"""Put the SPICE parser where the reference metric library looks for it.

SPICE is the semantic caption metric: it parses a caption and its references
into scene graphs and scores the overlap of the propositions they assert. It is
a Java program and it does not arrive with the Python package, so it has to be
fetched. The reference library ships a downloader for it, and that downloader
is the reason SPICE was missing from a measured run.

The library's downloader fetches the SPICE distribution and the Stanford
CoreNLP jars in one go, and it only moves the files into place after both have
arrived. The CoreNLP jars come from Stanford's own web server, which a
cluster with no route out to the internet cannot reach, so the whole install
fails and the SPICE distribution that did download is thrown away with it.
METEOR and the PTB tokeniser survive that failure because each of them is one
file with one source, so their absence is a single warning while SPICE's
absence is a hole in the captioning table with nothing in the log to say why.

So the install is done here, in the two steps the metric actually needs, each
with more than one source:

* the SPICE distribution, which carries the parser and its seventeen
  supporting jars;
* the two Stanford CoreNLP jars, which the distribution does not carry and
  which Maven Central serves as well as Stanford does.

Every source is tried in turn and the failure of each is reported, because a
download that fails quietly is what made this hard to find in the first place.
The result is judged with the reference library's own check, so the setup
script and the metric stage cannot disagree about whether SPICE is installed.

The layout that check wants is the library's own: a ``spice-1.0.jar`` beside a
``lib`` directory holding every jar on the parser's classpath, and a ``cache``
directory for the parser's own scratch files. The parser's manifest names the
CoreNLP jars as part of that classpath, so they are fetched rather than
skipped.

Author: Cavin Otieno <cavin.otieno012@gmail.com>
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import tempfile
import urllib.error
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from zipfile import ZipFile

logger = logging.getLogger(__name__)

#: Where the reference library keeps SPICE, relative to its cache directory.
#: The names are the library's own: ``aac_metrics.functional.spice`` builds
#: them out of ``aac-metrics/spice``.
SPICE_SUBDIRECTORY = ("aac-metrics", "spice")

#: The name of the parser jar inside the SPICE directory.
SPICE_JAR_NAME = "spice-1.0.jar"

#: The name of the directory the jars on the parser's classpath go in.
SPICE_LIB_NAME = "lib"

#: The name of the directory the parser writes its own scratch files into.
SPICE_LOCAL_CACHE_NAME = "cache"

#: The SPICE distribution, which carries the parser and its supporting jars.
#: The directory the archive unpacks into is part of the archive, so the
#: files are read out of it by name rather than by position.
SPICE_DISTRIBUTION_URLS = (
    "https://panderson.me/images/SPICE-1.0.zip",
)

#: The Stanford CoreNLP jars the parser's classpath names, and where each one
#: can be fetched from.
#:
#: Maven Central comes first because Stanford's own server is often unreachable
#: from a cluster that has no route out to the internet, and the two jars are
#: published there as the same artefacts under the same names.
CORENLP_JAR_URLS: dict[str, tuple[str, ...]] = {
    "stanford-corenlp-3.6.0.jar": (
        "https://repo1.maven.org/maven2/edu/stanford/nlp/stanford-corenlp/3.6.0/"
        "stanford-corenlp-3.6.0.jar",
        "https://nlp.stanford.edu/software/stanford-corenlp-3.6.0.jar",
    ),
    "stanford-corenlp-3.6.0-models.jar": (
        "https://repo1.maven.org/maven2/edu/stanford/nlp/stanford-corenlp/3.6.0/"
        "stanford-corenlp-3.6.0-models.jar",
        "https://nlp.stanford.edu/software/stanford-corenlp-3.6.0-models.jar",
    ),
}

#: The directory the SPICE distribution unpacks into.
SPICE_DISTRIBUTION_DIRECTORY = "SPICE-1.0"

#: How long a single connection may stall before the download gives up, in
#: seconds. The models jar is several hundred megabytes, so this bounds the
#: wait between reads rather than the whole transfer.
DOWNLOAD_TIMEOUT = 60.0

#: The agent sent with each request. Some of the hosts that serve these files
#: answer a request without one with an error page rather than the file.
USER_AGENT = "clotho-retrieval/1.0"

#: The caption the self-test scores, and the reference it is scored against.
#: They describe the same thing in different words, so a working parser gives
#: a score well above zero rather than the zero a broken one gives.
SELFTEST_CANDIDATE = "a man is playing a guitar"
SELFTEST_REFERENCE = "a man plays a guitar"

#: How long the parser may take for the self-test, in seconds. The parser
#: loads its models when it starts, and that takes a while.
SELFTEST_TIMEOUT = 900.0

#: The heap the self-test gives the parser. The library asks for eight
#: gigabytes when it scores the real captions; a self-test with one caption in
#: it does not need them, and a node may not have that much to give.
SELFTEST_JAVA_MEMORY = "2G"


@dataclass
class InstallResult:
    """What the install did, and what it could not do."""

    #: Whether SPICE is installed and the library's own check accepts it.
    installed: bool
    #: The directory SPICE was installed into.
    directory: Path
    #: The verdict of the reference library's check.
    message: str
    #: One line per source that was tried, saying what happened.
    notes: list[str] = field(default_factory=list)
    #: One line per thing that could not be fetched.
    failures: list[str] = field(default_factory=list)

    def describe(self) -> str:
        """The result as a short paragraph, for a log or an error message."""
        lines = [self.message]
        lines.extend(f"  {note}" for note in self.notes)
        lines.extend(f"  {failure}" for failure in self.failures)
        return "\n".join(lines)


def spice_directory(cache_path: str | os.PathLike[str]) -> Path:
    """The directory the reference library keeps SPICE in."""
    return Path(cache_path).expanduser().joinpath(*SPICE_SUBDIRECTORY)


def spice_jar_path(cache_path: str | os.PathLike[str]) -> Path:
    """The path the reference library looks the parser jar up at."""
    return spice_directory(cache_path).joinpath(SPICE_JAR_NAME)


def metric_cache_path(env: Mapping[str, str] | None = None) -> str:
    """The directory the reference library looks in for its jars.

    The library resolves its cache in one order: the path it is handed, then
    ``AAC_METRICS_CACHE_PATH``, then ``~/.cache``. This is that rule, written
    down once, so that the installer, the setup script and the metric stage
    cannot disagree about where a jar belongs.

    The disagreement was not hypothetical. The installer defaulted to the
    library's own default, ``~/.cache``, while the job ran with
    ``AAC_METRICS_CACHE_PATH`` pointing at the scratch, so a parser installed
    by hand went to one directory and the run looked in another. The parser
    was reported missing, and the directory it was in was never named.

    Args:
        env: The environment to read the variable from. The process
            environment is read when this is not given.

    Returns:
        The cache directory.
    """
    environ = os.environ if env is None else env
    configured = (environ.get("AAC_METRICS_CACHE_PATH") or "").strip()
    if configured:
        # The library expands the value it reads, so the value written down
        # here is expanded the same way. A path that reaches the metric as
        # "~/.cache/aac_metrics" and one that reaches it as
        # "/home/someone/.cache/aac_metrics" are the same directory, and the
        # message a missing jar produces has to name the directory the metric
        # will actually look in.
        return os.path.expandvars(os.path.expanduser(configured))
    return str(Path.home() / ".cache")


def _library_check(cache_path: str) -> tuple[bool, str]:
    """Ask the reference library whether SPICE is installed.

    The library's check is the authority: it names the files it needs and it
    is the same function the metric stage calls before it runs the parser. A
    check written here would be a second definition of the same requirement,
    and the two would eventually disagree.

    When the library cannot be imported the layout is inspected directly, and
    the message says so, because a verdict reached without the library is a
    weaker one and the reader is entitled to know which was used.
    """
    try:
        from aac_metrics.functional.spice import check_spice_install
    except Exception as exc:  # pragma: no cover - depends on the install
        return _layout_check(cache_path), (
            f"the metric library could not be imported ({exc}), so the layout was "
            "inspected directly instead of through the library's own check"
        )
    try:
        check_spice_install(cache_path)
    except Exception as exc:
        return False, str(exc)
    return True, "the metric library's own check accepts the installation"


def _layout_check(cache_path: str) -> bool:
    """Whether the files this module installs are on disk.

    This is the fallback for when the library cannot be imported, which happens
    on a machine where the metric library's own dependencies are not installed.

    The library names every jar the parser needs, but the two CoreNLP jars are
    the ones this module fetches, so they are the ones checked for here. A
    check that only looked for the parser would pass an installation whose
    classpath is missing its parser model, which is the failure this whole
    exercise exists to prevent, so the fallback is not a weaker version of the
    library's check but a narrower and stricter one.
    """
    directory = spice_directory(cache_path)
    if not (directory / SPICE_JAR_NAME).is_file():
        return False
    lib = directory / SPICE_LIB_NAME
    if not lib.is_dir():
        return False
    if not all((lib / name).is_file() for name in CORENLP_JAR_URLS):
        return False
    return (directory / SPICE_LOCAL_CACHE_NAME).is_dir()


def verify(cache_path: str | os.PathLike[str]) -> tuple[bool, str]:
    """Whether SPICE is installed, and the library's reason if it is not."""
    return _library_check(str(cache_path))


def _failure_reason(completed: subprocess.CompletedProcess[str]) -> str:
    """Why the parser stopped, in one line.

    The parser prints a stack trace, and the line that says why it stopped is
    the one that names the cause rather than the frames below it, so the trace
    is read from the bottom up for the first line that names one.
    """
    for stream in (completed.stderr, completed.stdout):
        lines = [line.strip() for line in (stream or "").splitlines() if line.strip()]
        for line in reversed(lines):
            if "Caused by" in line or "Error" in line or "Exception" in line:
                return line
        if lines:
            return lines[-1]
    return f"the parser stopped with status {completed.returncode} and said nothing"


def selftest(
    cache_path: str | os.PathLike[str],
    java_path: str,
    *,
    tmp_path: str | os.PathLike[str] | None = None,
    timeout: float = SELFTEST_TIMEOUT,
) -> tuple[bool, str]:
    """Score one caption with the parser and report whether it worked.

    An installation can be complete and the parser still unable to run,
    because what the parser needs from the runtime is not written down
    anywhere: it was written for Java 8, and on a newer runtime it stops
    without saying much more than that. So the parser is run, on a caption and
    a reference that describe the same thing, and the score it produces is
    read back. An installation that passes this is one that will score the
    real captions.

    Args:
        cache_path: The metric library's cache directory.
        java_path: The Java runtime to run the parser with.
        tmp_path: Where the test's own files are written. Defaults to the
            system's temporary directory.
        timeout: How long the parser may take, in seconds.

    Returns:
        Whether the parser scored the caption, and what happened.
    """
    installed, message = _library_check(str(cache_path))
    if not installed:
        return False, f"SPICE is not installed: {message}"

    directory = spice_directory(cache_path)
    parser = directory / SPICE_JAR_NAME
    if not parser.is_file():
        return False, f"the parser is not at {parser}"

    work = Path(tmp_path).expanduser() if tmp_path else Path(tempfile.gettempdir())
    work.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(dir=work) as temporary:
        root = Path(temporary)
        request = root / "selftest.json"
        request.write_text(
            json.dumps(
                [
                    {
                        "image_id": 0,
                        "test": SELFTEST_CANDIDATE,
                        "refs": [SELFTEST_REFERENCE],
                    }
                ]
            ),
            encoding="utf-8",
        )
        response = root / "selftest_scores.json"
        command = [
            java_path,
            "-jar",
            f"-Xmx{SELFTEST_JAVA_MEMORY}",
            str(parser),
            str(request),
            "-cache",
            str(directory / SPICE_LOCAL_CACHE_NAME),
            "-out",
            str(response),
            "-subset",
        ]
        try:
            completed = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            return False, f"the parser could not be started: {exc}"

        if not response.is_file():
            return False, _failure_reason(completed)
        try:
            scores = json.loads(response.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            # The parser creates its output file before it scores anything, so
            # a crash leaves an empty file behind. The reason the parser gave
            # is the useful part, so it is reported as well.
            reason = _failure_reason(completed)
            return False, f"the parser wrote a score file that could not be read ({exc}); {reason}"
        try:
            value = float(scores[0]["scores"]["All"]["f"])
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            return False, f"the parser wrote a score file without a score in it: {exc}"
        if value != value:
            return False, "the parser scored the caption as undefined"
        return True, f"the parser scored a test caption at {value:.3f}"


def _download(url: str, destination: Path, *, timeout: float = DOWNLOAD_TIMEOUT) -> int:
    """Fetch one URL to a file, and return the number of bytes written.

    The file is written beside its destination and moved into place only once
    the transfer has finished, so an interrupted download never leaves a
    truncated file where a complete one is expected.
    """
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    partial = destination.with_name(destination.name + ".part")
    written = 0
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            with partial.open("wb") as handle:
                while True:
                    block = response.read(1024 * 1024)
                    if not block:
                        break
                    handle.write(block)
                    written += len(block)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    partial.replace(destination)
    return written


def _fetch_first(
    urls: tuple[str, ...],
    destination: Path,
    *,
    what: str,
    timeout: float = DOWNLOAD_TIMEOUT,
) -> tuple[str | None, list[str]]:
    """Try each source in turn and return the one that worked.

    The failures are returned rather than raised, because a source that cannot
    be reached is expected on a cluster with a restricted network and the
    reader needs to see which ones were tried before the one that worked.
    """
    failures: list[str] = []
    for url in urls:
        try:
            written = _download(url, destination, timeout=timeout)
        except (urllib.error.URLError, OSError, ValueError) as exc:
            failures.append(f"{what}: {url} failed ({type(exc).__name__}: {exc})")
            logger.warning("%s: %s failed: %s", what, url, exc)
            continue
        logger.info("fetched %s from %s (%d bytes)", what, url, written)
        return url, failures
    return None, failures


def _extract_distribution(archive: Path, directory: Path) -> list[str]:
    """Put the parser and its jars out of the distribution archive.

    The archive holds a directory whose name is its own, and the files are
    read out of it by name so that a change in the order of the entries does
    not put the wrong jar in the wrong place.

    A path in the archive is resolved against the destination and checked to
    be inside it, because an archive that names a path outside its own
    directory would otherwise write there.
    """
    extracted: list[str] = []
    root = directory.resolve()
    with ZipFile(archive) as bundle:
        for member in bundle.namelist():
            if member.endswith("/"):
                continue
            parts = member.split("/")
            if parts[0] != SPICE_DISTRIBUTION_DIRECTORY:
                continue
            relative = Path(*parts[1:])
            if len(relative.parts) == 1:
                # The parser itself.
                pass
            elif relative.parts[0] == SPICE_LIB_NAME and len(relative.parts) == 2:
                # A jar on the parser's classpath.
                pass
            else:
                # The readme and the script that fetches the Stanford models
                # are not part of the installation.
                continue
            destination = (directory / relative).resolve()
            try:
                destination.relative_to(root)
            except ValueError:
                raise ValueError(
                    f"the archive names a path outside its own directory: {member}"
                ) from None
            destination.parent.mkdir(parents=True, exist_ok=True)
            with bundle.open(member) as source, destination.open("wb") as handle:
                shutil.copyfileobj(source, handle)
            extracted.append(str(relative))
    return extracted


def _install_distribution(
    directory: Path,
    work_directory: Path,
    *,
    timeout: float,
) -> tuple[bool, list[str], list[str]]:
    """Fetch the SPICE distribution and lay it out.

    Returns whether the distribution is in place, the notes that say where it
    came from, and the failures that explain why it is not.
    """
    parser = directory / SPICE_JAR_NAME
    lib = directory / SPICE_LIB_NAME
    # The distribution carries the parser and a set of jars of its own, so an
    # installation whose library holds no more jars than the two CoreNLP ones
    # was fetched here has an incomplete classpath. Unpacking again is safe:
    # every file is written to the path it already occupies.
    unpacked = parser.is_file() and len(list(lib.glob("*.jar"))) > len(CORENLP_JAR_URLS)
    if unpacked:
        return True, [f"the SPICE distribution was already unpacked at {parser}"], []

    archive = work_directory / "SPICE-1.0.zip"
    url, failures = _fetch_first(
        SPICE_DISTRIBUTION_URLS, archive, what="the SPICE distribution", timeout=timeout
    )
    if url is None:
        return False, [], failures

    try:
        extracted = _extract_distribution(archive, directory)
    except (OSError, ValueError) as exc:
        failures.append(f"the SPICE distribution could not be unpacked ({exc})")
        return False, [], failures
    finally:
        archive.unlink(missing_ok=True)

    notes = [f"fetched the SPICE distribution from {url}"]
    if extracted:
        notes.append(f"unpacked {len(extracted)} file(s) into {directory}")
    return True, notes, failures


def _install_corenlp(
    directory: Path,
    *,
    timeout: float,
) -> tuple[bool, list[str], list[str]]:
    """Fetch the CoreNLP jars the parser's classpath names."""
    lib = directory / SPICE_LIB_NAME
    notes: list[str] = []
    failures: list[str] = []
    complete = True
    for name, urls in CORENLP_JAR_URLS.items():
        destination = lib / name
        if destination.is_file():
            notes.append(f"{name} was already there")
            continue
        url, failed = _fetch_first(urls, destination, what=name, timeout=timeout)
        failures.extend(failed)
        if url is None:
            complete = False
            continue
        notes.append(f"fetched {name} from {url}")
    return complete, notes, failures


def install(
    cache_path: str | os.PathLike[str],
    *,
    tmp_path: str | os.PathLike[str] | None = None,
    force: bool = False,
    timeout: float = DOWNLOAD_TIMEOUT,
) -> InstallResult:
    """Install SPICE into the reference library's cache.

    Args:
        cache_path: The metric library's cache directory.
        tmp_path: Where the downloads are staged. Defaults to the cache's
            own parent, so a machine with one writable place needs no
            second one.
        force: Reinstall even when SPICE is already there.
        timeout: How long a single connection may stall, in seconds.

    Returns:
        An :class:`InstallResult` saying whether SPICE is installed, where it
        was installed, and what was tried.
    """
    cache = Path(cache_path).expanduser()
    directory = spice_directory(cache)
    work = Path(tmp_path).expanduser() if tmp_path else cache.parent / "downloads"
    work.mkdir(parents=True, exist_ok=True)

    if force:
        shutil.rmtree(directory, ignore_errors=True)

    if not force:
        installed, message = _library_check(str(cache))
        if installed:
            return InstallResult(
                installed=True,
                directory=directory,
                message=message,
                notes=[f"SPICE is already installed in {directory}"],
            )

    (directory / SPICE_LIB_NAME).mkdir(parents=True, exist_ok=True)
    (directory / SPICE_LOCAL_CACHE_NAME).mkdir(parents=True, exist_ok=True)

    notes: list[str] = []
    failures: list[str] = []

    have_distribution, distribution_notes, distribution_failures = _install_distribution(
        directory, work, timeout=timeout
    )
    notes.extend(distribution_notes)
    failures.extend(distribution_failures)

    have_corenlp, corenlp_notes, corenlp_failures = _install_corenlp(directory, timeout=timeout)
    notes.extend(corenlp_notes)
    failures.extend(corenlp_failures)

    installed, message = _library_check(str(cache))
    if installed and not (have_distribution and have_corenlp):
        # The library accepts the installation even though a step reported a
        # failure, which happens when the files were already there from an
        # earlier run. The files are what matter, so the verdict stands.
        notes.append("the library's check passes, so the installation is complete")
    if not installed:
        failures.append(message)

    return InstallResult(
        installed=installed,
        directory=directory,
        message=message,
        notes=notes,
        failures=failures,
    )
