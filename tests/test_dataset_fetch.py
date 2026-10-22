"""Tests for the dataset fetch and the reachability probe.

Clotho v2.1 is fetched from Zenodo, and Zenodo is not reachable from every
node of every cluster. The compute nodes of the CHUI cluster have no route
out to the internet, and a job that tried to download the audio there died
with::

    socket.gaierror: [Errno -2] Name or service not known
    urllib3.exceptions.NameResolutionError: HTTPSConnection(host='zenodo.org', port=443):
        Failed to resolve 'zenodo.org'

The traceback underneath that error is the one thing nobody can act on. It
names neither the node that failed nor the node that would have worked, and
it is forty lines long, so the part that matters is buried.

What is worth testing here is therefore the diagnosis, not the transfer:

* the probe tells a name that does not resolve from a connection that is
  refused, because the two have different causes;
* a failed transfer becomes an error that names the remedy;
* the check-only mode reports the remedy and exits with a status a shell
  script can act on.
"""

from __future__ import annotations

import importlib.util
import socket
import sys
from pathlib import Path

import pytest
import requests

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
SRC = ROOT / "src"


def _load_script(name: str):
    """Import a script by path, since scripts/ is not a package."""
    for path in (str(SCRIPTS), str(SRC)):
        if path not in sys.path:
            sys.path.insert(0, path)
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def download_module():
    from clotho_retrieval.data import download

    return download


@pytest.fixture(scope="module")
def download_script():
    return _load_script("download_clotho")


# ---------------------------------------------------------------------------
# The probe
# ---------------------------------------------------------------------------


def test_the_probe_names_a_host_that_does_not_resolve(download_module, monkeypatch):
    """A missing name and a refused connection are different problems.

    A compute node with no DNS cannot resolve anything. A node that
    resolves but has no route out is refused. Both look the same from the
    outside, and the difference decides whether the remedy is "use the
    login node" or "use the proxy the login node uses".
    """

    def no_dns(*args, **kwargs):
        raise socket.gaierror(-2, "Name or service not known")

    monkeypatch.setattr(download_module.socket, "getaddrinfo", no_dns)

    reachable, reason = download_module.check_zenodo_reachable()

    assert reachable is False
    assert "could not be resolved" in reason
    assert "zenodo.org" in reason


def test_the_probe_names_a_connection_that_is_refused(download_module, monkeypatch):
    """The name resolves but the route does not."""

    def refuse(*args, **kwargs):
        raise requests.exceptions.ConnectionError("connection refused")

    monkeypatch.setattr(download_module.socket, "getaddrinfo", lambda *a, **k: [])
    monkeypatch.setattr(download_module.requests, "head", refuse)

    reachable, reason = download_module.check_zenodo_reachable()

    assert reachable is False
    assert "could not be reached" in reason
    assert "zenodo.org" in reason


def test_the_probe_accepts_any_answer_below_five_hundred(download_module, monkeypatch):
    """A server that dislikes the method has still answered.

    A 403 or a 405 means the network path works, which is the only thing
    the probe asks about. Treating it as a failure would tell the operator
    to move the download to another node for no reason.
    """
    monkeypatch.setattr(download_module.socket, "getaddrinfo", lambda *a, **k: [])

    class _Response:
        status_code = 405

    monkeypatch.setattr(download_module.requests, "head", lambda *a, **k: _Response())

    reachable, reason = download_module.check_zenodo_reachable()

    assert reachable is True
    assert "zenodo.org" in reason


# ---------------------------------------------------------------------------
# The failure
# ---------------------------------------------------------------------------


def test_a_failed_transfer_becomes_an_error_that_names_the_remedy(
    download_module, tmp_path, monkeypatch
):
    """The traceback is replaced by a sentence that can be acted on.

    The raw failure is a ``requests.ConnectionError`` carrying a urllib3
    traceback, and neither the exception type nor the message says that the
    dataset has to be fetched on another node.
    """

    def refuse(*args, **kwargs):
        raise requests.exceptions.ConnectionError(
            "Failed to resolve 'zenodo.org' ([Errno -2] Name or service not known)"
        )

    monkeypatch.setattr(download_module.requests, "get", refuse)
    monkeypatch.setattr(
        download_module,
        "check_zenodo_reachable",
        lambda **kwargs: (False, "the name zenodo.org could not be resolved"),
    )

    with pytest.raises(download_module.DatasetUnreachable) as error:
        download_module.download_file(
            "clotho_audio_development.7z", tmp_path, verify=False
        )

    message = str(error.value)
    assert "could not be resolved" in message
    assert "route out to the internet" in message
    assert "login node" in message


def test_the_remedy_names_the_command_to_run(download_module):
    """The hint has to be runnable, not merely suggestive.

    The operator reading the log has to be able to copy one command out of
    it, and the transfer resumes, so a partial download is not lost.
    """
    hint = download_module.DATASET_FETCH_HINT
    assert "python scripts/download_clotho.py" in hint
    assert "--root" in hint
    assert "resumes" in hint


# ---------------------------------------------------------------------------
# The check-only mode
# ---------------------------------------------------------------------------


def test_the_check_only_mode_reports_the_remedy_and_exits_with_its_own_status(
    download_script, monkeypatch, capsys
):
    """A shell script has to be able to tell this failure from another one.

    The status is 3 rather than 1, so that a wrapper can tell "the network
    is the problem" from "the download ran and something else went wrong".
    """
    monkeypatch.setattr(sys, "argv", ["download_clotho.py", "--check-only"])
    monkeypatch.setattr(
        download_script,
        "check_zenodo_reachable",
        lambda **kwargs: (False, "the name zenodo.org could not be resolved"),
    )

    status = download_script.main()
    captured = capsys.readouterr()

    assert status == download_script.EXIT_UNREACHABLE
    assert status != 1
    assert "could not be resolved" in captured.out
    assert "login node" in captured.err


def test_the_check_only_mode_downloads_nothing(download_script, monkeypatch, capsys):
    """The probe must not fetch a byte.

    It runs before a multi-gigabyte transfer, and it is also used by the
    setup script to find out whether this node has a route out at all.
    """
    calls: list[str] = []

    def record(*args, **kwargs):
        calls.append("download")
        raise AssertionError("the probe must not download anything")

    monkeypatch.setattr(sys, "argv", ["download_clotho.py", "--check-only"])
    monkeypatch.setattr(
        download_script,
        "check_zenodo_reachable",
        lambda **kwargs: (True, "zenodo.org is reachable"),
    )
    monkeypatch.setattr(download_script, "download_clotho", record)

    status = download_script.main()
    captured = capsys.readouterr()

    assert status == 0
    assert calls == []
    assert "reachable" in captured.out


def test_a_reachable_host_leaves_the_check_only_mode_quiet(
    download_script, monkeypatch, capsys
):
    """Nothing is printed to stderr when there is nothing wrong."""
    monkeypatch.setattr(sys, "argv", ["download_clotho.py", "--check-only"])
    monkeypatch.setattr(
        download_script,
        "check_zenodo_reachable",
        lambda **kwargs: (True, "zenodo.org is reachable"),
    )

    status = download_script.main()
    captured = capsys.readouterr()

    assert status == 0
    assert captured.err == ""


# ---------------------------------------------------------------------------
# The summary printed after a successful download
# ---------------------------------------------------------------------------


def _fake_download(monkeypatch, download_script, root):
    """Replace the transfer so the summary block runs against real CSVs."""

    class _Report:
        def summary(self):
            return f"0 downloaded, 0 already present (0.00 GiB in {root})"

    monkeypatch.setattr(download_script, "download_clotho", lambda *a, **k: _Report())


def test_the_summary_reads_the_keys_the_statistics_function_actually_produces(
    download_script, synthetic_clotho_csv, monkeypatch, capsys
):
    """The summary must survive a real run over real CSVs.

    This block was never executed on the cluster until the setup script began
    fetching the audio, because it sits behind ``not metadata_only``. It then
    died on the first line that touched it::

        TypeError: argument should be a str or an os.PathLike object where
        __fspath__ returns a str, not 'ClothoSplit'

    ``dataset_statistics`` takes the data root and a tuple of split names, and
    nests the per-split detail under ``"splits"``. The block had been written
    against a flat dictionary with the key names of a different function, so
    fixing the argument alone would only have moved the failure to the next
    line. Driving ``main()`` over a synthetic release is what catches the
    whole shape at once.
    """
    _fake_download(monkeypatch, download_script, synthetic_clotho_csv)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "download_clotho.py",
            "--root",
            str(synthetic_clotho_csv),
            "--splits",
            "evaluation",
        ],
    )

    status = download_script.main()
    captured = capsys.readouterr()

    # The fixture holds three clips of five captions each.
    assert status == 0
    assert "3 clips" in captured.out
    assert "15 captions" in captured.out


def test_a_split_shorter_than_the_release_says_so_in_the_summary(
    download_script, synthetic_clotho_csv, monkeypatch, capsys
):
    """A short extraction is easy to miss when the counts are just printed.

    ``dataset_statistics`` logs a warning for a split whose size differs from
    the release, but a warning scrolls past in the middle of an install log. A
    split that came out short means every later stage will be scored on fewer
    clips than the report claims, so the count carries the expected value.
    """
    from clotho_retrieval.constants import CLOTHO_SPLIT_SIZES

    _fake_download(monkeypatch, download_script, synthetic_clotho_csv)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "download_clotho.py",
            "--root",
            str(synthetic_clotho_csv),
            "--splits",
            "evaluation",
        ],
    )

    download_script.main()
    captured = capsys.readouterr()

    assert f"the release has {CLOTHO_SPLIT_SIZES['evaluation']}" in captured.out


def test_the_metadata_only_run_does_not_touch_the_statistics(
    download_script, synthetic_clotho_csv, monkeypatch, capsys
):
    """With metadata only there is no audio, and no statistics to print.

    The block is skipped rather than run against a split whose audio is
    absent, which is what the Colab rehearsal path does.
    """
    _fake_download(monkeypatch, download_script, synthetic_clotho_csv)
    monkeypatch.setattr(
        sys,
        "argv",
        ["download_clotho.py", "--root", str(synthetic_clotho_csv), "--metadata-only"],
    )

    status = download_script.main()
    captured = capsys.readouterr()

    assert status == 0
    assert "clips" not in captured.out
