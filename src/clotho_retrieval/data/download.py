"""Download and verify Clotho v2.1 from Zenodo.

Clotho v2.1 is open access on Zenodo (record 4783391), published by Tampere
University. There is no LDC release for Clotho; the reference loader contains
no LDC URLs at all, and every ``ldc.upenn.edu`` Clotho path returns HTTP 404.
The practical consequence is that no account, licence click-through or
embargo is involved, and the archives support HTTP Range requests.
"""

from __future__ import annotations

import hashlib
import logging
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import requests

from ..constants import (
    CLOTHO_FILES,
    CLOTHO_MD5,
    CLOTHO_SPLITS,
    CLOTHO_ZENODO_RECORD,
)

logger = logging.getLogger(__name__)

#: Files small enough that the caption CSVs and metadata can be fetched without
#: any of the multi-gigabyte audio archives.
METADATA_KINDS = ("captions", "metadata")

#: Progress bar granularity for the very large audio archives.
CHUNK_BYTES = 8 * 1024 * 1024


@dataclass
class DownloadReport:
    """What was downloaded, skipped and verified."""

    root: Path
    downloaded: list[Path] = field(default_factory=list)
    skipped: list[Path] = field(default_factory=list)
    verified: dict[str, str] = field(default_factory=dict)

    @property
    def total_bytes(self) -> int:
        return sum(p.stat().st_size for p in self.downloaded + self.skipped)

    def summary(self) -> str:
        gib = self.total_bytes / 1024**3
        return (
            f"{len(self.downloaded)} downloaded, {len(self.skipped)} already present "
            f"({gib:.2f} GiB in {self.root})"
        )


def file_url(filename: str, record: str = CLOTHO_ZENODO_RECORD) -> str:
    """Return the direct download URL for one Clotho archive member.

    The ``?download=1`` form is required. The Zenodo API content endpoint
    ignores the start offset of a Range header and always serves from byte 0,
    which silently breaks resumable downloads.
    """
    return f"https://zenodo.org/records/{record}/files/{filename}?download=1"


def md5sum(path: Path, chunk_size: int = CHUNK_BYTES) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest()


def _verify(path: Path) -> str:
    """Check a downloaded file against its published MD5."""
    expected = CLOTHO_MD5.get(path.name)
    if expected is None:
        logger.debug("No published checksum for %s; skipping verification", path.name)
        return "unverified"
    actual = md5sum(path)
    if actual != expected:
        raise ValueError(
            f"Checksum mismatch for {path.name}: expected {expected}, got {actual}. "
            "Delete the file and re-run the download."
        )
    return actual


def download_file(
    filename: str,
    dest_dir: Path,
    *,
    resume: bool = True,
    timeout: float = 60.0,
    verify: bool = True,
) -> Path:
    """Download one file, resuming a partial transfer when possible.

    Zenodo advertises ``accept-ranges: bytes``, so an interrupted 4.5 GB
    transfer can continue rather than restart.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    target = dest_dir / filename
    url = file_url(filename)

    if target.exists() and target.stat().st_size > 0:
        logger.info("Reusing existing %s (%.1f MiB)", filename, target.stat().st_size / 1024**2)
        if verify:
            _verify(target)
        return target

    partial = target.with_suffix(target.suffix + ".part")
    existing = partial.stat().st_size if (resume and partial.exists()) else 0
    headers = {"Range": f"bytes={existing}-"} if existing else {}

    mode = "ab" if existing else "wb"
    logger.info("Downloading %s (%s)", filename, f"resuming at {existing / 1024**2:.1f} MiB" if existing else "from start")
    with requests.get(url, headers=headers, stream=True, timeout=timeout) as response:
        response.raise_for_status()
        # A server that ignored the Range header answers 200 rather than 206,
        # in which case the existing bytes must be discarded, not appended.
        if existing and response.status_code != 206:
            logger.warning("Server ignored the Range request; restarting %s", filename)
            existing = 0
            mode = "wb"
        total = int(response.headers.get("Content-Length", 0)) + existing
        done = existing
        with partial.open(mode) as handle:
            for block in response.iter_content(chunk_size=CHUNK_BYTES):
                if not block:
                    continue
                handle.write(block)
                done += len(block)
                if total:
                    pct = 100.0 * done / total
                    logger.info("  %s: %5.1f%% (%.2f / %.2f GiB)", filename, pct, done / 1024**3, total / 1024**3)

    partial.replace(target)
    if verify:
        _verify(target)
    return target


def download_clotho(
    root: Path,
    splits: tuple[str, ...] = CLOTHO_SPLITS,
    *,
    include_audio: bool = True,
    include_metadata: bool = True,
    extract_audio: bool = True,
    verify: bool = True,
) -> DownloadReport:
    """Fetch the requested Clotho components into ``root``.

    Args:
        root: Destination directory, normally ``data/clotho``.
        splits: Which of development/validation/evaluation to fetch.
        include_audio: Download the 7z audio archives (about 7.0 GiB in total).
        include_metadata: Download the caption and metadata CSVs.
        extract_audio: Extract the archives after download.
        verify: Check every download against its published MD5.

    Returns:
        A :class:`DownloadReport` describing what was fetched.
    """
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    report = DownloadReport(root=root)

    for split in splits:
        if split not in CLOTHO_FILES:
            raise ValueError(f"Unknown Clotho split: {split!r}. Choose from {CLOTHO_FILES}.")
        files = CLOTHO_FILES[split]

        kinds: list[str] = []
        if include_metadata:
            kinds.extend(METADATA_KINDS)
        if include_audio:
            kinds.append("audio")

        for kind in kinds:
            filename = files[kind]
            target = root / filename
            existed = target.exists() and target.stat().st_size > 0
            path = download_file(filename, root, verify=verify)
            (report.skipped if existed else report.downloaded).append(path)
            report.verified[filename] = "ok" if verify else "not-checked"

        if include_audio and extract_audio:
            audio_dir = root / split
            if not audio_dir.exists():
                logger.info("Extracting %s audio archive", split)
                _extract_7z(root / files["audio"], audio_dir)
            else:
                logger.info("Audio for split %r already extracted to %s", split, audio_dir)

    logger.info(report.summary())
    return report


def _extract_7z(archive: Path, dest: Path) -> None:
    """Extract a 7z archive, flattening the single top-level split directory.

    Each archive holds ``<split>/<file>.wav`` and nothing else, so extraction
    flattens one level to give ``dest/<file>.wav``.
    """
    import py7zr

    dest.mkdir(parents=True, exist_ok=True)
    staging = dest.parent / f".{dest.name}.staging"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)

    with py7zr.SevenZipFile(archive, mode="r") as archive_handle:
        archive_handle.extractall(path=staging)

    # Collapse the single top-level directory that the archive adds.
    children = [c for c in staging.iterdir() if c.is_dir()]
    source = children[0] if len(children) == 1 else staging
    for item in source.iterdir():
        if item.is_file():
            shutil.move(str(item), dest / item.name)
    shutil.rmtree(staging)
    logger.info("Extracted %d files into %s", sum(1 for _ in dest.iterdir()), dest)


def ensure_metadata(root: Path, splits: tuple[str, ...] = CLOTHO_SPLITS) -> dict[str, Path]:
    """Guarantee the caption and metadata CSVs exist, returning their paths.

    Downloading only the CSVs is a few megabytes, which makes it cheap to run
    the split-size assertions and the unit tests without pulling 7 GiB of audio.
    """
    root = Path(root)
    paths: dict[str, Path] = {}
    for split in splits:
        for kind in METADATA_KINDS:
            filename = CLOTHO_FILES[split][kind]
            path = download_file(filename, root, verify=True)
            paths[f"{split}_{kind}"] = path
    return paths
