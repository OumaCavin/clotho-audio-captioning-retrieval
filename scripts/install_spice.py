#!/usr/bin/env python
"""Install the SPICE parser into the reference metric library's cache.

This is the command line face of :mod:`clotho_retrieval.metrics.spice_install`,
which holds the rule for where SPICE goes and where it comes from. The rule
belongs to the metric library, and both the setup script and the metric stage
go through the same module, so they cannot disagree about the same machine.

SPICE is the one caption metric that does not arrive with the Python package.
It is a Java program, so it has to be fetched, and the library's own
downloader for it fails on a cluster with no route out to the internet: it
wants the Stanford CoreNLP jars from Stanford's web server, and when that
cannot be reached it discards the SPICE distribution it had already
downloaded. This script fetches the two parts from sources that include Maven
Central, and it judges the result with the library's own check.

The exit status is zero when SPICE is installed and the library's check
accepts it, and one when it is not, so the setup script can report the
difference without reading the output.

Usage::

    python scripts/install_spice.py --cache-path /path/to/cache
    python scripts/install_spice.py --cache-path /path/to/cache --check-only
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from clotho_retrieval.metrics.spice_install import (  # noqa: E402
    install,
    metric_cache_path,
    selftest,
    spice_directory,
    spice_jar_path,
    verify,
)

__all__ = ["main", "selftest", "spice_directory", "spice_jar_path", "verify"]


def main(argv: Sequence[str] | None = None) -> int:
    """Install SPICE, or report whether it is installed."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache-path",
        default=None,
        help="The metric library's cache directory. Defaults to the "
        "AAC_METRICS_CACHE_PATH the library reads.",
    )
    parser.add_argument(
        "--tmp-path",
        default=None,
        help="Where the downloads are staged. Defaults to a directory beside "
        "the cache.",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="report whether SPICE is installed without downloading anything",
    )
    parser.add_argument(
        "--selftest",
        action="store_true",
        help="score one caption with the parser and report whether it worked",
    )
    parser.add_argument(
        "--java-path",
        default=None,
        help="the Java runtime to run the parser with. Defaults to the "
        "AAC_METRICS_JAVA_PATH the metric library reads, and then to java "
        "on PATH.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="reinstall even when SPICE is already there",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=60.0,
        help="how long a single connection may stall, in seconds",
    )
    args = parser.parse_args(argv)

    cache_path = args.cache_path
    if not cache_path:
        # The library's own rule, written down once: the path it is handed,
        # then AAC_METRICS_CACHE_PATH, then ~/.cache. The metric stage
        # resolves it the same way, so the directory this script writes to
        # is the directory the metric will look in.
        cache_path = metric_cache_path()
        print(f"install_spice: no cache path given, using {cache_path}")

    if args.check_only:
        installed, message = verify(cache_path)
        print(f"install_spice: {message}")
        print(f"install_spice: SPICE lives in {spice_directory(cache_path)}")
        print(f"install_spice: the parser jar is {spice_jar_path(cache_path)}")
        return 0 if installed else 1

    result = install(
        cache_path,
        tmp_path=args.tmp_path,
        force=args.force,
        timeout=args.timeout,
    )
    print(result.describe())
    print(f"install_spice: SPICE lives in {result.directory}")
    print(f"install_spice: the parser jar is {spice_jar_path(cache_path)}")

    if not args.selftest:
        return 0 if result.installed else 1

    java_path = (
        args.java_path
        or os.environ.get("AAC_METRICS_JAVA_PATH")
        or shutil.which("java")
        or "java"
    )
    passed, message = selftest(cache_path, java_path, tmp_path=args.tmp_path)
    print(f"install_spice: {message}")
    return 0 if (result.installed and passed) else 1


if __name__ == "__main__":
    raise SystemExit(main())
