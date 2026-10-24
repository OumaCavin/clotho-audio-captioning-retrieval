#!/usr/bin/env python
"""Choose the Java runtime that the caption metrics can actually run on.

The metric library refuses a Java runtime outside the range its metrics were
written for, and the setup script already asks it, so the runtime that is
chosen here is one the library accepts. Accepting a runtime is not the same as
being able to run the metrics on it.

SPICE is the metric that tells the two apart. It is a Java program that was
written in 2016 for Java 8, and the two things it needs are not written down
anywhere: it reflects into the private fields of the classes of the standard
library, which Java 9 forbids unless the packages are opened to it, and it
computes its score with a script engine that Java 15 removed. The first is
remedied by opening the packages, the second cannot be remedied at all.

So the parser is run. One caption is scored against one reference, and the
score is read back. A runtime that cannot do that is a runtime that will
leave SPICE and SPIDEr unmeasured, and the setup log says so while there is
still time to do something about it.

The runtime itself is tried first, and it is the answer when it works. Only
when it fails, and only on a runtime with a module system, a launcher that
opens the packages the parser needs is written and tried as well. A runtime
that works is therefore never given anything it did not need.

The program to use is written to the standard output on its own, so it can be
read with a command substitution, and everything else is written to the
standard error.

Usage::

    python scripts/choose_metrics_java.py --java /path/to/java --cache-path /path/to/cache
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from clotho_retrieval.metrics.java_runtime import choose_working_java  # noqa: E402
from clotho_retrieval.metrics.spice_install import (  # noqa: E402
    metric_cache_path,
    selftest,
)

__all__ = ["main"]


def main(argv: Sequence[str] | None = None) -> int:
    """Choose the runtime, and write it to the standard output."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--java",
        required=True,
        help="the Java runtime to try",
    )
    parser.add_argument(
        "--cache-path",
        default=None,
        help="the metric library's cache directory. Defaults to the "
        "AAC_METRICS_CACHE_PATH the library reads.",
    )
    parser.add_argument(
        "--launcher-dir",
        default=None,
        help="where a launcher is written if one is needed. Defaults to a "
        "bin directory beside the cache.",
    )
    parser.add_argument(
        "--tmp-path",
        default=None,
        help="where the test's own files are written",
    )
    args = parser.parse_args(argv)

    cache_path = args.cache_path
    if not cache_path:
        # The library's own rule, written down once, so that this probe
        # looks for the parser where the metric stage will look for it.
        cache_path = metric_cache_path()
    launcher_dir = (
        Path(args.launcher_dir) if args.launcher_dir else Path(cache_path).parent / "bin"
    )

    def probe(program: str) -> tuple[bool, str]:
        return selftest(cache_path, program, tmp_path=args.tmp_path)

    program, message, worked = choose_working_java(args.java, launcher_dir, probe)
    print(f"choose_metrics_java: {message}", file=sys.stderr)
    print(program)
    return 0 if worked else 1


if __name__ == "__main__":
    raise SystemExit(main())
