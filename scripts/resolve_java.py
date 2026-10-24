#!/usr/bin/env python
"""Find a Java runtime that the reference caption metrics can use.

This is the command line face of :mod:`clotho_retrieval.metrics.java_runtime`,
which holds the rule for what a usable runtime is. The rule belongs to the
metric library, and the setup script and the metric stage both ask it through
that module, so they cannot disagree about the same machine.

The path of the runtime that was found is printed on the first line and the
JDK home it belongs to on the second. The exit status is zero when a usable
runtime was found, one when none was, and two when the metric library could
not be imported and so nothing could be decided.

Usage::

    python scripts/resolve_java.py --env-path /path/to/conda/env
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from clotho_retrieval.metrics.java_runtime import (  # noqa: E402
    UNDECIDABLE,
    Undecidable,
    candidates,
    java_home,
    resolve,
)

__all__ = ["UNDECIDABLE", "Undecidable", "candidates", "java_home", "main", "resolve"]


def main(argv: list[str] | None = None) -> int:
    """Print the runtime that was found, and say so on the status."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--env-path",
        default=None,
        help="The conda environment prefix to look for a java executable in.",
    )
    args = parser.parse_args(argv)

    try:
        found = resolve(args.env_path)
    except Undecidable as exc:
        print(f"resolve_java: {exc}", file=sys.stderr)
        return UNDECIDABLE

    if found is None:
        print(
            "resolve_java: no java runtime the metric suite accepts was found",
            file=sys.stderr,
        )
        return 1

    java_path, home = found
    print(java_path)
    print(home)
    return 0


if __name__ == "__main__":
    sys.exit(main())
