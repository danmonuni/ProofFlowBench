"""Command line entry point: ``proofflow release ...``.

The study itself is driven by the scripts in ``experiments/``.
"""

from __future__ import annotations

import argparse
import sys
from typing import Optional, Sequence

from .release.cli import add_parser as add_release_parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="proofflow", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    add_release_parser(sub)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
