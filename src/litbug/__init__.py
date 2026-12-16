"""litbug: BibTeX journal ranking checker powered by Polars and SCImago."""

from __future__ import annotations

import sys

from litbug.cli import main as cli_main

__all__ = ["main"]


def main() -> None:
    """Console script entry point for ``litbug``."""
    sys.exit(cli_main())
