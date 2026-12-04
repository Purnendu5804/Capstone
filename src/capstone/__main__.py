"""Module entrypoint for `python -m capstone`."""

from __future__ import annotations

import sys

from capstone.cli import main

if __name__ == "__main__":
    sys.exit(main())
