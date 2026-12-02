#!/usr/bin/env python3
"""Launch the F08 temporal-event viewer or headless exports."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from minesafe.f08 import main


if __name__ == "__main__":
    raise SystemExit(main())
