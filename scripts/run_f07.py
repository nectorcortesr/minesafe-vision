#!/usr/bin/env python3
"""Launch the F07 uncertainty viewer or headless export."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from minesafe.f07 import main


if __name__ == "__main__":
    raise SystemExit(main())
