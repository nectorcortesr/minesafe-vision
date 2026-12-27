#!/usr/bin/env python3
"""Run the pixel-space intrusion pixel-space intrusion replay."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from minesafe.intrusion.pixel_baseline import main


if __name__ == "__main__":
    raise SystemExit(main())

