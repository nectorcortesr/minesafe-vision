#!/usr/bin/env python3
"""Run the Tracking temporal association replay."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from minesafe.perception.tracking_benchmark import main  # noqa: E402

raise SystemExit(main())
