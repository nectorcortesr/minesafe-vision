#!/usr/bin/env python3
"""Run the Resize coordinate-frame comparison from a source checkout."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from minesafe.geometry.resize_replay import main  # noqa: E402

raise SystemExit(main())
