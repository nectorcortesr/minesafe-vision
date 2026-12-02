#!/usr/bin/env python3
"""Run the F04 metric ground-plane replay from a source checkout."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from minesafe.f04 import main  # noqa: E402

raise SystemExit(main())
