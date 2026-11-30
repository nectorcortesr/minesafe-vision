#!/usr/bin/env python3
"""Run the F02 coordinate-frame comparison from a source checkout."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from minesafe.f02 import main  # noqa: E402

raise SystemExit(main())
