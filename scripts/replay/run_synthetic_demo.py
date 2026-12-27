#!/usr/bin/env python3
"""Run the MineSafe demo directly from a source checkout."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from minesafe.replay.demo import main  # noqa: E402

raise SystemExit(main())
