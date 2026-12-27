#!/usr/bin/env python3
"""Run the GroundProjection metric ground-plane replay from a source checkout."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from minesafe.geometry.ground_projection import main  # noqa: E402

raise SystemExit(main())
