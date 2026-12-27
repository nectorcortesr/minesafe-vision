#!/usr/bin/env python3
"""Run the Distortion radial-distortion demo from a source checkout."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from minesafe.camera.distortion_replay import main  # noqa: E402

raise SystemExit(main())
