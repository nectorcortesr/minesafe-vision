#!/usr/bin/env python3
"""Run the F05 synthetic detection and annotation experiment."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from minesafe.f05 import main  # noqa: E402

raise SystemExit(main())
