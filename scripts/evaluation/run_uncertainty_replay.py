#!/usr/bin/env python3
"""Launch the Uncertainty uncertainty viewer or headless export."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from minesafe.evaluation.uncertainty_replay import main


if __name__ == "__main__":
    raise SystemExit(main())
