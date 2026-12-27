#!/usr/bin/env python3
"""Launch the Event temporal-event viewer or headless exports."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from minesafe.evaluation.event_benchmark import main


if __name__ == "__main__":
    raise SystemExit(main())
