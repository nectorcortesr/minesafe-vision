#!/usr/bin/env python3
"""Validate the data manifest and export DatasetReadiness replay evidence."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from minesafe.datasets.readiness_benchmark import main


if __name__ == "__main__":
    raise SystemExit(main())
