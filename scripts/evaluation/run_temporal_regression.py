#!/usr/bin/env python3
"""Export the fixed-configuration TemporalRegression N=2 replay without opening a window."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from minesafe.evaluation.event_benchmark import main as event_main


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs" / "evaluation" / "temporal_regression.yaml"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts" / "temporal_regression_corrected")
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    snapshot = args.output_dir / "effective_config.yaml"
    shutil.copyfile(CONFIG, snapshot)
    print(f"Effective replay configuration: {snapshot}")
    return event_main(
        [
            "--headless",
            "--config",
            str(snapshot),
            "--output-dir",
            str(args.output_dir),
        ]
    )


if __name__ == "__main__":
    raise SystemExit(main())
