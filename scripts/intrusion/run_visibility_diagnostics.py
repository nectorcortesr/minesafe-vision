#!/usr/bin/env python3
"""Run visibility diagnostics visibility diagnostics on the annotation alignment development clip."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from minesafe.intrusion.visibility_diagnostics import main


if __name__ == "__main__":
    raise SystemExit(main())
