#!/usr/bin/env python3
"""Validate session-level split boundaries and available annotation paths."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from minesafe.datasets.manifest import ManifestValidationError, validate_dataset_manifest


ROOT = Path(__file__).resolve().parents[2]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "data" / "manifests" / "sequence_manifest.yaml")
    args = parser.parse_args(argv)
    try:
        result = validate_dataset_manifest(args.manifest, ROOT)
    except ManifestValidationError as error:
        print(str(error), file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
