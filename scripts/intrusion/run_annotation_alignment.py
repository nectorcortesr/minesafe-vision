#!/usr/bin/env python3
"""Run the annotation alignment synthetic clip/annotation replay."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from minesafe.intrusion.annotation_alignment import main
from minesafe.datasets.synthetic_sequences import generate_sequence_assets, load_sequence_config


if __name__ == "__main__":
    if "--generate-data-only" in sys.argv:
        sys.argv.remove("--generate-data-only")
        config_path = Path(__file__).resolve().parents[2] / "configs" / "intrusion" / "synthetic_sequences.yaml"
        config = load_sequence_config(config_path)
        for sequence in config.sequences:
            result = generate_sequence_assets(config, sequence)
            print(
                f"Generated {result['sequence_id']}: {result['frames_written']} frames, "
                f"video={result['video_path']}, annotations={result['annotation_path']}"
            )
        raise SystemExit(0)
    raise SystemExit(main())
