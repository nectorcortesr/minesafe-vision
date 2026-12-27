from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from minesafe.datasets.manifest import ManifestValidationError, validate_dataset_manifest


ROOT = Path(__file__).parents[2]
MANIFEST = ROOT / "data" / "manifests" / "sequence_manifest.yaml"


def test_available_synthetic_sessions_are_separate_and_annotations_readable() -> None:
    result = validate_dataset_manifest(MANIFEST, ROOT)
    assert result["valid"] is True
    assert result["available_clips"] == 4
    assert result["shared_session_ids"] == []
    assert result["annotation_rows"]["haul-road-west-development-v1"] == 60
    assert result["annotation_rows"]["haul-road-east-evaluation-v1"] == 60
    assert result["annotation_rows"]["event-zone-crossings-v1"] == 60
    assert result["annotation_rows"]["tracking-haul-truck-occlusion-v1"] == 40
    assert "jrdb-external-evaluation-pending" in result["unavailable_clip_ids"]


def test_shared_session_across_development_and_evaluation_is_rejected(tmp_path: Path) -> None:
    document = yaml.safe_load(MANIFEST.read_text(encoding="utf-8"))
    development = next(clip for clip in document["clips"] if clip["partition"] == "development")
    evaluation = next(clip for clip in document["clips"] if clip["partition"] == "evaluation")
    evaluation["session_id"] = development["session_id"]
    changed = tmp_path / "manifest.yaml"
    changed.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")

    with pytest.raises(ManifestValidationError, match=development["session_id"]):
        validate_dataset_manifest(changed, ROOT)


def test_available_clip_with_missing_annotation_is_rejected(tmp_path: Path) -> None:
    document = yaml.safe_load(MANIFEST.read_text(encoding="utf-8"))
    m1_clip = next(clip for clip in document["clips"] if clip["clip_id"] == "haul-road-west-development-v1")
    m1_clip["annotation_path"] = "data/annotations/missing.csv"
    changed = tmp_path / "manifest.yaml"
    changed.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")

    with pytest.raises(ManifestValidationError, match="references missing annotation_path"):
        validate_dataset_manifest(changed, ROOT)


def test_available_clip_with_missing_video_is_rejected(tmp_path: Path) -> None:
    document = yaml.safe_load(MANIFEST.read_text(encoding="utf-8"))
    m1_clip = next(clip for clip in document["clips"] if clip["clip_id"] == "haul-road-west-development-v1")
    m1_clip["video_path"] = "data/clips/missing.mp4"
    changed = tmp_path / "manifest.yaml"
    changed.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")

    with pytest.raises(ManifestValidationError, match="references missing video_path"):
        validate_dataset_manifest(changed, ROOT)


def test_same_scenario_across_development_and_evaluation_is_rejected(tmp_path: Path) -> None:
    document = yaml.safe_load(MANIFEST.read_text(encoding="utf-8"))
    development = next(clip for clip in document["clips"] if clip["partition"] == "development")
    evaluation = next(clip for clip in document["clips"] if clip["partition"] == "evaluation")
    evaluation["scenario_id"] = development["scenario_id"]
    changed = tmp_path / "manifest.yaml"
    changed.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")

    with pytest.raises(ManifestValidationError, match="scenario_id shared by development and evaluation"):
        validate_dataset_manifest(changed, ROOT)


def test_same_sequence_across_development_and_evaluation_is_rejected(tmp_path: Path) -> None:
    document = yaml.safe_load(MANIFEST.read_text(encoding="utf-8"))
    development = next(clip for clip in document["clips"] if clip["partition"] == "development")
    evaluation = next(clip for clip in document["clips"] if clip["partition"] == "evaluation")
    evaluation["sequence_id"] = development["sequence_id"]
    changed = tmp_path / "manifest.yaml"
    changed.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")

    with pytest.raises(ManifestValidationError, match="sequence_id shared by development and evaluation"):
        validate_dataset_manifest(changed, ROOT)
