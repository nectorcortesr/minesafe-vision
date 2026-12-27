from pathlib import Path

import pytest

from minesafe.perception.detection_benchmark import (
    _build_clip_evaluation,
    evaluate_source_frames,
    load_experiment_config,
    tune_shape_threshold,
)
from minesafe.perception.hsv_detector import HSVComponentDetector
from minesafe.evaluation.detection_metrics import aggregate_metrics, box_iou, evaluate_boxes
from minesafe.perception.synthetic_detections import SyntheticDetectionClip


ROOT = Path(__file__).parents[2]
CONFIG = ROOT / "configs" / "perception" / "detection_benchmark.yaml"


def _experiment():
    config = load_experiment_config(CONFIG)
    detector = HSVComponentDetector(config.detector)
    return config, detector


def test_iou_matches_the_known_shifted_box_example() -> None:
    assert box_iou((0, 0, 20, 40), (5, 0, 25, 40)) == pytest.approx(0.6)


def test_box_matching_is_one_to_one_and_maximizes_matches() -> None:
    predictions = [(0, 0, 40, 40), (0, 0, 20, 40)]
    ground_truth = [(0, 0, 20, 40), (20, 0, 40, 40)]
    metrics = evaluate_boxes(predictions, ground_truth, iou_threshold=0.5)

    assert metrics.tp == 2
    assert metrics.fp == 0
    assert metrics.fn == 0
    assert len({pair[0] for pair in metrics.matched_pairs}) == 2
    assert len({pair[1] for pair in metrics.matched_pairs}) == 2


def test_development_selects_one_point_five_and_reserved_metrics_match_expected() -> None:
    config, detector = _experiment()
    development = SyntheticDetectionClip(config.source, config.source.clips["development"])
    development_frames = [development.frame(index) for index in range(development.spec.frames)]
    threshold, sweep = tune_shape_threshold(
        development_frames,
        detector,
        config.shape_ratio_candidates,
        config.iou_threshold,
    )

    assert threshold == 1.5
    assert [(value, metrics.fp, metrics.fn) for value, metrics in sweep] == [
        (0.5, 0, 0),
        (1.0, 0, 0),
        (1.5, 0, 0),
        (2.1, 0, 12),
    ]

    reserved = SyntheticDetectionClip(config.source, config.source.clips["reserved"])
    frames = [reserved.frame(index) for index in range(reserved.spec.frames)]
    evaluation = _build_clip_evaluation("reserved", frames, detector, threshold, config.iou_threshold)

    assert (evaluation.color_total.tp, evaluation.color_total.fp, evaluation.color_total.fn) == (10, 4, 0)
    assert evaluation.color_total.precision == pytest.approx(10 / 14)
    assert evaluation.color_total.recall == 1.0
    assert (evaluation.shape_total.tp, evaluation.shape_total.fp, evaluation.shape_total.fn) == (10, 0, 0)
    assert evaluation.shape_total.precision == 1.0
    assert evaluation.shape_total.recall == 1.0
    assert evaluation.unobserved_frames == 2
    assert [index for index, frame in enumerate(frames) if not frame.annotation.visible] == [8, 9]
    assert frames[8].annotation.pedestrian_box_xyxy is None
    assert frames[8].annotation.footpoint_px is None


def test_a_proposal_during_occlusion_is_false_positive_not_unknown_truth() -> None:
    metrics = evaluate_boxes([(50, 50, 70, 90)], [], iou_threshold=0.5)
    assert (metrics.tp, metrics.fp, metrics.fn) == (0, 1, 0)


def test_manual_development_threshold_two_point_one_discards_people() -> None:
    config, detector = _experiment()
    development = SyntheticDetectionClip(config.source, config.source.clips["development"])
    frames = [development.frame(index) for index in range(development.spec.frames)]
    metrics = aggregate_metrics(
        [frame.shape_metrics for frame in evaluate_source_frames(frames, detector, 2.1, config.iou_threshold)]
    )
    assert (metrics.tp, metrics.fp, metrics.fn) == (0, 0, 12)


def test_tall_same_color_challenge_passes_both_rules() -> None:
    config, detector = _experiment()
    challenge = SyntheticDetectionClip(config.source, config.source.clips["challenge"])
    frames = [challenge.frame(index) for index in range(challenge.spec.frames)]
    evaluation = _build_clip_evaluation("challenge", frames, detector, 1.5, config.iou_threshold)
    assert (evaluation.shape_total.tp, evaluation.shape_total.fp, evaluation.shape_total.fn) == (8, 4, 0)
    assert evaluation.shape_total.precision == pytest.approx(8 / 12)
