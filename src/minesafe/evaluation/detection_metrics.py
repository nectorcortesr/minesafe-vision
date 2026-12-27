"""IoU matching and detection metrics for the Detection synthetic clips."""

from __future__ import annotations

from dataclasses import dataclass

from minesafe.perception.synthetic_detections import Box


@dataclass(frozen=True)
class DetectionMetrics:
    tp: int
    fp: int
    fn: int
    precision: float
    recall: float | None
    matched_pairs: tuple[tuple[int, int, float], ...]


def box_iou(first: Box, second: Box) -> float:
    """Intersection-over-union for half-open xyxy boxes in pixel units."""
    left = max(first[0], second[0])
    top = max(first[1], second[1])
    right = min(first[2], second[2])
    bottom = min(first[3], second[3])
    intersection = max(0, right - left) * max(0, bottom - top)
    first_area = max(0, first[2] - first[0]) * max(0, first[3] - first[1])
    second_area = max(0, second[2] - second[0]) * max(0, second[3] - second[1])
    union = first_area + second_area - intersection
    return float(intersection / union) if union else 0.0


def match_boxes(
    predictions: list[Box], ground_truth: list[Box], iou_threshold: float = 0.5
) -> tuple[tuple[int, int, float], ...]:
    """Maximum-cardinality one-to-one matching over edges above the IoU gate."""
    adjacency: list[list[tuple[int, float]]] = []
    for prediction in predictions:
        overlaps = [
            (truth_index, box_iou(prediction, truth))
            for truth_index, truth in enumerate(ground_truth)
        ]
        adjacency.append(
            sorted(
                ((index, iou) for index, iou in overlaps if iou >= iou_threshold),
                key=lambda pair: (-pair[1], pair[0]),
            )
        )

    truth_to_prediction: dict[int, int] = {}

    def assign(prediction_index: int, visited_truths: set[int]) -> bool:
        for truth_index, _ in adjacency[prediction_index]:
            if truth_index in visited_truths:
                continue
            visited_truths.add(truth_index)
            previous_prediction = truth_to_prediction.get(truth_index)
            if previous_prediction is None or assign(previous_prediction, visited_truths):
                truth_to_prediction[truth_index] = prediction_index
                return True
        return False

    for prediction_index in range(len(predictions)):
        assign(prediction_index, set())

    pairs = []
    for truth_index, prediction_index in truth_to_prediction.items():
        pairs.append(
            (
                prediction_index,
                truth_index,
                box_iou(predictions[prediction_index], ground_truth[truth_index]),
            )
        )
    return tuple(sorted(pairs, key=lambda pair: (pair[0], pair[1])))


def evaluate_boxes(
    predictions: list[Box],
    ground_truth: list[Box],
    iou_threshold: float = 0.5,
) -> DetectionMetrics:
    matches = match_boxes(predictions, ground_truth, iou_threshold)
    tp = len(matches)
    fp = len(predictions) - tp
    fn = len(ground_truth) - tp
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else None
    return DetectionMetrics(tp, fp, fn, precision, recall, matches)


def aggregate_metrics(metrics: list[DetectionMetrics]) -> DetectionMetrics:
    tp = sum(item.tp for item in metrics)
    fp = sum(item.fp for item in metrics)
    fn = sum(item.fn for item in metrics)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else None
    pairs = tuple(pair for item in metrics for pair in item.matched_pairs)
    return DetectionMetrics(tp, fp, fn, precision, recall, pairs)
