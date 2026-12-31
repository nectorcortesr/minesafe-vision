"""HOG person detection and class-aware evaluation in native pixel coordinates."""
from __future__ import annotations

from dataclasses import dataclass
import math
import time

import cv2


@dataclass(frozen=True)
class Detection:
    box: tuple[float, float, float, float]
    class_name: str
    score: float


def box_iou(first, second):
    """IoU for half-open xyxy boxes; degenerate unions have IoU zero."""
    for box in (first, second):
        if len(box) != 4 or not all(math.isfinite(float(v)) for v in box) or box[2] < box[0] or box[3] < box[1]:
            raise ValueError('Box must be finite xyxy with min <= max')
    intersection = max(0, min(first[2], second[2]) - max(first[0], second[0])) * max(0, min(first[3], second[3]) - max(first[1], second[1]))
    area_a = (first[2]-first[0])*(first[3]-first[1])
    area_b = (second[2]-second[0])*(second[3]-second[1])
    union = area_a + area_b - intersection
    return intersection / union if union else 0.0


def match_detections(predictions, references, threshold=0.5):
    """Sort by score and match the best unused same-class reference."""
    if not 0 <= threshold <= 1:
        raise ValueError('IoU threshold must be between 0 and 1')
    if any(not math.isfinite(p.score) for p in predictions):
        raise ValueError('Detection scores must be finite')
    unused=set(range(len(references)))
    matches=[]
    for index, prediction in sorted(enumerate(predictions), key=lambda x: (-x[1].score, x[0])):
        options=[(box_iou(prediction.box, references[j].box), j) for j in sorted(unused) if prediction.class_name == references[j].class_name]
        if options:
            overlap, ref_index=max(options,key=lambda item:(item[0],-item[1]))
            if overlap >= threshold:
                unused.remove(ref_index)
                matches.append((index, ref_index, overlap))
    return matches


def evaluate_frame(predictions, references, threshold=0.5):
    matches=match_detections(predictions,references,threshold)
    tp=len(matches); fp=len(predictions)-tp; fn=len(references)-tp
    return {'tp':tp,'fp':fp,'fn':fn,'matches':matches}


def ratios(tp,fp,fn):
    return {'precision':tp/(tp+fp) if tp+fp else None,
            'recall':tp/(tp+fn) if tp+fn else None}


class HogPedestrianDetector:
    """OpenCV built-in pretrained HOG+linear SVM; scores are margins."""
    def __init__(self, group_threshold=2):
        start=time.perf_counter_ns()
        self.hog=cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        self.group_threshold=group_threshold
        self.initialization_ms=(time.perf_counter_ns()-start)/1e6

    def infer(self, image):
        start=time.perf_counter_ns()
        boxes, weights=self.hog.detectMultiScale(image, hitThreshold=0.0, winStride=(8,8), padding=(8,8), scale=1.05, groupThreshold=self.group_threshold)
        elapsed=(time.perf_counter_ns()-start)/1e6
        detections=[Detection((int(x),int(y),int(x+w),int(y+h)), 'pedestrian',float(score)) for (x,y,w,h),score in zip(boxes,weights)]
        if any(not math.isfinite(item.score) or item.box[2] <= item.box[0] or item.box[3] <= item.box[1] for item in detections):
            raise ValueError('HOG produced an invalid score or bounding box')
        return detections, elapsed
