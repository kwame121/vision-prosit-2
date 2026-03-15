"""
Sprint 2: Non-maximum suppression from scratch.

Input: boxes (x1, y1, x2, y2), scores. Greedily keep top box, suppress others
with IoU above threshold. No torchvision.ops.nms; manual IoU and loop.
"""
import numpy as np


def box_iou_numpy(boxes_a: np.ndarray, boxes_b: np.ndarray):
    """
    IoU between two sets of boxes. boxes in xyxy format, shape (N, 4) and (M, 4).
    Returns (N, M) IoU array.
    """
    if boxes_a.size == 0 or boxes_b.size == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)

    x1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    y1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    x2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    y2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])
    inter_w = np.maximum(0, x2 - x1)
    inter_h = np.maximum(0, y2 - y1)
    inter = inter_w * inter_h
    area_a = (boxes_a[:, 2] - boxes_a[:, 0]) * (boxes_a[:, 3] - boxes_a[:, 1])
    area_b = (boxes_b[:, 2] - boxes_b[:, 0]) * (boxes_b[:, 3] - boxes_b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    union = np.maximum(union, 1e-6)
    return inter / union


def nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float):
    """
    Greedy NMS: sort by score descending; repeatedly take top, suppress overlapping.

    Args:
        boxes: (N, 4) in xyxy format.
        scores: (N,) float.
        iou_threshold: Suppress boxes with IoU >= this with the last kept box.

    Returns:
        indices: (K,) int array of indices to keep.
    """
    if len(boxes) == 0:
        return np.array([], dtype=np.int64)
    boxes = np.asarray(boxes, dtype=np.float64)
    scores = np.asarray(scores, dtype=np.float64)
    order = np.argsort(-scores)
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        if order.size == 1:
            break
        ious = box_iou_numpy(boxes[order[1:]], boxes[i : i + 1]).ravel()
        mask = ious < iou_threshold
        order = order[1:][mask]
    return np.array(keep, dtype=np.int64)


def nms_per_class(boxes: np.ndarray, scores: np.ndarray, class_ids: np.ndarray, iou_threshold: float):
    """
    Run NMS independently per class. boxes (N,4), scores (N,), class_ids (N,).
    Returns keep indices.
    """
    if len(boxes) == 0:
        return np.array([], dtype=np.int64)
    unique_classes = np.unique(class_ids)
    keep = []
    for c in unique_classes:
        mask = class_ids == c
        inds = np.where(mask)[0]
        if len(inds) == 0:
            continue
        keep_c = nms(boxes[inds], scores[inds], iou_threshold)
        keep.extend(inds[keep_c])
    return np.array(sorted(keep), dtype=np.int64)
