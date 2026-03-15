"""
Sprint 2: Evaluation script for detection (mAP@0.5, optional mIoU).
Run from project root: python eval/eval_detection.py
"""
import os
import sys
import argparse
import numpy as np
import torch
from tqdm import tqdm

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
from config import sprint2_config as config
from unet import UNetEncoder
from detection_head import DetectionHead
from load.dataset_detection import get_detection_loaders, DetectionDataset, GRID_H, GRID_W
from nms import nms_per_class, box_iou_numpy


class EncoderDetectionModel(torch.nn.Module):
    def __init__(self):
        super(EncoderDetectionModel, self).__init__()
        self.encoder = UNetEncoder()
        self.head = DetectionHead()

    def forward(self, x):
        feats = self.encoder(x)
        return self.head(feats[0])


def compute_ap(recalls, precisions):
    """Area under precision-recall curve (interpolated)."""
    ap = 0.0
    for t in np.arange(0, 1.01, 0.1):
        if np.sum(recalls >= t) == 0:
            p = 0
        else:
            p = np.max(precisions[recalls >= t])
        ap += p / 11.0
    return ap


def compute_map(pred_boxes, pred_scores, pred_classes, gt_boxes, gt_classes, iou_thresh=0.5):
    """
    pred_boxes: list of (N,4) xyxy
    pred_scores: list of (N,)
    pred_classes: list of (N,)
    gt_boxes: list of (M,4) xyxy
    gt_classes: list of (M,)
    Returns mAP (scalar) and per-class AP dict.
    """
    num_classes = config.NUM_CLASSES
    all_scores = [[] for _ in range(num_classes)]
    all_tp = [[] for _ in range(num_classes)]
    all_gt_count = [0] * num_classes

    for pb, ps, pc, gb, gc in zip(pred_boxes, pred_scores, pred_classes, gt_boxes, gt_classes):
        gb = np.asarray(gb) if len(gb) else np.zeros((0, 4))
        gc = np.asarray(gc) if len(gc) else np.zeros(0, dtype=np.int64)
        for c in range(num_classes):
            all_gt_count[c] += np.sum(gc == c)
        pb = np.asarray(pb) if len(pb) else np.zeros((0, 4))
        ps = np.asarray(ps) if len(ps) else np.zeros(0)
        pc = np.asarray(pc) if len(pc) else np.zeros(0, dtype=np.int64)
        for c in range(num_classes):
            mask = pc == c
            if not np.any(mask):
                continue
            pred_c = pb[mask]
            score_c = ps[mask]
            gt_c = gb[gc == c]
            if len(gt_c) == 0:
                all_scores[c].extend(score_c.tolist() if hasattr(score_c, 'tolist') else score_c)
                all_tp[c].extend([0] * len(score_c))
                continue
            ious = box_iou_numpy(pred_c, gt_c)
            order = np.argsort(-score_c)
            matched_gt = set()
            for idx in order:
                s = score_c[idx]
                iou_row = ious[idx]
                best_j = np.argmax(iou_row)
                tp = 1 if iou_row[best_j] >= iou_thresh and best_j not in matched_gt else 0
                if tp:
                    matched_gt.add(best_j)
                all_scores[c].append(s)
                all_tp[c].append(tp)

    aps = []
    for c in range(num_classes):
        if all_gt_count[c] == 0:
            aps.append(float("nan"))
            continue
        sc = np.array(all_scores[c])
        tp = np.array(all_tp[c])
        if len(sc) == 0:
            aps.append(0.0)
            continue
        order = np.argsort(-sc)
        tp = tp[order]
        fp = 1 - tp
        tp_cum = np.cumsum(tp)
        fp_cum = np.cumsum(fp)
        recalls = tp_cum / all_gt_count[c]
        precisions = tp_cum / (tp_cum + fp_cum + 1e-12)
        ap = compute_ap(recalls, precisions)
        aps.append(ap)
    return np.nanmean(aps), aps


def run_evaluation(model, data_loader, device):
    """
    Run detection evaluation (mAP@0.5) on the given model and loader.
    Returns (mAP, per_class_aps). If data_loader is None, returns (nan, []).
    """
    if data_loader is None:
        return float("nan"), []

    model.eval()
    pred_boxes_list = []
    pred_scores_list = []
    pred_classes_list = []
    gt_boxes_list = []
    gt_classes_list = []

    with torch.no_grad():
        for images, targets in tqdm(data_loader, desc="Eval", leave=False):
            images = images.to(device)
            pred_obj, pred_cls, pred_box = model(images)
            decoded = DetectionHead.decode_to_boxes(
                pred_obj, pred_cls, pred_box,
                score_thresh=config.NMS_SCORE_THRESHOLD,
                topk=100,
            )
            for b, (boxes, scores, cls_ids) in enumerate(decoded):
                boxes = np.asarray(boxes)
                scores = np.asarray(scores)
                cls_ids = np.asarray(cls_ids)
                if len(boxes) > 0:
                    keep = nms_per_class(
                        boxes, scores, cls_ids,
                        iou_threshold=config.NMS_IOU_THRESHOLD,
                    )
                    boxes = boxes[keep]
                    scores = scores[keep]
                    cls_ids = cls_ids[keep]
                pred_boxes_list.append(boxes)
                pred_scores_list.append(scores)
                pred_classes_list.append(cls_ids)

            B = images.size(0)
            for b in range(B):
                mask = targets["mask"][b].numpy()
                tcls = targets["target_cls"][b].numpy()
                tbox = targets["target_box"][b].numpy()
                gt_b = []
                gt_c = []
                for i in range(GRID_H):
                    for j in range(GRID_W):
                        if mask[0, i, j] < 0.5:
                            continue
                        cx_n, cy_n, w_n, h_n = tbox[:, i, j]
                        cx_px = cx_n * config.DETECTION_INPUT_WIDTH
                        cy_px = cy_n * config.DETECTION_INPUT_HEIGHT
                        w_px = w_n * config.DETECTION_INPUT_WIDTH
                        h_px = h_n * config.DETECTION_INPUT_HEIGHT
                        x1 = cx_px - w_px / 2
                        y1 = cy_px - h_px / 2
                        x2 = cx_px + w_px / 2
                        y2 = cy_px + h_px / 2
                        gt_b.append([x1, y1, x2, y2])
                        gt_c.append(int(tcls[i, j]))
                gt_boxes_list.append(np.array(gt_b) if gt_b else np.zeros((0, 4)))
                gt_classes_list.append(np.array(gt_c) if gt_c else np.zeros(0, dtype=np.int64))

    mAP, aps = compute_map(
        pred_boxes_list, pred_scores_list, pred_classes_list,
        gt_boxes_list, gt_classes_list,
        iou_thresh=config.MAP_IOU_THRESHOLD,
    )
    return float(mAP), list(aps)


def main():
    parser = argparse.ArgumentParser(description="Sprint 2: evaluate detection mAP@0.5.")
    parser.add_argument("--ckpt", type=str, required=True, help="Path to sprint2 detection checkpoint")
    parser.add_argument("--batch-size", type=int, default=config.DETECTION_BATCH_SIZE)
    parser.add_argument("--image-dir", type=str, default=None, help="Override: image dir for eval (use with --annotations-dir for comparative analysis)")
    parser.add_argument("--annotations-dir", type=str, default=None, help="Override: annotations dir for eval (use with --image-dir)")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.image_dir and args.annotations_dir:
        if not os.path.isdir(args.image_dir) or not os.path.isdir(args.annotations_dir):
            print("--image-dir and --annotations-dir must be existing directories.")
            return
        dataset = DetectionDataset(args.image_dir, args.annotations_dir)
        val_loader = torch.utils.data.DataLoader(
            dataset, batch_size=args.batch_size, shuffle=False, num_workers=0
        )
    else:
        _, val_loader = get_detection_loaders(batch_size=args.batch_size)
    if val_loader is None:
        print("No validation data. Add annotations to config paths or use --image-dir and --annotations-dir.")
        return

    model = EncoderDetectionModel().to(device)
    state = torch.load(args.ckpt, map_location=device)
    if isinstance(state, dict) and "model" in state:
        state = state["model"]
    model.load_state_dict(state, strict=True)

    mAP, aps = run_evaluation(model, val_loader, device)
    print(f"mAP@{config.MAP_IOU_THRESHOLD}: {mAP:.4f}")
    for c, name in enumerate(config.CLASS_NAMES):
        print(f"  {name}: AP = {aps[c]:.4f}" if not np.isnan(aps[c]) else f"  {name}: no GT")


if __name__ == "__main__":
    main()
