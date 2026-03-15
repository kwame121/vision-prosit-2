"""
Create detection annotations from Kaggle Cityscapes Image Pairs.

Each composite image is 256×512: left half = RGB photo, right half = segmentation
label (RGB colors from the 19-class Cityscapes palette). This script splits each
composite, maps label pixels to Sprint 2's 8 classes, extracts bounding boxes
via connected components, and writes per-image JSON + left-half images.

Usage (from project root):
  python transform/create_detection_from_cityscapes_pairs.py --pairs-dir ./data/cityscapes_pairs
"""
import os
import sys
import json
import argparse
from collections import Counter
import numpy as np
from PIL import Image
from tqdm import tqdm

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
from config import sprint2_config as config

# Cityscapes 19-class palette (RGB -> trainId 0..18). Matches official
# cityscapesScripts/helpers/labels.py (trainId 0-18 evaluation classes).
# https://github.com/mcordts/cityscapesScripts/blob/master/cityscapesscripts/helpers/labels.py
CITYSCAPES_COLORS = {
    (128, 64, 128): 0,
    (244, 35, 232): 1,
    (70, 70, 70): 2,
    (102, 102, 156): 3,
    (190, 153, 153): 4,
    (153, 153, 153): 5,
    (250, 170, 30): 6,
    (220, 220, 0): 7,
    (107, 142, 35): 8,
    (152, 251, 152): 9,
    (70, 130, 180): 10,
    (220, 20, 60): 11,
    (255, 0, 0): 12,
    (0, 0, 142): 13,
    (0, 0, 70): 14,
    (0, 60, 100): 15,
    (0, 80, 100): 16,
    (0, 0, 230): 17,
    (119, 11, 32): 18,
}

# Official labelId -> trainId (from labels.py; only ids with trainId 0-18).
# Used when the label half is grayscale/indexed (labelIds) instead of RGB.
LABELID_TO_TRAINID = {
    7: 0, 8: 1, 11: 2, 12: 3, 13: 4, 17: 5, 18: 5, 19: 6, 20: 7, 21: 8,
    22: 9, 23: 10, 24: 11, 25: 12, 26: 13, 27: 14, 28: 15, 31: 16, 32: 17, 33: 18,
}

# Cityscapes trainId (0..18) -> Sprint 2 class_id (0..7). Only classes we detect.
CITYSCAPES_TO_SPRINT2 = {
    5: 3,   # pole -> traffic_cone
    6: 5,   # traffic light -> sign
    7: 5,   # traffic sign -> sign
    11: 1,  # person -> pedestrian
    12: 1,  # rider -> pedestrian
    13: 0,  # car -> vehicle
    14: 0,  # truck -> vehicle
    15: 0,  # bus -> vehicle
    16: 0,  # train -> vehicle
    17: 2,  # motorcycle -> motorcycle
    18: 2,  # bicycle -> motorcycle
}

# Human-readable names for trainId 0..18 (for diagnostic output)
CITYSCAPES_TRAINID_NAMES = [
    "road", "sidewalk", "building", "wall", "fence", "pole", "traffic light",
    "traffic sign", "vegetation", "terrain", "sky", "person", "rider", "car",
    "truck", "bus", "train", "motorcycle", "bicycle",
]


def rgb_to_class_mask(mask_rgb: np.ndarray, palette: dict, tolerance: int = 0) -> np.ndarray:
    """
    (H,W,3) RGB -> (H,W) class index 0..18. Unknown = -1.
    If tolerance > 0, match if max(|r-r'|,|g-g'|,|b-b'|) <= tolerance for any palette entry.
    """
    h, w = mask_rgb.shape[:2]
    out = np.full((h, w), -1, dtype=np.int32)
    if tolerance <= 0:
        for (r, g, b), idx in palette.items():
            match = (
                (mask_rgb[..., 0] == r)
                & (mask_rgb[..., 1] == g)
                & (mask_rgb[..., 2] == b)
            )
            out[match] = idx
    else:
        for (r, g, b), idx in palette.items():
            match = (
                (np.abs(mask_rgb[..., 0].astype(np.int32) - r) <= tolerance)
                & (np.abs(mask_rgb[..., 1].astype(np.int32) - g) <= tolerance)
                & (np.abs(mask_rgb[..., 2].astype(np.int32) - b) <= tolerance)
            )
            out[match] = idx
    return out


def _is_labelids(right: np.ndarray) -> bool:
    """True if right half looks like labelIds (grayscale or R==G==B)."""
    if right.ndim == 2:
        return True
    if right.ndim == 3 and right.shape[2] >= 3:
        r, g, b = right[..., 0], right[..., 1], right[..., 2]
        if np.array_equal(r, g) and np.array_equal(g, b):
            return True
    return False


def labelids_to_trainid_mask(right: np.ndarray) -> np.ndarray:
    """(H,W) or (H,W,3) with R==G==B -> (H,W) trainId 0..18 or -1."""
    if right.ndim == 3:
        right = right[..., 0]
    out = np.full(right.shape, -1, dtype=np.int32)
    for label_id, train_id in LABELID_TO_TRAINID.items():
        out[right == label_id] = train_id
    return out


def right_half_to_trainid_mask(
    right: np.ndarray,
    tolerance: int = 0,
    use_bgr: bool = False,
    use_labelids: bool = False,
) -> np.ndarray:
    """
    Decode right half to (H,W) trainId 0..18 or -1.
    If use_labelids or right is grayscale/R==G==B: use labelIds mapping.
    Else: use RGB (or BGR if use_bgr) color palette.
    """
    if use_labelids or _is_labelids(right):
        return labelids_to_trainid_mask(right)
    if use_bgr and right.ndim == 3 and right.shape[2] >= 3:
        right = right[:, :, ::-1]
    return rgb_to_class_mask(right, CITYSCAPES_COLORS, tolerance=tolerance)


def _box_iou_1x1(a: list, b: list) -> float:
    """IoU of two boxes [x1,y1,x2,y2]. Returns 0 if no overlap."""
    ax1, ay1, ax2, ay2 = a[0], a[1], a[2], a[3]
    bx1, by1, bx2, by2 = b[0], b[1], b[2], b[3]
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _box_gap(a: list, b: list) -> float:
    """Min gap between two boxes (0 if overlapping)."""
    ax1, ay1, ax2, ay2 = a[0], a[1], a[2], a[3]
    bx1, by1, bx2, by2 = b[0], b[1], b[2], b[3]
    if ax2 < bx1 or bx2 < ax1 or ay2 < by1 or by2 < ay1:
        dx = max(bx1 - ax2, ax1 - bx2, 0)
        dy = max(by1 - ay2, ay1 - by2, 0)
        return (dx * dx + dy * dy) ** 0.5
    return 0.0


def merge_boxes_same_class(boxes: list, class_ids: list, iou_thresh: float = 0.0, max_gap: float = 5.0) -> tuple:
    """
    Merge overlapping or nearby same-class boxes. Returns (boxes, class_ids).
    Two boxes of same class merge if IoU > iou_thresh or gap <= max_gap (union bbox).
    """
    if not boxes:
        return boxes, class_ids
    # Group by class_id
    by_class = {}
    for box, cid in zip(boxes, class_ids):
        cid = int(cid)
        if cid not in by_class:
            by_class[cid] = []
        by_class[cid].append(list(box))

    merged_boxes = []
    merged_ids = []
    for cid in sorted(by_class.keys()):
        blist = by_class[cid]
        changed = True
        while changed:
            changed = False
            n = len(blist)
            for i in range(n):
                if i >= len(blist):
                    break
                for j in range(i + 1, len(blist)):
                    if j >= len(blist):
                        break
                    a, b = blist[i], blist[j]
                    if _box_iou_1x1(a, b) > iou_thresh or _box_gap(a, b) <= max_gap:
                        union = [
                            min(a[0], b[0]), min(a[1], b[1]),
                            max(a[2], b[2]), max(a[3], b[3]),
                        ]
                        blist[i] = union
                        blist.pop(j)
                        changed = True
                        break
                if changed:
                    break
        for b in blist:
            merged_boxes.append(b)
            merged_ids.append(cid)
    return merged_boxes, merged_ids


def dilate_mask(mask_binary: np.ndarray, iterations: int) -> np.ndarray:
    """Dilate binary mask by N iterations (3x3 structure). Merges nearby blobs."""
    if iterations <= 0:
        return mask_binary
    try:
        from scipy import ndimage
        structure = np.ones((3, 3), dtype=mask_binary.dtype)
        return ndimage.binary_dilation(mask_binary, structure=structure, iterations=iterations).astype(np.uint8)
    except ImportError:
        try:
            import cv2
            kernel = np.ones((3, 3), dtype=np.uint8)
            out = mask_binary
            for _ in range(iterations):
                out = cv2.dilate(out, kernel)
            return out
        except ImportError:
            return mask_binary


def connected_components_bbox(mask_binary: np.ndarray):
    """Return list of (x1,y1,x2,y2) for each connected component."""
    try:
        from scipy import ndimage
        labeled, n = ndimage.label(mask_binary)
        boxes = []
        for i in range(1, n + 1):
            ys, xs = np.where(labeled == i)
            if len(ys) < 4:
                continue
            x1, x2 = int(xs.min()), int(xs.max()) + 1
            y1, y2 = int(ys.min()), int(ys.max()) + 1
            boxes.append((x1, y1, x2, y2))
        return boxes
    except ImportError:
        ys, xs = np.where(mask_binary > 0)
        if len(ys) < 4:
            return []
        return [(int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)]


def _closest_palette_entry(r: int, g: int, b: int):
    """Return (trainId, name, max_norm_dist) for the palette color closest to (r,g,b)."""
    best_tid = -1
    best_name = ""
    best_d = 999
    for (pr, pg, pb), tid in CITYSCAPES_COLORS.items():
        d = max(abs(r - pr), abs(g - pg), abs(b - pb))
        if d < best_d:
            best_d = d
            best_tid = tid
            best_name = CITYSCAPES_TRAINID_NAMES[tid]
    return best_tid, best_name, best_d


def run_diagnose(paths: list, tolerance: int, num_samples: int):
    """
    Load up to num_samples composites, split right half, and report per-class
    pixel counts for RGB (at tolerance 0, 2, 5), BGR, and labelIds. Optionally
    sample top unknown (R,G,B) and closest palette. No files written.
    """
    n = min(len(paths), num_samples)
    TOLS = [0, 2, 5]
    counts_by_tol = {t: {i: 0 for i in range(19)} for t in TOLS}
    unknown_by_tol = {t: 0 for t in TOLS}
    counts_bgr = {i: 0 for i in range(19)}
    counts_id = {i: 0 for i in range(19)}
    unknown_bgr = unknown_id = 0
    total_pixels = 0
    used_labelids = False
    last_right = None
    unknown_rgb0_pixels = []

    for path in paths[:n]:
        try:
            img = Image.open(path).convert("RGB")
            arr = np.array(img)
        except Exception as e:
            print(f"Skip {path}: {e}")
            continue
        h, w = arr.shape[:2]
        if w < 2:
            continue
        mid = w // 2
        right = arr[:, mid:]
        last_right = right
        total_pixels += right.shape[0] * right.shape[1]

        # RGB at multiple tolerances
        for t in TOLS:
            m = rgb_to_class_mask(right, CITYSCAPES_COLORS, tolerance=t)
            for i in range(19):
                counts_by_tol[t][i] += int((m == i).sum())
            unknown_by_tol[t] += int((m == -1).sum())
            if t == 0 and right.ndim == 3:
                unknown_pts = right[m == -1]
                if len(unknown_pts) > 0:
                    for row in unknown_pts[: 5000]:
                        unknown_rgb0_pixels.append(tuple(int(x) for x in row))

        # BGR (tolerance 0)
        if right.ndim == 3 and right.shape[2] >= 3:
            right_bgr = right[:, :, ::-1].copy()
            m_bgr = rgb_to_class_mask(right_bgr, CITYSCAPES_COLORS, tolerance=0)
            for i in range(19):
                counts_bgr[i] += int((m_bgr == i).sum())
            unknown_bgr += int((m_bgr == -1).sum())
        else:
            unknown_bgr = unknown_by_tol[0]
            counts_bgr = {i: counts_by_tol[0][i] for i in range(19)}

        if _is_labelids(right):
            used_labelids = True
            m_id = labelids_to_trainid_mask(right)
            for i in range(19):
                counts_id[i] += int((m_id == i).sum())
            unknown_id += int((m_id == -1).sum())
        else:
            counts_id = {i: 0 for i in range(19)}
            unknown_id = total_pixels

    print("=== Cityscapes label half diagnostic ===\n")
    print(f"Images sampled: {n}, total label pixels: {total_pixels}\n")

    # Multi-tolerance summary
    print("RGB match summary:")
    print("-" * 50)
    for t in TOLS:
        matched = total_pixels - unknown_by_tol[t]
        print("  tolerance={}: unknown {:10d}, matched {:10d}".format(t, unknown_by_tol[t], matched))
    best_tol = min(TOLS, key=lambda t: unknown_by_tol[t])
    print("  (best: tolerance={})\n".format(best_tol))

    # Per-class table for best tolerance
    print("Encoding: RGB (tolerance={}) per-class:".format(best_tol))
    print("-" * 50)
    for i in range(19):
        c = counts_by_tol[best_tol][i]
        if c > 0:
            print("  trainId {:2d} {:18s}: {:10d} px".format(i, CITYSCAPES_TRAINID_NAMES[i], c))
    print("  unknown (no match): {:10d} px\n".format(unknown_by_tol[best_tol]))

    # Top unknown (R,G,B) at tolerance=0 and closest palette
    if unknown_rgb0_pixels:
        cnt = Counter(unknown_rgb0_pixels)
        top = cnt.most_common(20)
        print("Top unknown (R,G,B) at tolerance=0 (sample), closest palette:")
        print("-" * 50)
        for (r, g, b), count in top:
            tid, name, d = _closest_palette_entry(r, g, b)
            print("  ({:3d},{:3d},{:3d}): {:8d} px  -> closest: {} (trainId {}), dist {}".format(
                r, g, b, count, name, tid, d))
        print()

    if last_right is not None and last_right.ndim == 3:
        print("Encoding: BGR (tolerance=0)")
        print("-" * 50)
        for i in range(19):
            c = counts_bgr[i]
            if c > 0:
                print("  trainId {:2d} {:18s}: {:10d} px".format(i, CITYSCAPES_TRAINID_NAMES[i], c))
        print("  unknown (no match): {:10d} px\n".format(unknown_bgr))
        if unknown_bgr < unknown_by_tol[0] and (unknown_by_tol[0] - unknown_bgr) > total_pixels * 0.05:
            print("  -> BGR encoding likely (fewer unknowns than RGB). Use --bgr.\n")

    if used_labelids:
        print("Encoding: labelIds (grayscale / R==G==B)")
        print("-" * 50)
        for i in range(19):
            c = counts_id[i]
            if c > 0:
                print("  trainId {:2d} {:18s}: {:10d} px".format(i, CITYSCAPES_TRAINID_NAMES[i], c))
        print("  unknown (no labelId map): {:10d} px\n".format(unknown_id))
        if unknown_id < min(unknown_by_tol[0], unknown_bgr):
            print("  -> labelIds encoding likely. Script will auto-detect.\n")
    else:
        print("Right half is not grayscale/R==G==B; labelIds counts skipped.\n")


def collect_pair_paths(pairs_dir: str, split: str = None):
    """
    Return list of full paths to composite images.
    If pairs_dir has train/ and val/ subdirs, use split ('train' or 'val') to pick one.
    Otherwise scan pairs_dir (or train/ val/ if present) for images.
    """
    paths = []
    if split:
        sub = os.path.join(pairs_dir, split)
        if os.path.isdir(sub):
            for name in sorted(os.listdir(sub)):
                if not name.lower().endswith((".jpg", ".jpeg", ".png")):
                    continue
                paths.append(os.path.join(sub, name))
            return paths
    # No split or subdir: scan pairs_dir and optionally train/ val/
    for name in sorted(os.listdir(pairs_dir)):
        full = os.path.join(pairs_dir, name)
        if os.path.isdir(full) and name in ("train", "val"):
            continue  # skip so we don't double-count if user passed root
        if not name.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        paths.append(full)
    if not paths and os.path.isdir(os.path.join(pairs_dir, "train")):
        for name in sorted(os.listdir(os.path.join(pairs_dir, "train"))):
            if name.lower().endswith((".jpg", ".jpeg", ".png")):
                paths.append(os.path.join(pairs_dir, "train", name))
    return paths


def main():
    parser = argparse.ArgumentParser(
        description="Create detection JSON + images from Cityscapes image pairs (256×512 composites)."
    )
    parser.add_argument("--pairs-dir", type=str, default=None,
                        help="Root dir of composite images (default: config.CITYSCAPES_PAIRS_DIR)")
    parser.add_argument("--out-images", type=str, default=None,
                        help="Output image dir (default: config.CITYSCAPES_DETECTION_IMAGES)")
    parser.add_argument("--out-annotations", type=str, default=None,
                        help="Output annotations dir (default: config.CITYSCAPES_DETECTION_ANNOTATIONS)")
    parser.add_argument("--split", type=str, default=None, choices=("train", "val"),
                        help="If pairs_dir has train/val subdirs, process only this split")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--tolerance", type=int, default=2,
                        help="RGB matching tolerance for label pixels (0=exact, 2=±2 per channel)")
    parser.add_argument("--bgr", action="store_true",
                        help="Interpret label half as BGR (e.g. OpenCV-saved) instead of RGB")
    parser.add_argument("--diagnose", type=int, nargs="?", const=5, default=None, metavar="N",
                        help="Run diagnostic on N images (default 5): report per-class pixel counts for RGB, BGR, labelIds. No output files written.")
    parser.add_argument("--dilate", type=int, default=2, metavar="N",
                        help="Dilate class mask N iterations before connected components (0=off, default 2 for larger boxes)")
    parser.add_argument("--merge-boxes", action="store_true",
                        help="Merge overlapping or nearby same-class boxes into one")
    parser.add_argument("--bicycle-as-pedestrian", action="store_true",
                        help="Map trainId 18 (bicycle) to pedestrian (1) instead of motorcycle; use for hybrid to avoid DINO bicycle->motorcycle confusion")
    args = parser.parse_args()

    pairs_dir = args.pairs_dir or config.CITYSCAPES_PAIRS_DIR
    out_images = args.out_images or config.CITYSCAPES_DETECTION_IMAGES
    out_annotations = args.out_annotations or config.CITYSCAPES_DETECTION_ANNOTATIONS

    if not os.path.isdir(pairs_dir):
        print(f"Pairs dir not found: {pairs_dir}")
        return

    os.makedirs(out_annotations, exist_ok=True)
    os.makedirs(out_images, exist_ok=True)

    paths = collect_pair_paths(pairs_dir, args.split)
    if args.limit:
        paths = paths[: args.limit]

    if not paths:
        print("No composite images found.")
        return

    if args.diagnose is not None:
        run_diagnose(paths, tolerance=args.tolerance, num_samples=args.diagnose)
        return

    # When building hybrid: bicycle (18) -> pedestrian (1) so mask fixes DINO bicycle->motorcycle
    cs_to_sprint2 = dict(CITYSCAPES_TO_SPRINT2)
    if getattr(args, "bicycle_as_pedestrian", False):
        cs_to_sprint2[18] = 1  # bicycle -> pedestrian

    for idx, path in enumerate(tqdm(paths, desc="Cityscapes -> boxes")):
        try:
            img = Image.open(path).convert("RGB")
            arr = np.array(img)
        except Exception as e:
            print(f"Skip {path}: {e}")
            continue

        h, w = arr.shape[:2]
        if w < 512 or h < 256:
            # Allow 256x512 or larger; split at midpoint
            mid = w // 2
            left = arr[:, :mid]
            right = arr[:, mid:]
        else:
            left = arr[:, :256]
            right = arr[:, 256:512]

        label_h, label_w = right.shape[:2]
        mask_idx = right_half_to_trainid_mask(
            right,
            tolerance=args.tolerance,
            use_bgr=args.bgr,
            use_labelids=False,
        )

        boxes = []
        class_ids = []
        for cs_id, sprint2_id in cs_to_sprint2.items():
            binary = (mask_idx == cs_id).astype(np.uint8)
            if binary.sum() < 4:
                continue
            if args.dilate > 0:
                binary = dilate_mask(binary, args.dilate)
            try:
                comp_boxes = connected_components_bbox(binary)
                for (x1, y1, x2, y2) in comp_boxes:
                    if (x2 - x1) < 2 or (y2 - y1) < 2:
                        continue
                    boxes.append([x1, y1, x2, y2])
                    class_ids.append(sprint2_id)
            except Exception:
                pass

        if args.merge_boxes and boxes:
            boxes, class_ids = merge_boxes_same_class(boxes, class_ids)

        base = os.path.splitext(os.path.basename(path))[0]
        if args.split:
            base = f"{args.split}_{idx:05d}_{base}"
        else:
            base = f"cityscapes_{idx:05d}_{base}"

        rec = {
            "image_path": os.path.join(out_images, base + ".png"),
            "image_id": base,
            "boxes": boxes,
            "class_ids": class_ids,
        }
        ann_path = os.path.join(out_annotations, base + ".json")
        with open(ann_path, "w", encoding="utf-8") as f:
            json.dump(rec, f, indent=0)

        left_pil = Image.fromarray(left)
        img_out = os.path.join(out_images, base + ".png")
        left_pil.save(img_out)

    print(f"Wrote {len(paths)} images and annotations to {out_images} and {out_annotations}")


if __name__ == "__main__":
    main()
