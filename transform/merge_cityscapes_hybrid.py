"""
Merge Cityscapes mask-derived and DINO-derived detection annotations (hybrid pipeline).

For each image: load mask JSON and DINO JSON (same base name). Start with all mask
boxes; add DINO boxes that do not overlap (or overlap weakly) with any mask box,
so DINO fills in missed/edge vehicles. Mask class is preferred when overlapping
(to fix e.g. bicycle->motorcycle). Output format matches per-image JSON used by
dataset_detection so training needs no change.

Usage:
  python transform/merge_cityscapes_hybrid.py --image-dir ./data/detection/cityscapes/images \\
    --mask-annotations ./data/detection/cityscapes/annotations_mask \\
    --dino-annotations ./data/detection/cityscapes/annotations_dino \\
    --out-annotations ./data/detection/cityscapes/annotations
"""
import os
import sys
import json
import argparse
import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
from nms import box_iou_numpy


def _load_json(path: str) -> dict:
    """Load JSON; return empty dict on missing/invalid."""
    if not path or not os.path.isfile(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def _boxes_list_to_array(boxes: list) -> np.ndarray:
    """(N, 4) xyxy float32."""
    if not boxes:
        return np.zeros((0, 4), dtype=np.float32)
    return np.asarray(boxes, dtype=np.float32).reshape(-1, 4)


def merge_one(mask_rec: dict, dino_rec: dict, iou_mask_prefer: float, iou_dino_add: float):
    """
    Merge mask and DINO annotations for one image.

    - Start with all mask boxes and their class_ids.
    - For each DINO box: if max IoU with any mask box >= iou_mask_prefer, treat as
      covered (do not add; mask is source of truth for class).
    - If max IoU < iou_dino_add, add the DINO box (fill-in for missed/edge objects).

    Returns (boxes, class_ids) and image_path/image_id for the output record.
    """
    mask_boxes = mask_rec.get("boxes") or []
    mask_ids = mask_rec.get("class_ids") or []
    dino_boxes = dino_rec.get("boxes") or []
    dino_ids = dino_rec.get("class_ids") or []

    out_boxes = [list(b) for b in mask_boxes]
    out_ids = list(mask_ids)

    # Use image_path/image_id from mask if available, else DINO
    image_path = mask_rec.get("image_path") or dino_rec.get("image_path") or ""
    image_id = mask_rec.get("image_id") or dino_rec.get("image_id") or ""

    if not dino_boxes:
        return out_boxes, out_ids, image_path, image_id

    mask_arr = _boxes_list_to_array(mask_boxes)
    dino_arr = _boxes_list_to_array(dino_boxes)

    # (num_dino, num_mask) IoU
    iou = box_iou_numpy(dino_arr, mask_arr)

    for i in range(len(dino_boxes)):
        max_iou = float(iou[i].max()) if mask_arr.size > 0 else 0.0
        if max_iou >= iou_mask_prefer:
            continue  # covered by mask; prefer mask, do not add
        if max_iou < iou_dino_add:
            out_boxes.append(dino_boxes[i])
            out_ids.append(dino_ids[i] if i < len(dino_ids) else 0)

    return out_boxes, out_ids, image_path, image_id


def main():
    parser = argparse.ArgumentParser(
        description="Merge Cityscapes mask + DINO annotations into final training annotations."
    )
    parser.add_argument("--image-dir", type=str, required=True,
                        help="Dir of left-half images (used to list base names)")
    parser.add_argument("--mask-annotations", type=str, required=True,
                        help="Dir where mask pipeline wrote JSONs")
    parser.add_argument("--dino-annotations", type=str, required=True,
                        help="Dir where DINO pipeline wrote JSONs")
    parser.add_argument("--out-annotations", type=str, required=True,
                        help="Output dir for merged JSONs (final annotations for training)")
    parser.add_argument("--iou-mask-prefer", type=float, default=0.3,
                        help="DINO box with IoU >= this with any mask box is considered covered; mask class preferred (default 0.3)")
    parser.add_argument("--iou-dino-add", type=float, default=0.5,
                        help="Add DINO box if max IoU with any mask box < this (default 0.5)")
    parser.add_argument("--limit", type=int, default=None, help="Max images to process (for debugging)")
    args = parser.parse_args()

    image_dir = args.image_dir
    mask_dir = args.mask_annotations
    dino_dir = args.dino_annotations
    out_dir = args.out_annotations

    if not os.path.isdir(image_dir):
        print(f"Image dir not found: {image_dir}")
        raise SystemExit(1)
    os.makedirs(out_dir, exist_ok=True)

    names = sorted(
        [n for n in os.listdir(image_dir) if n.lower().endswith((".jpg", ".jpeg", ".png"))]
    )
    entries = [(os.path.splitext(n)[0], n) for n in names]
    if args.limit is not None:
        entries = entries[: args.limit]

    if not entries:
        print("No images found in {}".format(image_dir))
        return

    merged = 0
    mask_only = 0
    dino_only = 0
    skipped = 0

    for base, img_name in entries:
        mask_path = os.path.join(mask_dir, base + ".json")
        dino_path = os.path.join(dino_dir, base + ".json")
        mask_rec = _load_json(mask_path)
        dino_rec = _load_json(dino_path)

        if not mask_rec and not dino_rec:
            skipped += 1
            continue

        if mask_rec and dino_rec:
            boxes, class_ids, image_path, image_id = merge_one(
                mask_rec, dino_rec, args.iou_mask_prefer, args.iou_dino_add
            )
            merged += 1
        elif mask_rec:
            boxes = mask_rec.get("boxes") or []
            class_ids = mask_rec.get("class_ids") or []
            image_path = mask_rec.get("image_path") or ""
            image_id = mask_rec.get("image_id") or base
            mask_only += 1
        else:
            boxes = dino_rec.get("boxes") or []
            class_ids = dino_rec.get("class_ids") or []
            image_path = dino_rec.get("image_path") or ""
            image_id = dino_rec.get("image_id") or base
            dino_only += 1

        rec = {
            "image_path": os.path.join(image_dir, img_name),
            "image_id": image_id or base,
            "boxes": boxes,
            "class_ids": class_ids,
        }
        out_path = os.path.join(out_dir, base + ".json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(rec, f, indent=0)

    print("Merge complete: {} merged (mask+dino), {} mask-only, {} dino-only, {} skipped (no JSON)".format(
        merged, mask_only, dino_only, skipped
    ))
    print("Output: {}".format(out_dir))


if __name__ == "__main__":
    main()
