"""
Create detection annotations from Udacity/Roboflow COCO export (human labels only).

Loads COCO JSON, samples images (default 10_000), maps categories to Sprint 2
classes, converts xywh to xyxy, and writes per-image JSONs. No DINO enrichment.
Splits into 70%% train / 20%% val / 10%% test and writes to train/, val/, test/
subdirs under the Udacity detection base.

Usage (from project root):
  python transform/create_detection_from_udacity_coco.py
  python transform/create_detection_from_udacity_coco.py --sample 5000 --seed 123
"""
import os
import sys
import json
import argparse
import random
from typing import Dict, List, Tuple

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from config import sprint2_config as config


def _load_coco(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _build_indices(coco: Dict) -> Tuple[Dict[int, Dict], Dict[int, List[Dict]], Dict[int, str]]:
    """Return (image_id -> image, image_id -> [ann], category_id -> name)."""
    id_to_image: Dict[int, Dict] = {}
    for img in coco.get("images", []):
        iid = int(img["id"])
        id_to_image[iid] = img

    id_to_annotations: Dict[int, List[Dict]] = {}
    for ann in coco.get("annotations", []):
        iid = int(ann["image_id"])
        id_to_annotations.setdefault(iid, []).append(ann)

    cat_id_to_name: Dict[int, str] = {}
    for cat in coco.get("categories", []):
        cid = int(cat["id"])
        cat_id_to_name[cid] = cat.get("name", str(cid))

    return id_to_image, id_to_annotations, cat_id_to_name


def _coco_cat_to_sprint2(cat_id: int) -> int:
    """
    Map Udacity COCO category_id to Sprint 2 class_id.

    COCO categories (from _annotations.coco.json):
      0: obstacles
      1: biker
      2: car
      3: pedestrian
      4-10: trafficLight variants
      11: truck
    """
    if cat_id in (0, 2, 11):
        return 0  # vehicle
    if cat_id == 3:
        return 1  # pedestrian
    if cat_id == 1:
        return 2  # motorcycle (biker)
    if 4 <= cat_id <= 10:
        return 5  # sign (traffic light variants)
    return -1


def _xywh_to_xyxy(bbox: List[float]) -> List[float]:
    """COCO bbox [x,y,w,h] -> [x1,y1,x2,y2]."""
    x, y, w, h = bbox
    return [x, y, x + w, y + h]


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _sample_and_split(
    ids: List[int], n: int, seed: int, train_frac: float = 0.7, val_frac: float = 0.2
) -> Tuple[List[int], List[int], List[int]]:
    """Sample n ids and split into train / val / test (train_frac / val_frac / rest)."""
    if n <= 0 or n >= len(ids):
        n = len(ids)
    rnd = random.Random(seed)
    sampled = rnd.sample(ids, min(n, len(ids)))
    n_train = int(len(sampled) * train_frac)
    n_val = int(len(sampled) * val_frac)
    n_test = len(sampled) - n_train - n_val
    train_ids = sampled[: n_train]
    val_ids = sampled[n_train : n_train + n_val]
    test_ids = sampled[n_train + n_val :]
    return train_ids, val_ids, test_ids


def _process_split(
    split_ids: List[int],
    id_to_image: Dict,
    id_to_annotations: Dict,
    export_dir: str,
    out_images: str,
    out_annotations: str,
) -> int:
    import shutil
    written = 0
    for iid in split_ids:
        info = id_to_image.get(iid)
        if not info:
            continue
        file_name = info.get("file_name")
        if not file_name:
            continue
        src_path = os.path.join(export_dir, file_name)
        if not os.path.isfile(src_path):
            continue
        anns = id_to_annotations.get(iid, [])
        boxes = []
        class_ids = []
        for ann in anns:
            cid = _coco_cat_to_sprint2(int(ann.get("category_id", -1)))
            if cid < 0:
                continue
            bbox = ann.get("bbox")
            if not bbox or len(bbox) != 4:
                continue
            xyxy = _xywh_to_xyxy(bbox)
            x1, y1, x2, y2 = xyxy
            if x2 <= x1 or y2 <= y1:
                continue
            boxes.append([float(x1), float(y1), float(x2), float(y2)])
            class_ids.append(int(cid))
        if not boxes:
            continue
        base, _ = os.path.splitext(os.path.basename(file_name))
        dst_img = os.path.join(out_images, base + ".png")
        try:
            shutil.copy2(src_path, dst_img)
        except Exception:
            dst_img = os.path.join(out_images, os.path.basename(file_name))
            shutil.copy2(src_path, dst_img)
        rec = {
            "image_path": dst_img,
            "image_id": base,
            "boxes": boxes,
            "class_ids": class_ids,
        }
        ann_path = os.path.join(out_annotations, base + ".json")
        with open(ann_path, "w", encoding="utf-8") as f:
            json.dump(rec, f, indent=0)
        written += 1
    return written


def main():
    parser = argparse.ArgumentParser(
        description="Create per-image Sprint 2 detection annotations from Udacity COCO (human labels only; 70:20:10 split)."
    )
    parser.add_argument(
        "--coco-json",
        type=str,
        default=config.UDACITY_COCO_JSON,
        help="Path to COCO JSON (default: config.UDACITY_COCO_JSON)",
    )
    parser.add_argument(
        "--export-dir",
        type=str,
        default=config.UDACITY_EXPORT_DIR,
        help="Directory with COCO images (default: config.UDACITY_EXPORT_DIR)",
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=10000,
        help="Number of images to sample then split 70:20:10 (default: 10000; <=0 = all)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for sampling and split (default: 42)",
    )
    args = parser.parse_args()

    if not os.path.isfile(args.coco_json):
        print(f"COCO JSON not found: {args.coco_json}")
        raise SystemExit(1)
    if not os.path.isdir(args.export_dir):
        print(f"Export dir not found: {args.export_dir}")
        raise SystemExit(1)

    coco = _load_coco(args.coco_json)
    id_to_image, id_to_annotations, _ = _build_indices(coco)
    image_ids = sorted(id_to_image.keys())
    if not image_ids:
        print("No images found in COCO JSON.")
        return

    train_ids, val_ids, test_ids = _sample_and_split(
        image_ids, args.sample, args.seed, train_frac=0.7, val_frac=0.2
    )
    n_total = len(train_ids) + len(val_ids) + len(test_ids)
    print(f"Total in COCO: {len(image_ids)} | Sampled: {n_total} (train={len(train_ids)} val={len(val_ids)} test={len(test_ids)})")

    _ensure_dir(config.UDACITY_DETECTION_TRAIN_IMAGES)
    _ensure_dir(config.UDACITY_DETECTION_TRAIN_ANNOTATIONS)
    _ensure_dir(config.UDACITY_DETECTION_VAL_IMAGES)
    _ensure_dir(config.UDACITY_DETECTION_VAL_ANNOTATIONS)
    _ensure_dir(config.UDACITY_DETECTION_TEST_IMAGES)
    _ensure_dir(config.UDACITY_DETECTION_TEST_ANNOTATIONS)

    w_train = _process_split(
        train_ids, id_to_image, id_to_annotations, args.export_dir,
        config.UDACITY_DETECTION_TRAIN_IMAGES, config.UDACITY_DETECTION_TRAIN_ANNOTATIONS,
    )
    w_val = _process_split(
        val_ids, id_to_image, id_to_annotations, args.export_dir,
        config.UDACITY_DETECTION_VAL_IMAGES, config.UDACITY_DETECTION_VAL_ANNOTATIONS,
    )
    w_test = _process_split(
        test_ids, id_to_image, id_to_annotations, args.export_dir,
        config.UDACITY_DETECTION_TEST_IMAGES, config.UDACITY_DETECTION_TEST_ANNOTATIONS,
    )
    print(f"Wrote train={w_train} val={w_val} test={w_test} (human COCO only; no DINO)")


if __name__ == "__main__":
    main()

