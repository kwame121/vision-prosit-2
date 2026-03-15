"""
Create clean-domain detection annotations from CamVid-style multi-class segmentation.

Reads images and colored segmentation masks (RGB per class_dict.csv), maps CamVid
classes to Sprint 2's 8 classes, finds connected components per class, and writes
one bounding box per component to per-image JSON in config.CLEAN_DETECTION_ANNOTATIONS.
Optionally copies or symlinks images to config.CLEAN_DETECTION_IMAGES.

Usage:
  python transform/create_clean_detection_from_camvid.py --image-dir ./data/train/feature --label-dir ./data/train/label
"""
import os
import sys
import json
import argparse
import numpy as np
from PIL import Image
from tqdm import tqdm

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
from config import sprint2_config as config

# CamVid class name -> Sprint 2 class index (config.CLASS_NAMES)
CAMVID_TO_SPRINT2 = {
    "Animal": 4,
    "Car": 0,
    "SUVPickupTruck": 0,
    "Truck_Bus": 0,
    "Pedestrian": 1,
    "Child": 1,
    "Bicyclist": 1,
    "MotorcycleScooter": 2,
    "TrafficCone": 3,
    "SignSymbol": 5,
    # pothole, speed_bump (6, 7) not in CamVid; leave unmapped
}


def load_class_dict(path: str):
    """Load class_dict.csv; return list of (name, (r,g,b))."""
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        lines = f.readlines()
    for line in lines[1:]:  # skip header
        parts = line.strip().split(",")
        if len(parts) >= 4:
            name = parts[0].strip()
            r, g, b = int(parts[1]), int(parts[2]), int(parts[3])
            rows.append((name, (r, g, b)))
    return rows


def rgb_to_class_mask(mask_rgb: np.ndarray, class_dict: list) -> np.ndarray:
    """(H,W,3) RGB -> (H,W) class index (0..len(class_dict)-1). Unknown = -1."""
    h, w = mask_rgb.shape[:2]
    out = np.full((h, w), -1, dtype=np.int32)
    for idx, (_, rgb) in enumerate(class_dict):
        match = (mask_rgb[..., 0] == rgb[0]) & (mask_rgb[..., 1] == rgb[1]) & (mask_rgb[..., 2] == rgb[2])
        out[match] = idx
    return out


def load_label_to_class_mask(label_path: str, class_dict: list) -> np.ndarray:
    """
    Load label image and return (H,W) class index (0..len(class_dict)-1), -1 for unknown.
    Supports: (1) single-channel / grayscale (pixel value = class index), (2) RGB where R==G==B
    (palette-decoded index), (3) RGB colors matching class_dict.
    """
    img = Image.open(label_path)
    arr = np.array(img)
    n_classes = len(class_dict)
    if arr.ndim == 2:
        # Single-channel: pixel value = class index (order matches class_dict)
        out = arr.astype(np.int32)
        out = np.clip(out, 0, n_classes - 1)
        return out
    if arr.ndim == 3 and arr.shape[2] >= 3:
        r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
        if np.array_equal(r, g) and np.array_equal(g, b):
            # R==G==B: treat as indexed (e.g. palette image decoded to RGB)
            out = r.astype(np.int32)
            out = np.clip(out, 0, n_classes - 1)
            return out
        # True RGB: match to class_dict colors
        return rgb_to_class_mask(arr, class_dict)
    if arr.ndim == 3 and arr.shape[2] == 1:
        out = arr.squeeze(-1).astype(np.int32)
        out = np.clip(out, 0, n_classes - 1)
        return out
    return rgb_to_class_mask(np.array(img.convert("RGB")), class_dict)


def connected_components_bbox(mask_binary: np.ndarray):
    """Return list of (x1,y1,x2,y2) for each connected component. Fallback: one box per class."""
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


def main():
    parser = argparse.ArgumentParser(description="Create clean detection JSON from CamVid-style segmentation.")
    parser.add_argument("--image-dir", type=str, default="./data/train/feature")
    parser.add_argument("--label-dir", type=str, default="./data/train/label")
    parser.add_argument("--class-dict", type=str, default="./data/cam_vid_datasets/class_dict.csv")
    parser.add_argument("--out-images", type=str, default=None, help="Copy images here (default: config.CLEAN_DETECTION_IMAGES)")
    parser.add_argument("--out-annotations", type=str, default=None)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    out_images = args.out_images or config.CLEAN_DETECTION_IMAGES
    out_annotations = args.out_annotations or config.CLEAN_DETECTION_ANNOTATIONS
    os.makedirs(out_annotations, exist_ok=True)
    if out_images:
        os.makedirs(out_images, exist_ok=True)

    if not os.path.isfile(args.class_dict):
        print(f"class_dict not found: {args.class_dict}. Skipping.")
        return
    class_dict = load_class_dict(args.class_dict)
    name_by_idx = {i: name for i, (name, _) in enumerate(class_dict)}

    pairs = []
    for name in sorted(os.listdir(args.image_dir)):
        if not name.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        base, ext = os.path.splitext(name)
        img_path = os.path.join(args.image_dir, name)
        label_path = None
        for candidate in [base + ".png", base + ".jpg", base + "_L.png", base + "_L.jpg"]:
            p = os.path.join(args.label_dir, candidate)
            if os.path.isfile(p):
                label_path = p
                break
        if os.path.isfile(img_path) and label_path is not None:
            pairs.append((img_path, label_path, base, ext))

    if args.limit:
        pairs = pairs[: args.limit]

    for img_path, label_path, base, ext in tqdm(pairs, desc="CamVid -> boxes"):
        mask_idx = load_label_to_class_mask(label_path, class_dict)
        boxes = []
        class_ids = []
        for camvid_idx, name in name_by_idx.items():
            if name not in CAMVID_TO_SPRINT2:
                continue
            cid = CAMVID_TO_SPRINT2[name]
            binary = (mask_idx == camvid_idx).astype(np.uint8)
            if binary.sum() < 4:
                continue
            try:
                comp_boxes = connected_components_bbox(binary)
                for (x1, y1, x2, y2) in comp_boxes:
                    if (x2 - x1) < 2 or (y2 - y1) < 2:
                        continue
                    boxes.append([x1, y1, x2, y2])
                    class_ids.append(cid)
            except Exception:
                pass
        rec = {"image_path": img_path, "image_id": base, "boxes": boxes, "class_ids": class_ids}
        out_path = os.path.join(out_annotations, base + ".json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(rec, f, indent=0)
        if out_images:
            dest = os.path.join(out_images, base + ext)
            if not os.path.abspath(dest) == os.path.abspath(img_path):
                try:
                    import shutil
                    shutil.copy2(img_path, dest)
                except Exception:
                    pass
    print(f"Wrote {len(pairs)} annotations to {out_annotations}")


if __name__ == "__main__":
    main()
