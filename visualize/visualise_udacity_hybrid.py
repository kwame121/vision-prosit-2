"""
Visualise Udacity hybrid detection data (images + GT bounding boxes).

Uses the final merged annotations produced by the Udacity COCO + DINO hybrid
pipeline and draws Sprint 2 class labels on the Udacity detection images.

Run from project root:
  python visualize/visualise_udacity_hybrid.py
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

COLORS = [
    (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0),
    (255, 0, 255), (0, 255, 255), (128, 128, 0), (128, 0, 128),
]


def draw_boxes_gt(image: np.ndarray, boxes: list, class_ids: list, labels: list):
    """Draw GT boxes on image (RGB). boxes list of [x1,y1,x2,y2], class_ids list of int."""
    try:
        import cv2
        img = image.copy()
        for k, box in enumerate(boxes):
            if len(box) < 4:
                continue
            x1, y1, x2, y2 = box[0], box[1], box[2], box[3]
            cid = int(class_ids[k]) if k < len(class_ids) else 0
            name = labels[cid] if cid < len(labels) else str(cid)
            color = tuple(int(c) for c in COLORS[cid % len(COLORS)])
            cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
            cv2.putText(
                img,
                name,
                (int(x1), max(0, int(y1) - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                1,
            )
        return img
    except ImportError:
        from PIL import ImageDraw
        pil_img = Image.fromarray(image)
        draw = ImageDraw.Draw(pil_img)
        for k, box in enumerate(boxes):
            if len(box) < 4:
                continue
            x1, y1, x2, y2 = box[0], box[1], box[2], box[3]
            cid = int(class_ids[k]) if k < len(class_ids) else 0
            name = labels[cid] if cid < len(labels) else str(cid)
            color = COLORS[cid % len(COLORS)]
            draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
            draw.text((x1, max(0, y1 - 12)), name, fill=color)
        return np.array(pil_img)


def build_pairs(image_dir: str, annotations_dir: str):
    """Return list of (image_path, annotation_path) for Udacity hybrid data."""
    pairs = []
    if not os.path.isdir(image_dir) or not os.path.isdir(annotations_dir):
        return pairs
    for name in sorted(os.listdir(image_dir)):
        if not name.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        base, _ = os.path.splitext(name)
        img_path = os.path.join(image_dir, name)
        ann_path = os.path.join(annotations_dir, base + ".json")
        if os.path.isfile(img_path) and os.path.isfile(ann_path):
            pairs.append((img_path, ann_path))
    return pairs


def main():
    parser = argparse.ArgumentParser(
        description="Visualise Udacity hybrid detection data (images + GT boxes)."
    )
    parser.add_argument(
        "--image-dir",
        type=str,
        default=None,
        help="Override image dir (default: config.UDACITY_DETECTION_IMAGES)",
    )
    parser.add_argument(
        "--annotations-dir",
        type=str,
        default=None,
        help="Override annotations dir (default: config.UDACITY_DETECTION_ANNOTATIONS)",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="./outputs/udacity_detection_vis",
    )
    parser.add_argument("--max-images", type=int, default=24)
    parser.add_argument(
        "--resize",
        type=int,
        default=512,
        help="Resize to this size (same as training input; 0 = no resize)",
    )
    args = parser.parse_args()

    image_dir = args.image_dir or config.UDACITY_DETECTION_IMAGES
    annotations_dir = args.annotations_dir or config.UDACITY_DETECTION_ANNOTATIONS

    pairs = build_pairs(image_dir, annotations_dir)
    if not pairs:
        print(
            "No Udacity image+annotation pairs found. "
            "Check that the hybrid pipeline has written images and JSONs."
        )
        return

    os.makedirs(args.out_dir, exist_ok=True)
    n = min(len(pairs), args.max_images)
    resize = args.resize if args.resize > 0 else None

    for idx, (img_path, ann_path) in enumerate(tqdm(pairs[:n], desc="Udacity hybrid vis")):
        img = Image.open(img_path).convert("RGB")
        img_arr = np.array(img)
        w, h = img.size

        with open(ann_path, "r", encoding="utf-8") as f:
            ann = json.load(f)
        boxes = ann.get("boxes", [])
        class_ids = ann.get("class_ids", [])

        if resize and (w != resize or h != resize):
            scale_x = resize / w
            scale_y = resize / h
            img_arr = np.array(img.resize((resize, resize), Image.BILINEAR))
            scaled_boxes = []
            for b in boxes:
                if len(b) < 4:
                    continue
                x1, y1, x2, y2 = b[0], b[1], b[2], b[3]
                scaled_boxes.append(
                    [
                        x1 * scale_x,
                        y1 * scale_y,
                        x2 * scale_x,
                        y2 * scale_y,
                    ]
                )
            boxes = scaled_boxes

        out = draw_boxes_gt(img_arr, boxes, class_ids, config.CLASS_NAMES)
        base = os.path.splitext(os.path.basename(img_path))[0]
        out_path = os.path.join(args.out_dir, f"gt_udacity_{idx:02d}_{base}.png")
        Image.fromarray(out).save(out_path)

    print(f"Saved {n} images to {args.out_dir}")


if __name__ == "__main__":
    main()

