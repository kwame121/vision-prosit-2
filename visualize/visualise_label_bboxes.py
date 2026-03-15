"""
Visualise samples of label images (or RGB images) with GT bounding box overlays.
Run from project root: python visualize/visualise_label_bboxes.py ...

Loads per-image JSON annotations and draws boxes on either the corresponding
label image (segmentation mask) or the RGB image. Use this to verify converter
output (e.g. Cityscapes mask→boxes) or inspect any detection dataset (clean,
Ghana, Cityscapes).

Usage:
  python visualize/visualise_label_bboxes.py --image-dir ./data/detection/cityscapes/images --annotations-dir ./data/detection/cityscapes/annotations --out-dir ./outputs/label_bbox_vis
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
    """Draw GT boxes on image (RGB or label). boxes list of [x1,y1,x2,y2], class_ids list of int."""
    try:
        import cv2
        img = image.copy()
        if img.ndim == 2:
            img = np.stack([img, img, img], axis=-1)
        for k, box in enumerate(boxes):
            if len(box) < 4:
                continue
            x1, y1, x2, y2 = box[0], box[1], box[2], box[3]
            cid = int(class_ids[k]) if k < len(class_ids) else 0
            name = labels[cid] if cid < len(labels) else str(cid)
            color = tuple(int(c) for c in COLORS[cid % len(COLORS)])
            cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
            cv2.putText(img, name, (int(x1), max(0, int(y1) - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        return img
    except ImportError:
        from PIL import ImageDraw
        if image.ndim == 2:
            pil_img = Image.fromarray(image).convert("RGB")
        else:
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


def build_pairs(image_dir: str, annotations_dir: str, label_dir: str = None):
    pairs = []
    if not os.path.isdir(image_dir) or not os.path.isdir(annotations_dir):
        return pairs
    for name in sorted(os.listdir(image_dir)):
        if not name.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        base, ext = os.path.splitext(name)
        img_path = os.path.join(image_dir, name)
        ann_path = os.path.join(annotations_dir, base + ".json")
        if not os.path.isfile(img_path) or not os.path.isfile(ann_path):
            continue
        label_path = None
        if label_dir and os.path.isdir(label_dir):
            for candidate in [base + ".png", base + ".jpg", base + "_label.png", base + "_label.jpg"]:
                p = os.path.join(label_dir, candidate)
                if os.path.isfile(p):
                    label_path = p
                    break
        pairs.append((img_path, ann_path, label_path))
    return pairs


def main():
    parser = argparse.ArgumentParser(
        description="Visualise label or RGB images with GT bounding box overlays."
    )
    parser.add_argument("--image-dir", type=str, required=True,
                        help="Directory of RGB images")
    parser.add_argument("--annotations-dir", type=str, required=True,
                        help="Directory of per-image JSON (boxes, class_ids)")
    parser.add_argument("--label-dir", type=str, default=None,
                        help="Optional: directory of label images; if set, boxes are drawn on labels")
    parser.add_argument("--out-dir", type=str, default="./outputs/label_bbox_vis")
    parser.add_argument("--max-images", type=int, default=24)
    parser.add_argument("--resize", type=int, default=0,
                        help="Resize output to this size (0 = no resize)")
    args = parser.parse_args()

    pairs = build_pairs(args.image_dir, args.annotations_dir, args.label_dir)
    if not pairs:
        print("No image+annotation pairs found.")
        return

    os.makedirs(args.out_dir, exist_ok=True)
    n = min(len(pairs), args.max_images)
    resize = args.resize if args.resize > 0 else None

    for idx, (img_path, ann_path, label_path) in enumerate(tqdm(pairs[:n], desc="Label bbox vis")):
        with open(ann_path, "r", encoding="utf-8") as f:
            ann = json.load(f)
        boxes = ann.get("boxes", [])
        class_ids = ann.get("class_ids", [])

        if args.label_dir and label_path and os.path.isfile(label_path):
            img = Image.open(label_path)
            img_arr = np.array(img)
            if img_arr.ndim == 3 and img_arr.shape[2] == 4:
                img_arr = img_arr[..., :3]
            w, h = img.size if hasattr(img, "size") else (img_arr.shape[1], img_arr.shape[0])
        else:
            img = Image.open(img_path).convert("RGB")
            img_arr = np.array(img)
            w, h = img.size

        if resize and (w != resize or h != resize):
            scale_x = resize / w
            scale_y = resize / h
            img_arr = np.array(
                Image.fromarray(img_arr).resize((resize, resize), Image.BILINEAR)
            )
            scaled_boxes = []
            for b in boxes:
                if len(b) < 4:
                    continue
                x1, y1, x2, y2 = b[0], b[1], b[2], b[3]
                scaled_boxes.append([
                    x1 * scale_x, y1 * scale_y, x2 * scale_x, y2 * scale_y
                ])
            boxes = scaled_boxes

        out = draw_boxes_gt(img_arr, boxes, class_ids, config.CLASS_NAMES)
        base = os.path.splitext(os.path.basename(img_path))[0]
        suffix = "label" if (args.label_dir and label_path) else "rgb"
        out_path = os.path.join(args.out_dir, f"bbox_{suffix}_{idx:02d}_{base}.png")
        Image.fromarray(out).save(out_path)

    print(f"Saved {n} images to {args.out_dir}")


if __name__ == "__main__":
    main()
