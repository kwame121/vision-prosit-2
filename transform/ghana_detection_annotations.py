"""
Create multi-class detection annotations for Ghana frames using Grounding DINO.

Reads images from the detection Ghana feature dir (sprint2_config.GHANA_DETECTION_FEATURE),
runs DINO with a Ghana-specific 6-class caption (vehicle terms + pedestrian, motorcycle,
traffic cone, animal, sign; no pothole/speed bump to avoid car->speedbump misclassification).
Maps phrase per box to class_id and saves per-image JSON to GHANA_DETECTION_ANNOTATIONS.

Usage (from project root):
  python extract/extract_frames.py --output-dir ./data/ghana_detection/feature
  python transform/ghana_detection_annotations.py
"""
import sys
import os
import json
import argparse

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

# Apply same patches as sam_mask_generator so Grounding DINO loads
from transformers import BertModel
if not hasattr(BertModel, "get_head_mask"):
    def _get_head_mask(self, head_mask, num_hidden_layers):
        return None
    BertModel.get_head_mask = _get_head_mask

import transformers.modeling_utils as _tf_utils
_orig_get_extended_attention_mask = _tf_utils.ModuleUtilsMixin.get_extended_attention_mask
def _patched_get_extended_attention_mask(self, attention_mask, input_shape, dtype=None):
    import torch
    if isinstance(dtype, torch.device):
        dtype = getattr(self, "dtype", torch.float32)
    return _orig_get_extended_attention_mask(self, attention_mask, input_shape, dtype=dtype)
_tf_utils.ModuleUtilsMixin.get_extended_attention_mask = _patched_get_extended_attention_mask

import numpy as np
import torch
from torchvision.ops import box_convert
from tqdm import tqdm

from groundingdino.util.inference import load_model, load_image, predict

from config import sprint2_config as config

# Ghana: no pothole/speed bump (avoids car->speedbump misclassification); richer vehicle terms for vans/trotros.
# building/kiosk in caption so DINO labels them instead of "vehicle"; we drop those boxes (DROP_PHRASES).
GHANA_CAPTION_PHRASES = [
    "car", "truck", "bus", "van", "minibus", "vehicle",
    "pedestrian", "motorcycle", "traffic cone", "animal", "sign",
    "building", "kiosk",
]
GHANA_CAPTION = " . ".join(GHANA_CAPTION_PHRASES) + " ."

# Phrases to drop from annotations (no matching class; reduces building-as-vehicle FPs)
DROP_PHRASES = {"building", "kiosk"}


def _boxes_normalized_to_pixel(boxes_xyxy_norm, height: int, width: int):
    """Convert normalized xyxy boxes (0-1) to pixel coordinates."""
    if boxes_xyxy_norm is None or len(boxes_xyxy_norm) == 0:
        return np.zeros((0, 4), dtype=np.float32)
    boxes = np.asarray(boxes_xyxy_norm, dtype=np.float32)
    scale = np.array([width, height, width, height], dtype=np.float32)
    return (boxes * scale).astype(np.float32)


# DINO often returns "car", "truck", "bus" etc.; map these to class 0 (incl. trotro for Ghana)
VEHICLE_PHRASES = {"vehicle", "car", "truck", "bus", "van", "minibus", "trotro"}


def filter_vehicle_boxes(boxes: list, class_ids: list, height: int, width: int,
                         max_bottom_frac: float = 0.85, max_area_frac: float = 0.40,
                         min_height: int = 8) -> tuple:
    """
    Post-filter vehicle boxes: clip bottom (dashboard zone) and drop oversized (buildings).
    Non-vehicle boxes are kept as-is. Returns (filtered_boxes, filtered_class_ids).
    """
    if height <= 0 or width <= 0:
        return boxes, class_ids
    max_bottom_y = max_bottom_frac * height
    max_area = max_area_frac * (height * width)
    out_boxes = []
    out_ids = []
    for box, cid in zip(boxes, class_ids):
        if cid != 0:
            out_boxes.append(box)
            out_ids.append(cid)
            continue
        x1, y1, x2, y2 = box[0], box[1], box[2], box[3]
        area = (x2 - x1) * (y2 - y1)
        if area > max_area and max_area_frac < 1.0:
            continue
        y2_clip = min(y2, max_bottom_y)
        if max_bottom_frac < 1.0:
            if y2_clip <= y1 + min_height:
                continue
            y2 = y2_clip
        out_boxes.append([x1, y1, x2, y2])
        out_ids.append(cid)
    return out_boxes, out_ids


def _phrase_to_class_id(phrase: str) -> int:
    """Map DINO phrase string to class_id 0..NUM_CLASSES-1; -1 if no match (incl. building/kiosk dropped)."""
    if phrase is None:
        return -1
    p = phrase.strip().lower()
    if p in DROP_PHRASES:
        return -1
    if p in VEHICLE_PHRASES:
        return 0
    for i, name in enumerate(config.DINO_CAPTION_PHRASES):
        if name.strip().lower() in p or p in name.strip().lower():
            return i
    return -1


def process_image(image_path: str, dino_model, device: str,
                  max_bottom_frac: float = 0.85, max_area_frac: float = 0.40):
    """
    Run DINO on one image; return boxes (N, 4) xyxy pixel and class_ids (N,) int.
    Vehicle boxes are post-filtered (clip bottom zone, drop oversized). If no boxes or invalid, returns empty lists.
    """
    try:
        image_source, image_transformed = load_image(image_path)
    except Exception:
        return [], []

    image_rgb = np.array(image_source)
    h, w = int(image_rgb.shape[0]), int(image_rgb.shape[1])
    if h <= 0 or w <= 0:
        return [], []

    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    with torch.inference_mode():
        with torch.autocast(device_type="cuda" if device == "cuda" else "cpu", dtype=dtype):
            boxes_norm, logits, phrases = predict(
                model=dino_model,
                image=image_transformed,
                caption=GHANA_CAPTION,
                box_threshold=0.15,
                text_threshold=0.15,
                device=device,
            )

    if boxes_norm is None or len(boxes_norm) == 0:
        return [], []

    boxes_norm = np.asarray(boxes_norm, dtype=np.float32)
    if boxes_norm.ndim != 2 or boxes_norm.shape[1] != 4:
        return [], []

    # DINO returns cxcywh normalized; convert to xyxy then pixel
    b = torch.as_tensor(boxes_norm, dtype=torch.float32)
    boxes_xyxy = box_convert(b, in_fmt="cxcywh", out_fmt="xyxy").numpy()
    boxes_px = _boxes_normalized_to_pixel(boxes_xyxy, h, w)

    # phrases: one per box; align by index
    if phrases is None:
        phrases = [None] * len(boxes_px)
    elif len(phrases) != len(boxes_px):
        phrases = list(phrases) + [None] * (len(boxes_px) - len(phrases))

    class_ids = []
    valid_boxes = []
    for i, (box, phr) in enumerate(zip(boxes_px, phrases)):
        cid = _phrase_to_class_id(phr if isinstance(phr, str) else str(phr) if phr is not None else "")
        if cid >= 0:
            class_ids.append(cid)
            valid_boxes.append(box.tolist())

    valid_boxes, class_ids = filter_vehicle_boxes(
        valid_boxes, class_ids, h, w,
        max_bottom_frac=max_bottom_frac, max_area_frac=max_area_frac,
    )
    return valid_boxes, class_ids


def main():
    parser = argparse.ArgumentParser(description="Generate Ghana detection annotations with DINO.")
    parser.add_argument("--feature-dir", type=str, default=None, help="Override feature dir (default: config.GHANA_DETECTION_FEATURE)")
    parser.add_argument("--annotations-dir", type=str, default=None, help="Override annotations output dir")
    parser.add_argument("--limit", type=int, default=None, help="Max images to process")
    parser.add_argument("--skip-existing", action="store_true", default=True, help="Skip images that already have a JSON")
    parser.add_argument("--no-skip-existing", action="store_false", dest="skip_existing", help="Overwrite existing JSONs")
    parser.add_argument("--dino-config", type=str, default=None, help="Path to DINO config (default: config/grounding_dino_config.py)")
    parser.add_argument("--dino-weights", type=str, default=None, help="Path to DINO weights (default: dino_weights/...)")
    parser.add_argument("--max-bottom-frac", type=float, default=0.85,
                        help="Clip vehicle box bottom to this fraction of image height (1.0 = disable)")
    parser.add_argument("--max-vehicle-area-frac", type=float, default=0.40,
                        help="Drop vehicle boxes larger than this fraction of image area (1.0 = disable)")
    args = parser.parse_args()

    feature_dir = args.feature_dir or config.GHANA_DETECTION_FEATURE
    annotations_dir = args.annotations_dir or config.GHANA_DETECTION_ANNOTATIONS
    dino_config = args.dino_config or os.path.join(_ROOT, "config", "grounding_dino_config.py")
    dino_weights = args.dino_weights or os.path.join(_ROOT, "dino_weights", "groundingdino_swint_ogc.pth")

    if not os.path.isdir(feature_dir):
        print(f"Feature dir not found: {feature_dir}. Run extract/extract_frames.py --output-dir {feature_dir} first.")
        raise SystemExit(1)
    os.makedirs(annotations_dir, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dino_model = load_model(
        model_config_path=dino_config,
        model_checkpoint_path=dino_weights,
        device=device,
    )

    names = sorted(
        [n for n in os.listdir(feature_dir) if n.lower().endswith((".jpg", ".jpeg", ".png"))]
    )
    if args.limit is not None:
        names = names[: args.limit]

    succeeded = 0
    skipped = 0
    failed = 0
    for name in tqdm(names, desc="DINO annotations"):
        image_path = os.path.join(feature_dir, name)
        if not os.path.isfile(image_path):
            continue
        base, _ = os.path.splitext(name)
        out_path = os.path.join(annotations_dir, base + ".json")
        if args.skip_existing and os.path.isfile(out_path):
            skipped += 1
            continue

        try:
            boxes, class_ids = process_image(
                image_path, dino_model, device,
                max_bottom_frac=args.max_bottom_frac,
                max_area_frac=args.max_vehicle_area_frac,
            )
            rec = {
                "image_path": image_path,
                "image_id": base,
                "boxes": boxes,
                "class_ids": class_ids,
            }
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(rec, f, indent=0)
            succeeded += 1
        except Exception as e:
            failed += 1
            tqdm.write(f"Error {name}: {e}")

    print(f"Done. Succeeded: {succeeded} | Skipped: {skipped} | Failed: {failed}")


if __name__ == "__main__":
    main()
