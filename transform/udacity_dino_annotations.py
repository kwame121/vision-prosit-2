"""
Create DINO-only detection annotations for Udacity self-driving dataset.

Runs Grounding DINO on Udacity images (sampled and copied by
create_detection_from_udacity_coco.py into config.UDACITY_DETECTION_IMAGES).
By default uses the same caption and phrase→class mapping as the
Cityscapes DINO script (vehicle, pedestrian, motorcycle, traffic cone,
animal, sign; optionally full 8-class caption).

Usage (from project root):
  python transform/udacity_dino_annotations.py
  python transform/udacity_dino_annotations.py --no-skip-existing --limit 100
"""
import os
import sys
import json
import argparse

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

# Same patches as ghana_detection_annotations / sam_mask_generator for Grounding DINO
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


UDACITY_CAPTION_PHRASES = config.DINO_CAPTION_PHRASES[:6]
UDACITY_CAPTION = " . ".join(UDACITY_CAPTION_PHRASES) + " ."


def _boxes_normalized_to_pixel(boxes_xyxy_norm, height: int, width: int):
    """Convert normalized xyxy boxes (0-1) to pixel coordinates."""
    if boxes_xyxy_norm is None or len(boxes_xyxy_norm) == 0:
        return np.zeros((0, 4), dtype=np.float32)
    boxes = np.asarray(boxes_xyxy_norm, dtype=np.float32)
    scale = np.array([width, height, width, height], dtype=np.float32)
    return (boxes * scale).astype(np.float32)


VEHICLE_PHRASES = {"vehicle", "car", "truck", "bus", "van", "minibus"}


def _phrase_to_class_id(phrase: str) -> int:
    """Map DINO phrase to class_id 0..NUM_CLASSES-1; -1 if no match."""
    if phrase is None:
        return -1
    p = phrase.strip().lower()
    if p in VEHICLE_PHRASES:
        return 0
    for i, name in enumerate(config.DINO_CAPTION_PHRASES):
        if name.strip().lower() in p or p in name.strip().lower():
            return i
    return -1


def process_image(image_path: str, dino_model, device: str, caption: str = None, pad: int = 0):
    """
    Run DINO on one image; return (boxes list of [x1,y1,x2,y2], class_ids list).
    caption: text prompt (default UDACITY_CAPTION). pad: pixels to add on each side to help edge detections.
    """
    caption = caption or UDACITY_CAPTION
    h_orig, w_orig = None, None
    tmp_path = None

    if pad > 0:
        try:
            from PIL import Image
            import tempfile
            img = Image.open(image_path).convert("RGB")
            arr = np.array(img)
            h_orig, w_orig = arr.shape[0], arr.shape[1]
            arr_pad = np.pad(arr, ((pad, pad), (pad, pad), (0, 0)), mode="reflect")
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".png")
            tmp_path = tmp.name
            tmp.close()
            Image.fromarray(arr_pad).save(tmp_path)
            image_source, image_transformed = load_image(tmp_path)
        except Exception:
            if tmp_path and os.path.isfile(tmp_path):
                try:
                    os.unlink(tmp_path)
                except Exception:
                    pass
            return [], []
    else:
        try:
            image_source, image_transformed = load_image(image_path)
        except Exception:
            return [], []

    image_rgb = np.array(image_source)
    h, w = int(image_rgb.shape[0]), int(image_rgb.shape[1])
    if h <= 0 or w <= 0:
        if tmp_path and os.path.isfile(tmp_path):
            try:
                os.unlink(tmp_path)
            except Exception:
                pass
        return [], []

    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    with torch.inference_mode():
        with torch.autocast(device_type="cuda" if device == "cuda" else "cpu", dtype=dtype):
            boxes_norm, logits, phrases = predict(
                model=dino_model,
                image=image_transformed,
                caption=caption,
                box_threshold=0.15,
                text_threshold=0.15,
                device=device,
            )

    if tmp_path and os.path.isfile(tmp_path):
        try:
            os.unlink(tmp_path)
        except Exception:
            pass

    if boxes_norm is None or len(boxes_norm) == 0:
        return [], []

    boxes_norm = np.asarray(boxes_norm, dtype=np.float32)
    if boxes_norm.ndim != 2 or boxes_norm.shape[1] != 4:
        return [], []

    b = torch.as_tensor(boxes_norm, dtype=torch.float32)
    boxes_xyxy = box_convert(b, in_fmt="cxcywh", out_fmt="xyxy").numpy()
    boxes_px = _boxes_normalized_to_pixel(boxes_xyxy, h, w)

    if pad > 0 and h_orig is not None and w_orig is not None:
        for i in range(len(boxes_px)):
            boxes_px[i][0] = max(0, min(w_orig, boxes_px[i][0] - pad))
            boxes_px[i][1] = max(0, min(h_orig, boxes_px[i][1] - pad))
            boxes_px[i][2] = max(0, min(w_orig, boxes_px[i][2] - pad))
            boxes_px[i][3] = max(0, min(h_orig, boxes_px[i][3] - pad))

    if phrases is None:
        phrases = [None] * len(boxes_px)
    elif len(phrases) != len(boxes_px):
        phrases = list(phrases) + [None] * (len(boxes_px) - len(phrases))

    class_ids = []
    valid_boxes = []
    for box, phr in zip(boxes_px, phrases):
        cid = _phrase_to_class_id(phr if isinstance(phr, str) else str(phr) if phr is not None else "")
        if cid >= 0:
            class_ids.append(cid)
            valid_boxes.append(box.tolist())

    return valid_boxes, class_ids


def main():
    parser = argparse.ArgumentParser(
        description="Generate Udacity detection annotations with DINO only."
    )
    parser.add_argument(
        "--image-dir",
        type=str,
        default=None,
        help="Image dir (default: config.UDACITY_DETECTION_IMAGES)",
    )
    parser.add_argument(
        "--annotations-dir",
        type=str,
        default=None,
        help="Annotations output dir (default: config.UDACITY_DETECTION_ANNOTATIONS_DINO)",
    )
    parser.add_argument("--limit", type=int, default=None, help="Max images to process")
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        default=True,
        help="Skip images that already have a JSON",
    )
    parser.add_argument(
        "--no-skip-existing",
        action="store_false",
        dest="skip_existing",
        help="Overwrite existing JSONs",
    )
    parser.add_argument(
        "--dino-config",
        type=str,
        default=None,
        help="Path to DINO config (default: config/grounding_dino_config.py)",
    )
    parser.add_argument(
        "--dino-weights",
        type=str,
        default=None,
        help="Path to DINO weights (default: dino_weights/...)",
    )
    parser.add_argument(
        "--pad",
        type=int,
        default=64,
        help="Pad image by N pixels on each side to improve edge detections (default 64)",
    )
    parser.add_argument(
        "--no-pad",
        action="store_true",
        help="Disable padding",
    )
    parser.add_argument(
        "--full-caption",
        action="store_true",
        help="Use all 8 classes (including pothole, speed bump); may overdetect speed bumps",
    )
    args = parser.parse_args()

    image_dir = args.image_dir or config.UDACITY_DETECTION_IMAGES
    annotations_dir = args.annotations_dir or config.UDACITY_DETECTION_ANNOTATIONS_DINO
    dino_config = args.dino_config or os.path.join(_ROOT, "config", "grounding_dino_config.py")
    dino_weights = args.dino_weights or os.path.join(_ROOT, "dino_weights", "groundingdino_swint_ogc.pth")

    if not os.path.isdir(image_dir):
        print(f"Image dir not found: {image_dir}. Run transform/create_detection_from_udacity_coco.py first.")
        raise SystemExit(1)
    os.makedirs(annotations_dir, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dino_model = load_model(
        model_config_path=dino_config,
        model_checkpoint_path=dino_weights,
        device=device,
    )

    names = sorted(
        [n for n in os.listdir(image_dir) if n.lower().endswith((".jpg", ".jpeg", ".png", ".png"))]
    )
    if args.limit is not None:
        names = names[: args.limit]

    if not names:
        print(f"No images found in {image_dir}")
        return

    caption = config.DINO_CAPTION if getattr(args, "full_caption", False) else UDACITY_CAPTION
    pad_px = 0 if args.no_pad else max(0, args.pad)

    succeeded = 0
    skipped = 0
    failed = 0
    for name in tqdm(names, desc="Udacity DINO"):
        image_path = os.path.join(image_dir, name)
        if not os.path.isfile(image_path):
            continue
        base, _ = os.path.splitext(name)
        out_path = os.path.join(annotations_dir, base + ".json")
        if args.skip_existing and os.path.isfile(out_path):
            skipped += 1
            continue

        try:
            boxes, class_ids = process_image(image_path, dino_model, device, caption=caption, pad=pad_px)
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

