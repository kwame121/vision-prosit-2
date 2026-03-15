"""
Generate binary road masks for extracted frames using Grounding DINO + SAM 2.

Workflow:
1. Grounding DINO: text prompts to bounding boxes (road / dirt road).
2. SAM 2: boxes to segmentation masks.
3. Merge masks into one binary mask per image and save for UNet dataset.

Run from project root: python transform/sam_mask_generator.py
"""
import sys
import os
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
_sam2_repo_root = os.path.join(_ROOT, "sam2")
if os.path.isdir(_sam2_repo_root):
    sys.path.insert(0, _sam2_repo_root)

import numpy as np
import torch
import cv2
from PIL import Image
from torchvision.ops import box_convert
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor
from tqdm import tqdm

# Confirm we're using local patched SAM2 (not pip-installed)
import sam2
_sam2_loc = os.path.dirname(os.path.abspath(sam2.__file__))
if not _sam2_loc.lower().replace("\\", "/").endswith("sam2/sam2"):
    print(f"WARNING: Using SAM2 from: {_sam2_loc}")
else:
    print(f"Using SAM2 from: {_sam2_loc}")

# Grounding DINO patches (see docstring)
from transformers import BertModel
if not hasattr(BertModel, "get_head_mask"):
    def _get_head_mask(self, head_mask, num_hidden_layers):
        return None
    BertModel.get_head_mask = _get_head_mask
import transformers.modeling_utils as _tf_utils
_orig_get_extended_attention_mask = _tf_utils.ModuleUtilsMixin.get_extended_attention_mask
def _patched_get_extended_attention_mask(self, attention_mask, input_shape, dtype=None):
    if isinstance(dtype, torch.device):
        dtype = getattr(self, "dtype", torch.float32)
    return _orig_get_extended_attention_mask(self, attention_mask, input_shape, dtype=dtype)
_tf_utils.ModuleUtilsMixin.get_extended_attention_mask = _patched_get_extended_attention_mask

from groundingdino.util.inference import load_model, load_image, predict

MASK_TEXT_PROMPTS = ["road", "dirt road"]
TEXT_PROMPT = " . ".join(MASK_TEXT_PROMPTS) + " ."

EXTRACTED_IMAGES_PATH = "./data/ghana/feature"
MASK_OUTPUT_PATH = "./data/ghana/label"
SAM_MODEL_PATH = os.path.join(_ROOT, "sam_checkpoints", "sam2_tiny.pt")
SAM_CONFIG_PATH = "configs/sam2.1/sam2.1_hiera_t.yaml"
GROUNDING_DINO_CONFIG_PATH = os.path.join(_ROOT, "config", "grounding_dino_config.py")
GROUNDING_DINO_WEIGHTS_PATH = os.path.join(_ROOT, "dino_weights", "groundingdino_swint_ogc.pth")


def _boxes_normalized_to_pixel(boxes: np.ndarray, height: int, width: int) -> np.ndarray:
    if boxes is None or len(boxes) == 0:
        return np.zeros((0, 4), dtype=np.float32)
    scale = np.array([width, height, width, height], dtype=np.float32)
    return (boxes * scale).astype(np.float32)


def _merge_masks_to_binary(masks: np.ndarray) -> np.ndarray:
    if masks is None or masks.size == 0:
        return None
    if masks.ndim == 2:
        return (masks > 0).astype(np.uint8)
    merged = np.zeros(masks.shape[1:], dtype=np.uint8)
    for i in range(masks.shape[0]):
        merged = np.maximum(merged, (masks[i] > 0).astype(np.uint8))
    return merged


MAX_PNG_DIM = 32767


def _save_mask_png(path: str, binary_mask: np.ndarray) -> None:
    assert binary_mask.ndim == 2 and binary_mask.dtype == np.uint8
    try:
        if cv2.imwrite(path, binary_mask):
            return
    except Exception:
        pass
    Image.fromarray(binary_mask).save(path, format="PNG")


def generate_sam_mask(image_path: str, text_prompt: str, sam_predictor, dino_model, device: str):
    try:
        image_source, image_transformed = load_image(image_path)
    except Exception as e:
        raise FileNotFoundError(f"Could not read image: {image_path}") from e
    image_rgb = np.array(image_source)
    h, w = int(image_rgb.shape[0]), int(image_rgb.shape[1])
    if h <= 0 or w <= 0:
        raise ValueError(f"Invalid image dimensions: {h}x{w}")
    if h > MAX_PNG_DIM or w > MAX_PNG_DIM:
        raise ValueError(f"Image dimensions {h}x{w} exceed PNG limit {MAX_PNG_DIM}")

    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    with torch.inference_mode():
        with torch.autocast(device_type="cuda" if device == "cuda" else "cpu", dtype=dtype):
            boxes_norm, logits, phrases = predict(
                model=dino_model, image=image_transformed, caption=text_prompt,
                box_threshold=0.3, text_threshold=0.25, device=device,
            )
        if boxes_norm is None:
            boxes_norm = np.zeros((0, 4), dtype=np.float32)
        if len(boxes_norm) == 0:
            raise ValueError("No boxes from DINO")
        boxes_norm = np.asarray(boxes_norm, dtype=np.float32)
        if boxes_norm.ndim != 2 or boxes_norm.shape[1] != 4 or boxes_norm.shape[0] == 0:
            raise ValueError(f"Invalid DINO boxes shape: {getattr(boxes_norm, 'shape', '?')}")
        b = torch.as_tensor(boxes_norm, dtype=torch.float32)
        boxes_xyxy = box_convert(b, in_fmt="cxcywh", out_fmt="xyxy").numpy()
        boxes_px = _boxes_normalized_to_pixel(boxes_xyxy, h, w)
        sam_predictor.set_image(image_rgb)
        multimask = len(boxes_px) == 1
        masks, iou_preds, _ = sam_predictor.predict(box=boxes_px, multimask_output=multimask, normalize_coords=True)
        sam_predictor.reset_predictor()

    merged = _merge_masks_to_binary(masks)
    if merged is None:
        raise ValueError("SAM returned no mask")
    binary_mask = (merged > 0).astype(np.uint8) * 255
    if binary_mask.shape[0] != h or binary_mask.shape[1] != w:
        if binary_mask.shape[0] <= 0 or binary_mask.shape[1] <= 0 or w <= 0 or h <= 0:
            raise ValueError(f"Cannot resize mask: mask shape {binary_mask.shape}, target ({h}, {w})")
        binary_mask = cv2.resize(binary_mask, (w, h), interpolation=cv2.INTER_NEAREST)
    if binary_mask.ndim != 2 or binary_mask.shape[0] != h or binary_mask.shape[1] != w:
        raise ValueError(f"Mask size {getattr(binary_mask, 'shape', '?')} != image size ({h}, {w})")
    return binary_mask, boxes_norm, logits


def process_directory(image_dir: str, mask_output_dir: str, sam_predictor, dino_model, device: str,
                      text_prompt: str = TEXT_PROMPT, limit: int = None, skip_existing: bool = True):
    os.makedirs(mask_output_dir, exist_ok=True)
    names = sorted([n for n in os.listdir(image_dir) if n.lower().endswith((".jpg", ".jpeg", ".png"))])
    if limit is not None:
        names = names[:limit]
    total, succeeded, skipped, failed = len(names), 0, 0, 0
    failed_entries = []
    for name in tqdm(names, desc=f"Generating masks for {image_dir}"):
        image_path = os.path.join(image_dir, name)
        if not os.path.isfile(image_path):
            continue
        base, ext = os.path.splitext(name)
        mask_path = os.path.join(mask_output_dir, base + ".png")
        if skip_existing and os.path.isfile(mask_path):
            skipped += 1
            continue
        try:
            binary_mask, _, _ = generate_sam_mask(image_path, text_prompt, sam_predictor, dino_model, device)
            _save_mask_png(mask_path, binary_mask)
            succeeded += 1
        except Exception as e:
            failed += 1
            failed_entries.append((image_path, str(e).strip().replace("\n", " ")))
            tqdm.write(f"Error: {name}: {e}")
    print(f"\nDone. Total: {total} | Succeeded: {succeeded} | Skipped: {skipped} | Failed: {failed}")
    if failed_entries:
        log_path = os.path.join(mask_output_dir, "failed_images.log")
        with open(log_path, "w", encoding="utf-8") as f:
            for path, err in failed_entries:
                f.write(f"{path}\t{err}\n")
        print(f"Failed list: {log_path}")


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    grounding_model = load_model(
        model_config_path=GROUNDING_DINO_CONFIG_PATH,
        model_checkpoint_path=GROUNDING_DINO_WEIGHTS_PATH,
        device=device,
    )
    sam_model = build_sam2(config_file=SAM_CONFIG_PATH, ckpt_path=SAM_MODEL_PATH, device=device)
    sam_predictor = SAM2ImagePredictor(sam_model)
    process_directory(EXTRACTED_IMAGES_PATH, MASK_OUTPUT_PATH, sam_predictor, grounding_model, device)
