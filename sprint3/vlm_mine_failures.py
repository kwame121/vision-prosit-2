"""
Sprint 3: Mine hard-negative frames using a Vision-Language Model (VLM).

Scores each image in a directory against each failure-pattern prompt via
image-text similarity (CLIP or BLIP). Writes a catalogue (JSONL) of (frame_path,
prompt_id, score) for pairs above threshold. Use build_mined_dataset.py next to
copy frames and build annotations for retraining.

Usage (from project root):
  python sprint3/vlm_mine_failures.py --frame-dir ./data/ghana_detection/feature
  python sprint3/vlm_mine_failures.py --frame-dir ./data/ghana_detection/feature --limit 500 --threshold 0.25
"""
import os
import sys
import json
import argparse
from pathlib import Path

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import torch
from PIL import Image
from tqdm import tqdm

from config import sprint3_config as s3_config


def _load_clip(device):
    """Load CLIP model and processor for image-text similarity."""
    from transformers import CLIPProcessor, CLIPModel
    model_name = "openai/clip-vit-base-patch32"
    processor = CLIPProcessor.from_pretrained(model_name)
    model = CLIPModel.from_pretrained(model_name).to(device)
    model.eval()
    return processor, model


def _score_image_text_clip(processor, model, image_path, text, device):
    """Return image-text cosine similarity in [0, 1] (normalized from [-1,1])."""
    image = Image.open(image_path).convert("RGB")
    inputs = processor(images=image, text=[text], return_tensors="pt", padding=True)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = model(**inputs)
    image_emb = outputs.image_embeds
    text_emb = outputs.text_embeds
    cos = (image_emb @ text_emb.T).item() / (
        image_emb.norm(dim=-1).item() * text_emb.norm(dim=-1).item() + 1e-8
    )
    return (cos + 1.0) / 2.0


def _list_images(frame_dir, limit=None):
    out = []
    for name in sorted(os.listdir(frame_dir)):
        if name.lower().endswith((".jpg", ".jpeg", ".png")):
            out.append(os.path.join(frame_dir, name))
            if limit and len(out) >= limit:
                break
    return out


def main():
    parser = argparse.ArgumentParser(description="Sprint 3: mine failure-pattern frames with VLM.")
    parser.add_argument("--frame-dir", type=str, default=s3_config.SPRINT3_DEFAULT_FRAME_DIR,
                        help="Directory of frames to search (default: Ghana feature dir)")
    parser.add_argument("--out-catalogue", type=str, default=s3_config.SPRINT3_CATALOGUE_PATH,
                        help="Output JSONL catalogue path")
    parser.add_argument("--threshold", type=float, default=s3_config.SPRINT3_SCORE_THRESHOLD,
                        help="Min similarity score to keep (default from config)")
    parser.add_argument("--max-per-prompt", type=int, default=s3_config.SPRINT3_MAX_PER_PROMPT,
                        help="Max frames to keep per prompt (default from config)")
    parser.add_argument("--limit", type=int, default=None, help="Max frames to score (for debugging)")
    parser.add_argument("--model", type=str, default="clip", choices=("clip",),
                        help="VLM to use (default: clip)")
    args = parser.parse_args()

    if not os.path.isdir(args.frame_dir):
        print(f"Frame dir not found: {args.frame_dir}")
        raise SystemExit(1)

    os.makedirs(os.path.dirname(args.out_catalogue) or ".", exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading VLM ({args.model}) on {device}...")
    processor, model = _load_clip(device)

    image_paths = _list_images(args.frame_dir, limit=args.limit)
    prompts = s3_config.SPRINT3_PROMPTS
    print(f"Scoring {len(image_paths)} images against {len(prompts)} prompts (threshold={args.threshold})...")

    catalogue = []
    for img_path in tqdm(image_paths, desc="Mine"):
        for prompt in prompts:
            try:
                score = _score_image_text_clip(
                    processor, model, img_path, prompt["text"], device
                )
            except Exception as e:
                continue
            if score >= args.threshold:
                catalogue.append({
                    "image_path": os.path.abspath(img_path),
                    "prompt_id": prompt["id"],
                    "prompt_text": prompt["text"],
                    "score": round(score, 4),
                })

    # Cap per prompt
    by_prompt = {}
    for row in catalogue:
        pid = row["prompt_id"]
        by_prompt.setdefault(pid, []).append(row)
    capped = []
    for pid, rows in by_prompt.items():
        rows.sort(key=lambda x: -x["score"])
        capped.extend(rows[: args.max_per_prompt])
    catalogue = capped

    with open(args.out_catalogue, "w", encoding="utf-8") as f:
        for row in catalogue:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Wrote {len(catalogue)} entries to {args.out_catalogue}")
    for pid in by_prompt:
        n = min(len(by_prompt[pid]), args.max_per_prompt)
        print(f"  {pid}: {n} frames")


if __name__ == "__main__":
    main()
