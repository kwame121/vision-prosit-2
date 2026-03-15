"""
Sprint 3: Build detection dataset from VLM mining catalogue.

Reads catalogue.jsonl from vlm_mine_failures.py, deduplicates by image path,
copies (or symlinks) frames into the sprint3_mined images dir with stable names,
and writes per-image JSON annotations. By default annotations are empty
(boxes=[], class_ids=[]). To pseudo-label with DINO, run after this:

  python transform/ghana_detection_annotations.py \\
    --feature-dir ./data/detection/sprint3_mined/images \\
    --annotations-dir ./data/detection/sprint3_mined/annotations

Usage (from project root):
  python sprint3/build_mined_dataset.py
  python sprint3/build_mined_dataset.py --catalogue ./data/detection/sprint3_mined/catalogue.jsonl --copy
"""
import os
import sys
import json
import argparse
import shutil
from pathlib import Path

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from config import sprint3_config as s3_config


def main():
    parser = argparse.ArgumentParser(description="Sprint 3: build mined images + annotations from catalogue.")
    parser.add_argument("--catalogue", type=str, default=s3_config.SPRINT3_CATALOGUE_PATH,
                        help="Input JSONL catalogue from vlm_mine_failures.py")
    parser.add_argument("--images-dir", type=str, default=s3_config.SPRINT3_MINED_IMAGES,
                        help="Output directory for mined images")
    parser.add_argument("--annotations-dir", type=str, default=s3_config.SPRINT3_MINED_ANNOTATIONS,
                        help="Output directory for per-image JSON annotations")
    parser.add_argument("--symlink", action="store_true", help="Symlink instead of copy (saves disk)")
    parser.add_argument("--copy", action="store_true", help="Copy files (default if neither symlink nor copy)")
    args = parser.parse_args()

    if not os.path.isfile(args.catalogue):
        print(f"Catalogue not found: {args.catalogue}. Run sprint3/vlm_mine_failures.py first.")
        raise SystemExit(1)

    do_copy = not args.symlink if args.copy else (not args.symlink)
    if args.symlink:
        do_copy = False

    # Collect unique image paths (keep first occurrence / prompt info in catalogue only)
    seen = set()
    rows = []
    with open(args.catalogue, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            path = row.get("image_path") or row.get("image")
            if not path or path in seen:
                continue
            seen.add(path)
            rows.append(row)

    os.makedirs(args.images_dir, exist_ok=True)
    os.makedirs(args.annotations_dir, exist_ok=True)

    for i, row in enumerate(rows):
        src = row["image_path"]
        if not os.path.isfile(src):
            continue
        stem = Path(src).stem
        ext = Path(src).suffix or ".jpg"
        dest_name = f"mined_{i:05d}{ext}"
        dest_path = os.path.join(args.images_dir, dest_name)
        if do_copy:
            shutil.copy2(src, dest_path)
        else:
            try:
                os.symlink(os.path.abspath(src), dest_path)
            except OSError:
                shutil.copy2(src, dest_path)
        ann_path = os.path.join(args.annotations_dir, f"mined_{i:05d}.json")
        ann = {"boxes": [], "class_ids": []}
        if not os.path.isfile(ann_path):
            with open(ann_path, "w", encoding="utf-8") as f:
                json.dump(ann, f, indent=0)

    print(f"Wrote {len(rows)} frames to {args.images_dir}, empty annotations to {args.annotations_dir}")
    print("To add DINO pseudo-labels run:")
    print(f"  python transform/ghana_detection_annotations.py --feature-dir {args.images_dir} --annotations-dir {args.annotations_dir}")


if __name__ == "__main__":
    main()
