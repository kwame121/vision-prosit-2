"""
Purge feature images that have no corresponding label.

Removes from data/ghana/feature any image (.jpg, .jpeg, .png) that does not
have a matching label (same base name, .png) in data/ghana/label. Keeps
feature and label sets in sync after partial mask generation.

Usage:
  python purge_unlabeled_features.py           # dry-run: list what would be removed
  python purge_unlabeled_features.py --execute # actually delete unlabeled feature images
"""
import argparse
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

FEATURE_DIR = "./data/ghana/feature"
LABEL_DIR = "./data/ghana/label"
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")


def main():
    parser = argparse.ArgumentParser(description="Purge feature images without a matching label.")
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Perform deletions; default is dry-run (no deletions).",
    )
    args = parser.parse_args()
    dry_run = not args.execute

    if not os.path.isdir(FEATURE_DIR):
        print(f"Feature dir not found: {FEATURE_DIR}")
        return
    if not os.path.isdir(LABEL_DIR):
        print(f"Label dir not found: {LABEL_DIR}")
        return

    feature_names = sorted(
        n
        for n in os.listdir(FEATURE_DIR)
        if n.lower().endswith(IMAGE_EXTENSIONS)
    )
    to_remove = []
    kept = 0
    for name in feature_names:
        base, _ = os.path.splitext(name)
        label_path = os.path.join(LABEL_DIR, base + ".png")
        if os.path.isfile(label_path):
            kept += 1
        else:
            to_remove.append(name)

    if dry_run:
        print("DRY-RUN (use --execute to delete)")
        for name in to_remove:
            print(f"  would remove: {name}")
        print(f"\nWould remove: {len(to_remove)} | Would keep: {kept}")
    else:
        for name in to_remove:
            path = os.path.join(FEATURE_DIR, name)
            try:
                os.remove(path)
            except OSError as e:
                print(f"Error removing {path}: {e}")
        print(f"Removed: {len(to_remove)} | Kept: {kept}")


if __name__ == "__main__":
    main()
