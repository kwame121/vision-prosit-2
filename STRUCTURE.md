# Project structure

Scripts are organized into seven directories. **Run all commands from the project root** so that relative paths (e.g. `./data/`, `config/`) resolve correctly.

## Directories

| Folder | Purpose | Example command |
|--------|---------|-----------------|
| **config/** | Central config (Python package). `sprint2_config`, `grounding_dino_config`. | (imported by other scripts) |
| **extract/** | Frame and data extraction. | `python extract/extract_frames.py --help` |
| **transform/** | Data transformation and annotation pipelines (Cityscapes, CamVid, Ghana/Udacity DINO, SAM masks, hybrid merge). | `python transform/ghana_detection_annotations.py --help` |
| **load/** | Data loading (Python package). `dataset_detection` for detection training. | (imported by train/eval/visualize) |
| **train/** | Training entrypoints. | `python train/train_sprint2.py --help` |
| **eval/** | Evaluation entrypoints (mAP). | `python eval/eval_detection.py --ckpt ./checkpoints_sprint2/sprint2_detection_latest.pth` |
| **visualize/** | Visualization (GT bboxes, training data, detection predictions). | `python visualize/visualise_label_bboxes.py --image-dir ./data/detection/cityscapes/images --annotations-dir ./data/detection/cityscapes/annotations --out-dir ./out` |

## Root (shared modules)

- **unet.py** – UNet encoder (used by segmentation and detection).
- **detection_head.py** – Grid-based detection head.
- **detection_losses.py** – Objectness, classification, localization losses.
- **nms.py** – NMS and IoU utilities.

These stay at the project root so that `train/` and `eval/` can import them after adding the project root to `sys.path`.

## Running from project root

```bash
# Extract frames (e.g. for Ghana detection)
python extract/extract_frames.py --output-dir ./data/ghana_detection/feature --video-dir ./ghana_source_videos

# Generate Ghana DINO annotations
python transform/ghana_detection_annotations.py

# Cityscapes: mask-derived boxes, then DINO, then merge
python transform/create_detection_from_cityscapes_pairs.py --pairs-dir ./data/cityscapes_data --out-annotations ./data/detection/cityscapes/annotations_mask --bicycle-as-pedestrian
python transform/cityscapes_dino_annotations.py --annotations-dir ./data/detection/cityscapes/annotations_dino
python transform/merge_cityscapes_hybrid.py --image-dir ./data/detection/cityscapes/images --mask-annotations ./data/detection/cityscapes/annotations_mask --dino-annotations ./data/detection/cityscapes/annotations_dino --out-annotations ./data/detection/cityscapes/annotations

# Udacity (COCO + DINO hybrid)
python transform/create_detection_from_udacity_coco.py --sample 5000
python transform/udacity_dino_annotations.py --annotations-dir ./data/detection/udacity/annotations_dino
python transform/merge_cityscapes_hybrid.py --image-dir ./data/detection/udacity/images --mask-annotations ./data/detection/udacity/annotations_coco --dino-annotations ./data/detection/udacity/annotations_dino --out-annotations ./data/detection/udacity/annotations

# Train detection
python train/train_sprint2.py --epochs 40

# Evaluate and visualize
python eval/eval_detection.py --ckpt ./checkpoints_sprint2/sprint2_detection_latest.pth
python visualize/visualise_detections.py --ckpt ./checkpoints_sprint2/sprint2_detection_latest.pth
```

## Imports

- Scripts under `extract/`, `transform/`, `train/`, `eval/`, `visualize/` add the project root to `sys.path` at startup so that `from config import sprint2_config`, `import unet`, `from load.dataset_detection import get_detection_loaders`, and `from nms import box_iou_numpy` work regardless of current working directory.
- DINO config and weights paths default to `config/grounding_dino_config.py` and `dino_weights/groundingdino_swint_ogc.pth` relative to the project root (resolved via the script’s `_ROOT`).
