# Cityscapes detection integration

This document describes how the **Kaggle Cityscapes Image Pairs** dataset is used to augment Sprint 2 object detection (8 classes).

## Source

- **Dataset**: [Cityscapes Image Pairs (Kaggle)](https://www.kaggle.com/datasets/dansbecker/cityscapes-image-pairs/data) (Pix2Pix-style).
- **Layout**: Each file is a single image of size **256×512** (height × width):
  - **Left half** (256×256): original RGB photo.
  - **Right half** (256×256): segmentation label as RGB colors (19-class Cityscapes palette).

## Palette (19 classes)

RGB values match [cityscapesScripts labels.py](https://github.com/mcordts/cityscapesScripts/blob/master/cityscapesscripts/helpers/labels.py).

| RGB (r,g,b)     | trainId | Class       |
|-----------------|--------|-------------|
| (128,64,128)    | 0      | road        |
| (244,35,232)    | 1      | sidewalk    |
| (70,70,70)      | 2      | building    |
| (102,102,156)   | 3      | wall        |
| (190,153,153)   | 4      | fence       |
| (153,153,153)   | 5      | pole        |
| (250,170,30)    | 6      | traffic light |
| (220,220,0)     | 7      | traffic sign |
| (107,142,35)    | 8      | vegetation  |
| (152,251,152)   | 9      | terrain     |
| (70,130,180)    | 10     | sky         |
| (220,20,60)     | 11     | person      |
| (255,0,0)       | 12     | rider       |
| (0,0,142)       | 13     | car         |
| (0,0,70)        | 14     | truck       |
| (0,60,100)      | 15     | bus         |
| (0,80,100)      | 16     | train       |
| (0,0,230)       | 17     | motorcycle  |
| (119,11,32)     | 18     | bicycle     |

## Mapping to Sprint 2 (8 classes)

Only the following Cityscapes classes are used for detection:

| Cityscapes trainId | Sprint 2 class_id | Class name    |
|--------------------|-------------------|---------------|
| 5 (pole)           | 3                 | traffic_cone  |
| 6, 7 (traffic light/sign) | 5        | sign          |
| 11, 12 (person, rider)     | 1        | pedestrian    |
| 13, 14, 15, 16 (car, truck, bus, train) | 0 | vehicle   |
| 17, 18 (motorcycle, bicycle) | 2    | motorcycle    |

Classes 0–4 and 8–10 (road, sidewalk, building, etc.) are not used for bounding boxes.

## Usage

### 1. Download and place data

Download the dataset from Kaggle and place the composite images under a directory, e.g.:

- `./data/cityscapes_pairs/train/` and `./data/cityscapes_pairs/val/`  
  or  
- `./data/cityscapes_pairs/` (flat list of 256×512 images).

Set `CITYSCAPES_PAIRS_DIR` in `sprint2_config.py` to this root, or pass `--pairs-dir` when running the converter.

### 2. Run the converter

```bash
python create_detection_from_cityscapes_pairs.py --pairs-dir ./data/cityscapes_pairs
```

Options:

- `--out-images`, `--out-annotations`: Override config output paths.
- `--split train` or `--split val`: Process only that subdir under `pairs-dir`.
- `--limit N`: Process only the first N images.
- `--tolerance 2`: Use ±2 per-channel RGB tolerance for label pixel matching (helps with JPEG).

The script writes:

- **Left-half RGB images** to `CITYSCAPES_DETECTION_IMAGES` (default `./data/detection/cityscapes/images`).
- **Per-image JSON** to `CITYSCAPES_DETECTION_ANNOTATIONS` (default `./data/detection/cityscapes/annotations`) with `boxes` and `class_ids` in the same format as clean/Ghana detection data.

### 3. Training

`get_detection_loaders()` in `dataset_detection.py` automatically concatenates clean, Ghana, and Cityscapes when the corresponding image and annotation dirs exist. Run training as usual:

```bash
python train_sprint2.py
```

### 4. Inspect label/bbox alignment

To visualize samples of label images (or RGB images) with bounding box overlays:

```bash
python visualise_label_bboxes.py --image-dir ./data/detection/cityscapes/images --annotations-dir ./data/detection/cityscapes/annotations --out-dir ./outputs/label_bbox_vis
```

With a separate directory of label masks (e.g. right-half exports):

```bash
python visualise_label_bboxes.py --image-dir ./data/detection/cityscapes/images --annotations-dir ./data/detection/cityscapes/annotations --label-dir ./data/detection/cityscapes/labels --out-dir ./outputs/label_bbox_vis
```

This helps verify that the converter’s mask→box extraction is correct.

### 5. DINO-only annotations (Option A)

To use **Grounding DINO** instead of (or to replace) mask-derived boxes, run DINO on the same Cityscapes RGB images and write new JSONs to the same annotations dir:

```bash
python cityscapes_dino_annotations.py
```

This reads images from `CITYSCAPES_DETECTION_IMAGES`, runs DINO with the 8-class caption, and overwrites (or writes) per-image JSON to `CITYSCAPES_DETECTION_ANNOTATIONS`. Use `--no-skip-existing` to overwrite existing JSONs. Training then uses DINO boxes only for Cityscapes (same loader, no code changes).

### 6. Hybrid pipeline (mask + DINO)

To combine mask-derived boxes (good for vehicles parked together and correct bicycle vs motorcycle from the label) with DINO boxes (fill-in for missed/edge vehicles), use the three-step hybrid workflow.

**Intermediate dirs** (in `sprint2_config.py`):

- `CITYSCAPES_DETECTION_ANNOTATIONS_MASK`: mask-only JSONs from the converter.
- `CITYSCAPES_DETECTION_ANNOTATIONS_DINO`: DINO-only JSONs from `cityscapes_dino_annotations.py`.
- Final training annotations stay in `CITYSCAPES_DETECTION_ANNOTATIONS` (written by the merge script).

**Step 1 – Mask pipeline** (writes left-half images and mask annotations):

```bash
python create_detection_from_cityscapes_pairs.py --out-images ./data/detection/cityscapes/images --out-annotations ./data/detection/cityscapes/annotations_mask --merge-boxes --bicycle-as-pedestrian
```

- `--merge-boxes`: merge overlapping/nearby same-class boxes for larger vehicle regions.
- `--bicycle-as-pedestrian`: map Cityscapes trainId 18 (bicycle) to Sprint 2 pedestrian (1) instead of motorcycle (2), so bicycles from the mask are never labeled motorcycle and the merge step keeps that class when DINO would say “motorcycle”.

**Step 2 – DINO pipeline** (same images, separate annotation dir):

```bash
python cityscapes_dino_annotations.py --annotations-dir ./data/detection/cityscapes/annotations_dino --no-skip-existing
```

Optional: `--limit N`, `--pad 64` (or `--no-pad`). DINO uses the 6-class caption (no pothole/speed bump) by default.

**Step 3 – Merge** (mask + DINO → final annotations):

```bash
python merge_cityscapes_hybrid.py --image-dir ./data/detection/cityscapes/images --mask-annotations ./data/detection/cityscapes/annotations_mask --dino-annotations ./data/detection/cityscapes/annotations_dino --out-annotations ./data/detection/cityscapes/annotations
```

- **Merge logic**: Start with all mask boxes. For each DINO box: if its max IoU with any mask box is ≥ `--iou-mask-prefer` (default 0.3), the DINO box is treated as covered and not added (mask class is preferred). If max IoU < `--iou-dino-add` (default 0.5), the DINO box is added as a fill-in (e.g. edge/missed vehicles).
- **Options**: `--iou-mask-prefer 0.3`, `--iou-dino-add 0.5`, `--limit N` for debugging.

If an image has only mask or only DINO JSON, the merge script writes that source’s boxes only. Training and evaluation use `CITYSCAPES_DETECTION_IMAGES` and `CITYSCAPES_DETECTION_ANNOTATIONS` as before; no changes to `dataset_detection.py` or `train_sprint2.py`.
