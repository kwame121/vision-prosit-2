"""
Sprint 2: Dataset loader for object detection (8 classes).

Loads images and per-image JSON annotations from config paths (clean, Ghana, Cityscapes).
Builds grid-shaped targets (objectness, class, box) for the detection head.
Uses config for paths and input size.
"""
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import json
import torch
from torch.utils.data import Dataset
import numpy as np
from PIL import Image

from config import sprint2_config as config
try:
    from config import sprint3_config as s3_config
except ImportError:
    s3_config = None

# Grid size = encoder bottleneck spatial size (UNet has 4 max-pools: 512/16 = 32)
GRID_H = config.DETECTION_INPUT_HEIGHT // 16  # 32
GRID_W = config.DETECTION_INPUT_WIDTH // 16    # 32


def _build_pairs(image_dir: str, annotations_dir: str):
    """Return list of (image_path, annotation_path)."""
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


def _boxes_to_grid_targets(boxes: list, class_ids: list, img_w: int, img_h: int):
    """
    Convert list of boxes (x1,y1,x2,y2) in image pixel coords and class_ids
    to grid targets. Each GT is assigned to the cell containing its center.
    Returns: target_obj (H,W), target_cls (H,W), target_box (4,H,W), mask (H,W).
    """
    target_obj = np.zeros((GRID_H, GRID_W), dtype=np.float32)
    target_cls = np.zeros((GRID_H, GRID_W), dtype=np.int64)
    target_box = np.zeros((4, GRID_H, GRID_W), dtype=np.float32)
    mask = np.zeros((GRID_H, GRID_W), dtype=np.float32)

    if not boxes or img_w <= 0 or img_h <= 0:
        return target_obj, target_cls, target_box, mask

    scale_x = config.DETECTION_INPUT_WIDTH / max(img_w, 1)
    scale_y = config.DETECTION_INPUT_HEIGHT / max(img_h, 1)
    cell_w = config.DETECTION_INPUT_WIDTH / GRID_W
    cell_h = config.DETECTION_INPUT_HEIGHT / GRID_H

    for box, cid in zip(boxes, class_ids):
        x1, y1, x2, y2 = box[:4]
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        w = x2 - x1
        h = y2 - y1
        # Scale to input size
        cx_s = cx * scale_x
        cy_s = cy * scale_y
        w_s = w * scale_x
        h_s = h * scale_y
        # Normalize to [0,1]
        cx_n = cx_s / config.DETECTION_INPUT_WIDTH
        cy_n = cy_s / config.DETECTION_INPUT_HEIGHT
        w_n = w_s / config.DETECTION_INPUT_WIDTH
        h_n = h_s / config.DETECTION_INPUT_HEIGHT
        # Cell index
        j = int(cx_s / cell_w)
        i = int(cy_s / cell_h)
        j = min(max(0, j), GRID_W - 1)
        i = min(max(0, i), GRID_H - 1)
        target_obj[i, j] = 1.0
        target_cls[i, j] = min(max(0, cid), config.NUM_CLASSES - 1)
        target_box[0, i, j] = cx_n
        target_box[1, i, j] = cy_n
        target_box[2, i, j] = w_n
        target_box[3, i, j] = h_n
        mask[i, j] = 1.0

    return target_obj, target_cls, target_box, mask


class DetectionDataset(Dataset):
    """
    Images + per-image JSON annotations. JSON: {"boxes": [[x1,y1,x2,y2],...], "class_ids": [0..7]}.
    Returns image tensor (3,H,W) normalized, and grid targets for loss.
    """

    def __init__(self, image_dir: str, annotations_dir: str, transform=None):
        self.pairs = _build_pairs(image_dir, annotations_dir)
        self.transform = transform

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        img_path, ann_path = self.pairs[idx]
        with open(ann_path, "r", encoding="utf-8") as f:
            ann = json.load(f)
        boxes = ann.get("boxes", [])
        class_ids = ann.get("class_ids", [])

        pil_img = Image.open(img_path).convert("RGB")
        w, h = pil_img.size  # original size for target scaling
        if self.transform is not None:
            image = self.transform(np.array(pil_img))
        else:
            # Resize in PIL (avoids full-size numpy), then tensor from uint8 (avoids float32 numpy copy)
            pil_img = pil_img.resize(
                (config.DETECTION_INPUT_WIDTH, config.DETECTION_INPUT_HEIGHT),
                Image.BILINEAR,
            )
            arr = np.array(pil_img, dtype=np.uint8)
            image = torch.from_numpy(arr).permute(2, 0, 1).float() / 255.0  # (3,H,W)

        target_obj, target_cls, target_box, mask = _boxes_to_grid_targets(
            boxes, class_ids, w, h
        )
        target_obj = torch.from_numpy(target_obj).unsqueeze(0)  # (1,H,W)
        target_cls = torch.from_numpy(target_cls)  # (H,W)
        target_box = torch.from_numpy(target_box)  # (4,H,W)
        mask = torch.from_numpy(mask).unsqueeze(0)  # (1,H,W)
        return image, {
            "target_obj": target_obj,
            "target_cls": target_cls,
            "target_box": target_box,
            "mask": mask,
        }


def get_detection_loaders(batch_size=None, num_workers=0):
    """
    Build train/val loaders from config paths. Train: clean, Ghana, Cityscapes,
    and Udacity train (or legacy single Udacity dir). Val: Udacity val when
    present, else clean / Cityscapes val. Udacity uses human COCO labels only
    (no DINO); 70:20:10 split when using create_detection_from_udacity_coco.
    """
    bs = batch_size or config.DETECTION_BATCH_SIZE
    from torch.utils.data import ConcatDataset

    clean_pairs = _build_pairs(config.CLEAN_DETECTION_IMAGES, config.CLEAN_DETECTION_ANNOTATIONS)
    ghana_pairs = _build_pairs(config.GHANA_DETECTION_FEATURE, config.GHANA_DETECTION_ANNOTATIONS)
    cityscapes_pairs = _build_pairs(
        config.CITYSCAPES_DETECTION_IMAGES, config.CITYSCAPES_DETECTION_ANNOTATIONS
    )
    udacity_train_pairs = _build_pairs(
        config.UDACITY_DETECTION_TRAIN_IMAGES, config.UDACITY_DETECTION_TRAIN_ANNOTATIONS
    )
    udacity_val_pairs = _build_pairs(
        config.UDACITY_DETECTION_VAL_IMAGES, config.UDACITY_DETECTION_VAL_ANNOTATIONS
    )
    udacity_legacy_pairs = _build_pairs(
        config.UDACITY_DETECTION_IMAGES, config.UDACITY_DETECTION_ANNOTATIONS
    )
    sprint3_mined_pairs = []
    if s3_config is not None:
        sprint3_mined_pairs = _build_pairs(
            getattr(s3_config, "SPRINT3_MINED_IMAGES", ""),
            getattr(s3_config, "SPRINT3_MINED_ANNOTATIONS", ""),
        )

    train_datasets = []
    # if clean_pairs:
    #     train_datasets.append(DetectionDataset(
    #         config.CLEAN_DETECTION_IMAGES, config.CLEAN_DETECTION_ANNOTATIONS
    #     ))
    # if ghana_pairs:
    #     train_datasets.append(DetectionDataset(
    #         config.GHANA_DETECTION_FEATURE, config.GHANA_DETECTION_ANNOTATIONS
    #     ))
    # if cityscapes_pairs:
    #     train_datasets.append(DetectionDataset(
    #         config.CITYSCAPES_DETECTION_IMAGES, config.CITYSCAPES_DETECTION_ANNOTATIONS
    #     ))
    if udacity_train_pairs:
        train_datasets.append(DetectionDataset(
            config.UDACITY_DETECTION_TRAIN_IMAGES, config.UDACITY_DETECTION_TRAIN_ANNOTATIONS
        ))
    elif udacity_legacy_pairs:
        train_datasets.append(DetectionDataset(
            config.UDACITY_DETECTION_IMAGES, config.UDACITY_DETECTION_ANNOTATIONS
        ))
    if sprint3_mined_pairs:
        train_datasets.append(DetectionDataset(
            s3_config.SPRINT3_MINED_IMAGES, s3_config.SPRINT3_MINED_ANNOTATIONS
        ))

    train_ds = ConcatDataset(train_datasets) if len(train_datasets) > 1 else (train_datasets[0] if train_datasets else None)

    val_ds = None
    if udacity_val_pairs:
        val_ds = DetectionDataset(
            config.UDACITY_DETECTION_VAL_IMAGES, config.UDACITY_DETECTION_VAL_ANNOTATIONS
        )
    # if clean_pairs and val_ds is None:
    #     val_ds = DetectionDataset(
    #         config.CLEAN_DETECTION_IMAGES, config.CLEAN_DETECTION_ANNOTATIONS
    #     )
    # if config.CITYSCAPES_DETECTION_VAL_IMAGES and config.CITYSCAPES_DETECTION_VAL_ANNOTATIONS:
    #     val_cs_pairs = _build_pairs(
    #         config.CITYSCAPES_DETECTION_VAL_IMAGES, config.CITYSCAPES_DETECTION_VAL_ANNOTATIONS
    #     )
    #     if val_cs_pairs and val_ds is not None:
    #         val_ds = ConcatDataset([
    #             val_ds,
    #             DetectionDataset(
    #                 config.CITYSCAPES_DETECTION_VAL_IMAGES,
    #                 config.CITYSCAPES_DETECTION_VAL_ANNOTATIONS,
    #             ),
    #         ])
    #     elif val_cs_pairs:
    #         val_ds = DetectionDataset(
    #             config.CITYSCAPES_DETECTION_VAL_IMAGES,
    #             config.CITYSCAPES_DETECTION_VAL_ANNOTATIONS,
    #         )

    train_loader = (
        torch.utils.data.DataLoader(
            train_ds, batch_size=bs, shuffle=True, num_workers=num_workers
        )
        if train_ds is not None
        else None
    )
    val_loader = (
        torch.utils.data.DataLoader(
            val_ds, batch_size=bs, shuffle=False, num_workers=num_workers
        )
        if val_ds is not None
        else None
    )
    return train_loader, val_loader
