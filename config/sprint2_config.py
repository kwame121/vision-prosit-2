"""
Sprint 2: Central config for object detection.

Paths, class list, hyperparameters, and thresholds. Experiment scripts
(train_sprint2.py, eval_detection.py, visualise_detections.py) import
from here; no magic numbers in those scripts.
"""
import os

# ---------------------------------------------------------------------------
# Detection dataset paths (separate from segmentation)
# ---------------------------------------------------------------------------
# Clean domain: images + box annotations (e.g. from BDD mapping or CamVid→boxes)
CLEAN_DETECTION_IMAGES = "./data/detection/clean/images"
CLEAN_DETECTION_ANNOTATIONS = "./data/detection/clean/annotations"

# Ghana domain: feature images + DINO-generated box annotations
GHANA_DETECTION_FEATURE = "./data/ghana_detection/feature"
GHANA_DETECTION_ANNOTATIONS = "./data/ghana_detection/annotations"

# Cityscapes (Kaggle image pairs): input composites and output for detection
CITYSCAPES_PAIRS_DIR = "./data/cityscapes_pairs"
CITYSCAPES_DETECTION_IMAGES = "./data/detection/cityscapes/images"
CITYSCAPES_DETECTION_ANNOTATIONS = "./data/detection/cityscapes/annotations"
# Intermediate dirs for hybrid pipeline (mask-only and DINO-only); merge script writes to CITYSCAPES_DETECTION_ANNOTATIONS
CITYSCAPES_DETECTION_ANNOTATIONS_MASK = "./data/detection/cityscapes/annotations_mask"
CITYSCAPES_DETECTION_ANNOTATIONS_DINO = "./data/detection/cityscapes/annotations_dino"
# Optional: separate val output if splitting train/val
CITYSCAPES_DETECTION_VAL_IMAGES = None  # e.g. "./data/detection/cityscapes/val_images"
CITYSCAPES_DETECTION_VAL_ANNOTATIONS = None  # e.g. "./data/detection/cityscapes/val_annotations"

# Optional: single COCO-style JSON for clean (if used instead of per-image JSON)
CLEAN_DETECTION_COCO_JSON = None  # e.g. "./data/detection/clean/annotations.json"

# Udacity self-driving dataset (human COCO labels only; no DINO enrichment)
# 70:20:10 train / val / test split; default sample 10k images
UDACITY_COCO_JSON = "./data/selfdrivingdataset/export/_annotations.coco.json"
UDACITY_EXPORT_DIR = "./data/selfdrivingdataset/export"
UDACITY_DETECTION_TRAIN_IMAGES = "./data/detection/udacity/train/images"
UDACITY_DETECTION_TRAIN_ANNOTATIONS = "./data/detection/udacity/train/annotations"
UDACITY_DETECTION_VAL_IMAGES = "./data/detection/udacity/val/images"
UDACITY_DETECTION_VAL_ANNOTATIONS = "./data/detection/udacity/val/annotations"
UDACITY_DETECTION_TEST_IMAGES = "./data/detection/udacity/test/images"
UDACITY_DETECTION_TEST_ANNOTATIONS = "./data/detection/udacity/test/annotations"
# Legacy (single dir, no split); kept for backward compat if present
UDACITY_DETECTION_IMAGES = "./data/detection/udacity/images"
UDACITY_DETECTION_ANNOTATIONS = "./data/detection/udacity/annotations"

# ---------------------------------------------------------------------------
# Eight domain-relevant classes (fixed order; class_id = index)
# ---------------------------------------------------------------------------
CLASS_NAMES = [
    "vehicle",
    "pedestrian",
    "motorcycle",
    "traffic_cone",
    "animal",
    "sign",
    "pothole",
    "speed_bump",
]
NUM_CLASSES = len(CLASS_NAMES)

# DINO caption phrase order must match CLASS_NAMES for phrase_id → class_id
DINO_CAPTION_PHRASES = [
    "vehicle", "pedestrian", "motorcycle", "traffic cone",
    "animal", "sign", "pothole", "speed bump",
]
DINO_CAPTION = " . ".join(DINO_CAPTION_PHRASES) + " ."

# ---------------------------------------------------------------------------
# Model / backbone
# ---------------------------------------------------------------------------
# Input size for detection (H, W); match preprocessing in dataset_detection
DETECTION_INPUT_HEIGHT = 512
DETECTION_INPUT_WIDTH = 512

# Encoder output channels (UNet bottleneck)
ENCODER_OUT_CHANNELS = 1024

# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
DETECTION_BATCH_SIZE = 4
DETECTION_LR = 1e-4
DETECTION_NUM_EPOCHS = 40  # more epochs help after balancing objectness loss
GRADIENT_ACCUMULATION_STEPS = 4

# Loss weights (L = lambda_obj * L_obj + lambda_cls * L_cls + lambda_loc * L_loc)
LAMBDA_OBJ = 1.0
LAMBDA_CLS = 1.0
LAMBDA_LOC = 2.0

# ---------------------------------------------------------------------------
# Inference / NMS / mAP
# ---------------------------------------------------------------------------
NMS_IOU_THRESHOLD = 0.5
# Use 0.05 so weakly trained models still yield detections for vis/eval; raise once calibrated
NMS_SCORE_THRESHOLD = 0.05
MAP_IOU_THRESHOLD = 0.5

# ---------------------------------------------------------------------------
# Checkpoints and outputs
# ---------------------------------------------------------------------------
SPRINT1_CHECKPOINT_DIR = "./checkpoints"
SPRINT2_CHECKPOINT_DIR = "./checkpoints_sprint2"
OUTPUTS_DETECTION_PATH = "./outputs/sprint2_detection"


def ensure_detection_dirs():
    """Create detection data and output dirs if missing."""
    for d in (
        CLEAN_DETECTION_IMAGES,
        CLEAN_DETECTION_ANNOTATIONS,
        GHANA_DETECTION_FEATURE,
        GHANA_DETECTION_ANNOTATIONS,
        CITYSCAPES_DETECTION_IMAGES,
        CITYSCAPES_DETECTION_ANNOTATIONS,
        CITYSCAPES_DETECTION_ANNOTATIONS_MASK,
        CITYSCAPES_DETECTION_ANNOTATIONS_DINO,
        UDACITY_DETECTION_TRAIN_IMAGES,
        UDACITY_DETECTION_TRAIN_ANNOTATIONS,
        UDACITY_DETECTION_VAL_IMAGES,
        UDACITY_DETECTION_VAL_ANNOTATIONS,
        UDACITY_DETECTION_TEST_IMAGES,
        UDACITY_DETECTION_TEST_ANNOTATIONS,
        UDACITY_DETECTION_IMAGES,
        UDACITY_DETECTION_ANNOTATIONS,
        SPRINT2_CHECKPOINT_DIR,
        OUTPUTS_DETECTION_PATH,
    ):
        if d:
            os.makedirs(d, exist_ok=True)
    for d in (CITYSCAPES_DETECTION_VAL_IMAGES, CITYSCAPES_DETECTION_VAL_ANNOTATIONS):
        if d:
            os.makedirs(d, exist_ok=True)
