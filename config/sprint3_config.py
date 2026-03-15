"""
Sprint 3: Vision-language failure mining.

Paths for mined hard examples and prompt definitions for VLM-based frame search.
Import from sprint2_config for CLASS_NAMES/paths shared with detection.
"""
import os

# ---------------------------------------------------------------------------
# Mined hard-negative dataset (output of vlm_mine_failures + build_mined_dataset)
# ---------------------------------------------------------------------------
SPRINT3_MINED_IMAGES = "./data/detection/sprint3_mined/images"
SPRINT3_MINED_ANNOTATIONS = "./data/detection/sprint3_mined/annotations"
SPRINT3_CATALOGUE_PATH = "./data/detection/sprint3_mined/catalogue.jsonl"

# Default frame source for mining (Ghana footage)
SPRINT3_DEFAULT_FRAME_DIR = "./data/ghana_detection/feature"

# ---------------------------------------------------------------------------
# Failure-pattern prompts (language queries for VLM)
# Brief: "find scenes where shadows resemble potholes," "frames with pedestrians
# partially occluded," "areas where road texture causes false hazard detection"
# ---------------------------------------------------------------------------
SPRINT3_PROMPTS = [
    {
        "id": "shadow_pothole",
        "text": "shadow or dark patch on the road that could be mistaken for a pothole",
    },
    {
        "id": "occluded_pedestrian",
        "text": "pedestrian partially occluded by vehicles or obstacles",
    },
    {
        "id": "texture_false_hazard",
        "text": "road texture or markings that could cause false hazard or obstacle detection",
    },
    {
        "id": "informal_obstacle",
        "text": "informal road obstacle such as cone, stones, or barrier",
    },
    {
        "id": "dust_haze",
        "text": "dust or haze reducing visibility on the road",
    },
    {
        "id": "speed_bump_texture",
        "text": "road surface that could be mistaken for a speed bump",
    },
]

# VLM similarity threshold: keep frames with score >= this (range depends on model; 0.2--0.5 typical for BLIP/CLIP)
SPRINT3_SCORE_THRESHOLD = 0.25

# Max frames to mine per prompt (cap to avoid huge sets)
SPRINT3_MAX_PER_PROMPT = 200
