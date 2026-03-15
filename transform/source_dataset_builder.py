"""Source Dataset builder for sprint 1. Run from project root: python transform/source_dataset_builder.py"""

import sys
import os
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import cv2
import pandas as pd
import numpy as np

OUTPUT_DIRECTORY = './data/binary_masks'
CAMVID_BASE_TRAIN_LABEL_PATH = './data/cam_vid_datasets/train_labels'
CAMVID_BASE_TRAIN_FEATURE_PATH = './data/cam_vid_datasets/train'
CAMVID_BASE_VAL_LABEL_PATH = './data/cam_vid_datasets/val_labels'
CAMVID_BASE_VAL_FEATURE_PATH = './data/cam_vid_datasets/val'
CAMVID_BASE_TEST_LABEL_PATH = './data/cam_vid_datasets/test_labels'
CAMVID_BASE_TEST_FEATURE_PATH = './data/cam_vid_datasets/test'
LABEL_CSV_PATH_CAM_VID = './data/cam_vid_datasets/class_dict.csv'

SOURCE_PATH_DICT = {
    'train': {'feature': CAMVID_BASE_TRAIN_FEATURE_PATH, 'label': CAMVID_BASE_TRAIN_LABEL_PATH},
    'val': {'feature': CAMVID_BASE_VAL_FEATURE_PATH, 'label': CAMVID_BASE_VAL_LABEL_PATH},
    'test': {'feature': CAMVID_BASE_TEST_FEATURE_PATH, 'label': CAMVID_BASE_TEST_LABEL_PATH},
}

TARGET_PATH_DICT = {
    'train': {'feature': './data/train/feature', 'label': './data/train/label'},
    'val': {'feature': './data/val/feature', 'label': './data/val/label'},
    'test': {'feature': './data/test/feature', 'label': './data/test/label'},
}


def rgb_to_binary_mask(mask_image, target_rgb_value):
    mask_image = cv2.cvtColor(mask_image, cv2.COLOR_BGR2RGB)
    is_road = np.all(mask_image == target_rgb_value, axis=-1)
    return is_road.astype(np.uint8)


def generate_binary_mask(split="train", limit=10):
    class_df = pd.read_csv(LABEL_CSV_PATH_CAM_VID)
    road_row = class_df[class_df['name'] == 'Road']
    r, g, b = int(road_row['r'].iloc[0]), int(road_row['g'].iloc[0]), int(road_row['b'].iloc[0])
    road_rgb_value = [r, g, b]
    frame_count = 0
    for image_path in os.listdir(SOURCE_PATH_DICT[split]['label']):
        if not os.path.exists(TARGET_PATH_DICT[split]['label']):
            os.makedirs(TARGET_PATH_DICT[split]['label'])
        if not os.path.exists(TARGET_PATH_DICT[split]['feature']):
            os.makedirs(TARGET_PATH_DICT[split]['feature'])
        feature_image_path = image_path.replace('_L.png', '.png')
        feature_image = cv2.imread(os.path.join(SOURCE_PATH_DICT[split]['feature'], feature_image_path))
        label_image = cv2.imread(os.path.join(SOURCE_PATH_DICT[split]['label'], image_path))
        if feature_image is None or label_image is None:
            print(f"Could not read image: {image_path} or {feature_image_path}")
            break
        binary_mask = rgb_to_binary_mask(label_image, road_rgb_value) * 255
        cv2.imwrite(os.path.join(TARGET_PATH_DICT[split]['label'], f"{split}_binary_mask_frame_{frame_count}.jpg"), binary_mask)
        cv2.imwrite(os.path.join(TARGET_PATH_DICT[split]['feature'], f"{split}_image_frame_{frame_count}.jpg"), feature_image)
        frame_count += 1


if __name__ == '__main__':
    for split in ['train', 'val', 'test']:
        generate_binary_mask(split)
        print(f"----------{split} data loading complete ------------")
