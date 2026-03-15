"""
Sprint 2: Draw predicted and (optionally) GT boxes on images.
Run from project root: python visualize/visualise_detections.py

Imports config, model, NMS; runs inference, decodes grid to boxes, runs NMS,
draws on images and saves to config.OUTPUTS_DETECTION_PATH.
"""
import os
import sys
import argparse
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
from config import sprint2_config as config
from unet import UNetEncoder
from detection_head import DetectionHead
from load.dataset_detection import get_detection_loaders, DetectionDataset
from nms import nms_per_class

COLORS = [
    (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0),
    (255, 0, 255), (0, 255, 255), (128, 128, 0), (128, 0, 128),
]


class EncoderDetectionModel(torch.nn.Module):
    def __init__(self):
        super(EncoderDetectionModel, self).__init__()
        self.encoder = UNetEncoder()
        self.head = DetectionHead()

    def forward(self, x):
        feats = self.encoder(x)
        return self.head(feats[0])


def draw_boxes(image: np.ndarray, boxes: np.ndarray, class_ids: np.ndarray, scores: np.ndarray, labels: list):
    try:
        import cv2
    except ImportError:
        from PIL import ImageDraw
        pil_img = Image.fromarray(image)
        draw = ImageDraw.Draw(pil_img)
        for k, (x1, y1, x2, y2) in enumerate(boxes):
            cid = int(class_ids[k]) if k < len(class_ids) else 0
            name = labels[cid] if cid < len(labels) else str(cid)
            sc = scores[k] if k < len(scores) else 0
            color = COLORS[cid % len(COLORS)]
            draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
            draw.text((x1, max(0, y1 - 12)), f"{name} {sc:.2f}", fill=color)
        return np.array(pil_img)
    img = image.copy()
    for k, (x1, y1, x2, y2) in enumerate(boxes):
        cid = int(class_ids[k]) if k < len(class_ids) else 0
        name = labels[cid] if cid < len(labels) else str(cid)
        sc = scores[k] if k < len(scores) else 0
        color = tuple(int(c) for c in COLORS[cid % len(COLORS)])
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
        cv2.putText(img, f"{name} {sc:.2f}", (int(x1), max(0, int(y1) - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    return img


def run_visualisation(model, data_loader, device, out_dir, max_images=20, score_thresh=None):
    """
    Run detection inference and draw predicted boxes on images; save PNGs to out_dir.
    Returns number of images saved. If data_loader is None, returns 0.
    """
    if data_loader is None:
        return 0
    thresh = score_thresh if score_thresh is not None else config.NMS_SCORE_THRESHOLD
    os.makedirs(out_dir, exist_ok=True)
    model.eval()
    saved = 0
    with torch.no_grad():
        for batch_idx, (images, targets) in enumerate(tqdm(data_loader, desc="Visualise", leave=False)):
            if saved >= max_images:
                break
            images = images.to(device)
            pred_obj, pred_cls, pred_box = model(images)
            decoded = DetectionHead.decode_to_boxes(
                pred_obj, pred_cls, pred_box,
                score_thresh=thresh,
                topk=100,
                min_boxes=5,
            )
            for b, (boxes, scores, cls_ids) in enumerate(decoded):
                if saved >= max_images:
                    break
                boxes = np.asarray(boxes)
                scores = np.asarray(scores)
                cls_ids = np.asarray(cls_ids)
                if len(boxes) > 0:
                    keep = nms_per_class(
                        boxes, scores, cls_ids,
                        iou_threshold=config.NMS_IOU_THRESHOLD,
                    )
                    boxes = boxes[keep]
                    scores = scores[keep]
                    cls_ids = cls_ids[keep]
                img = images[b].cpu().numpy().transpose(1, 2, 0)
                img = (np.clip(img, 0, 1) * 255).astype(np.uint8)
                img = draw_boxes(img, boxes, cls_ids, scores, config.CLASS_NAMES)
                out_path = os.path.join(out_dir, f"det_{saved}.png")
                Image.fromarray(img).save(out_path)
                saved += 1
    return saved


def main():
    parser = argparse.ArgumentParser(description="Sprint 2: visualise detection predictions.")
    parser.add_argument("--ckpt", type=str, required=True, help="Path to sprint2 detection checkpoint")
    parser.add_argument("--out-dir", type=str, default=config.OUTPUTS_DETECTION_PATH)
    parser.add_argument("--max-images", type=int, default=20)
    parser.add_argument("--score-thresh", type=float, default=config.NMS_SCORE_THRESHOLD,
                        help="Min score to show (default 0.05; raise for trained models)")
    parser.add_argument("--image-dir", type=str, default=None, help="Override: image dir (use with --annotations-dir for comparative analysis)")
    parser.add_argument("--annotations-dir", type=str, default=None, help="Override: annotations dir (use with --image-dir)")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.image_dir and args.annotations_dir:
        if not os.path.isdir(args.image_dir) or not os.path.isdir(args.annotations_dir):
            print("--image-dir and --annotations-dir must be existing directories.")
            return
        dataset = DetectionDataset(args.image_dir, args.annotations_dir)
        loader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    else:
        train_loader, val_loader = get_detection_loaders(batch_size=1)
        loader = val_loader if val_loader is not None else train_loader
    if loader is None:
        print("No data. Add images + annotations to config paths or use --image-dir and --annotations-dir.")
        return

    model = EncoderDetectionModel().to(device)
    state = torch.load(args.ckpt, map_location=device)
    if isinstance(state, dict) and "model" in state:
        state = state["model"]
    model.load_state_dict(state, strict=True)

    n_saved = run_visualisation(
        model, loader, device, args.out_dir,
        max_images=args.max_images, score_thresh=args.score_thresh,
    )
    print(f"Saved {n_saved} images to {args.out_dir}")


if __name__ == "__main__":
    main()
