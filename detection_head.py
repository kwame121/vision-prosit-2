"""
Sprint 2: Custom detection head (grid-based, YOLO-style).

Takes encoder feature map (B, 1024, H, W) and outputs per-cell objectness,
8 class logits, and 4 box coordinates (cx, cy, w, h normalized 0-1).
No torchvision detection APIs; implemented from scratch.
"""
import numpy as np
import torch
import torch.nn as nn

from config import sprint2_config as config


class DetectionHead(nn.Module):
    """
    One prediction per spatial location: objectness (1), class logits (NUM_CLASSES), box (4).
    Box format: (cx, cy, w, h) normalized in [0, 1] relative to image (sigmoid on output).
    """

    def __init__(self, in_channels=None, num_classes=None):
        super(DetectionHead, self).__init__()
        self.in_channels = in_channels or config.ENCODER_OUT_CHANNELS
        self.num_classes = num_classes or config.NUM_CLASSES
        self.out_channels = 1 + self.num_classes + 4  # objectness + classes + (cx, cy, w, h)
        self.conv = nn.Conv2d(self.in_channels, self.out_channels, kernel_size=1)

    def forward(self, x):
        """
        Args:
            x: (B, in_channels, H, W) from encoder bottleneck.

        Returns:
            objectness: (B, 1, H, W) logits
            class_logits: (B, num_classes, H, W) logits
            box: (B, 4, H, W) in [0,1] (cx, cy, w, h) after sigmoid
        """
        B, _, H, W = x.shape
        out = self.conv(x)  # (B, 1+num_classes+4, H, W)
        objectness = out[:, 0:1]  # (B, 1, H, W)
        class_logits = out[:, 1 : 1 + self.num_classes]  # (B, num_classes, H, W)
        box = torch.sigmoid(out[:, 1 + self.num_classes :])  # (B, 4, H, W) in (0,1)
        return objectness, class_logits, box

    @staticmethod
    def decode_to_boxes(objectness, class_logits, box, score_thresh=0.05, topk=100, min_boxes=0):
        """
        Decode grid output to list of boxes (xyxy pixel), scores, class_ids per image.
        objectness (B,1,H,W), class_logits (B,C,H,W), box (B,4,H,W).
        If no cell passes score_thresh, returns top min_boxes by score when min_boxes > 0 (for vis).
        Returns list of (boxes np (N,4), scores np (N,), class_ids np (N,)) per batch item.
        """
        import torch.nn.functional as F
        B, _, H, W = objectness.shape
        obj = torch.sigmoid(objectness).squeeze(1)  # (B,H,W)
        probs = F.softmax(class_logits, dim=1)  # (B,C,H,W)
        max_cls = probs.max(dim=1)  # values (B,H,W), indices (B,H,W)
        scores = obj * max_cls.values
        box_flat = box.permute(0, 2, 3, 1)  # (B,H,W,4)
        results = []
        for b in range(B):
            sc = scores[b].cpu().numpy()
            cls_ids = max_cls.indices[b].cpu().numpy()
            bx = box_flat[b].cpu().numpy()  # (H,W,4) in 0-1
            idx = sc.ravel().argsort()[::-1][:topk]
            keep = sc.ravel()[idx] >= score_thresh
            idx = idx[keep]
            if len(idx) == 0 and min_boxes > 0:
                idx = sc.ravel().argsort()[::-1][:min_boxes]
            if len(idx) == 0:
                results.append((np.zeros((0, 4)), np.zeros(0), np.zeros(0, dtype=np.int64)))
                continue
            i = idx // W
            j = idx % W
            cx_n = bx[i, j, 0]
            cy_n = bx[i, j, 1]
            w_n = bx[i, j, 2]
            h_n = bx[i, j, 3]
            # Convert to xyxy in pixel coords (input size from config)
            cx_px = cx_n * config.DETECTION_INPUT_WIDTH
            cy_px = cy_n * config.DETECTION_INPUT_HEIGHT
            w_px = w_n * config.DETECTION_INPUT_WIDTH
            h_px = h_n * config.DETECTION_INPUT_HEIGHT
            x1 = cx_px - w_px / 2
            y1 = cy_px - h_px / 2
            x2 = cx_px + w_px / 2
            y2 = cy_px + h_px / 2
            boxes_xyxy = np.stack([x1, y1, x2, y2], axis=1)
            sc_list = sc.ravel()[idx]
            cls_list = cls_ids.ravel()[idx]
            results.append((boxes_xyxy, sc_list, cls_list))
        return results
