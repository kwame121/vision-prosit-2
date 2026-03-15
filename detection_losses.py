"""
Sprint 2: Detection losses (objectness, classification, localization).

Implemented by hand; no torchvision detection APIs. Combined loss:
  L = lambda_obj * L_obj + lambda_cls * L_cls + lambda_loc * L_loc
See SPRINT2_LOSSES.md for equations.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def objectness_loss(pred_obj: torch.Tensor, target_obj: torch.Tensor, pos_weight_cap: float = 100.0):
    """
    BCE on objectness. pred_obj and target_obj (B, 1, H, W); target_obj in {0, 1}.
    Uses pos_weight to balance: grid has ~1000 cells but only a few positives per image,
    so without weighting the model collapses to predicting 0 everywhere.
    """
    target = target_obj.clamp(0, 1)
    n_pos = (target >= 0.5).sum().float().clamp(min=1e-6)
    n_neg = (target < 0.5).sum().float()
    pos_weight = (n_neg / n_pos).clamp(max=pos_weight_cap)
    pw = pred_obj.new_tensor([float(pos_weight)])
    return F.binary_cross_entropy_with_logits(
        pred_obj, target, reduction="mean", pos_weight=pw
    )


def classification_loss(
    pred_cls: torch.Tensor, target_cls: torch.Tensor, mask: torch.Tensor, num_classes: int
):
    """
    Cross-entropy for cells that have an object (mask=1). pred_cls (B, C, H, W),
    target_cls (B, H, W) long, mask (B, 1, H, W) or (B, H, W). Only cells with mask=1
    contribute; target_cls should be in [0, num_classes-1] where mask=1.
    """
    B, C, H, W = pred_cls.shape
    pred_flat = pred_cls.permute(0, 2, 3, 1).reshape(-1, C)  # (B*H*W, C)
    target_flat = target_cls.reshape(-1)  # (B*H*W,)
    if mask.dim() == 4:
        mask = mask.squeeze(1)
    mask_flat = mask.reshape(-1)
    pos = mask_flat > 0.5
    if pos.sum() == 0:
        return pred_cls.new_zeros(1)
    pred_pos = pred_flat[pos]
    target_pos = target_flat[pos].clamp(0, num_classes - 1)
    return F.cross_entropy(pred_pos, target_pos, reduction="mean")


def localization_loss(pred_box: torch.Tensor, target_box: torch.Tensor, mask: torch.Tensor):
    """
    Smooth L1 on box (cx, cy, w, h) only where mask=1. pred_box and target_box (B, 4, H, W).
    mask (B, 1, H, W) or (B, H, W).
    """
    if mask.dim() == 4:
        mask = mask.expand_as(pred_box)
    else:
        mask = mask.unsqueeze(1).expand_as(pred_box)
    diff = pred_box - target_box
    loss = F.smooth_l1_loss(pred_box, target_box, reduction="none")
    loss = (loss * mask).sum() / (mask.sum() + 1e-6)
    return loss


class DetectionLoss(nn.Module):
    """
    Combined detection loss: L = lambda_obj * L_obj + lambda_cls * L_cls + lambda_loc * L_loc.
    Targets are grid-shaped: target_obj (B,1,H,W), target_cls (B,H,W) long, target_box (B,4,H,W),
    mask (B,1,H,W) indicating which cells have a positive.
    """

    def __init__(self, lambda_obj=1.0, lambda_cls=1.0, lambda_loc=2.0, num_classes=8):
        super(DetectionLoss, self).__init__()
        self.lambda_obj = lambda_obj
        self.lambda_cls = lambda_cls
        self.lambda_loc = lambda_loc
        self.num_classes = num_classes

    def forward(
        self,
        pred_obj,
        pred_cls,
        pred_box,
        target_obj,
        target_cls,
        target_box,
        mask,
    ):
        L_obj = objectness_loss(pred_obj, target_obj)
        L_cls = classification_loss(pred_cls, target_cls, mask, self.num_classes)
        L_loc = localization_loss(pred_box, target_box, mask)
        return (
            self.lambda_obj * L_obj + self.lambda_cls * L_cls + self.lambda_loc * L_loc,
            {"obj": L_obj.item(), "cls": L_cls.item(), "loc": L_loc.item()},
        )
