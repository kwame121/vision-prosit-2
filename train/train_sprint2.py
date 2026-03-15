"""
Sprint 2: Training script for detection (encoder + detection head).
Run from project root: python train/train_sprint2.py
"""
import os
import sys
import argparse
import numpy as np
import torch
from torch.optim import AdamW
from tqdm import tqdm

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
from config import sprint2_config as config
from unet import UNetEncoder
from detection_head import DetectionHead
from detection_losses import DetectionLoss
from load.dataset_detection import get_detection_loaders
from eval.eval_detection import run_evaluation
from visualize.visualise_detections import run_visualisation


class EncoderDetectionModel(torch.nn.Module):
    """Encoder (UNet) + detection head. Forward returns (obj, cls, box) for loss."""

    def __init__(self, load_seg_ckpt=None):
        super(EncoderDetectionModel, self).__init__()
        self.encoder = UNetEncoder()
        self.head = DetectionHead()
        if load_seg_ckpt and os.path.isfile(load_seg_ckpt):
            state = torch.load(load_seg_ckpt, map_location="cpu")
            # Sprint 1 checkpoint is full UNET (encoder.* + decoder.*); load with strict=False to fill encoder only
            self.load_state_dict(state, strict=False)
            print(f"Loaded encoder from {load_seg_ckpt}")

    def forward(self, x):
        feats = self.encoder(x)
        bottleneck = feats[0]
        return self.head(bottleneck)


def run_epoch(model, train_loader, optimizer, loss_fn, device, accumulation_steps):
    model.train()
    total_loss = 0.0
    n_batches = 0
    optimizer.zero_grad()
    for batch_idx, (images, targets) in enumerate(tqdm(train_loader, desc="Train", leave=False)):
        images = images.to(device)
        target_obj = targets["target_obj"].to(device)
        target_cls = targets["target_cls"].to(device)
        target_box = targets["target_box"].to(device)
        mask = targets["mask"].to(device)

        pred_obj, pred_cls, pred_box = model(images)
        loss, _ = loss_fn(
            pred_obj, pred_cls, pred_box,
            target_obj, target_cls, target_box, mask,
        )
        (loss / accumulation_steps).backward()
        if (batch_idx + 1) % accumulation_steps == 0 or (batch_idx + 1) == len(train_loader):
            optimizer.step()
            optimizer.zero_grad()
        total_loss += loss.item()
        n_batches += 1
    return total_loss / max(n_batches, 1)


def main():
    parser = argparse.ArgumentParser(description="Sprint 2: train detection (encoder + head).")
    parser.add_argument("--ckpt-seg", type=str, default=None, help="Sprint 1 checkpoint to load into encoder")
    parser.add_argument("--resume", type=str, default=None,
                        help="Resume from checkpoint (e.g. checkpoints_sprint2/sprint2_detection_latest.pth)")
    parser.add_argument("--start-epoch", type=int, default=0,
                        help="Start epoch when resuming from a legacy checkpoint that has no epoch saved (default 0)")
    parser.add_argument("--epochs", type=int, default=config.DETECTION_NUM_EPOCHS)
    parser.add_argument("--lr", type=float, default=config.DETECTION_LR)
    parser.add_argument("--batch-size", type=int, default=config.DETECTION_BATCH_SIZE)
    parser.add_argument("--accumulation", type=int, default=config.GRADIENT_ACCUMULATION_STEPS)
    parser.add_argument("--out-dir", type=str, default=config.SPRINT2_CHECKPOINT_DIR)
    parser.add_argument("--eval-every", type=int, default=2, help="Run eval and vis every N epochs")
    parser.add_argument("--vis-images", type=int, default=10, help="Max images to save per mid-training vis")
    parser.add_argument("--no-mid-eval", action="store_true", help="Disable mid-training eval and visualisation")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_loader, val_loader = get_detection_loaders(batch_size=args.batch_size)
    if train_loader is None:
        print("No detection data found. Add images + annotations to config paths.")
        return

    model = EncoderDetectionModel(load_seg_ckpt=args.ckpt_seg).to(device)
    optimizer = AdamW(model.parameters(), lr=args.lr)
    loss_fn = DetectionLoss(
        lambda_obj=config.LAMBDA_OBJ,
        lambda_cls=config.LAMBDA_CLS,
        lambda_loc=config.LAMBDA_LOC,
        num_classes=config.NUM_CLASSES,
    )

    start_epoch = 0
    if args.resume and os.path.isfile(args.resume):
        ckpt = torch.load(args.resume, map_location=device)
        if isinstance(ckpt, dict) and "model" in ckpt:
            model.load_state_dict(ckpt["model"], strict=True)
            start_epoch = ckpt.get("epoch", args.start_epoch)
            if "optimizer" in ckpt:
                try:
                    optimizer.load_state_dict(ckpt["optimizer"])
                except Exception:
                    pass
            print(f"Resumed from {args.resume} at epoch {start_epoch}")
        else:
            model.load_state_dict(ckpt, strict=True)
            start_epoch = args.start_epoch
            print(f"Resumed model from {args.resume} (legacy checkpoint), start_epoch={start_epoch}")
    elif args.resume:
        print(f"Resume path not found: {args.resume}. Starting from scratch.")
        args.resume = None

    os.makedirs(args.out_dir, exist_ok=True)
    ckpt_path = os.path.join(args.out_dir, "sprint2_detection_latest.pth")
    for epoch in range(start_epoch, args.epochs):
        train_loss = run_epoch(
            model, train_loader, optimizer, loss_fn, device, args.accumulation
        )
        print(f"Epoch {epoch + 1} train loss: {train_loss:.4f}")
        torch.save({
            "epoch": epoch + 1,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
        }, ckpt_path)

        if (epoch + 1) % args.eval_every == 0 and not args.no_mid_eval:
            eval_loader = val_loader if val_loader is not None else train_loader
            if eval_loader is not None:
                mAP, aps = run_evaluation(model, eval_loader, device)
                print(f"Epoch {epoch + 1} mAP@{config.MAP_IOU_THRESHOLD}: {mAP:.4f}")
                for c, name in enumerate(config.CLASS_NAMES):
                    print(f"  {name}: AP = {aps[c]:.4f}" if not np.isnan(aps[c]) else f"  {name}: no GT")
                vis_dir = os.path.join(args.out_dir, f"vis_epoch_{epoch + 1}")
                n_saved = run_visualisation(
                    model, eval_loader, device, vis_dir, max_images=args.vis_images
                )
                print(f"Saved {n_saved} vis images to {vis_dir}")


if __name__ == "__main__":
    main()
