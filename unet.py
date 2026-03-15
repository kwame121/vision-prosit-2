"""
Sprint 1: CNN-based binary road segmentation with domain shift robustness.

Produces pixel-level road vs non-road masks from dashboard frames. Supports:
- baseline: Train on clean (developed-road) data only; evaluate on clean val/test and Ghana.
- domain: Train on clean data with domain-inspired augmentations (shadows, dust, blur, etc.);
  evaluate on clean and Ghana to show robustness improvement.
- sprint1: Run baseline then domain training, print IoU comparison table, save segmentation
  samples for both; one-command submission workflow.
- eval_only: Load a checkpoint and evaluate on clean val/test and Ghana; save sample outputs.

Checkpoints: MODEL_CHECKPOINT_PATH (default ./checkpoints).
Segmentation samples: OUTPUTS_SEGMENTATION_PATH (default ./outputs/sprint1_segmentation).
"""
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import Dataset, DataLoader
import torchvision
from torchvision import transforms
from matplotlib import pyplot as plt 
import os
import cv2
import numpy as np
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2
from tqdm import tqdm, trange
import math
import random
import datetime
import argparse
import json

TRAIN_LABELS_PATH = "./data/train/label"
TRAIN_FEATURES_PATH = "./data/train/feature"

TEST_LABELS_PATH = './data/test/label'
TEST_FEATURES_PATH = './data/test/feature'

VAL_LABELS_PATH = './data/val/label'
VAL_FEATURES_PATH = './data/val/feature'

GHANA_FEATURES_PATH = "./data/ghana/feature"
GHANA_LABELS_PATH = "./data/ghana/label"

MODEL_CHECKPOINT_PATH = './checkpoints'
OUTPUTS_SEGMENTATION_PATH = "./outputs/sprint1_segmentation"


# Training hyperparameters
LEARNING_RATE = 1e-3
NUM_EPOCHS = 10


transforms_pipeline = A.Compose([
    A.Resize(height=512, width=512),
    A.Rotate(limit=35, p=1.0),
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.1),
    A.Normalize(
        mean=[0.0, 0.0, 0.0],
        std=[1.0, 1.0, 1.0],
        max_pixel_value=255.0,
    ),
    ToTensorV2(),
])

# Eval-only: resize + normalize, no augmentation (for val, test, Ghana)
transforms_eval = A.Compose([
    A.Resize(height=512, width=512),
    A.Normalize(
        mean=[0.0, 0.0, 0.0],
        std=[1.0, 1.0, 1.0],
        max_pixel_value=255.0,
    ),
    ToTensorV2(),
])

# Domain-inspired augmentations for Ghana-like conditions: shadows, dust/haze, motion blur, uneven lighting, noise
transforms_pipeline_domain = A.Compose([
    A.Resize(height=512, width=512),
    A.Rotate(limit=35, p=1.0),
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.1),
    A.RandomBrightnessContrast(brightness_limit=0.35, contrast_limit=0.4, p=0.7),
    A.RandomGamma(gamma_limit=(60, 140), p=0.5),
    A.GaussianBlur(blur_limit=(3, 7), p=0.4),
    A.GaussNoise(p=0.4),
    A.MotionBlur(blur_limit=7, p=0.3),
    A.RandomFog(p=0.3),
    A.Normalize(
        mean=[0.0, 0.0, 0.0],
        std=[1.0, 1.0, 1.0],
        max_pixel_value=255.0,
    ),
    ToTensorV2(),
])

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")


def _build_image_mask_pairs(image_path, mask_path):
    """Build list of (image_path, mask_path). Pairs by base name, or by source_dataset_builder naming."""
    image_dir = image_path
    mask_dir = mask_path
    pairs = []
    for name in sorted(os.listdir(image_dir)):
        if not name.lower().endswith(IMAGE_EXTENSIONS):
            continue
        base, ext_img = os.path.splitext(name)
        img_full = os.path.join(image_dir, name)
        mask_full = None
        # Same base name: label is base.png or base.jpg (e.g. Ghana: feature.jpg / label.png)
        for ext in (".png", ".jpg", ".jpeg"):
            candidate = os.path.join(mask_dir, base + ext)
            if os.path.isfile(candidate):
                mask_full = candidate
                break
        # source_dataset_builder: feature "{split}_image_frame_{N}.jpg", label "{split}_binary_mask_frame_{N}.jpg"
        if mask_full is None and "_image_frame_" in base:
            mask_base = base.replace("_image_frame_", "_binary_mask_frame_")
            for ext in (".jpg", ".jpeg", ".png"):
                candidate = os.path.join(mask_dir, mask_base + ext)
                if os.path.isfile(candidate):
                    mask_full = candidate
                    break
        if mask_full is not None:
            pairs.append((img_full, mask_full))
    return pairs


class BaseDataset(Dataset):
    """Image/mask dataset for road segmentation. Pairs files by base name (supports .jpg feature with .png label)."""

    def __init__(self, image_path, mask_path, transform=None):
        self.image_path = image_path
        self.mask_path = mask_path
        self.transform = transform
        self.pairs = _build_image_mask_pairs(image_path, mask_path)

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        img_full_path, mask_full_path = self.pairs[idx]

        image = np.array(Image.open(img_full_path).convert("RGB"))
        mask = np.array(Image.open(mask_full_path).convert("L"), dtype=np.float32)

        # Ensure mask is strictly 0.0 or 1.0
        mask = (mask > 127.5).astype(np.float32)

        if self.transform is not None:
            augmentations = self.transform(image=image, mask=mask)
            image = augmentations['image']
            mask = augmentations['mask']
            
            # Ensure mask has a channel dimension (1, H, W) for PyTorch
            if len(mask.shape) == 2:
                mask = mask.unsqueeze(0)

        return image, mask

def double_convolution(in_channels, out_channels):
    """Two 3x3 convs with BatchNorm and ReLU; padding=1 to preserve spatial size."""
    conv_op = nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True)
    )
    return conv_op

class DiceLoss(nn.Module):
    """Dice loss (1 - Dice coefficient) for binary segmentation; smooth avoids div-by-zero."""

    def __init__(self, smooth=1.0):
        super(DiceLoss, self).__init__()
        self.smooth = smooth

    def forward(self, predict, target):
        predict = predict.view(-1)
        target = target.view(-1)

        intersection = (predict * target).sum()
        dice = (2. * intersection + self.smooth) / (predict.sum() + target.sum() + self.smooth)
        return 1 - dice

class CombinedBCEDiceLoss(nn.Module):
    """Combination of BCEWithLogits and Dice loss for binary segmentation."""

    def __init__(self, alpha=0.5, beta=0.5):
        super(CombinedBCEDiceLoss, self).__init__()
        self.alpha = alpha
        self.beta = beta

        self.bce_loss_fn = nn.BCEWithLogitsLoss() 
        self.dice_loss_fn = DiceLoss()

    def forward(self, pred, target):
        bce_loss = self.bce_loss_fn(pred, target)
        #Applying sigmoid because U-NET model implementation does not have a sigmoid layer
        pred_sigmoid = torch.sigmoid(pred)
        dice_loss = self.dice_loss_fn(pred_sigmoid, target)

        total_loss = (self.alpha * bce_loss) + (self.beta * dice_loss)
        return total_loss


def binary_iou(pred_logits, target, smooth=1e-6, threshold=0.5):
    """Binary IoU: pred_logits and target (B,1,H,W) or (B,H,W); target in [0,1]. Returns scalar."""
    pred = (torch.sigmoid(pred_logits) > threshold).float()
    if pred.dim() == 4:
        pred = pred.view(-1)
        target = target.view(-1)
    else:
        pred = pred.reshape(-1)
        target = target.reshape(-1)
    intersection = (pred * target).sum()
    union = pred.sum() + target.sum() - intersection
    return (intersection + smooth) / (union + smooth)


def evaluate_dataset(model, dataloader, device, loss_fn):
    """Run model in eval mode; return mean loss and mean IoU."""
    model.eval()
    total_loss = 0.0
    total_iou = 0.0
    n_batches = 0
    with torch.no_grad():
        for X, Y in dataloader:
            x, y = X.to(device), Y.to(device)
            pred = model(x)
            loss = loss_fn(pred, y)
            iou = binary_iou(pred, y)
            total_loss += loss.item()
            total_iou += iou.item()
            n_batches += 1
    n_batches = max(n_batches, 1)
    return {"loss": total_loss / n_batches, "iou": total_iou / n_batches}


def save_sample_segmentations(model, dataloader, device, out_dir, tag, max_samples=4):
    """Save up to max_samples images: input, GT mask, pred mask (side-by-side or overlay)."""
    os.makedirs(out_dir, exist_ok=True)
    model.eval()
    saved = 0
    with torch.no_grad():
        for X, Y in dataloader:
            if saved >= max_samples:
                break
            x = X.to(device)
            pred = model(x)
            pred_bin = (torch.sigmoid(pred) > 0.5).float()
            for i in range(x.size(0)):
                if saved >= max_samples:
                    break
                img = x[i].cpu().numpy().transpose(1, 2, 0)
                img = (np.clip(img, 0, 1) * 255).astype(np.uint8)
                gt = Y[i].cpu().numpy()
                if gt.ndim == 3:
                    gt = gt.squeeze(0)
                gt = (np.clip(gt, 0, 1) * 255).astype(np.uint8)
                pr = pred_bin[i].cpu().numpy()
                if pr.ndim == 3:
                    pr = pr.squeeze(0)
                pr = (np.clip(pr, 0, 1) * 255).astype(np.uint8)
                fig, axes = plt.subplots(1, 3, figsize=(12, 4))
                axes[0].imshow(img)
                axes[0].set_title("Input")
                axes[0].axis("off")
                axes[1].imshow(gt, cmap="gray")
                axes[1].set_title("GT")
                axes[1].axis("off")
                axes[2].imshow(pr, cmap="gray")
                axes[2].set_title("Pred")
                axes[2].axis("off")
                plt.tight_layout()
                path = os.path.join(out_dir, f"{tag}_{saved}.png")
                plt.savefig(path, dpi=100, bbox_inches="tight")
                plt.close()
                saved += 1


class UNetEncoder(nn.Module):
    """
    U-Net encoder: down_conv 1--5 with 4 max-pools. Returns bottleneck (B, 1024, H/16, W/16) and
    skip features (down_4, down_3, down_2, down_1) for the segmentation decoder.
    Used by UNET and by Sprint 2 detection (encoder output fed to detection head).
    """

    def __init__(self):
        super(UNetEncoder, self).__init__()
        self.max_pool_2D = nn.MaxPool2d(kernel_size=2)
        self.down_convolution_1 = double_convolution(3, 64)
        self.down_convolution_2 = double_convolution(64, 128)
        self.down_convolution_3 = double_convolution(128, 256)
        self.down_convolution_4 = double_convolution(256, 512)
        self.down_convolution_5 = double_convolution(512, 1024)

    def forward(self, x):
        down_1 = self.down_convolution_1(x)
        down_1_pool = self.max_pool_2D(down_1)
        down_2 = self.down_convolution_2(down_1_pool)
        down_2_pool = self.max_pool_2D(down_2)
        down_3 = self.down_convolution_3(down_2_pool)
        down_3_pool = self.max_pool_2D(down_3)
        down_4 = self.down_convolution_4(down_3_pool)
        down_4_pool = self.max_pool_2D(down_4)
        down_5 = self.down_convolution_5(down_4_pool)
        return down_5, down_4, down_3, down_2, down_1


class UNetSegDecoder(nn.Module):
    """U-Net segmentation decoder: upsample + skip connections; outputs logits (no sigmoid)."""

    def __init__(self, num_classes):
        super(UNetSegDecoder, self).__init__()
        self.up_transpose_1 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
        self.up_convolution_1 = double_convolution(1024, 512)
        self.up_transpose_2 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.up_convolution_2 = double_convolution(512, 256)
        self.up_transpose_3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.up_convolution_3 = double_convolution(256, 128)
        self.up_transpose_4 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.up_convolution_4 = double_convolution(128, 64)
        self.out = nn.Conv2d(64, num_classes, kernel_size=1, stride=1)

    def forward(self, down_5, down_4, down_3, down_2, down_1):
        up_1 = self.up_transpose_1(down_5)
        x = self.up_convolution_1(torch.cat([down_4, up_1], 1))
        up_2 = self.up_transpose_2(x)
        x = self.up_convolution_2(torch.cat([down_3, up_2], 1))
        up_3 = self.up_transpose_3(x)
        x = self.up_convolution_3(torch.cat([down_2, up_3], 1))
        up_4 = self.up_transpose_4(x)
        x = self.up_convolution_4(torch.cat([down_1, up_4], 1))
        return self.out(x)


class UNET(nn.Module):
    """U-Net for binary semantic segmentation: encoder + decoder; outputs logits (no sigmoid)."""

    def __init__(self, num_classes):
        super(UNET, self).__init__()
        self.encoder = UNetEncoder()
        self.decoder = UNetSegDecoder(num_classes)

    def forward(self, x):
        feats = self.encoder(x)
        return self.decoder(*feats)

def run_train_batch(dataloader_train, dataloader_val, model, optimizer, loss_fn, device, accumulation_steps=4):
    """One epoch: train with gradient accumulation, then validate; return mean validation loss."""
    model.train()
    optimizer.zero_grad()

    for batch, (X, Y) in tqdm(enumerate(dataloader_train),desc="Training", leave=False):
        x, y = X.to(device), Y.to(device)

        pred = model(x)
        loss = loss_fn(pred, y) / accumulation_steps

        loss.backward()

        if (batch + 1) % accumulation_steps == 0 or (batch + 1) == len(dataloader_train):
            optimizer.step()
            optimizer.zero_grad()

        if batch % 100 == 0:
            print(f"Batch {batch}: | Loss: {(loss.item() * accumulation_steps):.4f}")

    
    val_loss = 0.0
    
    model.eval()

    for val_batch, (X,Y) in tqdm(enumerate(dataloader_val),desc="Validation",leave=False):
        x,y = X.to(device), Y.to(device)

        with torch.no_grad():
            pred = model(x)
            step_loss = loss_fn(pred, y)

            val_loss = step_loss.item() + val_loss
        
            if val_batch % 100 == 0:
                print(f"Validation Batch {val_batch} | Loss:{step_loss.item():.4f}")

    return val_loss / len(dataloader_val)




def _build_loaders(phase):
    """Build train/val/test/Ghana loaders. phase in ('baseline', 'domain', 'sprint1', 'eval_only')."""
    eval_tf = transforms_eval
    val_ds = BaseDataset(VAL_FEATURES_PATH, VAL_LABELS_PATH, transform=eval_tf)
    test_ds = BaseDataset(TEST_FEATURES_PATH, TEST_LABELS_PATH, transform=eval_tf)
    ghana_ds = None
    if os.path.isdir(GHANA_FEATURES_PATH) and os.path.isdir(GHANA_LABELS_PATH):
        ghana_ds = BaseDataset(GHANA_FEATURES_PATH, GHANA_LABELS_PATH, transform=eval_tf)

    train_tf = transforms_pipeline if phase == "baseline" else transforms_pipeline_domain
    train_ds = BaseDataset(TRAIN_FEATURES_PATH, TRAIN_LABELS_PATH, transform=train_tf)
    if phase != "eval_only" and len(train_ds) == 0:
        raise ValueError(
            f"Train dataset is empty. Ensure '{TRAIN_FEATURES_PATH}' and '{TRAIN_LABELS_PATH}' exist "
            "and contain paired image/mask files (same base name; e.g. img.jpg and img.png). "
            "Run source_dataset_builder.py to populate train/val/test from CamVid."
        )
    train_loader = DataLoader(train_ds, batch_size=2, num_workers=2, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=2, num_workers=2, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=2, num_workers=2, shuffle=False)
    ghana_loader = DataLoader(ghana_ds, batch_size=2, num_workers=2, shuffle=False) if ghana_ds and len(ghana_ds) > 0 else None
    return train_loader, val_loader, test_loader, ghana_loader


def _save_checkpoint_safe(state_dict, ckpt_dir, filename):
    """Save state_dict to ckpt_dir/filename via temp file; avoid partial/corrupt writes on failure."""
    ckpt_dir = os.path.abspath(ckpt_dir)
    os.makedirs(ckpt_dir, exist_ok=True)
    path = os.path.join(ckpt_dir, filename)
    tmp_path = path + ".tmp"
    try:
        torch.save(state_dict, tmp_path)
        if os.path.isfile(path):
            os.remove(path)
        os.rename(tmp_path, path)
    except Exception as e:
        if os.path.isfile(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise RuntimeError(
            f"Checkpoint save failed: {e}. Check disk space and write permissions for: {ckpt_dir}"
        ) from e


def _run_training_phase(phase, device, loss_fn, ckpt_dir, tag):
    """Train for NUM_EPOCHS, evaluate on val/test/Ghana, save best checkpoint and return metrics."""
    ckpt_dir = os.path.abspath(ckpt_dir)
    os.makedirs(ckpt_dir, exist_ok=True)
    train_loader, val_loader, test_loader, ghana_loader = _build_loaders(phase)
    model = UNET(num_classes=1).to(device)
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE)
    best_loss = math.inf
    for epoch in trange(NUM_EPOCHS, desc="Epochs"):
        val_loss = run_train_batch(
            dataloader_train=train_loader,
            dataloader_val=val_loader,
            model=model,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device=device,
            accumulation_steps=4,
        )
        if val_loss < best_loss:
            best_loss = val_loss
            try:
                _save_checkpoint_safe(model.state_dict(), ckpt_dir, f"unet-{tag}-best.pth")
            except RuntimeError as e:
                print(f"Warning: {e}. Training will continue but this checkpoint was not saved.")
    # Final eval
    val_metrics = evaluate_dataset(model, val_loader, device, loss_fn)
    test_metrics = evaluate_dataset(model, test_loader, device, loss_fn) if test_loader else {}
    ghana_metrics = evaluate_dataset(model, ghana_loader, device, loss_fn) if ghana_loader else {}
    return {"val": val_metrics, "test": test_metrics, "ghana": ghana_metrics}, model, val_loader, test_loader, ghana_loader


def _print_iou_table(results_baseline, results_domain):
    """Print IoU comparison table (Clean Val, Clean Test, Ghana) for Baseline vs Domain-augmented (Sprint 1 deliverable)."""
    print("\n" + "=" * 60)
    print("IoU-based performance comparison (Sprint 1)")
    print("=" * 60)
    print(f"{'Phase':<22} {'Clean Val IoU':<16} {'Clean Test IoU':<18} {'Ghana IoU':<12}")
    print("-" * 60)
    rows = [("Baseline", results_baseline), ("Domain-augmented", results_domain)]
    for name, res in rows:
        if not res:
            print(f"{name:<22} {'N/A':<16} {'N/A':<18} {'N/A':<12}")
            continue
        v = res.get("val", {})
        t = res.get("test", {})
        g = res.get("ghana", {})
        viou = f"{v.get('iou', 0):.4f}" if v else "N/A"
        tiou = f"{t.get('iou', 0):.4f}" if t else "N/A"
        giou = f"{g.get('iou', 0):.4f}" if g else "N/A"
        print(f"{name:<22} {viou:<16} {tiou:<18} {giou:<12}")
    print("=" * 60)


def _run_sprint1(device, loss_fn, ckpt_dir, save_results_path):
    """Run baseline then domain training, print IoU table, save samples for both. Produces full Sprint 1 deliverables."""
    baseline_metrics, model_b, val_loader, test_loader, ghana_loader = _run_training_phase(
        "baseline", device, loss_fn, ckpt_dir, "baseline"
    )
    print("\n--- Baseline complete. Starting domain-augmented training ---\n")
    domain_metrics, model_d, _, _, _ = _run_training_phase(
        "domain", device, loss_fn, ckpt_dir, "domain"
    )
    save_sample_segmentations(model_b, val_loader, device, OUTPUTS_SEGMENTATION_PATH, "baseline_clean", max_samples=4)
    if ghana_loader:
        save_sample_segmentations(model_b, ghana_loader, device, OUTPUTS_SEGMENTATION_PATH, "baseline_ghana", max_samples=4)
    save_sample_segmentations(model_d, val_loader, device, OUTPUTS_SEGMENTATION_PATH, "domain_clean", max_samples=4)
    if ghana_loader:
        save_sample_segmentations(model_d, ghana_loader, device, OUTPUTS_SEGMENTATION_PATH, "domain_ghana", max_samples=4)
    _print_iou_table(baseline_metrics, domain_metrics)
    if save_results_path:
        with open(save_results_path, "w") as f:
            json.dump({"baseline": baseline_metrics, "domain": domain_metrics}, f, indent=2)
    return baseline_metrics, domain_metrics


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description="UNet binary road segmentation (Sprint 1): baseline, domain-augmented, sprint1 (both), or eval-only."
    )
    parser.add_argument(
        "--phase",
        choices=["baseline", "domain", "sprint1", "eval_only"],
        default="baseline",
        help="baseline: train on clean data; domain: train with domain-inspired aug; "
             "sprint1: run both and print comparison; eval_only: load --ckpt and evaluate.",
    )
    parser.add_argument("--ckpt", type=str, default=None, help="Checkpoint path (required for eval_only).")
    parser.add_argument("--save_results", type=str, default=None, help="Path to save metrics JSON (optional).")
    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")
    loss_function = CombinedBCEDiceLoss(alpha=0.5, beta=0.5).to(device)
    os.makedirs(MODEL_CHECKPOINT_PATH, exist_ok=True)

    if args.phase == "eval_only":
        if not args.ckpt or not os.path.isfile(args.ckpt):
            print("eval_only requires --ckpt pointing to a .pth file. Exiting.")
            raise SystemExit(1)
        _, val_loader, test_loader, ghana_loader = _build_loaders("baseline")
        model = UNET(num_classes=1).to(device)
        model.load_state_dict(torch.load(args.ckpt, map_location=device))
        res = {}
        res["val"] = evaluate_dataset(model, val_loader, device, loss_function)
        res["test"] = evaluate_dataset(model, test_loader, device, loss_function) if test_loader else {}
        res["ghana"] = evaluate_dataset(model, ghana_loader, device, loss_function) if ghana_loader else {}
        print(f"Val  -> loss: {res['val']['loss']:.4f}, IoU: {res['val']['iou']:.4f}")
        if res.get("test"):
            print(f"Test -> loss: {res['test']['loss']:.4f}, IoU: {res['test']['iou']:.4f}")
        if res.get("ghana"):
            print(f"Ghana -> loss: {res['ghana']['loss']:.4f}, IoU: {res['ghana']['iou']:.4f}")
        save_sample_segmentations(model, val_loader, device, OUTPUTS_SEGMENTATION_PATH, "clean_val", max_samples=4)
        if ghana_loader:
            save_sample_segmentations(model, ghana_loader, device, OUTPUTS_SEGMENTATION_PATH, "ghana", max_samples=4)
        if args.save_results:
            with open(args.save_results, "w") as f:
                json.dump(res, f, indent=2)
        print("Eval-only complete.")
        raise SystemExit(0)

    if args.phase == "sprint1":
        _run_sprint1(device, loss_function, MODEL_CHECKPOINT_PATH, args.save_results)
        print("*********SPRINT1 COMPLETE****************")
        raise SystemExit(0)

    tag = "baseline" if args.phase == "baseline" else "domain"
    metrics, model, val_loader, test_loader, ghana_loader = _run_training_phase(
        args.phase, device, loss_function, MODEL_CHECKPOINT_PATH, tag
    )
    print(f"\n{tag.upper()} phase complete.")
    print(f"Val  -> loss: {metrics['val']['loss']:.4f}, IoU: {metrics['val']['iou']:.4f}")
    if metrics.get("test"):
        print(f"Test -> loss: {metrics['test']['loss']:.4f}, IoU: {metrics['test']['iou']:.4f}")
    if metrics.get("ghana"):
        print(f"Ghana -> loss: {metrics['ghana']['loss']:.4f}, IoU: {metrics['ghana']['iou']:.4f}")
    save_sample_segmentations(model, val_loader, device, OUTPUTS_SEGMENTATION_PATH, f"{tag}_clean", max_samples=4)
    if ghana_loader:
        save_sample_segmentations(model, ghana_loader, device, OUTPUTS_SEGMENTATION_PATH, f"{tag}_ghana", max_samples=4)
    if args.save_results:
        with open(args.save_results, "w") as f:
            json.dump(metrics, f, indent=2)
    _print_iou_table(metrics if tag == "baseline" else None, metrics if tag == "domain" else None)
    print("*********TRAINING COMPLETE****************")