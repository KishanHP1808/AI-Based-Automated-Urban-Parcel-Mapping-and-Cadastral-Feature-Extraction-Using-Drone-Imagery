"""Train a PyTorch U-Net (ResNet34, FP16) segmentation model on 3,000 drone patches.

Auto-tunes batch size for GPU VRAM (e.g., 32 on Colab T4 15GB, 8 on 4GB laptop GPUs).
Requires optional training packages: `pip install segmentation-models-pytorch albumentations`

Usage:
    python scripts/train_unet_3k.py --data-dir ./data/dataset_3k --out-dir ./data/models --epochs 15
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core_pipeline.classification import LAND_CLASSES

NUM_CLASSES = len(LAND_CLASSES)


class DroneSegDataset(Dataset):
    """512x512 RGB + uint8 class mask dataset mapped to LAND_CLASSES."""

    def __init__(self, data_root: Path, split: str, transform=None):
        self.img_paths = sorted((data_root / split / "images").glob("*.jpg"))
        self.msk_dir = data_root / split / "masks"
        self.transform = transform

    def __len__(self) -> int:
        return len(self.img_paths)

    def __getitem__(self, idx: int):
        ip = self.img_paths[idx]
        mp = self.msk_dir / f"{ip.stem}.png"
        img = cv2.cvtColor(cv2.imread(str(ip)), cv2.COLOR_BGR2RGB)
        msk = cv2.imread(str(mp), cv2.IMREAD_UNCHANGED).astype(np.int64)
        if self.transform is not None:
            aug = self.transform(image=img, mask=msk)
            img, msk = aug["image"], aug["mask"]
        img_t = torch.from_numpy(img.transpose(2, 0, 1)).float() / 255.0
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        img_t = (img_t - mean) / std
        return img_t, torch.from_numpy(np.ascontiguousarray(msk)).long()


def _auto_batch_size() -> int:
    if not torch.cuda.is_available():
        return 4
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    if vram_gb >= 12.0:
        return 32
    if vram_gb >= 7.0:
        return 16
    return 8


def evaluate_model(model: nn.Module, loader: DataLoader, criterion, device: torch.device) -> dict:
    """Compute pixel accuracy, per-class IoU/F1, and mean IoU over real classes (0..6)."""
    model.eval()
    tp = np.zeros(7, dtype=np.int64)
    fp = np.zeros(7, dtype=np.int64)
    fn = np.zeros(7, dtype=np.int64)
    correct = 0
    total = 0
    total_loss = 0.0
    n_batches = 0
    use_amp = device.type == "cuda"

    with torch.inference_mode():
        for imgs, msks in loader:
            imgs = imgs.to(device, non_blocking=True)
            msks = msks.to(device, non_blocking=True)
            if use_amp:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    logits = model(imgs)
                    loss = criterion(logits, msks)
            else:
                logits = model(imgs)
                loss = criterion(logits, msks)
            total_loss += float(loss.item())
            n_batches += 1

            preds = torch.argmax(logits, dim=1).cpu().numpy()
            gts = msks.cpu().numpy()
            valid = gts < 7
            p_v = preds[valid]
            g_v = gts[valid]
            correct += int(np.sum(p_v == g_v))
            total += int(g_v.size)
            for c in range(7):
                tp[c] += int(np.sum((p_v == c) & (g_v == c)))
                fp[c] += int(np.sum((p_v == c) & (g_v != c)))
                fn[c] += int(np.sum((p_v != c) & (g_v == c)))

    iou = tp / np.maximum(tp + fp + fn, 1)
    f1 = (2 * tp) / np.maximum(2 * tp + fp + fn, 1)
    return {
        "loss": round(total_loss / max(n_batches, 1), 4),
        "pixel_acc": round(float(correct / max(total, 1)), 4),
        "miou": round(float(np.mean(iou)), 4),
        "macro_f1": round(float(np.mean(f1)), 4),
        "per_class": {
            LAND_CLASSES[c]: {"iou": round(float(iou[c]), 4), "f1": round(float(f1[c]), 4)}
            for c in range(7)
        },
    }


def train_unet(
    data_root: Path,
    out_dir: Path,
    epochs: int = 15,
    batch_size: int = 0,
    seed: int = 42,
) -> dict:
    """Train U-Net (ResNet34) with FP16 AMP and evaluate on the held-out test split."""
    cv2.setNumThreads(0)
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True

    out_dir.mkdir(parents=True, exist_ok=True)
    bs = batch_size if batch_size > 0 else _auto_batch_size()

    train_tf = A.Compose(
        [
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.03, p=0.5),
        ]
    )

    train_ds = DroneSegDataset(data_root, "train", transform=train_tf)
    val_ds = DroneSegDataset(data_root, "val", transform=None)
    test_ds = DroneSegDataset(data_root, "test", transform=None)

    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=2, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False, num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=bs, shuffle=False, num_workers=2, pin_memory=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    model = smp.Unet(encoder_name="resnet34", encoder_weights="imagenet", in_channels=3, classes=NUM_CLASSES).to(device)

    ce_loss = nn.CrossEntropyLoss(ignore_index=7)
    dice_loss = smp.losses.DiceLoss(mode="multiclass", ignore_index=7)

    def criterion(logits, targets):
        return 0.5 * ce_loss(logits, targets) + 0.5 * dice_loss(logits, targets)

    optimizer = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=8e-4, epochs=epochs, steps_per_epoch=max(len(train_loader), 1), pct_start=0.15
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_miou = -1.0
    best_path = out_dir / "cadastral_seg_unet_resnet34_3k.pth"
    history = []
    t_start = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        ep_loss = 0.0
        t_ep = time.time()
        for imgs, msks in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            msks = msks.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            if use_amp:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    logits = model(imgs)
                    loss = criterion(logits, msks)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                logits = model(imgs)
                loss = criterion(logits, msks)
                loss.backward()
                optimizer.step()
            scheduler.step()
            ep_loss += float(loss.item())

        val_res = evaluate_model(model, val_loader, criterion, device)
        train_loss = round(ep_loss / max(len(train_loader), 1), 4)
        rec = {"epoch": epoch, "train_loss": train_loss, **val_res, "sec": round(time.time() - t_ep, 1)}
        history.append(rec)
        if val_res["miou"] > best_miou:
            best_miou = val_res["miou"]
            torch.save(
                {
                    "arch": "unet_resnet34",
                    "classes": LAND_CLASSES,
                    "num_classes": NUM_CLASSES,
                    "epoch": epoch,
                    "val_miou": best_miou,
                    "state_dict": model.state_dict(),
                },
                best_path,
            )
        print(
            f"Epoch {epoch:02d}/{epochs} | train_loss={train_loss:.4f} | val_acc={val_res['pixel_acc']:.4f} | "
            f"val_mIoU={val_res['miou']:.4f} | best={best_miou:.4f} ({rec['sec']}s)",
            flush=True,
        )

    ckpt = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    test_res = evaluate_model(model, test_loader, criterion, device)

    summary = {
        "model": "U-Net (ResNet34, 3K Drone)",
        "batch_size": bs,
        "dataset_images": {"train": len(train_ds), "val": len(val_ds), "test": len(test_ds)},
        "epochs": epochs,
        "best_epoch": int(ckpt["epoch"]),
        "best_val_miou": float(ckpt["val_miou"]),
        "test_metrics": test_res,
        "total_train_sec": round(time.time() - t_start, 1),
        "history": history,
    }
    (out_dir / "seg_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Train U-Net (ResNet34) on 3,000 prepared drone patches.")
    parser.add_argument("--data-dir", default="./data/dataset_3k")
    parser.add_argument("--out-dir", default="./data/models")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=0, help="0 = auto-detect from GPU VRAM")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    summary = train_unet(
        data_root=Path(args.data_dir),
        out_dir=Path(args.out_dir),
        epochs=args.epochs,
        batch_size=args.batch_size,
        seed=args.seed,
    )
    print(json.dumps(summary["test_metrics"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
