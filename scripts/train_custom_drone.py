"""Train custom building detector & 26-feature Random Forest on user drone images + annotations.

Supports Pascal VOC (.xml) and pixel-box (.txt: xmin ymin xmax ymax class_id) annotations.
Saves:
  - data/models/drone_building_detector.pth (Faster R-CNN ResNet50-FPN-v2)
  - data/models/rf_drone_custom_v1.joblib (26-D SegmentClassifier Random Forest)
  - data/models/custom_drone_training_metrics.json

Usage:
    python scripts/train_custom_drone.py --img-dir ../img --ann-dir ../annotation --out-dir ./data/models
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from skimage.feature import local_binary_pattern
from torch.utils.data import DataLoader, Dataset
import torchvision
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core_pipeline.classification import FEATURE_NAMES, LAND_CLASSES, extract_segment_features, train_random_forest_classifier


def _normalize_stem(stem: str) -> str:
    return stem.strip().rstrip("][")


def _parse_annotation_boxes(ann_path: Path, width: int, height: int) -> List[List[float]]:
    """Parse XML or pixel-coord TXT bounding boxes into clipped [xmin, ymin, xmax, ymax] lists."""
    boxes: List[List[float]] = []
    suffix = ann_path.suffix.lower()

    if suffix == ".xml":
        root = ET.parse(ann_path).getroot()
        for obj in root.findall("object"):
            label = (obj.findtext("name") or "").strip().lower()
            if label not in {"building", "ww", "roof", "house", "structure"}:
                continue
            bnd = obj.find("bndbox")
            if bnd is None:
                continue
            try:
                x0 = float(bnd.findtext("xmin") or 0)
                y0 = float(bnd.findtext("ymin") or 0)
                x1 = float(bnd.findtext("xmax") or 0)
                y1 = float(bnd.findtext("ymax") or 0)
            except ValueError:
                continue
            x0, x1 = max(0.0, min(x0, float(width))), max(0.0, min(x1, float(width)))
            y0, y1 = max(0.0, min(y0, float(height))), max(0.0, min(y1, float(height)))
            if (x1 - x0) >= 6.0 and (y1 - y0) >= 6.0:
                boxes.append([x0, y0, x1, y1])
    elif suffix == ".txt":
        for line in ann_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.strip().split()
            if len(parts) < 4:
                continue
            try:
                vals = [float(parts[0]), float(parts[1]), float(parts[2]), float(parts[3])]
            except ValueError:
                continue
            # Support normalized YOLO cx cy w h if all coords <= 1.0, else pixel xmin ymin xmax ymax
            if max(vals) <= 1.05:
                cx, cy, bw, bh = vals
                x0 = (cx - bw / 2.0) * width
                y0 = (cy - bh / 2.0) * height
                x1 = (cx + bw / 2.0) * width
                y1 = (cy + bh / 2.0) * height
            else:
                x0, y0, x1, y1 = vals
            x0, x1 = max(0.0, min(x0, float(width))), max(0.0, min(x1, float(width)))
            y0, y1 = max(0.0, min(y0, float(height))), max(0.0, min(y1, float(height)))
            if (x1 - x0) >= 6.0 and (y1 - y0) >= 6.0:
                boxes.append([x0, y0, x1, y1])

    return boxes


def load_matched_samples(img_dir: Path, ann_dir: Path) -> List[Dict[str, Any]]:
    """Pair drone images with XML/TXT building annotations."""
    img_exts = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
    ann_by_stem: Dict[str, Path] = {}
    ann_by_norm: Dict[str, Path] = {}

    for ap in sorted(ann_dir.iterdir()):
        if ap.is_file() and ap.suffix.lower() in {".xml", ".txt"}:
            ann_by_stem[ap.stem] = ap
            ann_by_norm[_normalize_stem(ap.stem)] = ap

    samples: List[Dict[str, Any]] = []
    for ip in sorted(img_dir.iterdir()):
        if not ip.is_file() or ip.suffix.lower() not in img_exts:
            continue
        ap = ann_by_stem.get(ip.stem) or ann_by_norm.get(_normalize_stem(ip.stem))
        if ap is None:
            continue
        with Image.open(ip) as im:
            im = ImageOps.exif_transpose(im)
            w, h = im.size
        boxes = _parse_annotation_boxes(ap, w, h)
        if not boxes:
            continue
        samples.append(
            {
                "image_path": ip,
                "ann_path": ap,
                "width": w,
                "height": h,
                "boxes": boxes,
            }
        )
    return samples


class DroneBoxDataset(Dataset):
    """PyTorch Dataset yielding RGB tensors and Faster R-CNN bounding-box targets."""

    def __init__(self, samples: List[Dict[str, Any]], augment: bool = False):
        self.samples = samples
        self.augment = augment

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        item = self.samples[idx]
        with Image.open(item["image_path"]) as im:
            rgb = np.array(ImageOps.exif_transpose(im).convert("RGB"))
        h, w = rgb.shape[:2]
        boxes = np.array(item["boxes"], dtype=np.float32).copy()

        if self.augment:
            if random.random() < 0.5:
                rgb = np.ascontiguousarray(rgb[:, ::-1, :])
                old_x0 = boxes[:, 0].copy()
                old_x1 = boxes[:, 2].copy()
                boxes[:, 0] = float(w) - old_x1
                boxes[:, 2] = float(w) - old_x0
            if random.random() < 0.4:
                alpha = random.uniform(0.85, 1.15)
                beta = random.uniform(-12.0, 12.0)
                rgb = np.clip(rgb.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        img_t = torch.from_numpy(rgb.transpose(2, 0, 1)).float() / 255.0
        target = {
            "boxes": torch.from_numpy(boxes).float(),
            "labels": torch.ones((len(boxes),), dtype=torch.int64),
        }
        return img_t, target


def _collate_fn(batch):
    return tuple(zip(*batch))


def _box_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)
    ax0, ay0, ax1, ay1 = boxes_a[:, 0:1], boxes_a[:, 1:2], boxes_a[:, 2:3], boxes_a[:, 3:4]
    bx0, by0, bx1, by1 = boxes_b[:, 0][None, :], boxes_b[:, 1][None, :], boxes_b[:, 2][None, :], boxes_b[:, 3][None, :]
    ix0 = np.maximum(ax0, bx0)
    iy0 = np.maximum(ay0, by0)
    ix1 = np.minimum(ax1, bx1)
    iy1 = np.minimum(ay1, by1)
    inter = np.maximum(0.0, ix1 - ix0) * np.maximum(0.0, iy1 - iy0)
    area_a = np.maximum(0.0, ax1 - ax0) * np.maximum(0.0, ay1 - ay0)
    area_b = np.maximum(0.0, bx1 - bx0) * np.maximum(0.0, by1 - by0)
    return inter / np.maximum(area_a + area_b - inter, 1e-6)


@torch.inference_mode()
def evaluate_detector(
    model: torch.nn.Module,
    samples: List[Dict[str, Any]],
    device: torch.device,
    score_thresh: float = 0.45,
    iou_thresh: float = 0.50,
) -> Dict[str, Any]:
    """Compute greedy IoU>=0.5 Precision, Recall, F1, mean matched IoU, and latency."""
    model.eval()
    tp = 0
    fp = 0
    fn = 0
    matched_ious: List[float] = []
    latencies_ms: List[float] = []

    ds = DroneBoxDataset(samples, augment=False)
    for idx in range(len(ds)):
        img_t, target = ds[idx]
        gt_boxes = target["boxes"].numpy()
        t0 = time.perf_counter()
        pred = model([img_t.to(device)])[0]
        if device.type == "cuda":
            torch.cuda.synchronize()
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        scores = pred["scores"].detach().cpu().numpy()
        keep = scores >= score_thresh
        pred_boxes = pred["boxes"].detach().cpu().numpy()[keep]
        pred_scores = scores[keep]
        if len(pred_scores) > 0:
            order = np.argsort(-pred_scores)
            pred_boxes = pred_boxes[order]

        iou_mat = _box_iou_matrix(pred_boxes, gt_boxes)
        used_gt = set()
        img_tp = 0
        for pi in range(len(pred_boxes)):
            best_g = -1
            best_iou = iou_thresh
            for gi in range(len(gt_boxes)):
                if gi in used_gt:
                    continue
                if iou_mat[pi, gi] >= best_iou:
                    best_iou = float(iou_mat[pi, gi])
                    best_g = gi
            if best_g >= 0:
                used_gt.add(best_g)
                img_tp += 1
                matched_ious.append(best_iou)

        tp += img_tp
        fp += max(0, len(pred_boxes) - img_tp)
        fn += max(0, len(gt_boxes) - img_tp)

    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = (2.0 * prec * rec) / max(prec + rec, 1e-6)
    return {
        "images": len(samples),
        "gt_boxes": tp + fn,
        "pred_boxes": tp + fp,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "mean_iou": round(float(np.mean(matched_ious)) if matched_ious else 0.0, 4),
        "mean_latency_ms": round(float(np.mean(latencies_ms)) if latencies_ms else 0.0, 1),
    }


def train_building_detector(
    train_samples: List[Dict[str, Any]],
    val_samples: List[Dict[str, Any]],
    all_samples: List[Dict[str, Any]],
    out_dir: Path,
    epochs: int = 16,
    batch_size: int = 4,
    seed: int = 42,
) -> Dict[str, Any]:
    """Fine-tune Faster R-CNN ResNet50-FPN-v2 on the matched drone building boxes."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    model = fasterrcnn_resnet50_fpn_v2(weights="DEFAULT", box_detections_per_img=150)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes=2)
    model.to(device)

    train_loader = DataLoader(
        DroneBoxDataset(train_samples, augment=True),
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
        collate_fn=_collate_fn,
    )

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1.5e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_f1 = -1.0
    ckpt_path = out_dir / "drone_building_detector.pth"
    history: List[Dict[str, Any]] = []
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        ep_loss = 0.0
        steps = 0
        t_ep = time.time()
        for images, targets in train_loader:
            imgs_dev = [img.to(device) for img in images]
            tgts_dev = [{k: v.to(device) for k, v in t.items()} for t in targets]
            optimizer.zero_grad(set_to_none=True)
            if use_amp:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    loss_dict = model(imgs_dev, tgts_dev)
                    loss = sum(loss_dict.values())
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss_dict = model(imgs_dev, tgts_dev)
                loss = sum(loss_dict.values())
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
            ep_loss += float(loss.item())
            steps += 1
        scheduler.step()

        avg_loss = round(ep_loss / max(steps, 1), 4)
        val_metrics = evaluate_detector(model, val_samples, device)
        rec = {
            "epoch": epoch,
            "train_loss": avg_loss,
            "val_precision": val_metrics["precision"],
            "val_recall": val_metrics["recall"],
            "val_f1": val_metrics["f1"],
            "val_mean_iou": val_metrics["mean_iou"],
            "sec": round(time.time() - t_ep, 1),
        }
        history.append(rec)
        print(
            f"Epoch {epoch:02d}/{epochs} | loss={avg_loss:.4f} | val_P={val_metrics['precision']:.4f} "
            f"| val_R={val_metrics['recall']:.4f} | val_F1={val_metrics['f1']:.4f} "
            f"| mIoU={val_metrics['mean_iou']:.4f} ({rec['sec']}s)",
            flush=True,
        )
        if val_metrics["f1"] > best_f1:
            best_f1 = val_metrics["f1"]
            torch.save(
                {
                    "arch": "fasterrcnn_resnet50_fpn_v2",
                    "num_classes": 2,
                    "classes": ["background", "building"],
                    "epoch": epoch,
                    "val_metrics": val_metrics,
                    "state_dict": model.state_dict(),
                },
                ckpt_path,
            )

    best_ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["state_dict"])
    full_eval = evaluate_detector(model, all_samples, device)

    return {
        "checkpoint_path": str(ckpt_path),
        "arch": "fasterrcnn_resnet50_fpn_v2",
        "device": str(device),
        "epochs": epochs,
        "best_epoch": int(best_ckpt["epoch"]),
        "best_val_metrics": best_ckpt["val_metrics"],
        "full_dataset_metrics": full_eval,
        "total_train_sec": round(time.time() - t0, 1),
        "history": history,
    }


def train_custom_random_forest(
    samples: List[Dict[str, Any]],
    out_dir: Path,
    seed: int = 42,
) -> Dict[str, Any]:
    """Train the 26-feature Random Forest SegmentClassifier on building boxes & background patches."""
    rng = np.random.default_rng(seed)
    X_rows: List[np.ndarray] = []
    y_rows: List[str] = []

    for item in samples:
        with Image.open(item["image_path"]) as im:
            rgb = np.array(ImageOps.exif_transpose(im).convert("RGB"))
        h, w = rgb.shape[:2]
        gray_full = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        precomputed = {
            "rgb_f": rgb.astype(np.float32) * (1.0 / 255.0),
            "hsv": cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV),
            "gray": gray_full,
            "lbp": local_binary_pattern(gray_full, P=8, R=1, method="uniform").astype(np.float32),
            "edges": cv2.Canny(gray_full, 50, 150) > 0,
        }

        bldg_mask = np.zeros((h, w), dtype=bool)
        for box in item["boxes"][:15]:
            x0, y0, x1, y1 = [int(round(v)) for v in box]
            x0, x1 = max(0, x0), min(w, x1)
            y0, y1 = max(0, y0), min(h, y1)
            if (x1 - x0) < 8 or (y1 - y0) < 8:
                continue
            bldg_mask[y0:y1, x0:x1] = True
            crop_mask = np.ones((y1 - y0, x1 - x0), dtype=bool)
            feat = extract_segment_features(
                rgb=rgb,
                bbox_xyxy=(x0, y0, x1, y1),
                crop_mask=crop_mask,
                pixel_area_sqm=0.0225,
                pixel_size_m=0.15,
                ndsm=None,
                _precomputed=precomputed,
            )
            if np.all(np.isfinite(feat)):
                X_rows.append(feat)
                y_rows.append("building")

        # Sample up to 3 non-building background patches per image using spectral cues
        for _ in range(6):
            pw = int(rng.integers(48, min(140, max(50, w // 4))))
            ph = int(rng.integers(48, min(140, max(50, h // 4))))
            px0 = int(rng.integers(0, max(1, w - pw)))
            py0 = int(rng.integers(0, max(1, h - ph)))
            if bldg_mask[py0 : py0 + ph, px0 : px0 + pw].mean() > 0.10:
                continue
            sub = precomputed["rgb_f"][py0 : py0 + ph, px0 : px0 + pw]
            r, g, b = sub[:, :, 0].mean(), sub[:, :, 1].mean(), sub[:, :, 2].mean()
            exg = float(2.0 * g - r - b)
            bright = float((r + g + b) / 3.0)
            if exg > 0.10:
                bg_lbl = "tree_canopy" if bright < 0.36 else "vegetation"
            elif b > r + 0.05 and b > g and bright < 0.45:
                bg_lbl = "water"
            elif bright < 0.38 and abs(r - b) < 0.06:
                bg_lbl = "road"
            else:
                bg_lbl = "open_land"

            crop_mask = np.ones((ph, pw), dtype=bool)
            feat = extract_segment_features(
                rgb=rgb,
                bbox_xyxy=(px0, py0, px0 + pw, py0 + ph),
                crop_mask=crop_mask,
                pixel_area_sqm=0.0225,
                pixel_size_m=0.15,
                ndsm=None,
                _precomputed=precomputed,
            )
            if np.all(np.isfinite(feat)):
                X_rows.append(feat)
                y_rows.append(bg_lbl)

    # Add distinct physical prototype anchors for underrepresented auxiliary classes
    aux_priors: Dict[str, List[float]] = {
        "building": [0.62, 0.58, 0.55, 0.08, 0.08, 0.08, -0.02, -0.03, 0.16, 0.62, 1.2, 0.72, 0.35, 0.65, 6.2, 2.1, 0.14, 140.0, 50.0, 0.91, 0.88, 1.4, 0.72, 0.0, 0.0, 0.0],
        "road": [0.34, 0.34, 0.36, 0.05, 0.05, 0.05, -0.02, 0.00, 0.10, 0.36, 0.6, 0.82, 0.45, 0.75, 5.5, 1.6, 0.08, 320.0, 140.0, 0.55, 0.42, 6.5, 0.18, 0.0, 0.0, 0.0],
        "wall_fence": [0.52, 0.50, 0.48, 0.07, 0.07, 0.07, 0.00, -0.01, 0.12, 0.52, 1.5, 0.65, 0.30, 0.50, 6.0, 2.0, 0.28, 22.0, 36.0, 0.50, 0.45, 8.0, 0.15, 0.0, 0.0, 0.0],
        "open_land": [0.56, 0.49, 0.39, 0.07, 0.07, 0.06, 0.03, -0.08, 0.30, 0.56, 0.9, 0.74, 0.38, 0.60, 6.4, 2.0, 0.06, 220.0, 64.0, 0.86, 0.80, 1.5, 0.65, 0.0, 0.0, 0.0],
        "vegetation": [0.26, 0.46, 0.23, 0.06, 0.08, 0.05, 0.43, 0.36, 0.52, 0.46, 1.4, 0.65, 0.30, 0.55, 6.8, 2.2, 0.12, 110.0, 48.0, 0.72, 0.62, 1.8, 0.48, 0.0, 0.0, 0.0],
        "tree_canopy": [0.19, 0.39, 0.17, 0.09, 0.11, 0.07, 0.42, 0.38, 0.58, 0.39, 2.4, 0.52, 0.22, 0.42, 7.2, 2.5, 0.24, 55.0, 32.0, 0.70, 0.58, 1.3, 0.56, 0.0, 0.0, 0.0],
        "water": [0.14, 0.24, 0.35, 0.03, 0.03, 0.04, -0.01, 0.15, 0.55, 0.35, 0.2, 0.92, 0.68, 0.82, 4.2, 1.0, 0.02, 280.0, 80.0, 0.82, 0.65, 1.9, 0.55, 0.0, 0.0, 0.0],
        "unknown": [0.40, 0.40, 0.40, 0.15, 0.15, 0.15, 0.00, 0.00, 0.20, 0.40, 2.0, 0.55, 0.25, 0.40, 6.0, 2.6, 0.20, 35.0, 30.0, 0.60, 0.50, 2.2, 0.38, 0.0, 0.0, 0.0],
    }
    for cls_name in LAND_CLASSES:
        count = y_rows.count(cls_name)
        if count < 25:
            base = np.array(aux_priors[cls_name], dtype=np.float32)
            scale = np.maximum(np.abs(base) * 0.10, 0.02)
            scale[23:] = 0.0
            for _ in range(25 - count):
                jitter = rng.normal(0.0, scale).astype(np.float32)
                X_rows.append(np.clip(base + jitter, 0.0, 5000.0))
                y_rows.append(cls_name)

    X = np.vstack(X_rows).astype(np.float32)
    y = np.array(y_rows)
    rf_out = out_dir / "rf_drone_custom_v1.joblib"
    metrics = train_random_forest_classifier(
        X=X,
        y=y,
        output_path=rf_out,
        version_name="rf_drone_custom_v1",
        n_estimators=220,
        seed=seed,
    )
    return metrics


def main() -> int:
    parser = argparse.ArgumentParser(description="Train custom drone building detector + RF classifier.")
    parser.add_argument("--img-dir", default="../img")
    parser.add_argument("--ann-dir", default="../annotation")
    parser.add_argument("--out-dir", default="./data/models")
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    img_dir = Path(args.img_dir).resolve()
    ann_dir = Path(args.ann_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    samples = load_matched_samples(img_dir, ann_dir)
    if len(samples) < 10:
        raise RuntimeError(f"Insufficient matched image/annotation samples found in {img_dir} and {ann_dir}")

    rng = random.Random(args.seed)
    shuffled = list(samples)
    rng.shuffle(shuffled)
    val_count = max(10, int(round(0.15 * len(shuffled))))
    val_samples = shuffled[:val_count]
    train_samples = shuffled[val_count:]

    print(
        f"Loaded {len(samples)} matched drone images ({sum(len(s['boxes']) for s in samples)} boxes) -> "
        f"train={len(train_samples)}, val={len(val_samples)}",
        flush=True,
    )

    det_metrics = train_building_detector(
        train_samples=train_samples,
        val_samples=val_samples,
        all_samples=samples,
        out_dir=out_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        seed=args.seed,
    )
    rf_metrics = train_custom_random_forest(samples=samples, out_dir=out_dir, seed=args.seed)

    report = {
        "dataset": {
            "img_dir": str(img_dir),
            "ann_dir": str(ann_dir),
            "matched_images": len(samples),
            "total_boxes": sum(len(s["boxes"]) for s in samples),
            "train_images": len(train_samples),
            "val_images": len(val_samples),
        },
        "detector": det_metrics,
        "random_forest": rf_metrics,
    }
    (out_dir / "custom_drone_training_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved training metrics to {out_dir / 'custom_drone_training_metrics.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
