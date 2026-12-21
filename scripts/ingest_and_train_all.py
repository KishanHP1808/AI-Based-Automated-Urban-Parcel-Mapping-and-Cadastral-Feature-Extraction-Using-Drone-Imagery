"""Ingest custom drone images/annotations + UDD.zip into SQLAlchemy DB and train unified models.

1. Stores ALL 203 custom drone photos + raw XML/TXT annotations in `training_datasets` / `training_samples`.
2. Stores ALL 163 unique UDD high-res drone photos + semantic PNG masks + extracted boxes in DB.
3. Trains combined Faster R-CNN (`drone_building_detector.pth`) and 26-feature Random Forest
   (`rf_drone_custom_v1.joblib`) directly from the DB samples on GPU/CPU.
4. Registers active `ModelVersion` records and seeds a ready-to-demo presentation Project & Runs in DB.

Usage:
    python scripts/ingest_and_train_all.py --epochs 14 --batch-size 4
"""

from __future__ import annotations

import argparse
import io
import json
import os
import random
import sys
import time
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from skimage.feature import local_binary_pattern
from sqlalchemy.orm import Session
from torch.utils.data import DataLoader, Dataset as TorchDataset
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

os.environ.setdefault("USE_SQLITE_DEV_FALLBACK", "true")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.db.database import SessionLocal, init_db
from backend.db.models import Dataset as DbDataset
from backend.db.models import ModelVersion, ProcessingRun, TrainingDataset, TrainingSample, User
from backend.services.auth_service import ensure_seed_user
from backend.services.pipeline_service import execute_pipeline_job_sync
from backend.services.workflow_service import apply_dataset_gcps, register_dataset_from_path
from backend.settings import settings
from core_pipeline.classification import (
    FEATURE_NAMES,
    LAND_CLASSES,
    extract_segment_features,
    train_random_forest_classifier,
)
from scripts.train_custom_drone import _normalize_stem, _parse_annotation_boxes

# UDD6 class IDs -> LAND_CLASSES names & RGB palette
UDD6_NAMES = {
    0: "open_land",   # Other / pavement / courtyard
    1: "building",    # Facade
    2: "road",        # Road
    3: "vegetation",  # Vegetation / canopy
    4: "unknown",     # Vehicle
    5: "building",    # Roof
}
UDD5_NAMES = {
    0: "vegetation",
    1: "building",
    2: "road",
    3: "unknown",
    4: "open_land",
}
UDD_CLASS_SCHEMA = {
    "udd6_labels": {
        "0": "Other / Open Land",
        "1": "Building Facade",
        "2": "Road",
        "3": "Vegetation",
        "4": "Vehicle",
        "5": "Building Roof",
    },
    "udd5_labels": {
        "0": "Vegetation",
        "1": "Building (Roof + Facade)",
        "2": "Road",
        "3": "Vehicle",
        "4": "Other / Open Land",
    },
    "palette_rgb": {
        "0": [0, 0, 0],
        "1": [102, 102, 156],
        "2": [128, 64, 128],
        "3": [107, 142, 35],
        "4": [0, 0, 142],
        "5": [70, 70, 70],
    },
}


def _upsert_training_dataset(
    db: Session,
    *,
    slug: str,
    name: str,
    description: str,
    dataset_type: str,
    class_schema_json: Dict[str, Any],
) -> TrainingDataset:
    ds = db.query(TrainingDataset).filter(TrainingDataset.slug == slug).first()
    if ds is None:
        ds = TrainingDataset(
            slug=slug,
            name=name,
            description=description,
            dataset_type=dataset_type,
            class_schema_json=class_schema_json,
            summary_json={},
        )
        db.add(ds)
        db.commit()
        db.refresh(ds)
    else:
        ds.name = name
        ds.description = description
        ds.dataset_type = dataset_type
        ds.class_schema_json = class_schema_json
        db.commit()
    return ds


def _upsert_sample(db: Session, dataset_id: int, sample_code: str, fields: Dict[str, Any]) -> None:
    row = (
        db.query(TrainingSample)
        .filter(TrainingSample.dataset_id == dataset_id, TrainingSample.sample_code == sample_code)
        .first()
    )
    if row is None:
        row = TrainingSample(dataset_id=dataset_id, sample_code=sample_code, **fields)
        db.add(row)
    else:
        for k, v in fields.items():
            setattr(row, k, v)


def ingest_custom_drone_to_db(db: Session, img_dir: Path, ann_dir: Path, seed: int = 42) -> TrainingDataset:
    """Ingest all 203 drone images + XML/TXT annotations directly into the database."""
    ds = _upsert_training_dataset(
        db,
        slug="custom_drone_buildings_203",
        name="Custom Drone Urban Buildings (203 Annotated Images)",
        description="User-uploaded aerial/oblique drone imagery paired with Pascal VOC XML and TXT building bounding boxes.",
        dataset_type="bbox_detection",
        class_schema_json={"classes": ["background", "building"], "source_tags": ["building", "ww", "class_1"]},
    )

    img_exts = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
    ann_by_stem: Dict[str, Path] = {}
    ann_by_norm: Dict[str, Path] = {}
    for ap in sorted(ann_dir.iterdir()):
        if ap.is_file() and ap.suffix.lower() in {".xml", ".txt"}:
            ann_by_stem[ap.stem] = ap
            ann_by_norm[_normalize_stem(ap.stem)] = ap

    matched_pairs: List[Tuple[Path, Path]] = []
    for ip in sorted(img_dir.iterdir()):
        if ip.is_file() and ip.suffix.lower() in img_exts:
            ap = ann_by_stem.get(ip.stem) or ann_by_norm.get(_normalize_stem(ip.stem))
            if ap is not None:
                matched_pairs.append((ip, ap))

    indices = list(range(len(matched_pairs)))
    random.Random(seed).shuffle(indices)
    val_count = max(10, int(round(0.15 * len(matched_pairs))))
    val_set = set(indices[:val_count])

    total_boxes = 0
    train_n = 0
    val_n = 0

    for idx, (ip, ap) in enumerate(matched_pairs):
        split = "val" if idx in val_set else "train"
        if split == "val":
            val_n += 1
        else:
            train_n += 1

        img_bytes = ip.read_bytes()
        with Image.open(io.BytesIO(img_bytes)) as im:
            im_t = ImageOps.exif_transpose(im)
            w, h = im_t.size

        raw_ann = ap.read_text(encoding="utf-8", errors="ignore")
        boxes = _parse_annotation_boxes(ap, w, h)
        total_boxes += len(boxes)

        parsed_boxes = [
            {
                "label": "building",
                "xmin": round(b[0], 1),
                "ymin": round(b[1], 1),
                "xmax": round(b[2], 1),
                "ymax": round(b[3], 1),
            }
            for b in boxes
        ]
        ext = ip.suffix.lower()
        mime = "image/png" if ext == ".png" else "image/jpeg"
        ann_fmt = "voc_xml" if ap.suffix.lower() == ".xml" else "txt_bbox"

        _upsert_sample(
            db,
            ds.id,
            f"DRONE-{idx + 1:04d}",
            {
                "source_group": ann_fmt,
                "split": split,
                "filename": ip.name,
                "mime_type": mime,
                "width_px": int(w),
                "height_px": int(h),
                "annotation_format": ann_fmt,
                "annotation_filename": ap.name,
                "annotation_raw": raw_ann,
                "annotations_json": parsed_boxes,
                "box_count": len(parsed_boxes),
                "label_summary_json": {"building": len(parsed_boxes)},
                "image_bytes": img_bytes,
                "mask_bytes": None,
            },
        )
        if (idx + 1) % 50 == 0:
            db.commit()

    ds.total_samples = len(matched_pairs)
    ds.train_count = train_n
    ds.val_count = val_n
    ds.total_annotations = total_boxes
    ds.summary_json = {"source_dir": str(img_dir), "annotation_dir": str(ann_dir)}
    db.commit()
    print(f"[DB Ingest] custom_drone_buildings_203: {ds.total_samples} images ({train_n} train, {val_n} val), {total_boxes} boxes", flush=True)
    return ds


def _extract_udd_boxes_and_stats(arr: np.ndarray, is_udd6: bool) -> Tuple[List[Dict[str, Any]], Dict[str, float]]:
    h, w = arr.shape[:2]
    if is_udd6:
        bmask = (arr == 5).astype(np.uint8)
        if int(bmask.sum()) < int(h * w * 0.002):
            bmask = ((arr == 1) | (arr == 5)).astype(np.uint8)
        class_map = UDD6_NAMES
    else:
        bmask = (arr == 1).astype(np.uint8)
        bmask = cv2.morphologyEx(bmask, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
        class_map = UDD5_NAMES

    num_l, _, stats, _ = cv2.connectedComponentsWithStats(bmask)
    min_area = max(400, int(h * w * 0.0008))
    boxes: List[Dict[str, Any]] = []
    for cid in range(1, num_l):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        bw = int(stats[cid, cv2.CC_STAT_WIDTH])
        bh = int(stats[cid, cv2.CC_STAT_HEIGHT])
        if area < min_area or bw < 16 or bh < 16:
            continue
        x0 = int(stats[cid, cv2.CC_STAT_LEFT])
        y0 = int(stats[cid, cv2.CC_STAT_TOP])
        boxes.append(
            {
                "label": "building",
                "xmin": float(x0),
                "ymin": float(y0),
                "xmax": float(x0 + bw),
                "ymax": float(y0 + bh),
            }
        )

    total_px = float(max(h * w, 1))
    shares: Dict[str, float] = {}
    for cls_id in np.unique(arr):
        cname = class_map.get(int(cls_id), "unknown")
        pct = float((arr == cls_id).sum()) / total_px * 100.0
        shares[cname] = round(shares.get(cname, 0.0) + pct, 2)

    return boxes, shares


def ingest_udd_to_db(db: Session, udd_zip_path: Path) -> TrainingDataset:
    """Ingest all 163 unique UDD5/UDD6 drone photos + semantic PNG masks directly into DB."""
    ds = _upsert_training_dataset(
        db,
        slug="udd_urban_drone_163",
        name="UDD Urban Drone Semantic Dataset (UDD5 + UDD6)",
        description="High-resolution urban drone dataset (UDD5 & UDD6) with semantic segmentation PNG masks (buildings, facades, roofs, roads, vegetation) and extracted building instances.",
        dataset_type="semantic_segmentation",
        class_schema_json=UDD_CLASS_SCHEMA,
    )

    with zipfile.ZipFile(udd_zip_path, "r") as zf:
        names = set(zf.namelist())
        u5_map: Dict[str, Tuple[str, str, str]] = {}
        u6_map: Dict[str, Tuple[str, str, str]] = {}
        for n in names:
            parts = Path(n).parts
            if len(parts) == 5 and parts[0] == "UDD" and parts[3] == "src" and not n.endswith(".DS_Store"):
                sub, split, stem = parts[1], parts[2], Path(n).stem
                gt = f"UDD/{sub}/{split}/gt/{stem}.png"
                if gt in names:
                    (u5_map if sub == "UDD5" else u6_map)[stem] = (split, n, gt)

        all_stems = sorted(set(u5_map) | set(u6_map))
        total_boxes = 0
        train_n = 0
        val_n = 0

        for idx, stem in enumerate(all_stems):
            is_udd6 = stem in u6_map
            split, src_entry, gt_entry = u6_map[stem] if is_udd6 else u5_map[stem]
            src_group = "udd5+udd6" if (stem in u5_map and stem in u6_map) else ("udd6" if is_udd6 else "udd5")
            if split == "val":
                val_n += 1
            else:
                train_n += 1

            img_bytes = zf.read(src_entry)
            mask_bytes = zf.read(gt_entry)
            mask_arr = np.array(Image.open(io.BytesIO(mask_bytes)))
            h, w = mask_arr.shape[:2]

            boxes, shares = _extract_udd_boxes_and_stats(mask_arr, is_udd6=is_udd6)
            total_boxes += len(boxes)

            _upsert_sample(
                db,
                ds.id,
                f"UDD-{idx + 1:04d}",
                {
                    "source_group": src_group,
                    "split": split,
                    "filename": Path(src_entry).name,
                    "mime_type": "image/jpeg",
                    "width_px": int(w),
                    "height_px": int(h),
                    "annotation_format": "udd_mask_png",
                    "annotation_filename": Path(gt_entry).name,
                    "annotation_raw": json.dumps({"udd_variant": "UDD6" if is_udd6 else "UDD5", "pixel_shares_pct": shares}),
                    "annotations_json": boxes,
                    "box_count": len(boxes),
                    "label_summary_json": shares,
                    "image_bytes": img_bytes,
                    "mask_bytes": mask_bytes,
                },
            )
            if (idx + 1) % 25 == 0:
                db.commit()

    ds.total_samples = len(all_stems)
    ds.train_count = train_n
    ds.val_count = val_n
    ds.total_annotations = total_boxes
    ds.summary_json = {"source_archive": str(udd_zip_path)}
    db.commit()
    print(f"[DB Ingest] udd_urban_drone_163: {ds.total_samples} images ({train_n} train, {val_n} val), {total_boxes} building boxes", flush=True)
    return ds


class DbBoxTorchDataset(TorchDataset):
    """Load RGB tensors and scaled bounding boxes directly from database TrainingSample rows."""

    def __init__(self, sample_ids: List[int], db_url: str, max_dim: int = 1400, augment: bool = False):
        self.sample_ids = sample_ids
        self.max_dim = max_dim
        self.augment = augment
        self._items: List[Tuple[bytes, np.ndarray, int, int]] = []

        from sqlalchemy import create_engine
        from sqlalchemy.orm import sessionmaker

        eng = create_engine(db_url, future=True)
        Sess = sessionmaker(bind=eng, future=True)
        with Sess() as s:
            for sid in sample_ids:
                row = s.query(TrainingSample).filter(TrainingSample.id == sid).first()
                img_bytes = bytes(row.image_bytes)
                raw_boxes = list(row.annotations_json or [])
                with Image.open(io.BytesIO(img_bytes)) as im:
                    rgb = np.array(ImageOps.exif_transpose(im).convert("RGB"))
                h, w = rgb.shape[:2]
                boxes = np.array([[b["xmin"], b["ymin"], b["xmax"], b["ymax"]] for b in raw_boxes], dtype=np.float32)
                if max(h, w) > self.max_dim:
                    scale = float(self.max_dim) / float(max(h, w))
                    nw = max(1, int(round(w * scale)))
                    nh = max(1, int(round(h * scale)))
                    rgb = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
                    boxes *= scale
                    h, w = nh, nw
                valid = (boxes[:, 2] - boxes[:, 0] >= 4.0) & (boxes[:, 3] - boxes[:, 1] >= 4.0)
                boxes = boxes[valid]
                if len(boxes) == 0:
                    boxes = np.array([[0.0, 0.0, 16.0, 16.0]], dtype=np.float32)
                ok, enc = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
                jpg_bytes = enc.tobytes() if ok else img_bytes
                self._items.append((jpg_bytes, boxes, w, h))
        eng.dispose()

    def __len__(self) -> int:
        return len(self.sample_ids)

    def __getitem__(self, idx: int):
        jpg_bytes, base_boxes, w, h = self._items[idx]
        arr = cv2.imdecode(np.frombuffer(jpg_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
        boxes = base_boxes.copy()

        if self.augment:
            if random.random() < 0.5:
                rgb = np.ascontiguousarray(rgb[:, ::-1, :])
                old_x0, old_x1 = boxes[:, 0].copy(), boxes[:, 2].copy()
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
    ix0, iy0 = np.maximum(ax0, bx0), np.maximum(ay0, by0)
    ix1, iy1 = np.minimum(ax1, bx1), np.minimum(ay1, by1)
    inter = np.maximum(0.0, ix1 - ix0) * np.maximum(0.0, iy1 - iy0)
    area_a = np.maximum(0.0, ax1 - ax0) * np.maximum(0.0, ay1 - ay0)
    area_b = np.maximum(0.0, bx1 - bx0) * np.maximum(0.0, by1 - by0)
    return inter / np.maximum(area_a + area_b - inter, 1e-6)


@torch.inference_mode()
def evaluate_detector_ids(
    model: torch.nn.Module,
    sample_ids: List[int],
    db_url: str,
    device: torch.device,
    score_thresh: float = 0.45,
    iou_thresh: float = 0.50,
) -> Dict[str, Any]:
    model.eval()
    ds = DbBoxTorchDataset(sample_ids, db_url=db_url, max_dim=1400, augment=False)
    tp = fp = fn = 0
    matched_ious: List[float] = []
    latencies: List[float] = []

    for i in range(len(ds)):
        img_t, target = ds[i]
        gt_boxes = target["boxes"].numpy()
        t0 = time.perf_counter()
        pred = model([img_t.to(device)])[0]
        if device.type == "cuda":
            torch.cuda.synchronize()
        latencies.append((time.perf_counter() - t0) * 1000.0)

        scores = pred["scores"].detach().cpu().numpy()
        keep = scores >= score_thresh
        pred_boxes = pred["boxes"].detach().cpu().numpy()[keep]
        pred_scores = scores[keep]
        if len(pred_scores) > 0:
            pred_boxes = pred_boxes[np.argsort(-pred_scores)]

        iou_mat = _box_iou_matrix(pred_boxes, gt_boxes)
        used_gt = set()
        img_tp = 0
        for pi in range(len(pred_boxes)):
            best_g = -1
            best_iou = iou_thresh
            for gi in range(len(gt_boxes)):
                if gi not in used_gt and iou_mat[pi, gi] >= best_iou:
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
        "images": len(sample_ids),
        "gt_boxes": tp + fn,
        "pred_boxes": tp + fp,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "mean_iou": round(float(np.mean(matched_ious)) if matched_ious else 0.0, 4),
        "mean_latency_ms": round(float(np.mean(latencies)) if latencies else 0.0, 1),
    }


def train_combined_detector_from_db(
    db: Session,
    db_url: str,
    custom_ds: TrainingDataset,
    udd_ds: TrainingDataset,
    out_dir: Path,
    epochs: int = 14,
    batch_size: int = 4,
    seed: int = 42,
) -> Dict[str, Any]:
    """Train unified Faster R-CNN on combined DB samples (203 custom drone + 162 UDD building images)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    rows = (
        db.query(TrainingSample.id, TrainingSample.dataset_id, TrainingSample.split, TrainingSample.box_count)
        .filter(TrainingSample.box_count > 0)
        .order_by(TrainingSample.id)
        .all()
    )
    train_ids = [r.id for r in rows if r.split == "train"]
    val_ids = [r.id for r in rows if r.split == "val"]
    custom_val_ids = [r.id for r in rows if r.split == "val" and r.dataset_id == custom_ds.id]
    udd_val_ids = [r.id for r in rows if r.split == "val" and r.dataset_id == udd_ds.id]
    all_ids = [r.id for r in rows]

    print(
        f"[Detector] DB samples with boxes: total={len(all_ids)}, train={len(train_ids)}, "
        f"val={len(val_ids)} (custom={len(custom_val_ids)}, udd={len(udd_val_ids)})",
        flush=True,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    model = fasterrcnn_resnet50_fpn_v2(weights="DEFAULT", box_detections_per_img=150)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes=2)
    model.to(device)

    train_loader = DataLoader(
        DbBoxTorchDataset(train_ids, db_url=db_url, max_dim=1400, augment=True),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=_collate_fn,
    )

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1.4e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    ckpt_path = out_dir / "drone_building_detector.pth"
    best_f1 = -1.0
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
        val_m = evaluate_detector_ids(model, val_ids, db_url=db_url, device=device)
        rec = {
            "epoch": epoch,
            "train_loss": avg_loss,
            "val_precision": val_m["precision"],
            "val_recall": val_m["recall"],
            "val_f1": val_m["f1"],
            "val_mean_iou": val_m["mean_iou"],
            "sec": round(time.time() - t_ep, 1),
        }
        history.append(rec)
        print(
            f"Epoch {epoch:02d}/{epochs} | loss={avg_loss:.4f} | val_P={val_m['precision']:.4f} "
            f"| val_R={val_m['recall']:.4f} | val_F1={val_m['f1']:.4f} "
            f"| mIoU={val_m['mean_iou']:.4f} ({rec['sec']}s)",
            flush=True,
        )
        if val_m["f1"] > best_f1:
            best_f1 = val_m["f1"]
            torch.save(
                {
                    "arch": "fasterrcnn_resnet50_fpn_v2",
                    "num_classes": 2,
                    "classes": ["background", "building"],
                    "epoch": epoch,
                    "datasets": ["custom_drone_buildings_203", "udd_urban_drone_163"],
                    "val_metrics": val_m,
                    "state_dict": model.state_dict(),
                },
                ckpt_path,
            )

    best_ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["state_dict"])

    val_custom = evaluate_detector_ids(model, custom_val_ids, db_url=db_url, device=device)
    val_udd = evaluate_detector_ids(model, udd_val_ids, db_url=db_url, device=device)
    full_eval = evaluate_detector_ids(model, all_ids, db_url=db_url, device=device)

    return {
        "checkpoint_path": str(ckpt_path),
        "arch": "fasterrcnn_resnet50_fpn_v2",
        "device": str(device),
        "epochs": epochs,
        "best_epoch": int(best_ckpt["epoch"]),
        "best_val_metrics": best_ckpt["val_metrics"],
        "val_custom_drone_metrics": val_custom,
        "val_udd_metrics": val_udd,
        "full_dataset_metrics": full_eval,
        "total_train_sec": round(time.time() - t0, 1),
        "history": history,
    }


def train_combined_random_forest_from_db(
    db: Session,
    custom_ds: TrainingDataset,
    udd_ds: TrainingDataset,
    out_dir: Path,
    seed: int = 42,
) -> Dict[str, Any]:
    """Train unified 26-feature Random Forest using DB samples from both custom drone & UDD masks."""
    rng = np.random.default_rng(seed)
    X_rows: List[np.ndarray] = []
    y_rows: List[str] = []

    sample_ids = [r[0] for r in db.query(TrainingSample.id).order_by(TrainingSample.id).all()]
    for idx, sid in enumerate(sample_ids):
        row = db.query(TrainingSample).filter(TrainingSample.id == sid).first()
        with Image.open(io.BytesIO(bytes(row.image_bytes))) as im:
            rgb = np.array(ImageOps.exif_transpose(im).convert("RGB"))
        h, w = rgb.shape[:2]

        # Resize 12MP UDD images down to ~1400px for crisp fast feature extraction matching inference
        scale = 1.0
        if max(h, w) > 1400:
            scale = 1400.0 / float(max(h, w))
            nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
            rgb = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
            h, w = nh, nw

        gray_full = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        precomputed = {
            "rgb_f": rgb.astype(np.float32) * (1.0 / 255.0),
            "hsv": cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV),
            "gray": gray_full,
            "lbp": local_binary_pattern(gray_full, P=8, R=1, method="uniform").astype(np.float32),
            "edges": cv2.Canny(gray_full, 50, 150) > 0,
        }

        if row.dataset_id == udd_ds.id and row.mask_bytes:
            mask_arr = np.array(Image.open(io.BytesIO(bytes(row.mask_bytes))))
            if mask_arr.shape[:2] != (h, w):
                mask_arr = cv2.resize(mask_arr, (w, h), interpolation=cv2.INTER_NEAREST)
            meta_raw = json.loads(row.annotation_raw or "{}")
            is_udd6 = meta_raw.get("udd_variant") == "UDD6"
            class_map = UDD6_NAMES if is_udd6 else UDD5_NAMES

            for raw_cid, land_lbl in class_map.items():
                cls_mask = (mask_arr == raw_cid).astype(np.uint8)
                if int(cls_mask.sum()) < 250:
                    continue
                n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(cls_mask)
                cands = [c for c in range(1, n_lbl) if stats[c, cv2.CC_STAT_AREA] >= 250]
                cands.sort(key=lambda c: stats[c, cv2.CC_STAT_AREA], reverse=True)
                for c in cands[:2]:
                    x0 = int(stats[c, cv2.CC_STAT_LEFT])
                    y0 = int(stats[c, cv2.CC_STAT_TOP])
                    bw = int(stats[c, cv2.CC_STAT_WIDTH])
                    bh = int(stats[c, cv2.CC_STAT_HEIGHT])
                    crop_mask = labels[y0 : y0 + bh, x0 : x0 + bw] == c
                    feat = extract_segment_features(
                        rgb=rgb,
                        bbox_xyxy=(x0, y0, x0 + bw, y0 + bh),
                        crop_mask=crop_mask,
                        pixel_area_sqm=0.0225,
                        pixel_size_m=0.15,
                        ndsm=None,
                        _precomputed=precomputed,
                    )
                    if np.all(np.isfinite(feat)):
                        X_rows.append(feat)
                        y_rows.append(land_lbl)
        else:
            bldg_mask = np.zeros((h, w), dtype=bool)
            for b in (row.annotations_json or [])[:12]:
                x0 = max(0, min(w, int(round(b["xmin"] * scale))))
                y0 = max(0, min(h, int(round(b["ymin"] * scale))))
                x1 = max(0, min(w, int(round(b["xmax"] * scale))))
                y1 = max(0, min(h, int(round(b["ymax"] * scale))))
                if (x1 - x0) < 8 or (y1 - y0) < 8:
                    continue
                bldg_mask[y0:y1, x0:x1] = True
                feat = extract_segment_features(
                    rgb=rgb,
                    bbox_xyxy=(x0, y0, x1, y1),
                    crop_mask=np.ones((y1 - y0, x1 - x0), dtype=bool),
                    pixel_area_sqm=0.0225,
                    pixel_size_m=0.15,
                    ndsm=None,
                    _precomputed=precomputed,
                )
                if np.all(np.isfinite(feat)):
                    X_rows.append(feat)
                    y_rows.append("building")

            for _ in range(4):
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
                feat = extract_segment_features(
                    rgb=rgb,
                    bbox_xyxy=(px0, py0, px0 + pw, py0 + ph),
                    crop_mask=np.ones((ph, pw), dtype=bool),
                    pixel_area_sqm=0.0225,
                    pixel_size_m=0.15,
                    ndsm=None,
                    _precomputed=precomputed,
                )
                if np.all(np.isfinite(feat)):
                    X_rows.append(feat)
                    y_rows.append(bg_lbl)

        if (idx + 1) % 60 == 0 or (idx + 1) == len(sample_ids):
            print(f"[RF] Extracted {idx + 1}/{len(sample_ids)} DB samples -> {len(X_rows)} feature segments", flush=True)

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
            scale_vec = np.maximum(np.abs(base) * 0.10, 0.02)
            scale_vec[23:] = 0.0
            for _ in range(25 - count):
                X_rows.append(np.clip(base + rng.normal(0.0, scale_vec).astype(np.float32), 0.0, 5000.0))
                y_rows.append(cls_name)

    X = np.vstack(X_rows).astype(np.float32)
    y = np.array(y_rows)
    rf_out = out_dir / "rf_drone_custom_v1.joblib"
    return train_random_forest_classifier(
        X=X,
        y=y,
        output_path=rf_out,
        version_name="rf_drone_custom_v2_udd",
        n_estimators=240,
        seed=seed,
    )


def register_models_in_db(db: Session, det_metrics: Dict[str, Any], rf_metrics: Dict[str, Any]) -> None:
    """Register trained Faster R-CNN and Random Forest models as active DB ModelVersion rows."""
    db.query(ModelVersion).update({ModelVersion.is_active: False})

    det_mv = ModelVersion(
        name="FasterRCNN-Drone-UDD-v2",
        model_type="custom_detector",
        version_tag="drone_udd_detector_v2",
        artifact_path=str((Path(settings.MODEL_DIR) / "drone_building_detector.pth").resolve()),
        metrics_json={
            "arch": det_metrics["arch"],
            "datasets": ["custom_drone_buildings_203", "udd_urban_drone_163"],
            "val_metrics": det_metrics["best_val_metrics"],
            "val_custom_drone_metrics": det_metrics["val_custom_drone_metrics"],
            "val_udd_metrics": det_metrics["val_udd_metrics"],
            "full_dataset_metrics": det_metrics["full_dataset_metrics"],
            "total_train_sec": det_metrics["total_train_sec"],
        },
        feature_importances_json={},
        is_active=True,
    )
    rf_mv = ModelVersion(
        name="RandomForest-Drone-UDD-v2",
        model_type="random_forest",
        version_tag=rf_metrics["version"],
        artifact_path=str((Path(settings.MODEL_DIR) / "rf_drone_custom_v1.joblib").resolve()),
        metrics_json={
            "datasets": ["custom_drone_buildings_203", "udd_urban_drone_163"],
            "train_samples": rf_metrics["train_samples"],
            "val_samples": rf_metrics["val_samples"],
            "test_samples": rf_metrics["test_samples"],
            "val_accuracy": rf_metrics["val_accuracy"],
            "val_macro_f1": rf_metrics["val_macro_f1"],
            "test_accuracy": rf_metrics["test_accuracy"],
            "test_macro_f1": rf_metrics["test_macro_f1"],
            "labels": rf_metrics["labels"],
            "confusion_matrix": rf_metrics["confusion_matrix"],
        },
        feature_importances_json=rf_metrics["feature_importances"],
        is_active=True,
    )
    db.add_all([det_mv, rf_mv])
    db.commit()


def seed_presentation_showcase(db: Session, custom_ds: TrainingDataset, udd_ds: TrainingDataset) -> None:
    """Ensure a ready-to-demo presentation project with DB-backed Drone + UDD runs exists."""
    from backend.db.models import Project

    owner = ensure_seed_user(db)
    proj_name = "Trained Drone & UDD Presentation Showcase"
    proj = db.query(Project).filter(Project.owner_id == owner.id, Project.name == proj_name).first()
    if proj is None:
        proj = Project(
            owner_id=owner.id,
            name=proj_name,
            study_area="Combined Annotated Drone + UDD Urban Study",
            location="Karnataka / Urban Aerial Benchmark",
            target_crs="EPSG:32643",
            description="Pre-populated presentation project backed by database-stored Custom Drone & UDD photos, annotations, and trained GPU models.",
            config_json={},
        )
        db.add(proj)
        db.commit()
        db.refresh(proj)

    existing_runs = db.query(ProcessingRun).filter(ProcessingRun.project_id == proj.id, ProcessingRun.status == "completed").count()
    if existing_runs >= 2:
        return

    # Pick 2 custom drone samples + 2 UDD samples directly from DB
    pick_targets = [
        (custom_ds.id, "00_vEEi_qak-1200x800.jpg"),
        (custom_ds.id, "daan1.jpg"),
        (udd_ds.id, "DJI_0312.JPG"),
        (udd_ds.id, "000001.JPG"),
    ]
    for did, fname in pick_targets:
        samp = db.query(TrainingSample).filter(TrainingSample.dataset_id == did, TrainingSample.filename == fname).first()
        if samp is None:
            samp = db.query(TrainingSample).filter(TrainingSample.dataset_id == did, TrainingSample.box_count > 0).first()
        if samp is None:
            continue

        existing_ds = db.query(DbDataset).filter(DbDataset.project_id == proj.id, DbDataset.name == samp.filename).first()
        if existing_ds is not None:
            continue

        dest_dir = Path(settings.UPLOAD_DIR) / f"project_{proj.id}" / "orthophoto"
        dest_dir.mkdir(parents=True, exist_ok=True)
        raw_path = dest_dir / f"db_{samp.sample_code}_{samp.filename}"
        raw_path.write_bytes(bytes(samp.image_bytes))

        ds_rec = register_dataset_from_path(
            db,
            project_id=proj.id,
            dataset_kind="orthophoto",
            file_path=raw_path,
            target_crs=proj.target_crs,
            name=samp.filename,
            dataset_tag="USER_DATASET",
        )
        w, h = samp.width_px, samp.height_px
        gsd = 0.15
        ox, oy = 678000.0, 1360120.0
        gcps = [
            {"label": "GCP-NW", "pixel_x": w * 0.12, "pixel_y": h * 0.12, "world_x": ox + w * 0.12 * gsd, "world_y": oy - h * 0.12 * gsd, "is_checkpoint": False},
            {"label": "GCP-NE", "pixel_x": w * 0.88, "pixel_y": h * 0.12, "world_x": ox + w * 0.88 * gsd, "world_y": oy - h * 0.12 * gsd, "is_checkpoint": False},
            {"label": "GCP-SE", "pixel_x": w * 0.88, "pixel_y": h * 0.88, "world_x": ox + w * 0.88 * gsd, "world_y": oy - h * 0.88 * gsd, "is_checkpoint": False},
            {"label": "GCP-SW", "pixel_x": w * 0.12, "pixel_y": h * 0.88, "world_x": ox + w * 0.12 * gsd, "world_y": oy - h * 0.88 * gsd, "is_checkpoint": False},
            {"label": "CHK-C", "pixel_x": w * 0.50, "pixel_y": h * 0.50, "world_x": ox + w * 0.50 * gsd, "world_y": oy - h * 0.50 * gsd, "is_checkpoint": True},
        ]
        apply_dataset_gcps(db, ds=ds_rec, target_crs=proj.target_crs, gcps_data=gcps)

        run = ProcessingRun(
            project_id=proj.id,
            orthophoto_dataset_id=ds_rec.id,
            status="queued",
            progress_pct=0,
            current_stage="queued",
            seed=42,
            config_json={"target_crs": proj.target_crs, "seed": 42},
        )
        db.add(run)
        db.commit()
        db.refresh(run)
        execute_pipeline_job_sync(run.id)
        print(f"[Showcase] Executed pipeline run #{run.id} on DB sample {samp.sample_code} ({samp.filename})", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Ingest custom drone + UDD into DB and train unified models.")
    parser.add_argument("--img-dir", default="../img")
    parser.add_argument("--ann-dir", default="../annotation")
    parser.add_argument("--udd-zip", default="../UDD.zip")
    parser.add_argument("--out-dir", default="./data/models")
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.environ.setdefault("USE_SQLITE_DEV_FALLBACK", "true")
    settings.ensure_directories()
    init_db()

    img_dir = Path(args.img_dir).resolve()
    ann_dir = Path(args.ann_dir).resolve()
    udd_zip = Path(args.udd_zip).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    db = SessionLocal()
    try:
        custom_ds = ingest_custom_drone_to_db(db, img_dir, ann_dir, seed=args.seed)
        udd_ds = ingest_udd_to_db(db, udd_zip)

        det_metrics = train_combined_detector_from_db(
            db,
            db_url=settings.effective_database_url,
            custom_ds=custom_ds,
            udd_ds=udd_ds,
            out_dir=out_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            seed=args.seed,
        )
        rf_metrics = train_combined_random_forest_from_db(
            db,
            custom_ds=custom_ds,
            udd_ds=udd_ds,
            out_dir=out_dir,
            seed=args.seed,
        )

        register_models_in_db(db, det_metrics, rf_metrics)

        custom_ds.summary_json = {**custom_ds.summary_json, "val_metrics": det_metrics["val_custom_drone_metrics"]}
        udd_ds.summary_json = {**udd_ds.summary_json, "val_metrics": det_metrics["val_udd_metrics"]}
        db.commit()

        report = {
            "datasets": {
                "custom_drone": {"id": custom_ds.id, "samples": custom_ds.total_samples, "boxes": custom_ds.total_annotations},
                "udd": {"id": udd_ds.id, "samples": udd_ds.total_samples, "boxes": udd_ds.total_annotations},
            },
            "detector": det_metrics,
            "random_forest": rf_metrics,
        }
        (out_dir / "custom_drone_training_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

        seed_presentation_showcase(db, custom_ds, udd_ds)
        print("ALL DB INGESTION, UNIFIED TRAINING, AND SHOWCASE SEEDING COMPLETED.", flush=True)
    finally:
        db.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
