"""Train the 26-feature Random Forest SegmentClassifier on 3,000 prepared drone patches.

Usage:
    python scripts/train_rf_3k.py --data-dir ./data/dataset_3k --out-dir ./data/models
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Tuple

import cv2
import joblib
import numpy as np
from skimage.feature import local_binary_pattern
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core_pipeline.classification import FEATURE_NAMES, LAND_CLASSES, extract_segment_features


def extract_split_features(data_root: Path, split_name: str, max_per_image: int = 12) -> Tuple[np.ndarray, np.ndarray]:
    """Extract 26-D spectral/GLCM/LBP/geometric features per connected component in a split."""
    img_dir = data_root / split_name / "images"
    msk_dir = data_root / split_name / "masks"
    img_paths = sorted(img_dir.glob("*.jpg"))
    X_list = []
    y_list = []
    t0 = time.time()

    for idx, ip in enumerate(img_paths):
        mp = msk_dir / f"{ip.stem}.png"
        bgr = cv2.imread(str(ip))
        mk = cv2.imread(str(mp), cv2.IMREAD_UNCHANGED)
        if bgr is None or mk is None:
            continue

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        gray_full = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        precomputed = {
            "rgb_f": rgb.astype(np.float32) * (1.0 / 255.0),
            "hsv": cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV),
            "gray": gray_full,
            "lbp": local_binary_pattern(gray_full, P=8, R=1, method="uniform").astype(np.float32),
            "edges": cv2.Canny(gray_full, 50, 150) > 0,
        }

        segs_added = 0
        for cls_idx in range(7):
            cls_mask = (mk == cls_idx).astype(np.uint8)
            if int(cls_mask.sum()) < 150:
                continue
            num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(cls_mask, connectivity=8)
            comp_ids = [c for c in range(1, num_labels) if stats[c, cv2.CC_STAT_AREA] >= 150]
            comp_ids.sort(key=lambda c: stats[c, cv2.CC_STAT_AREA], reverse=True)
            for cid in comp_ids[:2]:
                x0 = int(stats[cid, cv2.CC_STAT_LEFT])
                y0 = int(stats[cid, cv2.CC_STAT_TOP])
                w = int(stats[cid, cv2.CC_STAT_WIDTH])
                h = int(stats[cid, cv2.CC_STAT_HEIGHT])
                x1, y1 = x0 + w, y0 + h
                crop_mask = labels[y0:y1, x0:x1] == cid
                feat = extract_segment_features(
                    rgb=rgb,
                    bbox_xyxy=(x0, y0, x1, y1),
                    crop_mask=crop_mask,
                    pixel_area_sqm=0.01,
                    pixel_size_m=0.1,
                    ndsm=None,
                    _precomputed=precomputed,
                )
                if np.all(np.isfinite(feat)):
                    X_list.append(feat)
                    y_list.append(LAND_CLASSES[cls_idx])
                    segs_added += 1
                if segs_added >= max_per_image:
                    break

        if (idx + 1) % 200 == 0 or (idx + 1) == len(img_paths):
            print(f"[{split_name}] {idx + 1}/{len(img_paths)} imgs -> {len(X_list)} segments ({time.time() - t0:.1f}s)", flush=True)

    return np.vstack(X_list).astype(np.float32), np.array(y_list)


def train_rf(data_root: Path, out_dir: Path, n_estimators: int = 200, max_depth: int = 22, seed: int = 42) -> dict:
    """Train RandomForestClassifier on prepared splits and save versioned .joblib + metrics."""
    out_dir.mkdir(parents=True, exist_ok=True)
    X_train, y_train = extract_split_features(data_root, "train")
    X_val, y_val = extract_split_features(data_root, "val")
    X_test, y_test = extract_split_features(data_root, "test")

    clf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=2,
        random_state=seed,
        class_weight="balanced",
        n_jobs=-1,
    )
    clf.fit(X_train, y_train)

    val_pred = clf.predict(X_val)
    test_pred = clf.predict(X_test)
    labels = sorted(list(set(y_train.tolist())))

    rf_path = out_dir / "rf_drone3k_v1.joblib"
    joblib.dump({"model": clf, "version": "rf_drone3k_v1", "feature_names": FEATURE_NAMES}, rf_path, compress=5)

    metrics = {
        "version": "rf_drone3k_v1",
        "dataset_images": {
            "train": len(list((data_root / "train" / "images").glob("*.jpg"))),
            "val": len(list((data_root / "val" / "images").glob("*.jpg"))),
            "test": len(list((data_root / "test" / "images").glob("*.jpg"))),
        },
        "train_segments": int(len(X_train)),
        "val_segments": int(len(X_val)),
        "test_segments": int(len(X_test)),
        "val_accuracy": round(float(accuracy_score(y_val, val_pred)), 4),
        "val_macro_f1": round(float(f1_score(y_val, val_pred, average="macro", zero_division=0)), 4),
        "test_accuracy": round(float(accuracy_score(y_test, test_pred)), 4),
        "test_macro_f1": round(float(f1_score(y_test, test_pred, average="macro", zero_division=0)), 4),
        "labels": labels,
        "confusion_matrix": confusion_matrix(y_test, test_pred, labels=labels).tolist(),
        "classification_report": classification_report(y_test, test_pred, output_dict=True, zero_division=0),
        "feature_importances": {
            FEATURE_NAMES[i]: round(float(imp), 4) for i, imp in enumerate(clf.feature_importances_)
        },
    }
    (out_dir / "rf_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def main() -> int:
    parser = argparse.ArgumentParser(description="Train Random Forest classifier on 3,000 prepared drone images.")
    parser.add_argument("--data-dir", default="./data/dataset_3k", help="Prepared dataset directory")
    parser.add_argument("--out-dir", default="./data/models", help="Output model directory")
    parser.add_argument("--n-estimators", type=int, default=200)
    parser.add_argument("--max-depth", type=int, default=22)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    res = train_rf(
        data_root=Path(args.data_dir),
        out_dir=Path(args.out_dir),
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        seed=args.seed,
    )
    print(f"RF Test Accuracy: {res['test_accuracy']} | Test Macro F1: {res['test_macro_f1']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
