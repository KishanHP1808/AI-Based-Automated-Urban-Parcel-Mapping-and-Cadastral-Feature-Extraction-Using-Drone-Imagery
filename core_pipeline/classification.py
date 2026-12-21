"""Module 2b: Feature Extraction, Random Forest Classification, Training & Explainability."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Dict, List, Optional, Tuple

import cv2
import joblib
import numpy as np
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split

LAND_CLASSES = [
    "building",
    "road",
    "wall_fence",
    "open_land",
    "vegetation",
    "tree_canopy",
    "water",
    "unknown",
]

FEATURE_NAMES = [
    "r_mean",
    "g_mean",
    "b_mean",
    "r_std",
    "g_std",
    "b_std",
    "exg_mean",
    "vari_mean",
    "hsv_s_mean",
    "hsv_v_mean",
    "glcm_contrast",
    "glcm_homogeneity",
    "glcm_energy",
    "glcm_correlation",
    "lbp_mean",
    "lbp_std",
    "edge_density",
    "area_sqm",
    "perimeter_m",
    "solidity",
    "rectangularity",
    "elongation",
    "compactness",
    "ndsm_mean",
    "ndsm_max",
    "ndsm_std",
]


@dataclass
class ClassificationSummary:
    """Classified segments + Random Forest explainability metadata."""

    classified_masks: List[Dict[str, Any]]
    class_counts: Dict[str, int]
    kept_parcel_related_count: int
    rejected_noise_or_occluder_count: int
    feature_importances: Dict[str, float]
    model_version: str
    model_source: str


def extract_segment_features(
    rgb: np.ndarray,
    bbox_xyxy: Tuple[int, int, int, int],
    crop_mask: np.ndarray,
    pixel_area_sqm: float = 0.01,
    pixel_size_m: float = 0.1,
    ndsm: Optional[np.ndarray] = None,
    *,
    _precomputed: Optional[Dict[str, np.ndarray]] = None,
) -> np.ndarray:
    """Extract spectral, GLCM/LBP texture, geometric, and optional DSM/nDSM features."""
    x0, y0, x1, y1 = bbox_xyxy
    sub_rgb = rgb[y0:y1, x0:x1]
    mask = crop_mask.astype(bool, copy=False)
    if not mask.any():
        return np.zeros(len(FEATURE_NAMES), dtype=np.float32)

    if _precomputed is not None:
        pixels = _precomputed["rgb_f"][y0:y1, x0:x1][mask]
        sub_hsv = _precomputed["hsv"][y0:y1, x0:x1]
        gray = _precomputed["gray"][y0:y1, x0:x1]
        lbp = _precomputed["lbp"][y0:y1, x0:x1]
        edges = _precomputed["edges"][y0:y1, x0:x1]
    else:
        pixels = sub_rgb[mask].astype(np.float32) / 255.0
        sub_hsv = cv2.cvtColor(sub_rgb, cv2.COLOR_RGB2HSV)
        gray = cv2.cvtColor(sub_rgb, cv2.COLOR_RGB2GRAY)
        lbp = local_binary_pattern(gray, P=8, R=1, method="uniform")
        edges = cv2.Canny(gray, 50, 150) > 0

    r = pixels[:, 0]
    g = pixels[:, 1]
    b = pixels[:, 2]

    r_mean, g_mean, b_mean = float(r.mean()), float(g.mean()), float(b.mean())
    r_std, g_std, b_std = float(r.std()), float(g.std()), float(b.std())

    exg = 2.0 * g - r - b
    vari = (g - r) / (g + r - b + 1e-5)
    exg_mean = float(np.mean(exg))
    vari_mean = float(np.clip(np.mean(vari), -2.0, 2.0))

    hsv_px = sub_hsv[mask]
    hsv_s_mean = float(hsv_px[:, 1].mean()) / 255.0
    hsv_v_mean = float(hsv_px[:, 2].mean()) / 255.0

    # Texture (GLCM + LBP + edge density)
    gray_q = (gray // 32).astype(np.uint8)  # 8 gray levels for fast stable GLCM
    try:
        glcm = graycomatrix(gray_q, distances=[1], angles=[0], levels=8, symmetric=True, normed=True)
        glcm_contrast = float(graycoprops(glcm, "contrast")[0, 0])
        glcm_homog = float(graycoprops(glcm, "homogeneity")[0, 0])
        glcm_energy = float(graycoprops(glcm, "energy")[0, 0])
        glcm_corr = float(graycoprops(glcm, "correlation")[0, 0])
    except Exception:
        glcm_contrast, glcm_homog, glcm_energy, glcm_corr = 0.0, 1.0, 0.5, 0.0

    lbp_vals = lbp[mask]
    lbp_mean = float(np.mean(lbp_vals))
    lbp_std = float(np.std(lbp_vals))

    edge_density = float(np.mean(edges[mask]))

    # Geometric descriptors
    mask_u8 = mask.astype(np.uint8)
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    area_px = int(mask.sum())
    area_sqm = float(area_px) * pixel_area_sqm

    if contours:
        cnt = max(contours, key=cv2.contourArea)
        perim_px = max(float(cv2.arcLength(cnt, True)), 1.0)
        perimeter_m = perim_px * pixel_size_m
        hull = cv2.convexHull(cnt)
        hull_area = max(float(cv2.contourArea(hull)), 1.0)
        solidity = float(cv2.contourArea(cnt)) / hull_area

        rect = cv2.minAreaRect(cnt)
        rw, rh = rect[1]
        rect_area = max(float(rw * rh), 1.0)
        rectangularity = min(float(cv2.contourArea(cnt)) / rect_area, 1.0)
        short_s = max(min(rw, rh), 1.0)
        long_s = max(rw, rh, 1.0)
        elongation = float(long_s / short_s)
        compactness = float((4.0 * math.pi * float(cv2.contourArea(cnt))) / (perim_px**2))
    else:
        perimeter_m = 4.0 * math.sqrt(max(area_sqm, 1.0))
        solidity, rectangularity, elongation, compactness = 0.8, 0.8, 1.0, 0.5

    # Optional DSM / nDSM
    if ndsm is not None:
        sub_ndsm = ndsm[y0:y1, x0:x1][mask]
        ndsm_mean = float(np.nanmean(sub_ndsm))
        ndsm_max = float(np.nanmax(sub_ndsm))
        ndsm_std = float(np.nanstd(sub_ndsm))
    else:
        ndsm_mean, ndsm_max, ndsm_std = 0.0, 0.0, 0.0

    return np.array(
        [
            r_mean,
            g_mean,
            b_mean,
            r_std,
            g_std,
            b_std,
            exg_mean,
            vari_mean,
            hsv_s_mean,
            hsv_v_mean,
            glcm_contrast,
            glcm_homog,
            glcm_energy,
            glcm_corr,
            lbp_mean,
            lbp_std,
            edge_density,
            area_sqm,
            perimeter_m,
            solidity,
            rectangularity,
            elongation,
            compactness,
            ndsm_mean,
            ndsm_max,
            ndsm_std,
        ],
        dtype=np.float32,
    )


@lru_cache(maxsize=4)
def _build_bootstrap_rf(seed: int = 42, n_estimators: int = 150) -> RandomForestClassifier:
    """Create a deterministic baseline Random Forest initialized with physical spectral/geometric prototypes.

    Used out-of-the-box when no site-specific labeled RF checkpoint has been trained yet.
    """
    rng = np.random.default_rng(seed)
    X_samples: List[np.ndarray] = []
    y_samples: List[str] = []

    # Prototype distributions per class matching FEATURE_NAMES order
    prototypes: Dict[str, Tuple[List[float], List[float]]] = {
        "building": (
            [0.62, 0.58, 0.55, 0.08, 0.08, 0.08, -0.02, -0.03, 0.16, 0.62, 1.2, 0.72, 0.35, 0.65, 6.2, 2.1, 0.14, 140.0, 50.0, 0.91, 0.88, 1.4, 0.72, 5.5, 7.0, 0.9],
            [0.14, 0.14, 0.14, 0.04, 0.04, 0.04, 0.05, 0.05, 0.10, 0.14, 0.6, 0.12, 0.12, 0.15, 1.2, 0.6, 0.06, 90.0, 20.0, 0.07, 0.08, 0.4, 0.12, 2.5, 3.0, 0.5],
        ),
        "road": (
            [0.34, 0.34, 0.36, 0.05, 0.05, 0.05, -0.02, 0.00, 0.10, 0.36, 0.6, 0.82, 0.45, 0.75, 5.5, 1.6, 0.08, 320.0, 140.0, 0.55, 0.42, 6.5, 0.18, 0.1, 0.3, 0.1],
            [0.08, 0.08, 0.08, 0.02, 0.02, 0.02, 0.03, 0.03, 0.06, 0.08, 0.3, 0.10, 0.10, 0.12, 1.0, 0.5, 0.05, 180.0, 60.0, 0.15, 0.15, 3.0, 0.10, 0.1, 0.2, 0.1],
        ),
        "wall_fence": (
            [0.52, 0.50, 0.48, 0.07, 0.07, 0.07, 0.00, -0.01, 0.12, 0.52, 1.5, 0.65, 0.30, 0.50, 6.0, 2.0, 0.28, 22.0, 36.0, 0.50, 0.45, 8.0, 0.15, 1.4, 2.0, 0.4],
            [0.10, 0.10, 0.10, 0.03, 0.03, 0.03, 0.04, 0.04, 0.08, 0.10, 0.6, 0.12, 0.10, 0.15, 1.0, 0.5, 0.08, 12.0, 14.0, 0.15, 0.15, 3.5, 0.08, 0.6, 0.8, 0.2],
        ),
        "open_land": (
            [0.56, 0.49, 0.39, 0.07, 0.07, 0.06, 0.03, -0.08, 0.30, 0.56, 0.9, 0.74, 0.38, 0.60, 6.4, 2.0, 0.06, 220.0, 64.0, 0.86, 0.80, 1.5, 0.65, 0.1, 0.3, 0.1],
            [0.10, 0.10, 0.09, 0.03, 0.03, 0.03, 0.05, 0.05, 0.10, 0.10, 0.4, 0.10, 0.10, 0.15, 1.0, 0.5, 0.04, 120.0, 25.0, 0.09, 0.10, 0.5, 0.12, 0.1, 0.2, 0.1],
        ),
        "vegetation": (
            [0.26, 0.46, 0.23, 0.06, 0.08, 0.05, 0.43, 0.36, 0.52, 0.46, 1.4, 0.65, 0.30, 0.55, 6.8, 2.2, 0.12, 110.0, 48.0, 0.72, 0.62, 1.8, 0.48, 0.4, 0.8, 0.2],
            [0.07, 0.09, 0.06, 0.03, 0.03, 0.02, 0.12, 0.12, 0.12, 0.09, 0.5, 0.12, 0.10, 0.15, 1.0, 0.5, 0.05, 70.0, 20.0, 0.12, 0.14, 0.6, 0.14, 0.3, 0.5, 0.15],
        ),
        "tree_canopy": (
            [0.19, 0.39, 0.17, 0.09, 0.11, 0.07, 0.42, 0.38, 0.58, 0.39, 2.4, 0.52, 0.22, 0.42, 7.2, 2.5, 0.24, 55.0, 32.0, 0.70, 0.58, 1.3, 0.56, 4.5, 7.5, 1.6],
            [0.06, 0.08, 0.05, 0.04, 0.04, 0.03, 0.12, 0.12, 0.14, 0.08, 0.7, 0.12, 0.08, 0.14, 1.1, 0.6, 0.08, 35.0, 14.0, 0.12, 0.12, 0.3, 0.14, 2.0, 3.0, 0.7],
        ),
        "water": (
            [0.14, 0.24, 0.35, 0.03, 0.03, 0.04, -0.01, 0.15, 0.55, 0.35, 0.2, 0.92, 0.68, 0.82, 4.2, 1.0, 0.02, 280.0, 80.0, 0.82, 0.65, 1.9, 0.55, 0.0, 0.1, 0.05],
            [0.05, 0.06, 0.08, 0.02, 0.02, 0.02, 0.05, 0.08, 0.14, 0.08, 0.2, 0.06, 0.12, 0.10, 0.8, 0.4, 0.02, 150.0, 30.0, 0.10, 0.14, 0.6, 0.15, 0.05, 0.1, 0.05],
        ),
        "unknown": (
            [0.40, 0.40, 0.40, 0.15, 0.15, 0.15, 0.0, 0.0, 0.20, 0.40, 2.0, 0.55, 0.25, 0.40, 6.0, 2.6, 0.20, 35.0, 30.0, 0.60, 0.50, 2.2, 0.38, 0.5, 1.0, 0.5],
            [0.20, 0.20, 0.20, 0.06, 0.06, 0.06, 0.12, 0.12, 0.15, 0.20, 0.9, 0.15, 0.12, 0.18, 1.5, 0.7, 0.10, 25.0, 15.0, 0.18, 0.18, 1.0, 0.15, 0.8, 1.2, 0.6],
        ),
    }

    for label, (means, stds) in prototypes.items():
        samples = rng.normal(loc=np.array(means), scale=np.array(stds), size=(90, len(FEATURE_NAMES)))
        # Clip bounded fractions
        samples[:, 0:3] = np.clip(samples[:, 0:3], 0.0, 1.0)
        samples[:, 16] = np.clip(samples[:, 16], 0.0, 1.0)
        samples[:, 17:19] = np.clip(samples[:, 17:19], 1.0, 5000.0)
        samples[:, 19:21] = np.clip(samples[:, 19:21], 0.05, 1.0)
        samples[:, 21] = np.clip(samples[:, 21], 1.0, 30.0)
        samples[:, 22] = np.clip(samples[:, 22], 0.02, 1.0)
        samples[:, 23:] = np.clip(samples[:, 23:], 0.0, 60.0)
        X_samples.append(samples.astype(np.float32))
        y_samples.extend([label] * 90)

    X = np.vstack(X_samples)
    y = np.array(y_samples)
    clf = RandomForestClassifier(n_estimators=n_estimators, random_state=seed, class_weight="balanced")
    clf.fit(X, y)
    return clf


def _resolve_trusted_model_path(model_path: str | Path) -> Path:
    """Resolve and validate that a Random Forest .joblib model stays inside trusted directories."""
    resolved = Path(model_path).resolve()
    if resolved.suffix.lower() != ".joblib" or not resolved.is_file():
        raise ValueError(f"Untrusted or invalid Random Forest artifact: '{model_path}'")

    allowed_roots: List[Path] = [
        Path(__file__).resolve().parent.parent.resolve(),
        Path.cwd().resolve(),
        Path(tempfile.gettempdir()).resolve(),
    ]
    for env_key in ("MODEL_DIR", "DATA_DIR", "UPLOAD_DIR", "OUTPUT_DIR"):
        raw = os.getenv(env_key, "").strip()
        if raw:
            allowed_roots.append(Path(raw).resolve())

    if not any(resolved.is_relative_to(root) for root in allowed_roots):
        raise ValueError(f"Refusing to load model artifact outside trusted workspaces: '{resolved}'")
    return resolved


class SegmentClassifier:
    """Random Forest land-cover & cadastral segment classifier with explainability."""

    def __init__(self, model_path: Optional[str] = None, seed: int = 42, n_estimators: int = 150):
        self.seed = seed
        if model_path and Path(model_path).is_file():
            safe_path = _resolve_trusted_model_path(model_path)
            payload = joblib.load(safe_path)
            if not isinstance(payload, dict) or "model" not in payload:
                raise ValueError(f"Invalid Random Forest checkpoint payload in '{safe_path.name}'.")
            self.model: RandomForestClassifier = payload["model"]
            self.model_version: str = str(payload.get("version", safe_path.stem))
            self.model_source: str = "user_trained_artifact"
        else:
            self.model = _build_bootstrap_rf(seed=seed, n_estimators=n_estimators)
            self.model_version = "bootstrap_physical_rf_v1"
            self.model_source = "bootstrap_heuristic_prior"

    def classify_segments(
        self,
        rgb: np.ndarray,
        masks: List[Dict[str, Any]],
        pixel_size_m: float = 0.1,
        ndsm: Optional[np.ndarray] = None,
    ) -> ClassificationSummary:
        """Classify each stitched segment and compute feature importances."""
        pixel_area_sqm = pixel_size_m * pixel_size_m
        if not masks:
            return ClassificationSummary(
                classified_masks=[],
                class_counts={},
                kept_parcel_related_count=0,
                rejected_noise_or_occluder_count=0,
                feature_importances={k: 0.0 for k in FEATURE_NAMES},
                model_version=self.model_version,
                model_source=self.model_source,
            )

        h_img, w_img = rgb.shape[:2]
        if (h_img * w_img) > 2_500_000 and len(masks) <= 64:
            precomputed = None
        else:
            gray_full = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            precomputed = {
                "rgb_f": rgb.astype(np.float32) * (1.0 / 255.0),
                "hsv": cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV),
                "gray": gray_full,
                "lbp": local_binary_pattern(gray_full, P=8, R=1, method="uniform").astype(np.float32),
                "edges": cv2.Canny(gray_full, 50, 150) > 0,
            }

        feats = np.vstack(
            [
                extract_segment_features(
                    rgb=rgb,
                    bbox_xyxy=m["bbox_xyxy"],
                    crop_mask=m["crop_mask"],
                    pixel_area_sqm=pixel_area_sqm,
                    pixel_size_m=pixel_size_m,
                    ndsm=ndsm,
                    _precomputed=precomputed,
                )
                for m in masks
            ]
        )

        probs = self.model.predict_proba(feats)
        classes = list(self.model.classes_)
        pred_indices = np.argmax(probs, axis=1)

        parcel_relevant = {"building", "open_land", "wall_fence", "vegetation"}
        class_counts: Dict[str, int] = {c: 0 for c in LAND_CLASSES}
        kept_count = 0
        rejected_count = 0

        enriched: List[Dict[str, Any]] = []
        for idx, m in enumerate(masks):
            pred_label = str(classes[pred_indices[idx]])
            prob_map = {str(classes[j]): round(float(probs[idx, j]), 4) for j in range(len(classes))}
            conf = float(probs[idx, pred_indices[idx]])
            is_parcel_candidate = pred_label in parcel_relevant and conf >= 0.25

            class_counts[pred_label] = class_counts.get(pred_label, 0) + 1
            if is_parcel_candidate:
                kept_count += 1
            else:
                rejected_count += 1

            item = dict(m)
            item.update(
                {
                    "segment_id": f"SEG-{idx + 1:04d}",
                    "land_class": pred_label,
                    "rf_confidence": round(conf, 4),
                    "class_probabilities": prob_map,
                    "is_parcel_candidate": is_parcel_candidate,
                    "rejection_reason": None if is_parcel_candidate else f"Classified as non-parcel class '{pred_label}'",
                    "feature_vector": {FEATURE_NAMES[k]: round(float(feats[idx, k]), 4) for k in range(len(FEATURE_NAMES))},
                }
            )
            enriched.append(item)

        importances = {
            FEATURE_NAMES[i]: round(float(imp), 4)
            for i, imp in enumerate(self.model.feature_importances_)
        }

        return ClassificationSummary(
            classified_masks=enriched,
            class_counts=class_counts,
            kept_parcel_related_count=kept_count,
            rejected_noise_or_occluder_count=rejected_count,
            feature_importances=importances,
            model_version=self.model_version,
            model_source=self.model_source,
        )


def train_random_forest_classifier(
    X: np.ndarray,
    y: np.ndarray,
    output_path: str | Path,
    version_name: str = "rf_v1",
    n_estimators: int = 200,
    seed: int = 42,
    val_size: float = 0.15,
    test_size: float = 0.15,
) -> Dict[str, Any]:
    """Train, evaluate (train/val/test split), and save a versioned Random Forest model."""
    if len(X) < 12:
        raise ValueError("Need at least 12 labeled feature rows to train and validate a Random Forest model.")

    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y if len(np.unique(y)) > 1 else None
    )
    rel_val = val_size / max(1.0 - test_size, 1e-6)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=rel_val,
        random_state=seed,
        stratify=y_train_val if len(np.unique(y_train_val)) > 1 else None,
    )

    clf = RandomForestClassifier(n_estimators=n_estimators, random_state=seed, class_weight="balanced")
    clf.fit(X_train, y_train)

    val_pred = clf.predict(X_val)
    test_pred = clf.predict(X_test)

    labels = sorted(list(set(y.tolist())))
    cm = confusion_matrix(y_test, test_pred, labels=labels).tolist()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": clf, "version": version_name, "feature_names": FEATURE_NAMES}, out)

    return {
        "version": version_name,
        "artifact_path": str(out),
        "train_samples": int(len(X_train)),
        "val_samples": int(len(X_val)),
        "test_samples": int(len(X_test)),
        "val_accuracy": round(float(accuracy_score(y_val, val_pred)), 4),
        "val_macro_f1": round(float(f1_score(y_val, val_pred, average="macro", zero_division=0)), 4),
        "test_accuracy": round(float(accuracy_score(y_test, test_pred)), 4),
        "test_macro_f1": round(float(f1_score(y_test, test_pred, average="macro", zero_division=0)), 4),
        "labels": labels,
        "confusion_matrix": cm,
        "classification_report": classification_report(y_test, test_pred, output_dict=True, zero_division=0),
        "feature_importances": {
            FEATURE_NAMES[i]: round(float(imp), 4) for i, imp in enumerate(clf.feature_importances_)
        },
    }
