"""Module: Ground-Truth Evaluation, Classical Baselines (Canny+Hough), and Ablation Runner."""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional

import cv2
import geopandas as gpd
import numpy as np
from rasterio.features import shapes
from rasterio.transform import Affine
from shapely import make_valid
from shapely.geometry import MultiPolygon, Polygon, shape
from shapely.ops import unary_union

from .alignment import align_legacy_to_ai
from .classification import SegmentClassifier
from .config import PipelineConfig
from .occlusion import analyze_boundaries_and_occlusions
from .preprocessing import enhance_orthophoto
from .segmentation import Segmenter
from .vectorization import vectorize_classified_segments


def evaluate_against_ground_truth(
    predicted_gdf: gpd.GeoDataFrame,
    ground_truth_gdf: Optional[gpd.GeoDataFrame],
) -> Dict[str, Any]:
    """Compute rigorous polygon & boundary metrics against reference polygons.

    Strictly returns 'Unavailable (reference dataset required)' if ground truth is absent.
    """
    if ground_truth_gdf is None or len(ground_truth_gdf) == 0:
        return {
            "status": "Unavailable (reference dataset required)",
            "available": False,
            "required_file": (
                "Georeferenced ground-truth polygon file (.geojson, .gpkg, or .zip Shapefile) "
                "covering the study area."
            ),
            "metrics": None,
        }

    if len(predicted_gdf) == 0:
        return {
            "status": "Computed (0 predicted parcels)",
            "available": True,
            "metrics": {
                "area_iou": 0.0,
                "precision": 0.0,
                "recall": 0.0,
                "f1": 0.0,
                "boundary_f1_0_5m": 0.0,
                "boundary_f1_1_0m": 0.0,
                "mean_hausdorff_m": None,
                "mean_displacement_m": None,
                "rmse_m": None,
                "area_diff_pct": -100.0,
                "predicted_count": 0,
                "ground_truth_count": int(len(ground_truth_gdf)),
            },
        }

    gt = ground_truth_gdf.copy()
    if gt.crs != predicted_gdf.crs and predicted_gdf.crs is not None and gt.crs is not None:
        gt = gt.to_crs(predicted_gdf.crs)

    pred_union = unary_union([make_valid(g) for g in predicted_gdf.geometry if g is not None and not g.is_empty])
    gt_union = unary_union([make_valid(g) for g in gt.geometry if g is not None and not g.is_empty])

    inter_area = float(pred_union.intersection(gt_union).area)
    union_area = float(pred_union.union(gt_union).area)
    pred_area = max(float(pred_union.area), 1e-6)
    gt_area = max(float(gt_union.area), 1e-6)

    iou = inter_area / max(union_area, 1e-6)
    precision = inter_area / pred_area
    recall = inter_area / gt_area
    f1 = (2.0 * precision * recall) / max(precision + recall, 1e-6)
    area_diff_pct = ((pred_area - gt_area) / gt_area) * 100.0

    # Boundary F1 at 0.5m and 1.0m buffer tolerance (Grift et al., 2026)
    pred_b = pred_union.boundary
    gt_b = gt_union.boundary

    def _boundary_f1(tol_m: float) -> float:
        if pred_b.length <= 0 or gt_b.length <= 0:
            return 0.0
        tp_p = pred_b.intersection(gt_b.buffer(tol_m)).length
        tp_r = gt_b.intersection(pred_b.buffer(tol_m)).length
        b_prec = tp_p / max(pred_b.length, 1e-6)
        b_rec = tp_r / max(gt_b.length, 1e-6)
        return float((2.0 * b_prec * b_rec) / max(b_prec + b_rec, 1e-6))

    bf1_05 = _boundary_f1(0.5)
    bf1_10 = _boundary_f1(1.0)

    # Per-parcel matching for centroid displacement, RMSE, and Hausdorff
    haus_vals: List[float] = []
    disp_vals: List[float] = []
    for _, gt_row in gt.iterrows():
        g_gt = gt_row.geometry
        if g_gt is None or g_gt.is_empty:
            continue
        cands = predicted_gdf[predicted_gdf.intersects(g_gt)]
        if len(cands) == 0:
            continue
        best_g = max(cands.geometry, key=lambda gp: gp.intersection(g_gt).area)
        haus_vals.append(float(g_gt.hausdorff_distance(best_g)))
        disp_vals.append(float(g_gt.centroid.distance(best_g.centroid)))

    mean_haus = float(np.mean(haus_vals)) if haus_vals else None
    mean_disp = float(np.mean(disp_vals)) if disp_vals else None
    rmse_m = float(np.sqrt(np.mean(np.square(disp_vals)))) if disp_vals else None

    return {
        "status": "Computed from uploaded ground truth",
        "available": True,
        "metrics": {
            "area_iou": round(iou, 4),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "boundary_f1_0_5m": round(bf1_05, 4),
            "boundary_f1_1_0m": round(bf1_10, 4),
            "mean_hausdorff_m": round(mean_haus, 4) if mean_haus is not None else None,
            "mean_displacement_m": round(mean_disp, 4) if mean_disp is not None else None,
            "rmse_m": round(rmse_m, 4) if rmse_m is not None else None,
            "area_diff_pct": round(area_diff_pct, 2),
            "matched_gt_parcels": len(disp_vals),
            "predicted_count": int(len(predicted_gdf)),
            "ground_truth_count": int(len(gt)),
        },
    }


def run_canny_hough_baseline(
    rgb: np.ndarray,
    full_transform: Affine,
    crs: str,
    min_parcel_area_sqm: float = 15.0,
) -> gpd.GeoDataFrame:
    """Classical baseline (a): Canny edge detection + Hough lines + closed-region polygonization."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 1.2)
    edges = cv2.Canny(blur, 50, 140)

    # Reinforce linear boundaries via Probabilistic Hough Transform
    line_canvas = edges.copy()
    lines = cv2.HoughLinesP(edges, rho=1, theta=np.pi / 180.0, threshold=40, minLineLength=25, maxLineGap=10)
    if lines is not None and len(lines) > 0:
        for ln in np.asarray(lines).reshape(-1, 4):
            cv2.line(line_canvas, (int(ln[0]), int(ln[1])), (int(ln[2]), int(ln[3])), 255, 2)

    closed = cv2.morphologyEx(line_canvas, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    interior = (closed == 0).astype(np.uint8)
    num_lbl, labels = cv2.connectedComponents(interior)

    records: List[Dict[str, Any]] = []
    h, w = rgb.shape[:2]
    max_area_px = int(0.45 * h * w)
    for lbl in range(1, num_lbl):
        mask = (labels == lbl).astype(np.uint8)
        area_px = int(mask.sum())
        if area_px < 120 or area_px > max_area_px:
            continue
        for geom_dict, val in shapes(mask, mask=(mask > 0), transform=full_transform):
            if int(val) != 1:
                continue
            poly = make_valid(shape(geom_dict)).simplify(0.4, preserve_topology=True)
            if isinstance(poly, MultiPolygon):
                poly = max(poly.geoms, key=lambda g: g.area)
            if isinstance(poly, Polygon) and poly.area >= min_parcel_area_sqm:
                records.append({"parcel_id": f"CH-{len(records) + 1:04d}", "geometry": poly})

    return (
        gpd.GeoDataFrame(records, geometry="geometry", crs=crs)
        if records
        else gpd.GeoDataFrame(columns=["parcel_id", "geometry"], geometry="geometry", crs=crs)
    )


def run_comparative_experiments(
    rgb: np.ndarray,
    full_transform: Affine,
    crs: str,
    config: PipelineConfig,
    legacy_gdf: Optional[gpd.GeoDataFrame] = None,
    ground_truth_gdf: Optional[gpd.GeoDataFrame] = None,
    ndsm: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Run comparative benchmark & ablation suite:
    (a) Canny+Hough, (b) Segmentation Only, (c) Segmentation+RF, (d) Full System + Ablations.
    """
    results: List[Dict[str, Any]] = []
    px_m = float(abs(full_transform.a))

    # (a) Canny + Hough
    t0 = time.perf_counter()
    ch_gdf = run_canny_hough_baseline(rgb, full_transform, crs, min_parcel_area_sqm=config.min_parcel_area_sqm)
    t_ch = round(time.perf_counter() - t0, 3)
    eval_ch = evaluate_against_ground_truth(ch_gdf, ground_truth_gdf)
    results.append(
        {
            "experiment": "baseline_canny_hough",
            "label": "(a) Classical Canny + Hough Baseline",
            "runtime_sec": t_ch,
            "parcel_count": int(len(ch_gdf)),
            "execution_mode": "opencv_canny_hough",
            "evaluation": eval_ch,
        }
    )

    # Shared enhancement + segmentation
    enh = enhance_orthophoto(rgb, config)
    t_seg0 = time.perf_counter()
    segmenter = Segmenter(config)
    seg_res = segmenter.segment_image(enh["enhanced_rgb"], full_transform)
    t_seg = time.perf_counter() - t_seg0

    # (b) Segmentation Only (treat all non-tiny segments as parcel candidates)
    t1 = time.perf_counter()
    seg_only_masks = []
    for i, m in enumerate(seg_res.masks):
        item = dict(m)
        item.update(
            {
                "segment_id": f"SEGONLY-{i + 1:04d}",
                "land_class": "building",
                "rf_confidence": float(m.get("score", 0.6)),
                "is_parcel_candidate": True,
            }
        )
        seg_only_masks.append(item)
    vec_b = vectorize_classified_segments(seg_only_masks, full_transform, crs, config)
    t_b = round(t_seg + (time.perf_counter() - t1), 3)
    results.append(
        {
            "experiment": "segmentation_only",
            "label": f"(b) Segmentation Only ({seg_res.execution_mode})",
            "runtime_sec": t_b,
            "parcel_count": int(len(vec_b.parcels_gdf)),
            "execution_mode": seg_res.execution_mode,
            "sam_used": seg_res.sam_used,
            "evaluation": evaluate_against_ground_truth(vec_b.parcels_gdf, ground_truth_gdf),
        }
    )

    # (c) Segmentation + RF
    t2 = time.perf_counter()
    clf = SegmentClassifier(model_path=config.rf_model_path, seed=config.seed, n_estimators=config.rf_n_estimators)
    cls_res = clf.classify_segments(rgb, seg_res.masks, pixel_size_m=px_m, ndsm=ndsm)
    vec_c = vectorize_classified_segments(cls_res.classified_masks, full_transform, crs, config)
    t_c = round(t_seg + (time.perf_counter() - t2), 3)
    results.append(
        {
            "experiment": "segmentation_plus_rf",
            "label": f"(c) Segmentation + RF ({seg_res.execution_mode})",
            "runtime_sec": t_c,
            "parcel_count": int(len(vec_c.parcels_gdf)),
            "execution_mode": seg_res.execution_mode,
            "sam_used": seg_res.sam_used,
            "evaluation": evaluate_against_ground_truth(vec_c.parcels_gdf, ground_truth_gdf),
        }
    )

    # (d) Full System + Ablations (with/without occlusion, ICP, LSA)
    ablation_configs = [
        ("full_system", "(d) Full System (Seg+RF+Occlusion+ICP+LSA)", True, True, True),
        ("ablation_no_occlusion", "Ablation: Without Occlusion Recovery", False, True, True),
        ("ablation_no_icp", "Ablation: Without ICP (Coarse+LSA)", True, False, True),
        ("ablation_no_lsa", "Ablation: Without LSA (Coarse+ICP)", True, True, False),
    ]

    for exp_key, exp_label, use_occ, use_icp, use_lsa in ablation_configs:
        t3 = time.perf_counter()
        sub_cfg = config.model_copy(
            update={"use_occlusion_recovery": use_occ, "use_icp": use_icp, "use_lsa": use_lsa}
        )
        occ_res = analyze_boundaries_and_occlusions(
            parcels_gdf=vec_c.parcels_gdf,
            rgb=rgb,
            edge_map=enh["edge_map"],
            full_transform=full_transform,
            crs=crs,
            config=sub_cfg,
            existing_cadastral_gdf=legacy_gdf,
            ndsm=ndsm,
        )
        align_summary = None
        if legacy_gdf is not None and len(legacy_gdf) > 0:
            al_res = align_legacy_to_ai(legacy_gdf, vec_c.parcels_gdf, sub_cfg)
            align_summary = {
                "pre_mean_displacement_m": al_res.pre_mean_displacement_m,
                "post_mean_displacement_m": al_res.post_mean_displacement_m,
                "pre_rmse_m": al_res.pre_rmse_m,
                "post_rmse_m": al_res.post_rmse_m,
                "outliers_suppressed": al_res.outliers_suppressed,
            }
        t_d = round(t_seg + (time.perf_counter() - t3), 3)
        results.append(
            {
                "experiment": exp_key,
                "label": exp_label,
                "runtime_sec": t_d,
                "parcel_count": int(len(vec_c.parcels_gdf)),
                "execution_mode": seg_res.execution_mode,
                "sam_used": seg_res.sam_used,
                "toggles": {"use_occlusion_recovery": use_occ, "use_icp": use_icp, "use_lsa": use_lsa},
                "uncertainty_summary": occ_res.uncertainty_summary,
                "alignment_summary": align_summary,
                "evaluation": evaluate_against_ground_truth(vec_c.parcels_gdf, ground_truth_gdf),
            }
        )

    return {
        "ground_truth_provided": ground_truth_gdf is not None and len(ground_truth_gdf) > 0,
        "execution_mode": seg_res.execution_mode,
        "sam_used": seg_res.sam_used,
        "fallback_reason": seg_res.fallback_reason,
        "experiments": results,
    }
