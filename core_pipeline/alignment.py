"""Module 4: GCP Georeferencing, Coarse Alignment, ICP, and Hierarchical Least Squares Adjustment."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import geopandas as gpd
import numpy as np
import rasterio
from pyproj import CRS
from rasterio.transform import Affine
from scipy.spatial import cKDTree
from shapely.affinity import affine_transform
from shapely.geometry import LineString

from .config import BoundaryState, PipelineConfig, sanitize_gtiff_profile


@dataclass
class GeoreferenceResult:
    """Result of GCP-based raster georeferencing and held-out checkpoint RMSE validation."""

    output_raster_path: str
    crs: str
    affine_transform: List[float]
    gcp_count: int
    checkpoint_count: int
    gcp_rmse_m: float
    checkpoint_rmse_x_m: Optional[float]
    checkpoint_rmse_y_m: Optional[float]
    checkpoint_rmse_xy_m: Optional[float]
    residuals: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class AlignmentResult:
    """Outputs of multi-stage cadastral alignment (Coarse -> ICP -> Hierarchical LSA)."""

    adjusted_legacy_gdf: gpd.GeoDataFrame
    displacement_vectors_gdf: gpd.GeoDataFrame
    stage_logs: List[Dict[str, Any]] = field(default_factory=list)
    pre_mean_displacement_m: float = 0.0
    post_mean_displacement_m: float = 0.0
    pre_rmse_m: float = 0.0
    post_rmse_m: float = 0.0
    final_matrix_2x3: List[float] = field(default_factory=lambda: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0])
    icp_convergence_history: List[Dict[str, Any]] = field(default_factory=list)
    outliers_suppressed: int = 0


def georeference_raster_with_gcps(
    input_raster_path: str | Path,
    output_raster_path: str | Path,
    gcps: List[Dict[str, float]],
    target_crs: str,
) -> GeoreferenceResult:
    """Fit a 2D affine geotransform from pixel (col, row) <-> world (x, y) GCPs.

    GCP dicts must contain: pixel_x, pixel_y, world_x, world_y, and optional is_checkpoint (bool).
    """
    train_gcps = [g for g in gcps if not g.get("is_checkpoint", False)]
    checkpoints = [g for g in gcps if g.get("is_checkpoint", False)]

    if len(train_gcps) < 3:
        raise ValueError("At least 3 non-checkpoint GCPs are required to fit an affine geotransform.")

    src_pts = np.array([[g["pixel_x"], g["pixel_y"], 1.0] for g in train_gcps], dtype=np.float64)
    dst_x = np.array([g["world_x"] for g in train_gcps], dtype=np.float64)
    dst_y = np.array([g["world_y"] for g in train_gcps], dtype=np.float64)

    coef_x, _, _, _ = np.linalg.lstsq(src_pts, dst_x, rcond=None)
    coef_y, _, _, _ = np.linalg.lstsq(src_pts, dst_y, rcond=None)
    # Affine(a, b, c, d, e, f): x' = a*col + b*row + c; y' = d*col + e*row + f
    affine = Affine(
        float(coef_x[0]),
        float(coef_x[1]),
        float(coef_x[2]),
        float(coef_y[0]),
        float(coef_y[1]),
        float(coef_y[2]),
    )
    if abs(affine.determinant) < 1e-12 or abs(affine.a) < 1e-12 or abs(affine.e) < 1e-12:
        raise ValueError(
            "GCP coordinates or pixel clicks are collinear/degenerate. "
            "Place at least 3 well-separated points forming a triangle with distinct X/Y ground coordinates."
        )

    pred_x = src_pts @ coef_x
    pred_y = src_pts @ coef_y
    gcp_errs = np.sqrt((pred_x - dst_x) ** 2 + (pred_y - dst_y) ** 2)
    gcp_rmse = float(np.sqrt(np.mean(gcp_errs**2)))

    residuals: List[Dict[str, Any]] = []
    for idx, g in enumerate(train_gcps):
        residuals.append(
            {
                "id": g.get("label", f"GCP-{idx + 1}"),
                "is_checkpoint": False,
                "dx_m": round(float(pred_x[idx] - dst_x[idx]), 4),
                "dy_m": round(float(pred_y[idx] - dst_y[idx]), 4),
                "error_m": round(float(gcp_errs[idx]), 4),
            }
        )

    cp_rmse_x = cp_rmse_y = cp_rmse_xy = None
    if checkpoints:
        cp_src = np.array([[g["pixel_x"], g["pixel_y"], 1.0] for g in checkpoints], dtype=np.float64)
        cp_dx = (cp_src @ coef_x) - np.array([g["world_x"] for g in checkpoints], dtype=np.float64)
        cp_dy = (cp_src @ coef_y) - np.array([g["world_y"] for g in checkpoints], dtype=np.float64)
        cp_rmse_x = round(float(np.sqrt(np.mean(cp_dx**2))), 4)
        cp_rmse_y = round(float(np.sqrt(np.mean(cp_dy**2))), 4)
        cp_rmse_xy = round(float(np.sqrt(np.mean(cp_dx**2 + cp_dy**2))), 4)
        for idx, g in enumerate(checkpoints):
            residuals.append(
                {
                    "id": g.get("label", f"CHK-{idx + 1}"),
                    "is_checkpoint": True,
                    "dx_m": round(float(cp_dx[idx]), 4),
                    "dy_m": round(float(cp_dy[idx]), 4),
                    "error_m": round(float(math.hypot(cp_dx[idx], cp_dy[idx])), 4),
                }
            )

    out_path = Path(output_raster_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    crs_obj = CRS.from_user_input(target_crs)

    with rasterio.open(input_raster_path) as src:
        profile = sanitize_gtiff_profile(src.profile)
        profile.update(
            {
                "driver": "GTiff",
                "crs": crs_obj,
                "transform": affine,
                "compress": "deflate",
            }
        )
        with rasterio.open(out_path, "w", **profile) as dst:
            dst.write(src.read())

    return GeoreferenceResult(
        output_raster_path=str(out_path),
        crs=crs_obj.to_string(),
        affine_transform=list(affine)[:6],
        gcp_count=len(train_gcps),
        checkpoint_count=len(checkpoints),
        gcp_rmse_m=round(gcp_rmse, 4),
        checkpoint_rmse_x_m=cp_rmse_x,
        checkpoint_rmse_y_m=cp_rmse_y,
        checkpoint_rmse_xy_m=cp_rmse_xy,
        residuals=residuals,
    )


def _sample_boundary_points(gdf: gpd.GeoDataFrame, spacing_m: float = 0.8) -> np.ndarray:
    """Densify exterior boundaries of polygons into an (N, 2) point cloud."""
    pts: List[Tuple[float, float]] = []
    for geom in gdf.geometry:
        if geom is None or geom.is_empty:
            continue
        boundary = geom.boundary
        if boundary.is_empty:
            continue
        lines = [boundary] if boundary.geom_type == "LineString" else list(getattr(boundary, "geoms", []))
        for line in lines:
            if line.length <= 0:
                continue
            n_steps = max(int(line.length / spacing_m), 4)
            n_steps = min(n_steps, 200)
            for d in np.linspace(0.0, line.length, n_steps, endpoint=False):
                p = line.interpolate(float(d))
                pts.append((float(p.x), float(p.y)))
    return np.array(pts, dtype=np.float64) if pts else np.empty((0, 2), dtype=np.float64)


def _apply_matrix_to_points(pts: np.ndarray, M: np.ndarray) -> np.ndarray:
    """Apply 3x3 homogeneous affine matrix M to (N, 2) points."""
    if len(pts) == 0:
        return pts
    hom = np.hstack([pts, np.ones((len(pts), 1), dtype=np.float64)])
    return (hom @ M.T)[:, :2]


def _apply_matrix_to_gdf(gdf: gpd.GeoDataFrame, M: np.ndarray) -> gpd.GeoDataFrame:
    """Apply 3x3 homogeneous affine matrix M to all geometries in a GeoDataFrame."""
    # shapely.affinity.affine_transform expects [a, b, d, e, xoff, yoff]
    params = [float(M[0, 0]), float(M[0, 1]), float(M[1, 0]), float(M[1, 1]), float(M[0, 2]), float(M[1, 2])]
    out = gdf.copy()
    out["geometry"] = out.geometry.apply(lambda g: affine_transform(g, params) if g is not None and not g.is_empty else g)
    return out


def _umeyama_similarity(src: np.ndarray, dst: np.ndarray, allow_scale: bool = True) -> np.ndarray:
    """Compute optimal 2D similarity/rigid transform matrix (3x3) mapping src -> dst."""
    if len(src) < 2:
        t = np.mean(dst - src, axis=0) if len(src) == 1 else np.zeros(2)
        M = np.eye(3, dtype=np.float64)
        M[0, 2], M[1, 2] = t[0], t[1]
        return M

    mu_s = np.mean(src, axis=0)
    mu_d = np.mean(dst, axis=0)
    sc = src - mu_s
    dc = dst - mu_d

    cov = (dc.T @ sc) / len(src)
    U, S, Vt = np.linalg.svd(cov)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = U @ Vt

    if allow_scale:
        var_s = float(np.mean(np.sum(sc**2, axis=1)))
        scale = float(np.sum(S) / max(var_s, 1e-9))
        # Constrain scale to physically plausible range [0.97, 1.03]
        scale = float(np.clip(scale, 0.97, 1.03))
    else:
        scale = 1.0

    t = mu_d - scale * (R @ mu_s)
    M = np.eye(3, dtype=np.float64)
    M[:2, :2] = scale * R
    M[:2, 2] = t
    return M


def _fit_affine_lsa(
    src: np.ndarray,
    dst: np.ndarray,
    weights: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Solve 6-parameter weighted Least Squares Adjustment: (A^T W A) x = A^T W l."""
    n = len(src)
    if n < 3:
        M = _umeyama_similarity(src, dst, allow_scale=False)
        res = np.linalg.norm(_apply_matrix_to_points(src, M) - dst, axis=1)
        return M, res

    w = np.ones(n, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    W_sqrt = np.sqrt(np.clip(w, 1e-6, None))[:, None]

    A = np.column_stack([src[:, 0], src[:, 1], np.ones(n, dtype=np.float64)])
    Aw = A * W_sqrt
    lx = dst[:, 0] * W_sqrt[:, 0]
    ly = dst[:, 1] * W_sqrt[:, 0]

    px, _, _, _ = np.linalg.lstsq(Aw, lx, rcond=None)
    py, _, _, _ = np.linalg.lstsq(Aw, ly, rcond=None)

    M = np.array(
        [
            [px[0], px[1], px[2]],
            [py[0], py[1], py[2]],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    pred = _apply_matrix_to_points(src, M)
    residuals = np.linalg.norm(pred - dst, axis=1)
    return M, residuals


def _evaluate_correspondence_errors(
    src_pts: np.ndarray,
    target_tree: cKDTree,
    target_pts: np.ndarray,
    max_dist: float,
    trim_quantile: float = 0.75,
) -> Tuple[float, float, np.ndarray, np.ndarray]:
    if len(src_pts) == 0 or len(target_pts) == 0:
        return 0.0, 0.0, np.empty(0, dtype=bool), np.empty(0, dtype=np.float64)
    dists, idxs = target_tree.query(src_pts, k=1)
    within_max = dists <= max_dist
    if not within_max.any():
        return float(np.mean(dists)), float(np.sqrt(np.mean(dists**2))), within_max, idxs
    # Trimmed correspondence mask (keeps closest trim_quantile fraction within max_dist for robustness)
    cutoff = float(np.quantile(dists[within_max], trim_quantile))
    valid = within_max & (dists <= max(cutoff, 0.25))
    v_dists = dists[valid]
    return float(np.mean(v_dists)), float(np.sqrt(np.mean(v_dists**2))), valid, idxs


def align_legacy_to_ai(
    legacy_gdf: gpd.GeoDataFrame,
    ai_parcels_gdf: gpd.GeoDataFrame,
    config: PipelineConfig,
) -> AlignmentResult:
    """Perform Coarse -> ICP -> Hierarchical LSA alignment of legacy cadastral parcels to AI boundaries."""
    if len(legacy_gdf) == 0 or len(ai_parcels_gdf) == 0:
        out = legacy_gdf.copy()
        out["boundary_state"] = BoundaryState.AUTO_ADJUSTED.value
        empty_vec = gpd.GeoDataFrame(
            columns=["parcel_id", "displacement_m", "dx_m", "dy_m", "geometry"],
            geometry="geometry",
            crs=legacy_gdf.crs,
        )
        return AlignmentResult(adjusted_legacy_gdf=out, displacement_vectors_gdf=empty_vec)

    src_pts_orig = _sample_boundary_points(legacy_gdf, spacing_m=0.8)
    dst_pts = _sample_boundary_points(ai_parcels_gdf, spacing_m=0.8)
    if len(src_pts_orig) == 0 or len(dst_pts) == 0:
        out = legacy_gdf.copy()
        out["boundary_state"] = BoundaryState.AUTO_ADJUSTED.value
        empty_vec = gpd.GeoDataFrame(
            columns=["parcel_id", "displacement_m", "dx_m", "dy_m", "geometry"],
            geometry="geometry",
            crs=legacy_gdf.crs,
        )
        return AlignmentResult(adjusted_legacy_gdf=out, displacement_vectors_gdf=empty_vec)

    dst_tree = cKDTree(dst_pts)
    pre_mean, pre_rmse, _, _ = _evaluate_correspondence_errors(
        src_pts_orig, dst_tree, dst_pts, config.icp_max_correspondence_m
    )

    stage_logs: List[Dict[str, Any]] = []
    M_total = np.eye(3, dtype=np.float64)
    best_M = M_total.copy()
    best_rmse = pre_rmse

    # ------------------------------------------------------------------
    # Stage (ii): Coarse Centroid / Block Alignment
    # ------------------------------------------------------------------
    leg_centroids = np.array([[g.centroid.x, g.centroid.y] for g in legacy_gdf.geometry if g is not None and not g.is_empty])
    ai_centroids = np.array([[g.centroid.x, g.centroid.y] for g in ai_parcels_gdf.geometry if g is not None and not g.is_empty])

    if len(leg_centroids) > 0 and len(ai_centroids) > 0:
        shift = np.median(ai_centroids, axis=0) - np.median(leg_centroids, axis=0)
        M_coarse = np.eye(3, dtype=np.float64)
        if np.linalg.norm(shift) > 0.35:
            M_coarse[0, 2], M_coarse[1, 2] = shift[0], shift[1]
        M_cand = M_coarse @ M_total
        pts_coarse = _apply_matrix_to_points(src_pts_orig, M_cand)
        c_mean, c_rmse, _, _ = _evaluate_correspondence_errors(
            pts_coarse, dst_tree, dst_pts, config.icp_max_correspondence_m
        )
        if c_rmse <= best_rmse + 1e-4:
            M_total = M_cand
            best_M = M_total.copy()
            best_rmse = c_rmse
        stage_logs.append(
            {
                "stage": "coarse_centroid_shift",
                "matrix": M_total.tolist(),
                "pre_mean_displacement_m": round(pre_mean, 4),
                "post_mean_displacement_m": round(c_mean if c_rmse <= best_rmse + 1e-4 else pre_mean, 4),
                "rmse_m": round(best_rmse, 4),
                "notes": f"Initial median shift dx={shift[0]:.3f}m, dy={shift[1]:.3f}m",
            }
        )

    # ------------------------------------------------------------------
    # Stage (iii): Fine ICP (Point-to-Boundary Registration)
    # ------------------------------------------------------------------
    icp_history: List[Dict[str, Any]] = []
    if config.use_icp and config.alignment_method in {"coarse_icp_lsa", "icp_only"}:
        prev_rmse = best_rmse
        pts_cur = _apply_matrix_to_points(src_pts_orig, M_total)
        for it in range(1, config.icp_max_iterations + 1):
            mean_d, rmse_d, valid, idxs = _evaluate_correspondence_errors(
                pts_cur, dst_tree, dst_pts, config.icp_max_correspondence_m
            )
            icp_history.append({"iteration": it, "mean_dist_m": round(mean_d, 4), "rmse_m": round(rmse_d, 4), "inliers": int(valid.sum())})
            if valid.sum() < 4:
                break
            M_step = _umeyama_similarity(pts_cur[valid], dst_pts[idxs[valid]], allow_scale=True)
            M_cand = M_step @ M_total
            pts_cand = _apply_matrix_to_points(src_pts_orig, M_cand)
            _, cand_rmse, _, _ = _evaluate_correspondence_errors(
                pts_cand, dst_tree, dst_pts, config.icp_max_correspondence_m
            )
            if cand_rmse <= best_rmse + 1e-4:
                M_total = M_cand
                best_M = M_total.copy()
                best_rmse = cand_rmse
                pts_cur = pts_cand
            else:
                break
            if abs(prev_rmse - cand_rmse) < config.icp_tolerance:
                break
            prev_rmse = cand_rmse

        icp_mean, icp_rmse, _, _ = _evaluate_correspondence_errors(
            _apply_matrix_to_points(src_pts_orig, M_total), dst_tree, dst_pts, config.icp_max_correspondence_m
        )
        stage_logs.append(
            {
                "stage": "icp_fine_registration",
                "matrix": M_total.tolist(),
                "iterations": len(icp_history),
                "post_mean_displacement_m": round(icp_mean, 4),
                "rmse_m": round(icp_rmse, 4),
                "notes": "Point-to-boundary trimmed KDTree ICP with monotonic RMSE guard",
            }
        )

    # ------------------------------------------------------------------
    # Stage (iv): Hierarchical Least Squares Adjustment (3 Levels)
    # ------------------------------------------------------------------
    outliers_suppressed = 0
    if config.use_lsa and config.alignment_method == "coarse_icp_lsa":
        pts_cur = _apply_matrix_to_points(src_pts_orig, M_total)
        _, _, valid, idxs = _evaluate_correspondence_errors(pts_cur, dst_tree, dst_pts, config.icp_max_correspondence_m)
        if valid.sum() >= 6:
            s_pts = pts_cur[valid]
            t_pts = dst_pts[idxs[valid]]

            # Level 1: Initial unweighted 6-param LSA
            M_l1, res_l1 = _fit_affine_lsa(s_pts, t_pts)
            M_cand1 = M_l1 @ M_total
            l1_mean, l1_rmse, _, _ = _evaluate_correspondence_errors(
                _apply_matrix_to_points(src_pts_orig, M_cand1), dst_tree, dst_pts, config.icp_max_correspondence_m
            )
            if l1_rmse <= best_rmse + 1e-4:
                M_total = M_cand1
                best_M = M_total.copy()
                best_rmse = l1_rmse
            stage_logs.append(
                {
                    "stage": "lsa_level_1_initial",
                    "matrix": M_total.tolist(),
                    "post_mean_displacement_m": round(l1_mean, 4),
                    "rmse_m": round(l1_rmse, 4),
                    "notes": "Unweighted 6-parameter affine Least Squares Adjustment",
                }
            )

            # Level 2: Huber IRLS residual-weighted refinement
            s_pts_l2 = _apply_matrix_to_points(src_pts_orig, M_total)[valid]
            res_cur = np.linalg.norm(s_pts_l2 - t_pts, axis=1)
            huber_c = max(float(np.median(res_cur)) * 1.5, 0.25)
            weights_l2 = np.where(res_cur <= huber_c, 1.0, huber_c / np.maximum(res_cur, 1e-6))
            M_l2, _ = _fit_affine_lsa(s_pts_l2, t_pts, weights=weights_l2)
            M_cand2 = M_l2 @ M_total
            l2_mean, l2_rmse, _, _ = _evaluate_correspondence_errors(
                _apply_matrix_to_points(src_pts_orig, M_cand2), dst_tree, dst_pts, config.icp_max_correspondence_m
            )
            if l2_rmse <= best_rmse + 1e-4:
                M_total = M_cand2
                best_M = M_total.copy()
                best_rmse = l2_rmse
            stage_logs.append(
                {
                    "stage": "lsa_level_2_weighted_irls",
                    "matrix": M_total.tolist(),
                    "post_mean_displacement_m": round(l2_mean, 4),
                    "rmse_m": round(l2_rmse, 4),
                    "notes": f"Huber IRLS weighting (threshold={huber_c:.3f}m)",
                }
            )

            # Level 3: Outlier detection & suppression (|v_i| > k * sigma_0)
            s_pts_l3 = _apply_matrix_to_points(src_pts_orig, M_total)[valid]
            res_l3_in = np.linalg.norm(s_pts_l3 - t_pts, axis=1)
            sigma_0 = max(float(np.std(res_l3_in)), 0.08)
            inlier_mask = res_l3_in <= (config.lsa_outlier_sigma * sigma_0)
            outliers_suppressed = int((~inlier_mask).sum())
            if inlier_mask.sum() >= 6:
                M_l3, _ = _fit_affine_lsa(s_pts_l3[inlier_mask], t_pts[inlier_mask])
                M_cand3 = M_l3 @ M_total
                l3_mean, l3_rmse, _, _ = _evaluate_correspondence_errors(
                    _apply_matrix_to_points(src_pts_orig, M_cand3), dst_tree, dst_pts, config.icp_max_correspondence_m
                )
                if l3_rmse <= best_rmse + 1e-4:
                    M_total = M_cand3
                    best_M = M_total.copy()
                    best_rmse = l3_rmse
                stage_logs.append(
                    {
                        "stage": "lsa_level_3_outlier_suppression",
                        "matrix": M_total.tolist(),
                        "outliers_suppressed": outliers_suppressed,
                        "post_mean_displacement_m": round(l3_mean, 4),
                        "rmse_m": round(l3_rmse, 4),
                        "notes": f"Data-snooping outlier filter (> {config.lsa_outlier_sigma}*sigma_0)",
                    }
                )

    M_total = best_M
    adjusted_gdf = _apply_matrix_to_gdf(legacy_gdf, M_total)
    adjusted_gdf["boundary_state"] = BoundaryState.AUTO_ADJUSTED.value

    pts_final = _apply_matrix_to_points(src_pts_orig, M_total)
    post_mean, post_rmse, _, _ = _evaluate_correspondence_errors(
        pts_final, dst_tree, dst_pts, config.icp_max_correspondence_m
    )

    # Generate displacement vectors per legacy parcel (pre-alignment -> post-alignment centroid shift)
    vec_records: List[Dict[str, Any]] = []
    for idx in range(len(legacy_gdf)):
        g_old = legacy_gdf.iloc[idx].geometry
        g_new = adjusted_gdf.iloc[idx].geometry
        if g_old is None or g_new is None or g_old.is_empty or g_new.is_empty:
            continue
        c1, c2 = g_old.centroid, g_new.centroid
        dx = float(c2.x - c1.x)
        dy = float(c2.y - c1.y)
        dist = math.hypot(dx, dy)
        pid = str(legacy_gdf.iloc[idx].get("parcel_id", f"LEG-{idx + 1:04d}"))
        vec_records.append(
            {
                "parcel_id": pid,
                "dx_m": round(dx, 4),
                "dy_m": round(dy, 4),
                "displacement_m": round(dist, 4),
                "geometry": LineString([(c1.x, c1.y), (c2.x, c2.y)]) if dist > 1e-4 else LineString([(c1.x, c1.y), (c1.x + 1e-4, c1.y)]),
            }
        )

    disp_gdf = (
        gpd.GeoDataFrame(vec_records, geometry="geometry", crs=legacy_gdf.crs)
        if vec_records
        else gpd.GeoDataFrame(columns=["parcel_id", "dx_m", "dy_m", "displacement_m", "geometry"], geometry="geometry", crs=legacy_gdf.crs)
    )

    matrix_2x3 = [
        round(float(M_total[0, 0]), 6),
        round(float(M_total[0, 1]), 6),
        round(float(M_total[0, 2]), 6),
        round(float(M_total[1, 0]), 6),
        round(float(M_total[1, 1]), 6),
        round(float(M_total[1, 2]), 6),
    ]

    return AlignmentResult(
        adjusted_legacy_gdf=adjusted_gdf,
        displacement_vectors_gdf=disp_gdf,
        stage_logs=stage_logs,
        pre_mean_displacement_m=round(pre_mean, 4),
        post_mean_displacement_m=round(post_mean, 4),
        pre_rmse_m=round(pre_rmse, 4),
        post_rmse_m=round(post_rmse, 4),
        final_matrix_2x3=matrix_2x3,
        icp_convergence_history=icp_history,
        outliers_suppressed=outliers_suppressed,
    )
