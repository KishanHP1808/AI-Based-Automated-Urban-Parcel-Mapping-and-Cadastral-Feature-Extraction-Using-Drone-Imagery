"""Module 3: Occlusion-Aware Boundary Recovery, Uncertainty Scoring & Warning Generation."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import cv2
import geopandas as gpd
import numpy as np
from rasterio.features import shapes
from rasterio.transform import Affine
from shapely.geometry import LineString, Polygon, shape
from shapely.ops import unary_union

from .config import BoundaryState, PipelineConfig


CONFIDENCE_FORMULA_DOC = (
    "Heuristic confidence (0-1) = 0.40*edge_gradient_support + 0.30*(1 - occlusion_overlap_fraction) "
    "+ 0.20*rf_classification_certainty + 0.10*geometric_regularity. "
    "Inferred bridge segments under occluders are strictly capped at <= 0.48 and flagged requires_human_review=True."
)


@dataclass
class OcclusionAnalysisResult:
    """Outputs of occlusion detection, boundary confidence scoring, and inferred bridges."""

    occluder_gdf: gpd.GeoDataFrame
    boundaries_gdf: gpd.GeoDataFrame
    inferred_bridges_gdf: gpd.GeoDataFrame
    uncertainty_summary: Dict[str, Any] = field(default_factory=dict)


def detect_occluder_masks(
    rgb: np.ndarray,
    full_transform: Affine,
    crs: str,
    config: PipelineConfig,
    ndsm: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, gpd.GeoDataFrame]:
    """Detect vegetation canopy (ExG/VARI), dark shadows, and optional nDSM roof overhangs."""
    rgb_f = rgb.astype(np.float32) / 255.0
    r, g, b = rgb_f[:, :, 0], rgb_f[:, :, 1], rgb_f[:, :, 2]

    exg = 2.0 * g - r - b
    vari = (g - r) / (g + r - b + 1e-5)
    veg_canopy_mask = (exg > config.exg_threshold) & (vari > config.vari_threshold)

    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    shadow_mask = (hsv[:, :, 2] < config.shadow_v_threshold) & (hsv[:, :, 1] < 185)

    # Clean noise speckles
    kernel = np.ones((5, 5), np.uint8)
    veg_clean = cv2.morphologyEx(veg_canopy_mask.astype(np.uint8), cv2.MORPH_OPEN, kernel)
    veg_clean = cv2.morphologyEx(veg_clean, cv2.MORPH_CLOSE, kernel)

    shadow_clean = cv2.morphologyEx(shadow_mask.astype(np.uint8), cv2.MORPH_OPEN, kernel)

    overhang_clean = np.zeros_like(veg_clean)
    if ndsm is not None:
        overhang_clean = (ndsm > config.ndsm_overhang_threshold_m).astype(np.uint8)
        overhang_clean = cv2.morphologyEx(overhang_clean, cv2.MORPH_OPEN, kernel)

    combined_mask = ((veg_clean > 0) | (shadow_clean > 0) | (overhang_clean > 0)).astype(np.uint8)

    records: List[Dict[str, Any]] = []
    for reason, mask_arr in [
        ("tree_canopy", veg_clean),
        ("shadow", shadow_clean),
        ("roof_overhang", overhang_clean),
    ]:
        if not mask_arr.any():
            continue
        for geom_dict, val in shapes(mask_arr, mask=(mask_arr > 0), transform=full_transform):
            if int(val) != 1:
                continue
            poly = shape(geom_dict).simplify(0.3, preserve_topology=True)
            if poly.is_empty or poly.area < 4.0:
                continue
            records.append(
                {
                    "occlusion_reason": reason,
                    "area_sqm": round(float(poly.area), 3),
                    "geometry": poly,
                }
            )

    gdf = (
        gpd.GeoDataFrame(records, geometry="geometry", crs=crs)
        if records
        else gpd.GeoDataFrame(columns=["occlusion_reason", "area_sqm", "geometry"], geometry="geometry", crs=crs)
    )
    return combined_mask, gdf


def _sample_edge_gradient_support(
    line: LineString,
    edge_map: np.ndarray,
    full_transform: Affine,
    *,
    _edge_dilated: Optional[np.ndarray] = None,
    _inv_t: Optional[Affine] = None,
) -> float:
    """Sample Scharr edge magnitude along a boundary LineString (0-1 normalized)."""
    if line.is_empty or line.length <= 0:
        return 0.0
    inv_t = _inv_t if _inv_t is not None else ~full_transform
    h, w = edge_map.shape[:2]
    n_samples = min(max(int(line.length / 0.5), 5), 120)

    if len(line.coords) == 2 and _edge_dilated is not None:
        (x0, y0), (x1, y1) = line.coords[0][:2], line.coords[1][:2]
        c0, r0 = inv_t @ (x0, y0)
        c1, r1 = inv_t @ (x1, y1)
        ts = np.linspace(0.0, 1.0, n_samples, dtype=np.float64)
        cols = np.rint(c0 + ts * (c1 - c0)).astype(np.int32)
        rows = np.rint(r0 + ts * (r1 - r0)).astype(np.int32)
        valid = (rows >= 1) & (rows < h - 1) & (cols >= 1) & (cols < w - 1)
        if not valid.any():
            return 0.35
        return float(np.clip(float(_edge_dilated[rows[valid], cols[valid]].mean()) * 1.4, 0.0, 1.0))

    vals: List[float] = []
    for d in np.linspace(0.0, line.length, n_samples):
        pt = line.interpolate(float(d))
        col, row = inv_t @ (pt.x, pt.y)
        r_i = int(round(row))
        c_i = int(round(col))
        if 1 <= r_i < h - 1 and 1 <= c_i < w - 1:
            local_max = (
                float(_edge_dilated[r_i, c_i])
                if _edge_dilated is not None
                else float(edge_map[r_i - 1 : r_i + 2, c_i - 1 : c_i + 2].max()) / 255.0
            )
            vals.append(local_max)
    if not vals:
        return 0.35
    return float(np.clip(np.mean(vals) * 1.4, 0.0, 1.0))


def _status_from_confidence(conf: float, is_occluded: bool, threshold: float = 0.55) -> str:
    if is_occluded:
        return "occluded"
    if conf >= 0.78:
        return "high"
    if conf >= threshold:
        return "medium"
    return "low"


def _segment_direction(p1: Tuple[float, float], p2: Tuple[float, float]) -> np.ndarray:
    v = np.array([p2[0] - p1[0], p2[1] - p1[1]], dtype=np.float64)
    norm = float(np.linalg.norm(v))
    return v / max(norm, 1e-9)


def analyze_boundaries_and_occlusions(
    parcels_gdf: gpd.GeoDataFrame,
    rgb: np.ndarray,
    edge_map: np.ndarray,
    full_transform: Affine,
    crs: str,
    config: PipelineConfig,
    existing_cadastral_gdf: Optional[gpd.GeoDataFrame] = None,
    ndsm: Optional[np.ndarray] = None,
) -> OcclusionAnalysisResult:
    """Decompose parcel boundaries into observed vs occluded segments and compute heuristic confidence."""
    combined_mask, occluder_gdf = detect_occluder_masks(
        rgb=rgb,
        full_transform=full_transform,
        crs=crs,
        config=config,
        ndsm=ndsm,
    )
    occluder_union = unary_union(occluder_gdf.geometry) if len(occluder_gdf) > 0 else None
    occluder_sindex = occluder_gdf.sindex if len(occluder_gdf) > 0 else None
    edge_dilated = cv2.dilate(edge_map, np.ones((3, 3), np.uint8)).astype(np.float32) * (1.0 / 255.0)
    inv_t = ~full_transform

    boundary_records: List[Dict[str, Any]] = []
    bridge_records: List[Dict[str, Any]] = []
    seg_counter = 0

    for _, row in parcels_gdf.iterrows():
        poly: Polygon = row.geometry
        if poly is None or poly.is_empty:
            continue
        coords = list(poly.exterior.coords)
        rf_conf = float(row.get("rf_confidence", 0.65))
        parcel_id = row.get("parcel_id", "UNKNOWN")
        block_id = row.get("block_id", "BLOCK-01")

        # Keep track of occluded segments to generate optional collinear bridge warnings
        occluded_segments: List[Tuple[Tuple[float, float], Tuple[float, float], str]] = []

        for i in range(len(coords) - 1):
            p1 = (float(coords[i][0]), float(coords[i][1]))
            p2 = (float(coords[i + 1][0]), float(coords[i + 1][1]))
            seg = LineString([p1, p2])
            if seg.length < 0.2:
                continue

            seg_counter += 1
            occ_frac = 0.0
            occ_reason = None
            if occluder_sindex is not None:
                cand_idx = list(occluder_sindex.intersection(seg.bounds))
                if cand_idx:
                    cand_gdf = occluder_gdf.iloc[cand_idx]
                    hits = cand_gdf[cand_gdf.intersects(seg)]
                    if len(hits) > 0:
                        local_union = unary_union(hits.geometry) if len(hits) > 1 else hits.iloc[0].geometry
                        inter_len = seg.intersection(local_union).length
                        occ_frac = float(np.clip(inter_len / max(seg.length, 1e-6), 0.0, 1.0))
                        if occ_frac > 0.18:
                            occ_reason = str(hits.iloc[0]["occlusion_reason"])

            edge_support = _sample_edge_gradient_support(
                seg,
                edge_map,
                full_transform,
                _edge_dilated=edge_dilated,
                _inv_t=inv_t,
            )
            regularity = 0.85 if seg.length >= 2.0 else 0.55

            is_occluded = occ_frac > 0.25
            conf = 0.40 * edge_support + 0.30 * (1.0 - occ_frac) + 0.20 * rf_conf + 0.10 * regularity
            conf = float(np.clip(conf, 0.05, 0.98))

            if is_occluded:
                # Strictly cap heuristic confidence for occluded segments
                conf = min(conf, 0.48)
                b_state = BoundaryState.INFERRED_OCCLUDED.value
                occluded_segments.append((p1, p2, occ_reason or "occluded"))
            else:
                b_state = BoundaryState.AI_DETECTED.value

            status = _status_from_confidence(conf, is_occluded, config.low_confidence_threshold)

            boundary_records.append(
                {
                    "boundary_id": f"BND-{seg_counter:05d}",
                    "parcel_id": parcel_id,
                    "block_id": block_id,
                    "boundary_state": b_state,
                    "confidence_score": round(conf, 4),
                    "confidence_status": status,
                    "edge_support": round(edge_support, 4),
                    "occlusion_overlap": round(occ_frac, 4),
                    "is_occluded": is_occluded,
                    "occlusion_reason": occ_reason,
                    "requires_human_review": bool(is_occluded or conf < config.low_confidence_threshold),
                    "length_m": round(float(seg.length), 3),
                    "geometry": seg,
                }
            )

        # Optional candidate bridge segments across occluded spans (clearly marked inferred_occluded)
        if config.use_occlusion_recovery and occluded_segments:
            legacy_prior = None
            if existing_cadastral_gdf is not None and len(existing_cadastral_gdf) > 0:
                near = existing_cadastral_gdf[existing_cadastral_gdf.intersects(poly.buffer(5.0))]
                if len(near) > 0:
                    legacy_prior = near.iloc[0].geometry.boundary

            for idx_o, (op1, op2, reason) in enumerate(occluded_segments):
                raw_bridge = LineString([op1, op2])
                if raw_bridge.length > config.max_bridge_gap_m:
                    continue
                bridge_geom = raw_bridge
                snapped_to_prior = False
                if legacy_prior is not None:
                    # Check if a nearby legacy boundary segment aligns collinearly
                    d_mid = raw_bridge.interpolate(0.5, normalized=True).distance(legacy_prior)
                    if d_mid <= 2.5:
                        p1_proj = legacy_prior.interpolate(legacy_prior.project(raw_bridge.boundary.geoms[0]))
                        p2_proj = legacy_prior.interpolate(legacy_prior.project(raw_bridge.boundary.geoms[1]))
                        cand = LineString([p1_proj, p2_proj])
                        if cand.length >= 0.5:
                            v_raw = _segment_direction(op1, op2)
                            v_cand = _segment_direction((p1_proj.x, p1_proj.y), (p2_proj.x, p2_proj.y))
                            cos_a = float(np.clip(abs(np.dot(v_raw, v_cand)), 0.0, 1.0))
                            ang = math.degrees(math.acos(cos_a))
                            if ang <= config.bridge_collinear_angle_deg:
                                bridge_geom = cand
                                snapped_to_prior = True

                b_conf = 0.42 if snapped_to_prior else 0.28
                bridge_records.append(
                    {
                        "bridge_id": f"BRG-{parcel_id}-{idx_o + 1:02d}",
                        "parcel_id": parcel_id,
                        "block_id": block_id,
                        "boundary_state": BoundaryState.INFERRED_OCCLUDED.value,
                        "confidence_score": b_conf,
                        "confidence_status": "occluded",
                        "occlusion_reason": reason,
                        "snapped_to_legacy_prior": snapped_to_prior,
                        "requires_human_review": True,
                        "warning": "HEURISTIC EXTRAPOLATION UNDER OCCLUSION — NOT OBSERVED GROUND TRUTH",
                        "length_m": round(float(bridge_geom.length), 3),
                        "geometry": bridge_geom,
                    }
                )

    boundaries_gdf = (
        gpd.GeoDataFrame(boundary_records, geometry="geometry", crs=crs)
        if boundary_records
        else gpd.GeoDataFrame(
            columns=[
                "boundary_id",
                "parcel_id",
                "block_id",
                "boundary_state",
                "confidence_score",
                "confidence_status",
                "edge_support",
                "occlusion_overlap",
                "is_occluded",
                "occlusion_reason",
                "requires_human_review",
                "length_m",
                "geometry",
            ],
            geometry="geometry",
            crs=crs,
        )
    )

    bridges_gdf = (
        gpd.GeoDataFrame(bridge_records, geometry="geometry", crs=crs)
        if bridge_records
        else gpd.GeoDataFrame(
            columns=[
                "bridge_id",
                "parcel_id",
                "block_id",
                "boundary_state",
                "confidence_score",
                "confidence_status",
                "occlusion_reason",
                "snapped_to_legacy_prior",
                "requires_human_review",
                "warning",
                "length_m",
                "geometry",
            ],
            geometry="geometry",
            crs=crs,
        )
    )

    total_segs = len(boundaries_gdf)
    occ_segs = int(boundaries_gdf["is_occluded"].sum()) if total_segs else 0
    low_segs = int((boundaries_gdf["confidence_score"] < config.low_confidence_threshold).sum()) if total_segs else 0
    mean_conf = float(boundaries_gdf["confidence_score"].mean()) if total_segs else 0.0

    summary = {
        "confidence_formula": CONFIDENCE_FORMULA_DOC,
        "total_boundary_segments": total_segs,
        "occluded_segments": occ_segs,
        "low_confidence_segments": low_segs,
        "inferred_bridge_count": len(bridges_gdf),
        "occluder_polygons_detected": len(occluder_gdf),
        "mean_boundary_confidence": round(mean_conf, 4),
        "requires_human_review_segments": int(boundaries_gdf["requires_human_review"].sum()) if total_segs else 0,
    }

    return OcclusionAnalysisResult(
        occluder_gdf=occluder_gdf,
        boundaries_gdf=boundaries_gdf,
        inferred_bridges_gdf=bridges_gdf,
        uncertainty_summary=summary,
    )
