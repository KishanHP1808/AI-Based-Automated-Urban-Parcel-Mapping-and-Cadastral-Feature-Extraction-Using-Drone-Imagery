"""Module 5a: Automated Mismatch Classification, Encroachment Detection & Topology Audits."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import geopandas as gpd
import numpy as np
from shapely.geometry import Polygon
from shapely.ops import unary_union

from .config import PipelineConfig


@dataclass
class ErrorDetectionResult:
    """Parcel mismatches, encroachment polygons, and topological errors."""

    mismatches: List[Dict[str, Any]]
    encroachments_gdf: gpd.GeoDataFrame
    topology_issues: List[Dict[str, Any]]
    summary: Dict[str, Any] = field(default_factory=dict)


def _mean_boundary_shift(poly_a: Polygon, poly_b: Polygon, n_samples: int = 32) -> float:
    """Mean nearest distance from sampled vertices of poly_a's exterior to poly_b's exterior."""
    b_a = poly_a.exterior
    b_b = poly_b.exterior
    if b_a.length <= 0 or b_b.length <= 0:
        return 0.0
    dists = [b_a.interpolate(float(d)).distance(b_b) for d in np.linspace(0.0, b_a.length, n_samples, endpoint=False)]
    return float(np.mean(dists))


def detect_mismatches_and_encroachments(
    aligned_legacy_gdf: gpd.GeoDataFrame,
    ai_parcels_gdf: gpd.GeoDataFrame,
    features_gdf: Optional[gpd.GeoDataFrame],
    config: PipelineConfig,
) -> ErrorDetectionResult:
    """Compare aligned legacy parcels vs AI-extracted parcels and check encroachments & topology."""
    crs = ai_parcels_gdf.crs or aligned_legacy_gdf.crs
    mismatches: List[Dict[str, Any]] = []
    encroachment_records: List[Dict[str, Any]] = []
    topology_issues: List[Dict[str, Any]] = []

    n_leg = len(aligned_legacy_gdf)
    n_ai = len(ai_parcels_gdf)

    # Build IoU & containment matrices
    leg_to_ai_hits: Dict[int, List[int]] = {i: [] for i in range(n_leg)}
    ai_to_leg_hits: Dict[int, List[int]] = {j: [] for j in range(n_ai)}
    iou_matrix = np.zeros((n_leg, n_ai), dtype=np.float64)

    for i in range(n_leg):
        g_leg = aligned_legacy_gdf.iloc[i].geometry
        if g_leg is None or g_leg.is_empty:
            continue
        for j in range(n_ai):
            g_ai = ai_parcels_gdf.iloc[j].geometry
            if g_ai is None or g_ai.is_empty:
                continue
            if not g_leg.intersects(g_ai):
                continue
            inter_area = float(g_leg.intersection(g_ai).area)
            if inter_area <= 0.0:
                continue
            union_area = float(g_leg.area + g_ai.area - inter_area)
            iou = inter_area / max(union_area, 1e-6)
            iou_matrix[i, j] = iou
            if (inter_area / max(g_leg.area, 1e-6)) >= 0.20 or (inter_area / max(g_ai.area, 1e-6)) >= 0.20:
                leg_to_ai_hits[i].append(j)
                ai_to_leg_hits[j].append(i)

    # 1. Detect Split (1 legacy -> >=2 AI), Merged (>=2 legacy -> 1 AI), Missing, Matched, Shifted, Resized
    matched_ai = set()
    for i in range(n_leg):
        leg_row = aligned_legacy_gdf.iloc[i]
        leg_id = str(leg_row.get("parcel_id", f"LEG-{i + 1:04d}"))
        g_leg = leg_row.geometry
        hits = leg_to_ai_hits[i]

        if not hits:
            mismatches.append(
                {
                    "mismatch_id": f"MIS-{len(mismatches) + 1:04d}",
                    "legacy_parcel_id": leg_id,
                    "ai_parcel_id": None,
                    "mismatch_type": "Missing",
                    "severity": "high",
                    "iou": 0.0,
                    "hausdorff_m": None,
                    "centroid_shift_m": None,
                    "boundary_shift_m": None,
                    "area_diff_pct": -100.0,
                    "encroachment_area_sqm": 0.0,
                    "suggested_action": "Verify whether legacy parcel is demolished, merged, or occluded in UAV orthophoto.",
                    "centroid_x": round(float(g_leg.centroid.x), 3) if g_leg else None,
                    "centroid_y": round(float(g_leg.centroid.y), 3) if g_leg else None,
                }
            )
            continue

        if len(hits) >= 2:
            ai_ids = [str(ai_parcels_gdf.iloc[j].get("parcel_id", f"PARCEL-{j + 1:04d}")) for j in hits]
            union_ai = unary_union([ai_parcels_gdf.iloc[j].geometry for j in hits])
            inter_a = float(g_leg.intersection(union_ai).area)
            u_a = float(g_leg.area + union_ai.area - inter_a)
            matched_ai.update(hits)
            mismatches.append(
                {
                    "mismatch_id": f"MIS-{len(mismatches) + 1:04d}",
                    "legacy_parcel_id": leg_id,
                    "ai_parcel_id": ",".join(ai_ids),
                    "mismatch_type": "Split",
                    "severity": "high",
                    "iou": round(inter_a / max(u_a, 1e-6), 4),
                    "hausdorff_m": round(float(g_leg.hausdorff_distance(union_ai)), 4),
                    "centroid_shift_m": round(float(g_leg.centroid.distance(union_ai.centroid)), 4),
                    "boundary_shift_m": None,
                    "area_diff_pct": round(((union_ai.area - g_leg.area) / max(g_leg.area, 1e-6)) * 100.0, 2),
                    "encroachment_area_sqm": 0.0,
                    "suggested_action": "Review potential parcel subdivision / partition against mutation records.",
                    "centroid_x": round(float(g_leg.centroid.x), 3),
                    "centroid_y": round(float(g_leg.centroid.y), 3),
                }
            )
            continue

        j = hits[0]
        matched_ai.add(j)
        if len(ai_to_leg_hits[j]) >= 2:
            # Handled below as Merged
            continue

        ai_row = ai_parcels_gdf.iloc[j]
        ai_id = str(ai_row.get("parcel_id", f"PARCEL-{j + 1:04d}"))
        g_ai = ai_row.geometry

        iou = float(iou_matrix[i, j])
        haus = float(g_leg.hausdorff_distance(g_ai))
        c_shift = float(g_leg.centroid.distance(g_ai.centroid))
        b_shift = _mean_boundary_shift(g_leg, g_ai)
        area_diff_pct = ((float(g_ai.area) - float(g_leg.area)) / max(float(g_leg.area), 1e-6)) * 100.0

        if abs(area_diff_pct) > config.area_change_threshold_pct and iou < config.matched_iou_threshold:
            mtype = "Resized"
            sev = "medium" if abs(area_diff_pct) < 20.0 else "high"
            action = "Inspect boundary expansion/shrinkage and verify wall/fence alignment."
        elif c_shift > config.shift_threshold_m or b_shift > config.shift_threshold_m:
            mtype = "Shifted"
            sev = "medium" if c_shift < 1.5 else "high"
            action = "Inspect residual local shift or apply manual vertex adjustment."
        elif iou >= config.matched_iou_threshold:
            mtype = "Matched"
            sev = "low"
            action = "Approve after visual spot-check."
        else:
            mtype = "Shifted"
            sev = "medium"
            action = "Review boundary shape discrepancy."

        mismatches.append(
            {
                "mismatch_id": f"MIS-{len(mismatches) + 1:04d}",
                "legacy_parcel_id": leg_id,
                "ai_parcel_id": ai_id,
                "mismatch_type": mtype,
                "severity": sev,
                "iou": round(iou, 4),
                "hausdorff_m": round(haus, 4),
                "centroid_shift_m": round(c_shift, 4),
                "boundary_shift_m": round(b_shift, 4),
                "area_diff_pct": round(area_diff_pct, 2),
                "encroachment_area_sqm": 0.0,
                "suggested_action": action,
                "centroid_x": round(float(g_ai.centroid.x), 3),
                "centroid_y": round(float(g_ai.centroid.y), 3),
            }
        )

    # Merged parcels (>=2 legacy -> 1 AI)
    for j in range(n_ai):
        leg_hits = ai_to_leg_hits[j]
        if len(leg_hits) >= 2:
            ai_row = ai_parcels_gdf.iloc[j]
            ai_id = str(ai_row.get("parcel_id", f"PARCEL-{j + 1:04d}"))
            g_ai = ai_row.geometry
            leg_ids = [str(aligned_legacy_gdf.iloc[i].get("parcel_id", f"LEG-{i + 1:04d}")) for i in leg_hits]
            union_leg = unary_union([aligned_legacy_gdf.iloc[i].geometry for i in leg_hits])
            inter_a = float(g_ai.intersection(union_leg).area)
            u_a = float(g_ai.area + union_leg.area - inter_a)
            mismatches.append(
                {
                    "mismatch_id": f"MIS-{len(mismatches) + 1:04d}",
                    "legacy_parcel_id": ",".join(leg_ids),
                    "ai_parcel_id": ai_id,
                    "mismatch_type": "Merged",
                    "severity": "high",
                    "iou": round(inter_a / max(u_a, 1e-6), 4),
                    "hausdorff_m": round(float(g_ai.hausdorff_distance(union_leg)), 4),
                    "centroid_shift_m": round(float(g_ai.centroid.distance(union_leg.centroid)), 4),
                    "boundary_shift_m": None,
                    "area_diff_pct": round(((g_ai.area - union_leg.area) / max(union_leg.area, 1e-6)) * 100.0, 2),
                    "encroachment_area_sqm": 0.0,
                    "suggested_action": "Verify whether adjacent legacy plots were amalgamated or share an unmapped internal wall.",
                    "centroid_x": round(float(g_ai.centroid.x), 3),
                    "centroid_y": round(float(g_ai.centroid.y), 3),
                }
            )
        elif j not in matched_ai:
            ai_row = ai_parcels_gdf.iloc[j]
            ai_id = str(ai_row.get("parcel_id", f"PARCEL-{j + 1:04d}"))
            g_ai = ai_row.geometry
            mismatches.append(
                {
                    "mismatch_id": f"MIS-{len(mismatches) + 1:04d}",
                    "legacy_parcel_id": None,
                    "ai_parcel_id": ai_id,
                    "mismatch_type": "Missing",
                    "severity": "medium",
                    "iou": 0.0,
                    "hausdorff_m": None,
                    "centroid_shift_m": None,
                    "boundary_shift_m": None,
                    "area_diff_pct": 100.0,
                    "encroachment_area_sqm": 0.0,
                    "suggested_action": "Unrecorded AI parcel candidate — verify against field registry (possible new encroachment/unregistered structure).",
                    "centroid_x": round(float(g_ai.centroid.x), 3),
                    "centroid_y": round(float(g_ai.centroid.y), 3),
                }
            )

    # 2. Encroachment Detection: detected buildings/walls crossing recorded legacy parcel boundaries
    if features_gdf is not None and len(features_gdf) > 0 and n_leg > 0:
        struct_feats = features_gdf[features_gdf["land_class"].isin(["building", "wall_fence"])]
        for _, f_row in struct_feats.iterrows():
            f_geom = f_row.geometry
            if f_geom is None or f_geom.is_empty:
                continue
            # Find legacy parcels intersected by this structure
            intersecting = []
            for i in range(n_leg):
                g_leg = aligned_legacy_gdf.iloc[i].geometry
                if g_leg is None or g_leg.is_empty:
                    continue
                if f_geom.intersects(g_leg):
                    inter = f_geom.intersection(g_leg)
                    if inter.area > 0.1:
                        intersecting.append((i, aligned_legacy_gdf.iloc[i], inter))

            # If structure crosses boundary into exterior (outside primary parcel) or spans >= 2 parcels
            if len(intersecting) >= 1:
                # Primary parcel = largest overlap
                intersecting.sort(key=lambda t: t[2].area, reverse=True)
                primary_idx, primary_leg, primary_inter = intersecting[0]
                outside_part = f_geom.difference(primary_leg.geometry)
                enc_area = float(outside_part.area) if not outside_part.is_empty else 0.0

                if enc_area >= config.encroachment_min_area_sqm:
                    target_pid = str(primary_leg.get("parcel_id", f"LEG-{primary_idx + 1:04d}"))
                    neighbor_pids = [
                        str(r.get("parcel_id", f"LEG-{idx2 + 1:04d}")) for idx2, r, _ in intersecting[1:]
                    ]
                    encroachment_records.append(
                        {
                            "encroachment_id": f"ENC-{len(encroachment_records) + 1:04d}",
                            "source_segment_id": str(f_row.get("segment_id", "SEG")),
                            "feature_class": str(f_row.get("land_class", "building")),
                            "primary_parcel_id": target_pid,
                            "affected_parcels": ",".join(neighbor_pids) if neighbor_pids else "ROW_OR_PUBLIC_SPACE",
                            "encroachment_area_sqm": round(enc_area, 3),
                            "severity": "high" if enc_area >= 3.0 else "medium",
                            "geometry": outside_part,
                        }
                    )
                    mismatches.append(
                        {
                            "mismatch_id": f"MIS-{len(mismatches) + 1:04d}",
                            "legacy_parcel_id": target_pid,
                            "ai_parcel_id": str(f_row.get("segment_id", "SEG")),
                            "mismatch_type": "Encroachment",
                            "severity": "high" if enc_area >= 3.0 else "medium",
                            "iou": None,
                            "hausdorff_m": None,
                            "centroid_shift_m": None,
                            "boundary_shift_m": None,
                            "area_diff_pct": None,
                            "encroachment_area_sqm": round(enc_area, 3),
                            "suggested_action": (
                                f"Detected {f_row.get('land_class')} extends {enc_area:.2f} sq.m across recorded "
                                f"boundary of {target_pid} into {', '.join(neighbor_pids) if neighbor_pids else 'adjacent space'}."
                            ),
                            "centroid_x": round(float(outside_part.centroid.x), 3),
                            "centroid_y": round(float(outside_part.centroid.y), 3),
                        }
                    )

    # 3. Topology Checks on AI Parcels
    for idx in range(n_ai):
        row = ai_parcels_gdf.iloc[idx]
        pid = str(row.get("parcel_id", f"PARCEL-{idx + 1:04d}"))
        geom = row.geometry
        if geom is None or geom.is_empty:
            topology_issues.append({"parcel_id": pid, "issue_type": "empty_geometry", "severity": "high"})
            continue
        if not geom.is_valid:
            topology_issues.append({"parcel_id": pid, "issue_type": "self_intersection_invalid", "severity": "high"})
        elong = float(row.get("elongation", 1.0)) if "elongation" in row else 1.0
        comp = float(row.get("compactness", 0.5)) if "compactness" in row else 0.5
        if elong > 12.0 or comp < 0.12:
            topology_issues.append(
                {
                    "parcel_id": pid,
                    "issue_type": "abnormal_sliver_shape",
                    "severity": "medium",
                    "detail": f"elongation={elong:.2f}, compactness={comp:.3f}",
                }
            )
        for j2 in range(idx + 1, n_ai):
            g2 = ai_parcels_gdf.iloc[j2].geometry
            if g2 is not None and geom.intersects(g2):
                inter_a = float(geom.intersection(g2).area)
                if inter_a > 0.25:
                    pid2 = str(ai_parcels_gdf.iloc[j2].get("parcel_id", f"PARCEL-{j2 + 1:04d}"))
                    topology_issues.append(
                        {
                            "parcel_id": f"{pid}<->{pid2}",
                            "issue_type": "parcel_overlap",
                            "severity": "medium",
                            "overlap_sqm": round(inter_a, 3),
                        }
                    )

    encroachments_gdf = (
        gpd.GeoDataFrame(encroachment_records, geometry="geometry", crs=crs)
        if encroachment_records
        else gpd.GeoDataFrame(
            columns=[
                "encroachment_id",
                "source_segment_id",
                "feature_class",
                "primary_parcel_id",
                "affected_parcels",
                "encroachment_area_sqm",
                "severity",
                "geometry",
            ],
            geometry="geometry",
            crs=crs,
        )
    )

    counts: Dict[str, int] = {}
    for m in mismatches:
        mt = m["mismatch_type"]
        counts[mt] = counts.get(mt, 0) + 1

    total_enc_area = round(sum(r["encroachment_area_sqm"] for r in encroachment_records), 3)
    summary = {
        "total_mismatches": len(mismatches),
        "breakdown": counts,
        "encroachment_count": len(encroachment_records),
        "total_encroachment_area_sqm": total_enc_area,
        "topology_issue_count": len(topology_issues),
    }
    return ErrorDetectionResult(
        mismatches=mismatches,
        encroachments_gdf=encroachments_gdf,
        topology_issues=topology_issues,
        summary=summary,
    )
