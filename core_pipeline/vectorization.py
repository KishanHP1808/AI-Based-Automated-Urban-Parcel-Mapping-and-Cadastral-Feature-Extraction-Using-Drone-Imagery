"""Module 2c: Clean Vectorization, Conditional Orthogonalization, Topology Cleaning & Block Grouping."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import cv2
import geopandas as gpd
import numpy as np
from rasterio.features import shapes
from rasterio.transform import Affine
from scipy.sparse.csgraph import connected_components
from skimage.morphology import skeletonize
from shapely import make_valid, snap
from shapely.geometry import LineString, MultiPolygon, Polygon, shape
from shapely.ops import unary_union

from .config import BoundaryState, PipelineConfig


@dataclass
class VectorizationResult:
    """Vectorized parcels, land features, road/wall centerlines, and topology report."""

    parcels_gdf: gpd.GeoDataFrame
    features_gdf: gpd.GeoDataFrame
    centerlines_gdf: gpd.GeoDataFrame
    topology_report: Dict[str, Any] = field(default_factory=dict)


def conditional_orthogonalize_polygon(
    poly: Polygon,
    angle_tolerance_deg: float = 12.0,
) -> Polygon:
    """Conditionally snap near-90° corners without forcing non-rectangular parcels into rectangles.

    For each exterior ring edge, if consecutive edges are within `angle_tolerance_deg` of
    perpendicular (90°) or collinear (180°), gently regularize the corner vertex onto the
    orthogonal projection; otherwise leave diagonal/curved edges untouched.
    """
    if poly.is_empty or not poly.is_valid:
        poly = make_valid(poly)
        if isinstance(poly, MultiPolygon):
            poly = max(poly.geoms, key=lambda g: g.area)
        if not isinstance(poly, Polygon):
            return poly

    coords = list(poly.exterior.coords)
    if len(coords) < 5:  # fewer than 4 unique vertices
        return poly

    pts = [np.array(c[:2], dtype=np.float64) for c in coords[:-1]]
    n = len(pts)
    if n < 4:
        return poly

    # Find dominant orientation weighted by edge lengths
    edge_vecs = [pts[(i + 1) % n] - pts[i] for i in range(n)]
    edge_lens = [float(np.linalg.norm(v)) for v in edge_vecs]
    if max(edge_lens, default=0.0) < 1e-6:
        return poly

    longest_idx = int(np.argmax(edge_lens))
    base_angle = math.atan2(edge_vecs[longest_idx][1], edge_vecs[longest_idx][0])

    # Check whether each edge is close to 0, 90, 180, 270 deg relative to dominant axis
    tol_rad = math.radians(angle_tolerance_deg)
    snapped_flags: List[Optional[int]] = []
    for vec in edge_vecs:
        ang = math.atan2(vec[1], vec[0]) - base_angle
        # Normalize to [-pi, pi]
        ang = (ang + math.pi) % (2 * math.pi) - math.pi
        best_quad = None
        for q in range(4):
            target = (q * math.pi / 2.0 + math.pi) % (2 * math.pi) - math.pi
            diff = abs((ang - target + math.pi) % (2 * math.pi) - math.pi)
            if diff <= tol_rad:
                best_quad = q
                break
        snapped_flags.append(best_quad)

    # Only adjust vertices flanked by two near-orthogonal axis-aligned edges
    new_pts = [p.copy() for p in pts]
    for i in range(n):
        prev_e = (i - 1) % n
        curr_e = i
        q_prev = snapped_flags[prev_e]
        q_curr = snapped_flags[curr_e]
        if q_prev is None or q_curr is None:
            continue
        if (q_prev - q_curr) % 2 == 0:
            continue  # Parallel edges, skip corner intersection

        p_prev = new_pts[prev_e]
        p_next = new_pts[(i + 1) % n]
        ang_prev = base_angle + q_prev * (math.pi / 2.0)
        ang_curr = base_angle + q_curr * (math.pi / 2.0)
        d1 = np.array([math.cos(ang_prev), math.sin(ang_prev)])
        d2 = np.array([math.cos(ang_curr), math.sin(ang_curr)])

        # Intersect p_prev + t*d1 = p_next + s*d2
        A = np.column_stack([d1, -d2])
        det = float(np.linalg.det(A))
        if abs(det) < 1e-6:
            continue
        t_val = float(np.linalg.solve(A, p_next - p_prev)[0])
        cand = p_prev + t_val * d1
        # Guard against excessive distortion (> 1.5m move)
        if np.linalg.norm(cand - pts[i]) <= 1.5:
            new_pts[i] = cand

    ring = [(float(p[0]), float(p[1])) for p in new_pts]
    ring.append(ring[0])
    candidate_poly = Polygon(ring, holes=[list(h.coords) for h in poly.interiors])
    candidate_poly = make_valid(candidate_poly)
    if isinstance(candidate_poly, MultiPolygon):
        candidate_poly = max(candidate_poly.geoms, key=lambda g: g.area)
    if isinstance(candidate_poly, Polygon) and candidate_poly.is_valid and candidate_poly.area > 0.5 * poly.area:
        return candidate_poly
    return poly


def extract_centerline_from_mask(
    crop_mask: np.ndarray,
    bbox_xyxy: Tuple[int, int, int, int],
    full_transform: Affine,
) -> Optional[LineString]:
    """Extract morphological skeleton centerline for elongated road/wall masks."""
    x0, y0, _, _ = bbox_xyxy
    skel = skeletonize(crop_mask.astype(bool))
    ys, xs = np.where(skel)
    if len(xs) < 2:
        return None
    # Order points via greedy nearest neighbor for clean LineString
    pts_px = np.column_stack([xs + x0 + 0.5, ys + y0 + 0.5])
    visited = np.zeros(len(pts_px), dtype=bool)
    order = [0]
    visited[0] = True
    for _ in range(len(pts_px) - 1):
        cur = pts_px[order[-1]]
        dists = np.linalg.norm(pts_px - cur, axis=1)
        dists[visited] = np.inf
        nxt = int(np.argmin(dists))
        if dists[nxt] > 6.0:
            break
        visited[nxt] = True
        order.append(nxt)
    if len(order) < 2:
        return None
    world_pts = [full_transform @ (float(pts_px[i, 0]), float(pts_px[i, 1])) for i in order]
    line = LineString(world_pts)
    return line.simplify(0.3, preserve_topology=False) if line.length > 0 else None


def _mask_to_polygon(
    crop_mask: np.ndarray,
    bbox_xyxy: Tuple[int, int, int, int],
    full_transform: Affine,
    simplify_tol_m: float,
    ortho_tol_deg: float,
) -> Optional[Polygon]:
    x0, y0, _, _ = bbox_xyxy
    # Morphological clean to eliminate 1-pixel staircase/pinholes (Grift et al., 2026)
    u8 = crop_mask.astype(np.uint8)
    kernel = np.ones((3, 3), np.uint8)
    u8 = cv2.morphologyEx(u8, cv2.MORPH_CLOSE, kernel, iterations=1)
    u8 = cv2.morphologyEx(u8, cv2.MORPH_OPEN, kernel, iterations=1)

    crop_transform = full_transform @ Affine.translation(x0, y0)
    geoms = []
    for geom_dict, val in shapes(u8, mask=(u8 > 0), transform=crop_transform):
        if int(val) == 1:
            g = shape(geom_dict)
            if g.area > 0:
                geoms.append(g)

    if not geoms:
        return None
    merged = unary_union(geoms)
    if isinstance(merged, MultiPolygon):
        merged = max(merged.geoms, key=lambda g: g.area)
    if not isinstance(merged, Polygon):
        return None

    simp = merged.simplify(simplify_tol_m, preserve_topology=True)
    if not isinstance(simp, Polygon) or simp.is_empty:
        return None
    return conditional_orthogonalize_polygon(simp, angle_tolerance_deg=ortho_tol_deg)


def _clean_topology_and_assign_blocks(
    parcels: List[Dict[str, Any]],
    crs: str,
    config: PipelineConfig,
) -> Tuple[gpd.GeoDataFrame, Dict[str, Any]]:
    """Snap vertices, remove overlaps/slivers, validate topology, and group into blocks."""
    if not parcels:
        empty = gpd.GeoDataFrame(
            columns=[
                "parcel_id",
                "block_id",
                "segment_id",
                "land_class",
                "rf_confidence",
                "boundary_state",
                "area_sqm",
                "perimeter_m",
                "geometry",
            ],
            geometry="geometry",
            crs=crs,
        )
        return empty, {"total_raw": 0, "valid_parcels": 0, "slivers_removed": 0, "overlaps_resolved": 0}

    # Sort largest/highest confidence first so cleaner parcels win overlap subtraction
    parcels_sorted = sorted(parcels, key=lambda p: p["geometry"].area * p.get("rf_confidence", 0.5), reverse=True)

    cleaned: List[Dict[str, Any]] = []
    slivers_removed = 0
    overlaps_resolved = 0

    for item in parcels_sorted:
        geom = make_valid(item["geometry"])
        if isinstance(geom, MultiPolygon):
            geom = max(geom.geoms, key=lambda g: g.area)
        if not isinstance(geom, Polygon) or geom.area < config.min_parcel_area_sqm:
            slivers_removed += 1
            continue

        g_bounds = geom.bounds
        # If this parcel is an interior rooftop/structure mostly inside an existing courtyard parcel,
        # absorb it into the enclosing parcel instead of punching a hole or duplicating it.
        absorbed = False
        for ex in cleaned:
            eb = ex["_bounds"]
            if g_bounds[2] < eb[0] or g_bounds[0] > eb[2] or g_bounds[3] < eb[1] or g_bounds[1] > eb[3]:
                continue
            ex_g = ex["geometry"]
            if geom.intersects(ex_g):
                inter_a = float(geom.intersection(ex_g).area)
                if inter_a / max(geom.area, 1e-6) >= 0.70 or ex_g.contains(geom.centroid):
                    merged = make_valid(ex_g.union(geom))
                    if isinstance(merged, MultiPolygon):
                        merged = max(merged.geoms, key=lambda g: g.area)
                    if isinstance(merged, Polygon):
                        ex["geometry"] = merged
                        ex["_bounds"] = merged.bounds
                        absorbed = True
                        overlaps_resolved += 1
                        break
        if absorbed:
            continue

        # Snap to existing cleaned boundaries and resolve minor perimeter overlaps
        snap_tol = config.snap_tolerance_m
        for ex in cleaned:
            eb = ex["_bounds"]
            if (
                g_bounds[2] + snap_tol < eb[0]
                or g_bounds[0] - snap_tol > eb[2]
                or g_bounds[3] + snap_tol < eb[1]
                or g_bounds[1] - snap_tol > eb[3]
            ):
                continue
            ex_g = ex["geometry"]
            if geom.distance(ex_g) <= snap_tol:
                snapped = make_valid(snap(geom, ex_g, snap_tol))
                if isinstance(snapped, MultiPolygon):
                    snapped = max(snapped.geoms, key=lambda g: g.area)
                if isinstance(snapped, Polygon) and snapped.is_valid and not snapped.is_empty:
                    geom = snapped
                    g_bounds = geom.bounds
            if geom.intersects(ex_g):
                inter = geom.intersection(ex_g)
                if inter.area > 0.05:
                    geom = make_valid(geom.difference(ex_g))
                    overlaps_resolved += 1
                    if isinstance(geom, MultiPolygon):
                        geom = max(geom.geoms, key=lambda g: g.area)
                    if not isinstance(geom, Polygon) or geom.is_empty:
                        break
                    g_bounds = geom.bounds

        if not isinstance(geom, Polygon) or geom.is_empty or geom.area < config.min_parcel_area_sqm:
            slivers_removed += 1
            continue

        new_item = dict(item)
        new_item["geometry"] = geom
        new_item["_bounds"] = g_bounds
        cleaned.append(new_item)

    if not cleaned:
        return _clean_topology_and_assign_blocks([], crs, config)

    # Spatial block clustering (connected components within block_distance_threshold_m)
    n = len(cleaned)
    adj = np.zeros((n, n), dtype=int)
    blk_thresh = config.block_distance_threshold_m
    for i in range(n):
        bi = cleaned[i]["_bounds"]
        gi = cleaned[i]["geometry"]
        for j in range(i + 1, n):
            bj = cleaned[j]["_bounds"]
            if max(bi[0] - bj[2], bj[0] - bi[2], bi[1] - bj[3], bj[1] - bi[3]) > blk_thresh:
                continue
            if gi.distance(cleaned[j]["geometry"]) <= blk_thresh:
                adj[i, j] = adj[j, i] = 1
    _, block_labels = connected_components(adj, directed=False)

    # Deterministic spatial ordering (top-to-bottom, left-to-right) for persistent IDs
    for idx, item in enumerate(cleaned):
        item.pop("_bounds", None)
        item["_raw_block"] = int(block_labels[idx])
        c = item["geometry"].centroid
        item["_sort_key"] = (-round(c.y, 1), round(c.x, 1))

    cleaned.sort(key=lambda x: x["_sort_key"])
    block_remap: Dict[int, str] = {}
    records: List[Dict[str, Any]] = []

    for idx, item in enumerate(cleaned):
        rb = item.pop("_raw_block")
        item.pop("_sort_key", None)
        if rb not in block_remap:
            block_remap[rb] = f"BLOCK-{len(block_remap) + 1:02d}"
        geom: Polygon = item["geometry"]
        records.append(
            {
                "parcel_id": f"PARCEL-{idx + 1:04d}",
                "block_id": block_remap[rb],
                "segment_id": item.get("segment_id"),
                "land_class": item.get("land_class", "unknown"),
                "rf_confidence": float(item.get("rf_confidence", 0.5)),
                "boundary_state": BoundaryState.AI_DETECTED.value,
                "area_sqm": round(float(geom.area), 3),
                "perimeter_m": round(float(geom.length), 3),
                "geometry": geom,
            }
        )

    gdf = gpd.GeoDataFrame(records, geometry="geometry", crs=crs)
    report = {
        "total_raw_candidates": len(parcels),
        "valid_parcels": len(gdf),
        "block_count": len(block_remap),
        "slivers_removed": slivers_removed,
        "overlaps_resolved": overlaps_resolved,
        "all_geometries_valid": bool(gdf.geometry.is_valid.all()),
    }
    return gdf, report


def vectorize_classified_segments(
    classified_masks: List[Dict[str, Any]],
    full_transform: Affine,
    crs: str,
    config: PipelineConfig,
) -> VectorizationResult:
    """Convert classified raster segments into topology-cleaned parcels, land features, and centerlines."""
    parcel_records: List[Dict[str, Any]] = []
    feature_records: List[Dict[str, Any]] = []
    centerline_records: List[Dict[str, Any]] = []

    for m in classified_masks:
        poly = _mask_to_polygon(
            crop_mask=m["crop_mask"],
            bbox_xyxy=m["bbox_xyxy"],
            full_transform=full_transform,
            simplify_tol_m=config.simplify_tolerance_m,
            ortho_tol_deg=config.ortho_tolerance_deg,
        )
        if poly is None or poly.is_empty:
            continue

        land_cls = m.get("land_class", "unknown")
        feat_rec = {
            "segment_id": m.get("segment_id"),
            "land_class": land_cls,
            "rf_confidence": float(m.get("rf_confidence", 0.5)),
            "area_sqm": round(float(poly.area), 3),
            "perimeter_m": round(float(poly.length), 3),
            "is_parcel_candidate": bool(m.get("is_parcel_candidate", False)),
            "geometry": poly,
        }
        feature_records.append(feat_rec)

        if land_cls in {"road", "wall_fence"}:
            line = extract_centerline_from_mask(m["crop_mask"], m["bbox_xyxy"], full_transform)
            if line is not None:
                centerline_records.append(
                    {
                        "segment_id": m.get("segment_id"),
                        "land_class": land_cls,
                        "length_m": round(float(line.length), 3),
                        "geometry": line,
                    }
                )

        if m.get("is_parcel_candidate") and land_cls in {"building", "open_land", "vegetation"}:
            parcel_records.append(
                {
                    "segment_id": m.get("segment_id"),
                    "land_class": land_cls,
                    "rf_confidence": float(m.get("rf_confidence", 0.5)),
                    "geometry": poly,
                }
            )

    parcels_gdf, topo_report = _clean_topology_and_assign_blocks(parcel_records, crs=crs, config=config)

    features_gdf = (
        gpd.GeoDataFrame(feature_records, geometry="geometry", crs=crs)
        if feature_records
        else gpd.GeoDataFrame(
            columns=["segment_id", "land_class", "rf_confidence", "area_sqm", "perimeter_m", "is_parcel_candidate", "geometry"],
            geometry="geometry",
            crs=crs,
        )
    )
    centerlines_gdf = (
        gpd.GeoDataFrame(centerline_records, geometry="geometry", crs=crs)
        if centerline_records
        else gpd.GeoDataFrame(columns=["segment_id", "land_class", "length_m", "geometry"], geometry="geometry", crs=crs)
    )

    return VectorizationResult(
        parcels_gdf=parcels_gdf,
        features_gdf=features_gdf,
        centerlines_gdf=centerlines_gdf,
        topology_report=topo_report,
    )
