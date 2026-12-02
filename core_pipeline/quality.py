"""Module 5b: Parcel and Block Geometric Quality Metrics with Transparent Formulas."""

from __future__ import annotations

import math
from typing import Any, Dict, List

import geopandas as gpd
from shapely.geometry import MultiPolygon, Polygon

QUALITY_FORMULAS_DOC = {
    "area_sqm": "Planar area in projected CRS square meters (Polygon.area)",
    "perimeter_m": "Exterior + interior boundary length in meters (Polygon.length)",
    "compactness": "Polsby-Popper compactness = (4 * pi * area_sqm) / (perimeter_m^2), in [0, 1]",
    "rectangularity": "area_sqm / area(minimum_rotated_rectangle), in [0, 1]",
    "elongation": "major_axis_length / minor_axis_length of minimum_rotated_rectangle (>= 1.0)",
    "vertex_count": "Number of unique vertices in exterior ring",
}


def compute_polygon_quality_metrics(poly: Polygon) -> Dict[str, Any]:
    """Compute geometric quality metrics for a single parcel polygon."""
    if isinstance(poly, MultiPolygon):
        poly = max(poly.geoms, key=lambda g: g.area)
    area = float(poly.area)
    perim = max(float(poly.length), 1e-6)
    compactness = (4.0 * math.pi * area) / (perim**2)

    mrr = poly.minimum_rotated_rectangle
    mrr_area = max(float(mrr.area), 1e-6)
    rectangularity = min(area / mrr_area, 1.0)

    # Extract side lengths of minimum rotated rectangle
    mrr_coords = list(mrr.exterior.coords) if hasattr(mrr, "exterior") else []
    if len(mrr_coords) >= 4:
        d1 = math.hypot(mrr_coords[1][0] - mrr_coords[0][0], mrr_coords[1][1] - mrr_coords[0][1])
        d2 = math.hypot(mrr_coords[2][0] - mrr_coords[1][0], mrr_coords[2][1] - mrr_coords[1][1])
        short_s = max(min(d1, d2), 1e-6)
        long_s = max(d1, d2, 1e-6)
        elongation = long_s / short_s
    else:
        elongation = 1.0

    vertex_count = max(len(list(poly.exterior.coords)) - 1, 0) if hasattr(poly, "exterior") else 0

    return {
        "area_sqm": round(area, 3),
        "perimeter_m": round(perim, 3),
        "compactness": round(float(min(compactness, 1.0)), 4),
        "rectangularity": round(float(rectangularity), 4),
        "elongation": round(float(elongation), 4),
        "vertex_count": int(vertex_count),
    }


def enrich_parcels_with_quality_metrics(parcels_gdf: gpd.GeoDataFrame) -> Dict[str, Any]:
    """Add geometric quality columns to a GeoDataFrame and compute block/global summaries."""
    if len(parcels_gdf) == 0:
        return {
            "parcels_gdf": parcels_gdf,
            "summary": {
                "parcel_count": 0,
                "total_area_sqm": 0.0,
                "mean_area_sqm": 0.0,
                "mean_compactness": 0.0,
                "mean_rectangularity": 0.0,
                "mean_elongation": 0.0,
                "blocks": [],
                "formulas": QUALITY_FORMULAS_DOC,
            },
        }

    out = parcels_gdf.copy()
    metrics_rows: List[Dict[str, Any]] = []
    for geom in out.geometry:
        if geom is None or geom.is_empty:
            metrics_rows.append(
                {"area_sqm": 0.0, "perimeter_m": 0.0, "compactness": 0.0, "rectangularity": 0.0, "elongation": 1.0, "vertex_count": 0}
            )
        else:
            metrics_rows.append(compute_polygon_quality_metrics(geom))

    for col in ["area_sqm", "perimeter_m", "compactness", "rectangularity", "elongation", "vertex_count"]:
        out[col] = [m[col] for m in metrics_rows]

    block_summaries: List[Dict[str, Any]] = []
    if "block_id" in out.columns:
        for blk_id, grp in out.groupby("block_id"):
            block_summaries.append(
                {
                    "block_id": str(blk_id),
                    "parcel_count": int(len(grp)),
                    "total_area_sqm": round(float(grp["area_sqm"].sum()), 2),
                    "mean_compactness": round(float(grp["compactness"].mean()), 4),
                    "mean_rectangularity": round(float(grp["rectangularity"].mean()), 4),
                    "mean_elongation": round(float(grp["elongation"].mean()), 4),
                }
            )

    summary = {
        "parcel_count": int(len(out)),
        "total_area_sqm": round(float(out["area_sqm"].sum()), 2),
        "mean_area_sqm": round(float(out["area_sqm"].mean()), 2),
        "mean_compactness": round(float(out["compactness"].mean()), 4),
        "mean_rectangularity": round(float(out["rectangularity"].mean()), 4),
        "mean_elongation": round(float(out["elongation"].mean()), 4),
        "blocks": block_summaries,
        "formulas": QUALITY_FORMULAS_DOC,
    }
    return {"parcels_gdf": out, "summary": summary}
