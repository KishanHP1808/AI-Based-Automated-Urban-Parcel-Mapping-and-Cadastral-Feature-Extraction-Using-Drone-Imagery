"""Synthetic Urban Cadastral Dataset Generator (SYNTHETIC_TEST_ONLY).

Generates a georeferenced EPSG:32643 UAV orthophoto, optional synthetic DSM,
deliberately shifted/distorted legacy cadastral map (with split + encroachment),
ground-truth parcel polygons, and sample GCPs/checkpoints for end-to-end testing.
"""

from __future__ import annotations

import argparse
import json
import math
import zipfile
from pathlib import Path
from typing import Any, Dict, List

import cv2
import geopandas as gpd
import numpy as np
import rasterio
from rasterio.transform import from_origin
from shapely.affinity import rotate, translate
from shapely.geometry import Polygon

SYNTHETIC_TAG = "SYNTHETIC_TEST_ONLY"
DEFAULT_CRS = "EPSG:32643"


def generate_synthetic_bundle(output_dir: str | Path, seed: int = 42) -> Dict[str, Any]:
    """Generate complete synthetic test package tagged SYNTHETIC_TEST_ONLY."""
    rng = np.random.default_rng(seed)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    width, height = 800, 800
    pixel_size = 0.15  # 15 cm GSD -> 120m x 120m urban study patch
    origin_x, origin_y = 678000.0, 1360120.0  # EPSG:32643 (Karnataka UTM 43N)
    transform = from_origin(origin_x, origin_y, pixel_size, pixel_size)

    def px_poly_to_world(x0: int, y0: int, x1: int, y1: int) -> Polygon:
        wx0, wy0 = transform @ (x0, y0)
        wx1, wy1 = transform @ (x1, y1)
        return Polygon([(wx0, wy0), (wx1, wy0), (wx1, wy1), (wx0, wy1)])

    # Base ground canvas (urban soil/pavement texture)
    rgb = np.zeros((height, width, 3), dtype=np.uint8)
    rgb[:, :] = (168, 154, 134)
    noise = rng.integers(-10, 11, size=(height, width, 3), dtype=np.int16)
    rgb = np.clip(rgb.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    dsm = np.full((height, width), 900.0, dtype=np.float32)  # Ground elevation ~900m MSL

    # Draw main horizontal road (y: 365..435) and vertical cross-road (x: 380..430)
    cv2.rectangle(rgb, (0, 365), (width, 435), (78, 82, 88), -1)
    cv2.rectangle(rgb, (380, 0), (430, height), (82, 85, 92), -1)
    # Road markings
    for x in range(15, width, 45):
        cv2.rectangle(rgb, (x, 398), (x + 22, 402), (225, 225, 210), -1)

    # Define 8 urban parcels across 4 quadrants (2 blocks north, 2 blocks south)
    # (x0, y0, x1, y1, roof_color, bldg_pad, height_m)
    parcel_specs = [
        # North-West Block
        (50, 60, 205, 200, (186, 118, 96), 22, 6.5),
        (215, 60, 365, 200, (205, 198, 185), 24, 5.2),
        (50, 210, 205, 350, (175, 165, 152), 20, 4.8),
        (215, 210, 365, 350, (148, 162, 178), 22, 7.0),
        # North-East Block
        (445, 60, 600, 205, (195, 145, 115), 24, 6.0),
        (610, 60, 755, 205, (215, 205, 190), 22, 5.5),
        (445, 215, 600, 350, (165, 140, 128), 20, 6.2),
        (610, 215, 755, 350, (180, 175, 165), 25, 4.5),
        # South-West Block
        (50, 455, 210, 605, (192, 130, 108), 22, 5.8),
        (220, 455, 365, 605, (210, 202, 192), 20, 6.4),
        # South-East Block
        (445, 455, 605, 610, (170, 155, 145), 22, 6.8),
        (615, 455, 755, 610, (198, 188, 172), 24, 5.0),
    ]

    gt_records: List[Dict[str, Any]] = []
    for idx, (x0, y0, x1, y1, roof_col, pad, b_height) in enumerate(parcel_specs):
        # Compound courtyard fill
        cv2.rectangle(rgb, (x0, y0), (x1, y1), (188, 178, 156), -1)
        # Distinct compound boundary wall
        cv2.rectangle(rgb, (x0, y0), (x1, y1), (235, 232, 224), 4)
        # Building footprint inside parcel
        bx0, by0, bx1, by1 = x0 + pad, y0 + pad, x1 - pad, y1 - pad
        # Add roof drop-shadow to southeast
        cv2.rectangle(rgb, (bx0 + 8, by0 + 8), (bx1 + 8, by1 + 8), (48, 48, 52), -1)
        cv2.rectangle(rgb, (bx0, by0), (bx1, by1), roof_col, -1)
        cv2.rectangle(rgb, (bx0, by0), (bx1, by1), (120, 115, 110), 2)
        dsm[by0:by1, bx0:bx1] = 900.0 + b_height

        # Simulated encroachment on parcel index 4 (North-East Block): building wing crosses west boundary
        if idx == 4:
            cv2.rectangle(rgb, (x0 - 22, y0 + 45), (x0 + 25, y0 + 100), (195, 145, 115), -1)
            cv2.rectangle(rgb, (x0 - 22, y0 + 45), (x0 + 25, y0 + 100), (120, 115, 110), 2)
            dsm[y0 + 45 : y0 + 100, x0 - 22 : x0 + 25] = 906.0

        world_poly = px_poly_to_world(x0, y0, x1, y1)
        gt_records.append(
            {
                "parcel_id": f"GT-{idx + 1:04d}",
                "dataset_tag": SYNTHETIC_TAG,
                "area_sqm": round(float(world_poly.area), 3),
                "geometry": world_poly,
            }
        )

    # Add 3 realistic tree canopies deliberately occluding parcel boundaries (to test Module 3)
    tree_centers = [(210, 130, 32), (365, 280, 30), (605, 530, 34)]
    for cx, cy, rad in tree_centers:
        # Ground shadow beneath canopy
        cv2.circle(rgb, (cx + 12, cy + 12), rad, (35, 42, 32), -1)
        # Canopy foliage texture
        cv2.circle(rgb, (cx, cy), rad, (42, 118, 44), -1)
        for _ in range(45):
            ox = int(rng.integers(-rad // 2, rad // 2 + 1))
            oy = int(rng.integers(-rad // 2, rad // 2 + 1))
            shade = (int(rng.integers(30, 68)), int(rng.integers(100, 155)), int(rng.integers(28, 60)))
            cv2.circle(rgb, (cx + ox, cy + oy), max(5, rad // 4), shade, -1)
        yy, xx = np.ogrid[:height, :width]
        dist_sq = (xx - cx) ** 2 + (yy - cy) ** 2
        dsm[dist_sq <= rad**2] = 905.5

    # Slight realistic sensor noise
    rgb = np.clip(rgb.astype(np.int16) + rng.integers(-4, 5, size=rgb.shape), 0, 255).astype(np.uint8)

    # Save Georeferenced GeoTIFF Orthophoto
    ortho_path = out / "ortho_rgb_synthetic.tif"
    with rasterio.open(
        ortho_path,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=3,
        dtype="uint8",
        crs=DEFAULT_CRS,
        transform=transform,
        compress="deflate",
    ) as dst:
        dst.write(np.transpose(rgb, (2, 0, 1)))
        dst.update_tags(DATASET_TAG=SYNTHETIC_TAG, NOTICE="Synthetic urban parcel test dataset")

    # Save Synthetic DSM GeoTIFF
    dsm_path = out / "dsm_synthetic.tif"
    with rasterio.open(
        dsm_path,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=1,
        dtype="float32",
        crs=DEFAULT_CRS,
        transform=transform,
        compress="deflate",
    ) as dst:
        dst.write(dsm, 1)
        dst.update_tags(DATASET_TAG=SYNTHETIC_TAG)

    # Save Ungeoreferenced PNG + GCP JSON for testing GCP Georeferencing Workflow
    ungeo_png = out / "ortho_ungeoreferenced_test.png"
    cv2.imwrite(str(ungeo_png), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    sample_pixels = [(60, 60, False, "GCP-1"), (740, 60, False, "GCP-2"), (740, 740, False, "GCP-3"), (60, 740, False, "GCP-4"), (400, 200, True, "CHK-1"), (400, 600, True, "CHK-2")]
    gcp_rows = []
    for px_x, px_y, is_chk, lbl in sample_pixels:
        wx, wy = transform @ (px_x, px_y)
        gcp_rows.append(
            {
                "label": lbl,
                "pixel_x": px_x,
                "pixel_y": px_y,
                "world_x": round(float(wx + rng.normal(0, 0.03)), 4),
                "world_y": round(float(wy + rng.normal(0, 0.03)), 4),
                "is_checkpoint": is_chk,
            }
        )
    gcp_path = out / "gcps_synthetic.json"
    gcp_path.write_text(json.dumps({"dataset_tag": SYNTHETIC_TAG, "crs": DEFAULT_CRS, "gcps": gcp_rows}, indent=2), encoding="utf-8")

    # Save Ground Truth Polygons
    gt_gdf = gpd.GeoDataFrame(gt_records, geometry="geometry", crs=DEFAULT_CRS)
    gt_geojson_path = out / "ground_truth_synthetic.geojson"
    gt_gdf.to_file(gt_geojson_path, driver="GeoJSON")

    # Build deliberately shifted/rotated legacy cadastral dataset (~0.85m shift + 0.8 deg rotation + 1 split)
    legacy_records: List[Dict[str, Any]] = []
    cx_all, cy_all = origin_x + 60.0, origin_y - 60.0
    for idx, rec in enumerate(gt_records):
        g = rec["geometry"]
        g_shift = translate(rotate(g, angle=0.8, origin=(cx_all, cy_all)), xoff=0.85, yoff=-0.65)
        if idx == 1:
            # Simulate a legacy parcel that was later split, or vice-versa (merge 2 into 1)
            minx, miny, maxx, maxy = g_shift.bounds
            midx = (minx + maxx) / 2.0
            legacy_records.append(
                {
                    "parcel_id": f"LEG-{idx + 1:04d}A",
                    "dataset_tag": SYNTHETIC_TAG,
                    "boundary_state": "existing_cadastral",
                    "geometry": Polygon([(minx, miny), (midx, miny), (midx, maxy), (minx, maxy)]),
                }
            )
            legacy_records.append(
                {
                    "parcel_id": f"LEG-{idx + 1:04d}B",
                    "dataset_tag": SYNTHETIC_TAG,
                    "boundary_state": "existing_cadastral",
                    "geometry": Polygon([(midx, miny), (maxx, miny), (maxx, maxy), (midx, maxy)]),
                }
            )
        else:
            legacy_records.append(
                {
                    "parcel_id": f"LEG-{idx + 1:04d}",
                    "dataset_tag": SYNTHETIC_TAG,
                    "boundary_state": "existing_cadastral",
                    "geometry": g_shift,
                }
            )

    legacy_gdf = gpd.GeoDataFrame(legacy_records, geometry="geometry", crs=DEFAULT_CRS)
    legacy_geojson_path = out / "legacy_cadastral_synthetic.geojson"
    legacy_gdf.to_file(legacy_geojson_path, driver="GeoJSON")

    # Also export legacy Shapefile ZIP bundle to verify Shapefile validator
    shp_tmp = out / "_legacy_shp_tmp"
    shp_tmp.mkdir(exist_ok=True)
    shp_file = shp_tmp / "legacy_cadastral_synthetic.shp"
    legacy_gdf.rename(columns={"dataset_tag": "DATA_TAG", "boundary_state": "BND_STATE"}).to_file(shp_file)
    legacy_zip_path = out / "legacy_cadastral_synthetic_shp.zip"
    with zipfile.ZipFile(legacy_zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for f in shp_tmp.iterdir():
            if f.is_file():
                zf.write(f, arcname=f.name)
    for f in shp_tmp.iterdir():
        f.unlink()
    shp_tmp.rmdir()

    manifest = {
        "dataset_tag": SYNTHETIC_TAG,
        "warning": "SYNTHETIC_TEST_ONLY — generated for end-to-end software testing and CI, NOT real-world UAV survey results.",
        "crs": DEFAULT_CRS,
        "orthophoto": str(ortho_path),
        "dsm": str(dsm_path),
        "ungeoreferenced_png": str(ungeo_png),
        "gcps_json": str(gcp_path),
        "legacy_geojson": str(legacy_geojson_path),
        "legacy_shapefile_zip": str(legacy_zip_path),
        "ground_truth_geojson": str(gt_geojson_path),
        "parcel_count": len(gt_records),
    }
    (out / "SYNTHETIC_MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate SYNTHETIC_TEST_ONLY cadastral dataset bundle.")
    parser.add_argument("--out", default="./data/synthetic_test_bundle", help="Output directory")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")
    args = parser.parse_args()
    res = generate_synthetic_bundle(args.out, seed=args.seed)
    print(json.dumps(res, indent=2))
