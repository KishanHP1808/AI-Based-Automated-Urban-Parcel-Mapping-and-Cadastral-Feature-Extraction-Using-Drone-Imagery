"""Module 1: Ingestion, CRS Validation, Image Quality Assessment, Enhancement, and Tiling."""

from __future__ import annotations

import logging
import shutil
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from pyproj import CRS
from rasterio.transform import Affine
from rasterio.warp import Resampling, calculate_default_transform, reproject
from shapely import wkt as shapely_wkt
from shapely.geometry import Point

from .config import PipelineConfig, sanitize_gtiff_profile

logger = logging.getLogger(__name__)


@dataclass
class RasterMetadata:
    """Validated metadata and georeferencing status for an input raster."""

    path: str
    driver: str
    width: int
    height: int
    bands: int
    dtype: str
    crs: Optional[str]
    georeferenced: bool
    georeferencing_required: bool
    bounds: Optional[Tuple[float, float, float, float]] = None
    resolution_x: Optional[float] = None
    resolution_y: Optional[float] = None
    transform: Optional[List[float]] = None
    warnings: List[str] = field(default_factory=list)


@dataclass
class ImageQualityReport:
    """Quantitative image quality metrics for UAV orthophoto screening."""

    blur_laplacian_var: float
    blur_status: str
    mean_brightness: float
    contrast_std: float
    shadow_fraction: float
    highlight_clipped_fraction: float
    overall_quality: str


@dataclass
class TileSpec:
    """Single overlapping raster tile specification."""

    tile_id: str
    row_idx: int
    col_idx: int
    x_off: int
    y_off: int
    width: int
    height: int
    transform: Affine


def inspect_raster(raster_path: str | Path) -> RasterMetadata:
    """Inspect a raster file and strictly check CRS and spatial transform presence.

    Never silently assigns an arbitrary CRS to an ungeoreferenced raster.
    """
    path = Path(raster_path)
    if not path.is_file():
        raise FileNotFoundError(f"Raster file not found: {path}")

    warnings: List[str] = []
    with rasterio.open(path) as src:
        crs_str = src.crs.to_string() if src.crs else None
        is_identity_transform = src.transform == Affine.identity()
        # Rasterio uses identity or pixel-space flip when unreferenced
        has_valid_transform = (
            not is_identity_transform
            and src.transform is not None
            and abs(src.transform.a) > 0
            and abs(src.transform.e) > 0
        )
        georeferenced = bool(crs_str is not None and has_valid_transform)

        if crs_str is None:
            warnings.append(
                "Missing CRS: raster lacks coordinate reference system metadata. "
                "Route through GCP georeferencing workflow before spatial analysis."
            )
        if not has_valid_transform:
            warnings.append(
                "Missing/identity geotransform: raster is in raw pixel space. "
                "GCP georeferencing is required."
            )

        res_x, res_y = (abs(src.transform.a), abs(src.transform.e)) if src.transform else (None, None)
        bounds = tuple(map(float, src.bounds)) if georeferenced else None

        return RasterMetadata(
            path=str(path),
            driver=src.driver,
            width=int(src.width),
            height=int(src.height),
            bands=int(src.count),
            dtype=str(src.dtypes[0]),
            crs=crs_str,
            georeferenced=georeferenced,
            georeferencing_required=not georeferenced,
            bounds=bounds,
            resolution_x=float(res_x) if res_x is not None else None,
            resolution_y=float(res_y) if res_y is not None else None,
            transform=list(src.transform)[:6] if src.transform else None,
            warnings=warnings,
        )


def reproject_raster(
    input_path: str | Path,
    output_path: str | Path,
    target_crs: str,
) -> RasterMetadata:
    """Reproject a georeferenced raster into target_crs. Raises if source CRS is missing."""
    meta = inspect_raster(input_path)
    if not meta.georeferenced or meta.crs is None:
        raise ValueError(
            "Cannot reproject an ungeoreferenced raster without CRS. "
            "Use the GCP georeferencing workflow first."
        )

    dst_crs = CRS.from_user_input(target_crs)
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with rasterio.open(input_path) as src:
        if CRS.from_user_input(src.crs) == dst_crs:
            # Copy directly if CRS already matches
            profile = sanitize_gtiff_profile(src.profile)
            with rasterio.open(out_path, "w", **profile) as dst:
                dst.write(src.read())
            return inspect_raster(out_path)

        transform, width, height = calculate_default_transform(
            src.crs, dst_crs, src.width, src.height, *src.bounds
        )
        profile = sanitize_gtiff_profile(src.profile)
        profile.update(
            {
                "driver": "GTiff",
                "crs": dst_crs,
                "transform": transform,
                "width": width,
                "height": height,
                "compress": "deflate",
            }
        )
        with rasterio.open(out_path, "w", **profile) as dst:
            for i in range(1, src.count + 1):
                reproject(
                    source=rasterio.band(src, i),
                    destination=rasterio.band(dst, i),
                    src_transform=src.transform,
                    src_crs=src.crs,
                    dst_transform=transform,
                    dst_crs=dst_crs,
                    resampling=Resampling.bilinear,
                )

    return inspect_raster(out_path)


def read_rgb_and_transform(raster_path: str | Path) -> Tuple[np.ndarray, Affine, Optional[str]]:
    """Read a raster as HxWx3 uint8 RGB array along with its Affine transform and CRS string."""
    with rasterio.open(raster_path) as src:
        count = src.count
        if count >= 3:
            arr = src.read([1, 2, 3])
            rgb = np.transpose(arr, (1, 2, 0))
        elif count == 1:
            band = src.read(1)
            rgb = np.stack([band, band, band], axis=-1)
        else:
            b1 = src.read(1)
            b2 = src.read(2)
            rgb = np.stack([b1, b2, b2], axis=-1)

        if rgb.dtype != np.uint8:
            rgb_f = rgb.astype(np.float32)
            p2, p98 = np.percentile(rgb_f, (2, 98))
            denom = max(float(p98 - p2), 1e-6)
            rgb = np.clip((rgb_f - p2) / denom * 255.0, 0, 255).astype(np.uint8)

        crs_str = src.crs.to_string() if src.crs else None
        return rgb, src.transform, crs_str


def validate_shapefile_bundle(path: Path) -> Dict[str, Any]:
    """Check whether .shp has required sidecar files (.shx, .dbf, .prj)."""
    stem = path.with_suffix("")
    required = [".shp", ".shx", ".dbf", ".prj"]
    present = [ext for ext in required if stem.with_suffix(ext).is_file()]
    missing = [ext for ext in required if ext not in present]
    return {
        "valid_bundle": len(missing) == 0,
        "present_components": present,
        "missing_components": missing,
    }


def safe_extract_zip(
    zip_path: str | Path,
    dest_dir: str | Path,
    *,
    max_files: int = 2000,
    max_total_bytes: int = 512 * 1024 * 1024,
) -> List[Path]:
    """Safely extract a ZIP archive preventing ZipSlip traversal, symlinks, and ZipBombs."""
    src = Path(zip_path)
    dest_root = Path(dest_dir).resolve()
    dest_root.mkdir(parents=True, exist_ok=True)
    extracted: List[Path] = []
    total_written = 0
    chunk_size = 64 * 1024

    with zipfile.ZipFile(src, "r") as zf:
        for member in zf.infolist():
            if member.is_dir():
                continue
            # Reject POSIX symlink entries embedded inside ZIP archives
            if ((member.external_attr >> 16) & 0o170000) == 0o120000:
                raise ValueError(f"Unsafe symlink entry in ZIP archive: {member.filename}")
            if len(extracted) >= max_files:
                raise ValueError(f"ZIP archive exceeds maximum allowed entry count ({max_files}).")

            target = (dest_root / member.filename).resolve()
            if not target.is_relative_to(dest_root):
                raise ValueError(f"Unsafe path traversal entry in ZIP archive: {member.filename}")

            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member, "r") as src_f, open(target, "wb") as out_f:
                while True:
                    chunk = src_f.read(chunk_size)
                    if not chunk:
                        break
                    total_written += len(chunk)
                    if total_written > max_total_bytes:
                        raise ValueError("ZIP archive exceeds maximum allowed uncompressed size.")
                    out_f.write(chunk)
            extracted.append(target)
    return extracted


def load_and_reproject_vector(
    vector_path: str | Path,
    target_crs: str,
) -> Tuple[gpd.GeoDataFrame, Dict[str, Any]]:
    """Load Shapefile (or ZIP of shapefile), GeoJSON, GeoPackage, KML, or CSV and reproject.

    Never silently assigns a CRS if vector lacks CRS information.
    """
    path = Path(vector_path)
    if not path.is_file():
        raise FileNotFoundError(f"Vector file not found: {path}")

    info: Dict[str, Any] = {"source_path": str(path), "warnings": []}

    # Handle zipped shapefile bundles
    load_target = path
    if path.suffix.lower() == ".zip":
        extract_dir = path.parent / f"{path.stem}_extracted"
        shutil.rmtree(extract_dir, ignore_errors=True)
        safe_extract_zip(path, extract_dir)
        shp_files = list(extract_dir.rglob("*.shp"))
        if shp_files:
            load_target = shp_files[0]
        else:
            geojson_files = list(extract_dir.rglob("*.geojson")) + list(extract_dir.rglob("*.json"))
            gpkg_files = list(extract_dir.rglob("*.gpkg"))
            if geojson_files:
                load_target = geojson_files[0]
            elif gpkg_files:
                load_target = gpkg_files[0]
            else:
                raise ValueError("ZIP archive contains no .shp, .geojson, or .gpkg vector file.")

    suffix = load_target.suffix.lower()
    if suffix == ".shp":
        bundle = validate_shapefile_bundle(load_target)
        info["shapefile_bundle"] = bundle
        if ".shx" in bundle["missing_components"] or ".dbf" in bundle["missing_components"]:
            raise ValueError(
                f"Incomplete Shapefile bundle. Missing required files: {bundle['missing_components']}"
            )
        if ".prj" in bundle["missing_components"]:
            raise ValueError(
                "Shapefile is missing .prj projection file; CRS cannot be silently assumed."
            )
        gdf = gpd.read_file(load_target)
    elif suffix in {".geojson", ".json", ".gpkg"}:
        gdf = gpd.read_file(load_target)
    elif suffix == ".kml":
        gdf = gpd.read_file(load_target, driver="KML")
    elif suffix == ".csv":
        df = pd.read_csv(load_target)
        if "wkt" in df.columns:
            geoms = [shapely_wkt.loads(val) for val in df["wkt"]]
            gdf = gpd.GeoDataFrame(df.drop(columns=["wkt"]), geometry=geoms)
        elif {"lon", "lat"}.issubset(df.columns):
            geoms = [Point(xy) for xy in zip(df["lon"], df["lat"])]
            gdf = gpd.GeoDataFrame(df, geometry=geoms, crs="EPSG:4326")
        elif {"x", "y"}.issubset(df.columns):
            geoms = [Point(xy) for xy in zip(df["x"], df["y"])]
            crs_col = df["crs"].iloc[0] if "crs" in df.columns else None
            gdf = gpd.GeoDataFrame(df, geometry=geoms, crs=crs_col)
        else:
            raise ValueError("CSV vector input must contain either 'wkt', ('lon','lat'), or ('x','y') columns.")
    else:
        raise ValueError(f"Unsupported vector format: {suffix}")

    if gdf.crs is None:
        raise ValueError(
            f"Vector dataset {path.name} has no CRS defined. Please assign or export with an explicit CRS."
        )

    info["source_crs"] = gdf.crs.to_string()
    info["feature_count"] = int(len(gdf))

    dst_crs = CRS.from_user_input(target_crs)
    if CRS.from_user_input(gdf.crs) != dst_crs:
        gdf = gdf.to_crs(dst_crs)
        info["reprojected"] = True
    else:
        info["reprojected"] = False

    info["target_crs"] = dst_crs.to_string()
    return gdf, info


def compute_image_quality(rgb: np.ndarray, shadow_v_threshold: int = 65) -> Tuple[ImageQualityReport, np.ndarray]:
    """Compute blur, brightness, contrast, shadow fraction, and binary shadow mask."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)

    blur_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    mean_bright = float(np.mean(gray))
    contrast_std = float(np.std(gray))

    v_channel = hsv[:, :, 2]
    s_channel = hsv[:, :, 1]
    # Shadow heuristic: low value and moderate/low saturation or strong dark regions
    shadow_mask = (v_channel < shadow_v_threshold) & (s_channel < 180)
    shadow_frac = float(np.mean(shadow_mask))
    clipped_frac = float(np.mean(gray >= 252))

    if blur_var < 40.0:
        blur_status = "blurry"
    elif blur_var < 120.0:
        blur_status = "moderate_sharpness"
    else:
        blur_status = "sharp"

    if blur_var < 40.0 or mean_bright < 40 or mean_bright > 225:
        overall = "degraded"
    elif shadow_frac > 0.28 or blur_var < 100.0:
        overall = "fair"
    else:
        overall = "good"

    report = ImageQualityReport(
        blur_laplacian_var=round(blur_var, 2),
        blur_status=blur_status,
        mean_brightness=round(mean_bright, 2),
        contrast_std=round(contrast_std, 2),
        shadow_fraction=round(shadow_frac, 4),
        highlight_clipped_fraction=round(clipped_frac, 4),
        overall_quality=overall,
    )
    return report, shadow_mask.astype(np.uint8)


def enhance_orthophoto(
    rgb: np.ndarray,
    config: PipelineConfig,
) -> Dict[str, np.ndarray]:
    """Apply CLAHE, denoising, and edge enhancement; return enhanced RGB and edge map."""
    img = rgb.copy()

    if config.apply_denoise:
        img = cv2.bilateralFilter(img, d=5, sigmaColor=35, sigmaSpace=35)

    if config.apply_clahe:
        lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=config.clahe_clip_limit, tileGridSize=(8, 8))
        l_eq = clahe.apply(l_ch)
        img = cv2.cvtColor(cv2.merge([l_eq, a_ch, b_ch]), cv2.COLOR_LAB2RGB)

    if config.apply_edge_enhance:
        blurred = cv2.GaussianBlur(img, (0, 0), sigmaX=1.2)
        img = cv2.addWeighted(img, 1.35, blurred, -0.35, 0)

    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    gx = cv2.Scharr(gray, cv2.CV_32F, 1, 0)
    gy = cv2.Scharr(gray, cv2.CV_32F, 0, 1)
    edge_mag = np.sqrt(gx**2 + gy**2)
    edge_u8 = np.clip((edge_mag / max(float(edge_mag.max()), 1.0)) * 255.0, 0, 255).astype(np.uint8)

    return {
        "enhanced_rgb": img,
        "edge_map": edge_u8,
    }


def generate_tiles(
    height: int,
    width: int,
    transform: Affine,
    tile_size: int = 1024,
    overlap: int = 128,
) -> List[TileSpec]:
    """Generate overlapping tile grid covering full raster dimensions."""
    step = max(tile_size - overlap, 64)
    tiles: List[TileSpec] = []

    y_starts = list(range(0, max(height - tile_size, 0) + 1, step))
    if not y_starts or y_starts[-1] + tile_size < height:
        y_starts.append(max(height - tile_size, 0))

    x_starts = list(range(0, max(width - tile_size, 0) + 1, step))
    if not x_starts or x_starts[-1] + tile_size < width:
        x_starts.append(max(width - tile_size, 0))

    # Deduplicate while preserving order
    y_starts = list(dict.fromkeys(y_starts))
    x_starts = list(dict.fromkeys(x_starts))

    for r_idx, y_off in enumerate(y_starts):
        th = min(tile_size, height - y_off)
        for c_idx, x_off in enumerate(x_starts):
            tw = min(tile_size, width - x_off)
            tile_transform = transform @ Affine.translation(x_off, y_off)
            tiles.append(
                TileSpec(
                    tile_id=f"tile_r{r_idx:03d}_c{c_idx:03d}",
                    row_idx=r_idx,
                    col_idx=c_idx,
                    x_off=x_off,
                    y_off=y_off,
                    width=tw,
                    height=th,
                    transform=tile_transform,
                )
            )
    return tiles


def stitch_tile_masks(
    tile_masks: List[Dict[str, Any]],
    full_shape: Tuple[int, int],
    nms_iou_threshold: float = 0.65,
) -> List[Dict[str, Any]]:
    """Stitch overlapping tile masks into global coordinates and merge seam duplicates.

    Each item in tile_masks should contain:
      - 'mask': 2D bool/uint8 array in tile coords
      - 'tile': TileSpec
      - 'score': float
      - 'source': str
    """
    H, W = full_shape
    if not tile_masks:
        return []

    global_items: List[Dict[str, Any]] = []
    for item in tile_masks:
        tile: TileSpec = item["tile"]
        if "crop_mask" in item and "bbox_xyxy" in item:
            lx0, ly0, lx1, ly1 = item["bbox_xyxy"]
            crop = item["crop_mask"].astype(bool, copy=False)
            area = int(item.get("area") or crop.sum())
            if area == 0:
                continue
            x0 = int(lx0 + tile.x_off)
            y0 = int(ly0 + tile.y_off)
            x1 = int(lx1 + tile.x_off)
            y1 = int(ly1 + tile.y_off)
            touches_border = bool(
                (ly0 == 0 and tile.y_off > 0)
                or (lx0 == 0 and tile.x_off > 0)
                or (ly1 >= tile.height and tile.y_off + tile.height < H)
                or (lx1 >= tile.width and tile.x_off + tile.width < W)
            )
        else:
            local_mask = item["mask"].astype(bool, copy=False)
            row_has = np.any(local_mask, axis=1)
            if not row_has.any():
                continue
            col_has = np.any(local_mask, axis=0)
            r_idx = np.flatnonzero(row_has)
            c_idx = np.flatnonzero(col_has)
            ly0, ly1 = int(r_idx[0]), int(r_idx[-1]) + 1
            lx0, lx1 = int(c_idx[0]), int(c_idx[-1]) + 1
            crop = local_mask[ly0:ly1, lx0:lx1].copy()
            area = int(crop.sum())
            x0, y0 = lx0 + tile.x_off, ly0 + tile.y_off
            x1, y1 = lx1 + tile.x_off, ly1 + tile.y_off
            touches_border = bool(
                (ly0 == 0 and tile.y_off > 0)
                or (lx0 == 0 and tile.x_off > 0)
                or (ly1 - 1 == tile.height - 1 and tile.y_off + tile.height < H)
                or (lx1 - 1 == tile.width - 1 and tile.x_off + tile.width < W)
            )
        global_items.append(
            {
                "bbox_xyxy": (x0, y0, x1, y1),
                "crop_mask": crop,
                "area": area,
                "score": float(item.get("score", 0.5)),
                "source": item.get("source", "unknown"),
                "touches_tile_border": touches_border,
            }
        )

    # Sort descending by area * score so complete interior masks take priority over truncated seam pieces
    global_items.sort(
        key=lambda m: (0 if m["touches_tile_border"] else 1, m["area"] * m["score"]),
        reverse=True,
    )

    kept: List[Dict[str, Any]] = []
    for cand in global_items:
        cx0, cy0, cx1, cy1 = cand["bbox_xyxy"]
        merged_into_existing = False
        suppress = False

        for ex in kept:
            ex0, ey0, ex1, ey1 = ex["bbox_xyxy"]
            ix0, iy0 = max(cx0, ex0), max(cy0, ey0)
            ix1, iy1 = min(cx1, ex1), min(cy1, ey1)
            if ix0 >= ix1 or iy0 >= iy1:
                continue

            c_sub = cand["crop_mask"][iy0 - cy0 : iy1 - cy0, ix0 - cx0 : ix1 - cx0]
            e_sub = ex["crop_mask"][iy0 - ey0 : iy1 - ey0, ix0 - ex0 : ix1 - ex0]
            inter = int(np.logical_and(c_sub, e_sub).sum())
            if inter == 0:
                continue

            union = cand["area"] + ex["area"] - inter
            iou = inter / max(union, 1)
            containment = inter / max(min(cand["area"], ex["area"]), 1)

            if iou >= nms_iou_threshold or containment >= 0.85:
                suppress = True
                break

            # Seamless tile-stitching: if both masks touch an overlap seam and share significant overlap,
            # union them into one continuous parcel mask across the tile seam.
            if (cand["touches_tile_border"] or ex["touches_tile_border"]) and (inter / max(min(cand["area"], ex["area"]), 1) > 0.25):
                nx0, ny0 = min(cx0, ex0), min(cy0, ey0)
                nx1, ny1 = max(cx1, ex1), max(cy1, ey1)
                merged = np.zeros((ny1 - ny0, nx1 - nx0), dtype=bool)
                merged[ey0 - ny0 : ey1 - ny0, ex0 - nx0 : ex1 - nx0] |= ex["crop_mask"]
                merged[cy0 - ny0 : cy1 - ny0, cx0 - nx0 : cx1 - nx0] |= cand["crop_mask"]
                ex["bbox_xyxy"] = (nx0, ny0, nx1, ny1)
                ex["crop_mask"] = merged
                ex["area"] = int(merged.sum())
                ex["score"] = max(ex["score"], cand["score"])
                ex["touches_tile_border"] = False
                merged_into_existing = True
                break

        if not suppress and not merged_into_existing:
            kept.append(cand)

    return kept
