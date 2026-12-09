"""File validation, secure storage, raster preview/tile rendering, and vector inspection."""

from __future__ import annotations

import io
import logging
import re
import uuid
from pathlib import Path
from typing import Any, Dict

import cv2
import numpy as np
import rasterio
from fastapi import HTTPException, UploadFile
from PIL import Image
from rasterio.warp import transform_bounds

from core_pipeline.preprocessing import (
    compute_image_quality,
    enhance_orthophoto,
    inspect_raster,
    load_and_reproject_vector,
    read_rgb_and_transform,
)
from core_pipeline.config import PipelineConfig

from ..settings import settings

logger = logging.getLogger(__name__)

ALLOWED_RASTER_EXTS = {".tif", ".tiff", ".png", ".jpg", ".jpeg"}
ALLOWED_VECTOR_EXTS = {".geojson", ".json", ".gpkg", ".shp", ".zip", ".kml", ".csv"}
ALLOWED_ALL_EXTS = ALLOWED_RASTER_EXTS | ALLOWED_VECTOR_EXTS


def _safe_filename(filename: str) -> str:
    base = Path(filename).name
    clean = re.sub(r"[^a-zA-Z0-9._-]", "_", base)
    return clean or f"upload_{uuid.uuid4().hex[:8]}"


async def save_uploaded_file(
    upload: UploadFile,
    project_id: int,
    dataset_kind: str,
) -> Path:
    """Validate extension & size and save upload safely under project upload directory."""
    if not upload.filename:
        raise HTTPException(status_code=400, detail="Missing uploaded filename.")
    ext = Path(upload.filename).suffix.lower()
    if ext not in ALLOWED_ALL_EXTS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file extension '{ext}'. Allowed: {sorted(ALLOWED_ALL_EXTS)}",
        )

    dest_dir = Path(settings.UPLOAD_DIR) / f"project_{project_id}" / dataset_kind
    dest_dir.mkdir(parents=True, exist_ok=True)
    safe_name = f"{uuid.uuid4().hex[:8]}_{_safe_filename(upload.filename)}"
    dest_path = dest_dir / safe_name

    max_bytes = settings.MAX_UPLOAD_MB * 1024 * 1024
    total_written = 0
    with open(dest_path, "wb") as out_f:
        while True:
            chunk = await upload.read(1024 * 1024)
            if not chunk:
                break
            total_written += len(chunk)
            if total_written > max_bytes:
                out_f.close()
                dest_path.unlink(missing_ok=True)
                raise HTTPException(
                    status_code=413,
                    detail=f"File exceeds maximum allowed size ({settings.MAX_UPLOAD_MB} MB).",
                )
            out_f.write(chunk)

    return dest_path


def inspect_uploaded_dataset(
    file_path: Path,
    dataset_kind: str,
    target_crs: str,
) -> Dict[str, Any]:
    """Inspect raster or vector metadata, CRS, quality, and WGS84 overlay bounds."""
    ext = file_path.suffix.lower()

    if dataset_kind in {"orthophoto", "dsm"} or ext in ALLOWED_RASTER_EXTS:
        meta = inspect_raster(file_path)
        quality_dict: Dict[str, Any] = {}
        wgs84_bounds = None

        if dataset_kind == "orthophoto":
            try:
                rgb, _, _ = read_rgb_and_transform(file_path)
                iq, shadow_mask = compute_image_quality(rgb)
                quality_dict = iq.__dict__
                # Generate compact web preview images next to uploaded raster without slowing serverless uploads
                prev_dir = file_path.parent / f"{file_path.stem}_previews"
                prev_dir.mkdir(exist_ok=True)
                ph, pw = rgb.shape[:2]
                prev_scale = min(1.0, 1024.0 / max(ph, pw, 1))
                prev_rgb = (
                    cv2.resize(rgb, (max(1, int(pw * prev_scale)), max(1, int(ph * prev_scale))), interpolation=cv2.INTER_AREA)
                    if prev_scale < 1.0
                    else rgb
                )
                prev_shadow = (
                    cv2.resize(
                        (shadow_mask * 255).astype(np.uint8),
                        (prev_rgb.shape[1], prev_rgb.shape[0]),
                        interpolation=cv2.INTER_NEAREST,
                    )
                    if prev_scale < 1.0
                    else (shadow_mask * 255).astype(np.uint8)
                )
                enh = enhance_orthophoto(prev_rgb, PipelineConfig())
                png_flags = [cv2.IMWRITE_PNG_COMPRESSION, 3]
                for name, arr in [
                    ("original.png", prev_rgb),
                    ("enhanced.png", enh["enhanced_rgb"]),
                    ("edge_map.png", enh["edge_map"]),
                    ("shadow_map.png", prev_shadow),
                ]:
                    p_out = prev_dir / name
                    if arr.ndim == 2:
                        cv2.imwrite(str(p_out), arr, png_flags)
                    else:
                        cv2.imwrite(str(p_out), cv2.cvtColor(arr, cv2.COLOR_RGB2BGR), png_flags)
            except Exception as exc:
                quality_dict = {"warning": f"Preview generation skipped: {exc}"}

        if meta.georeferenced and meta.crs and meta.bounds:
            try:
                west, south, east, north = transform_bounds(meta.crs, "EPSG:4326", *meta.bounds)
                wgs84_bounds = [[south, west], [north, east]]
            except Exception:
                wgs84_bounds = None

        # Detect SYNTHETIC_TEST_ONLY tag from GeoTIFF metadata if present
        dataset_tag = "USER_DATASET"
        try:
            with rasterio.open(file_path) as src:
                tags = src.tags()
                if tags.get("DATASET_TAG") == "SYNTHETIC_TEST_ONLY":
                    dataset_tag = "SYNTHETIC_TEST_ONLY"
        except Exception as exc:
            logger.debug("Dataset tag inspection skipped for %s: %s", file_path.name, exc)

        return {
            "file_format": ext.lstrip("."),
            "crs": meta.crs,
            "georeferenced": meta.georeferenced,
            "georeferencing_required": meta.georeferencing_required,
            "width_px": meta.width,
            "height_px": meta.height,
            "bands": meta.bands,
            "resolution_m": meta.resolution_x,
            "feature_count": None,
            "dataset_tag": dataset_tag,
            "quality_metrics_json": quality_dict,
            "metadata_json": {
                "bounds": meta.bounds,
                "wgs84_bounds": wgs84_bounds,
                "warnings": meta.warnings,
            },
        }

    # Vector dataset inspection
    try:
        gdf, info = load_and_reproject_vector(file_path, target_crs)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    dataset_tag = "USER_DATASET"
    if "dataset_tag" in gdf.columns and (gdf["dataset_tag"] == "SYNTHETIC_TEST_ONLY").any():
        dataset_tag = "SYNTHETIC_TEST_ONLY"
    elif "DATA_TAG" in gdf.columns and (gdf["DATA_TAG"] == "SYNTHETIC_TEST_ONLY").any():
        dataset_tag = "SYNTHETIC_TEST_ONLY"

    wgs84_bounds = None
    try:
        b = gdf.to_crs("EPSG:4326").total_bounds  # minx, miny, maxx, maxy
        wgs84_bounds = [[float(b[1]), float(b[0])], [float(b[3]), float(b[2])]]
    except Exception as exc:
        logger.debug("Could not transform vector bounds to WGS84 for %s: %s", file_path.name, exc)

    return {
        "file_format": ext.lstrip("."),
        "crs": info.get("source_crs"),
        "georeferenced": True,
        "georeferencing_required": False,
        "width_px": None,
        "height_px": None,
        "bands": None,
        "resolution_m": None,
        "feature_count": info.get("feature_count", len(gdf)),
        "dataset_tag": dataset_tag,
        "quality_metrics_json": {},
        "metadata_json": {
            "reprojected_to": info.get("target_crs"),
            "shapefile_bundle": info.get("shapefile_bundle"),
            "wgs84_bounds": wgs84_bounds,
            "warnings": info.get("warnings", []),
        },
    }


def render_raster_png_bytes(raster_path: Path, max_dim: int = 1600) -> bytes:
    """Render a raster (GeoTIFF/PNG/JPG) into web-friendly PNG bytes for Leaflet/preview."""
    rgb, _, _ = read_rgb_and_transform(raster_path)
    h, w = rgb.shape[:2]
    if max(h, w) > max_dim:
        scale = max_dim / max(h, w)
        rgb = cv2.resize(rgb, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    img = Image.fromarray(rgb)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()
