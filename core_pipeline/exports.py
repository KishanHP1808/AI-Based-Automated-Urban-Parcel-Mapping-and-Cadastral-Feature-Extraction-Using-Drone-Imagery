"""Module 6a: Multi-Format GIS Export Bundle (GeoJSON, Shapefile, GPKG, KML, CSV, QML, ZIP)."""

from __future__ import annotations

import json
import logging
import shutil
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import fiona
import geopandas as gpd
import pandas as pd

from .config import LEGAL_DISCLAIMER, BoundaryState

logger = logging.getLogger(__name__)

# Enable KML driver in Fiona if available
try:
    fiona.supported_drivers["KML"] = "rw"
    fiona.supported_drivers["LIBKML"] = "rw"
except Exception as exc:
    logger.debug("KML driver registration unavailable in Fiona: %s", exc)


QML_PARCELS_STYLE = """<!DOCTYPE qgis PUBLIC 'http://mrcc.com/qgis.dtd' 'SYSTEM'>
<qgis styleCategories="Symbology|Labeling" version="3.34">
  <renderer-v2 attr="boundary_state" type="categorizedSymbol" symbollevels="0" enableorderby="0">
    <categories>
      <category value="existing_cadastral" label="Existing Cadastral (Legacy)" symbol="0" render="true"/>
      <category value="ai_detected" label="AI Detected (Visible Features)" symbol="1" render="true"/>
      <category value="inferred_occluded" label="Inferred Occluded (Uncertain Draft)" symbol="2" render="true"/>
      <category value="auto_adjusted" label="Auto-Adjusted (ICP + LSA)" symbol="3" render="true"/>
      <category value="manually_verified" label="Manually Verified (HITL)" symbol="4" render="true"/>
    </categories>
    <symbols>
      <symbol name="0" type="fill" alpha="0.35"><layer class="SimpleFill"><prop k="color" v="120,120,120,80"/><prop k="outline_color" v="90,90,90,255"/><prop k="outline_width" v="0.5"/></layer></symbol>
      <symbol name="1" type="fill" alpha="0.45"><layer class="SimpleFill"><prop k="color" v="37,99,235,60"/><prop k="outline_color" v="37,99,235,255"/><prop k="outline_width" v="0.6"/></layer></symbol>
      <symbol name="2" type="fill" alpha="0.35"><layer class="SimpleFill"><prop k="color" v="220,38,38,40"/><prop k="outline_color" v="220,38,38,255"/><prop k="outline_style" v="dash"/><prop k="outline_width" v="0.7"/></layer></symbol>
      <symbol name="3" type="fill" alpha="0.40"><layer class="SimpleFill"><prop k="color" v="234,88,12,50"/><prop k="outline_color" v="234,88,12,255"/><prop k="outline_width" v="0.6"/></layer></symbol>
      <symbol name="4" type="fill" alpha="0.45"><layer class="SimpleFill"><prop k="color" v="22,163,74,60"/><prop k="outline_color" v="22,163,74,255"/><prop k="outline_width" v="0.8"/></layer></symbol>
    </symbols>
  </renderer-v2>
</qgis>
"""

QML_BOUNDARIES_STYLE = """<!DOCTYPE qgis PUBLIC 'http://mrcc.com/qgis.dtd' 'SYSTEM'>
<qgis styleCategories="Symbology" version="3.34">
  <renderer-v2 attr="boundary_state" type="categorizedSymbol" symbollevels="0">
    <categories>
      <category value="existing_cadastral" label="Existing Cadastral" symbol="0" render="true"/>
      <category value="ai_detected" label="AI Detected" symbol="1" render="true"/>
      <category value="inferred_occluded" label="Inferred Occluded (Warning)" symbol="2" render="true"/>
      <category value="auto_adjusted" label="Auto-Adjusted" symbol="3" render="true"/>
      <category value="manually_verified" label="Manually Verified" symbol="4" render="true"/>
    </categories>
    <symbols>
      <symbol name="0" type="line"><layer class="SimpleLine"><prop k="line_color" v="107,114,128,255"/><prop k="line_width" v="0.5"/></layer></symbol>
      <symbol name="1" type="line"><layer class="SimpleLine"><prop k="line_color" v="37,99,235,255"/><prop k="line_width" v="0.7"/></layer></symbol>
      <symbol name="2" type="line"><layer class="SimpleLine"><prop k="line_color" v="220,38,38,255"/><prop k="line_style" v="dash"/><prop k="line_width" v="0.9"/></layer></symbol>
      <symbol name="3" type="line"><layer class="SimpleLine"><prop k="line_color" v="249,115,22,255"/><prop k="line_width" v="0.7"/></layer></symbol>
      <symbol name="4" type="line"><layer class="SimpleLine"><prop k="line_color" v="22,163,74,255"/><prop k="line_width" v="0.9"/></layer></symbol>
    </symbols>
  </renderer-v2>
</qgis>
"""


def _sanitize_for_shapefile(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Truncate column names to <=10 chars uniquely and stringify complex objects for ESRI Shapefile."""
    out = gdf.copy()
    rename_map: Dict[str, str] = {}
    used = set()
    for col in out.columns:
        if col == "geometry":
            continue
        short = col[:10]
        idx = 1
        while short in used:
            suffix = str(idx)
            short = f"{col[: 10 - len(suffix)]}{suffix}"
            idx += 1
        used.add(short)
        rename_map[col] = short
        if out[col].dtype == object:
            out[col] = out[col].apply(lambda v: json.dumps(v) if isinstance(v, (dict, list)) else v)
    return out.rename(columns=rename_map)


def export_layer_formats(
    layers: Dict[str, gpd.GeoDataFrame],
    output_dir: str | Path,
    bundle_name: str = "cadastral_export",
    dataset_tag: Optional[str] = None,
    extra_raster_path: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Export GIS layers into GeoJSON, Shapefile, GeoPackage, KML, CSV, QML, and a single ZIP."""
    out_dir = Path(output_dir)
    stage_dir = out_dir / f"{bundle_name}_files"
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)

    exported_files: List[str] = []
    gpkg_path = stage_dir / f"{bundle_name}.gpkg"

    for layer_name, gdf in layers.items():
        if gdf is None or len(gdf) == 0:
            continue

        clean_gdf = gdf.copy()
        clean_gdf["legal_note"] = "ADVISORY_NON_LEGAL_DRAFT"
        if dataset_tag:
            clean_gdf["data_tag"] = dataset_tag

        # 1. GeoJSON (WGS84 per RFC 7946 + native CRS copy if projected)
        gj_native = stage_dir / f"{layer_name}.geojson"
        clean_gdf.to_file(gj_native, driver="GeoJSON")
        exported_files.append(gj_native.name)

        # 2. GeoPackage (preserves projected CRS & full field names)
        clean_gdf.to_file(gpkg_path, layer=layer_name, driver="GPKG")

        # 3. ESRI Shapefile
        shp_dir = stage_dir / f"{layer_name}_shp"
        shp_dir.mkdir(exist_ok=True)
        shp_gdf = _sanitize_for_shapefile(clean_gdf)
        shp_path = shp_dir / f"{layer_name}.shp"
        shp_gdf.to_file(shp_path, driver="ESRI Shapefile", encoding="utf-8")
        exported_files.append(f"{layer_name}_shp/{layer_name}.shp")

        # 4. CSV with WKT + native CRS string
        csv_df = pd.DataFrame(clean_gdf.drop(columns=["geometry"]))
        csv_df["crs"] = clean_gdf.crs.to_string() if clean_gdf.crs else "UNKNOWN"
        csv_df["wkt"] = clean_gdf.geometry.apply(lambda g: g.wkt if g is not None else "")
        csv_path = stage_dir / f"{layer_name}.csv"
        csv_df.to_csv(csv_path, index=False)
        exported_files.append(csv_path.name)

        # 5. KML (WGS84)
        try:
            kml_gdf = clean_gdf.to_crs("EPSG:4326") if clean_gdf.crs else clean_gdf
            kml_path = stage_dir / f"{layer_name}.kml"
            kml_gdf.to_file(kml_path, driver="KML")
            exported_files.append(kml_path.name)
        except Exception as exc:
            logger.debug("Skipping KML export for layer %s: %s", layer_name, exc)

    if gpkg_path.exists():
        exported_files.append(gpkg_path.name)

    # 6. QGIS QML Style files
    qml_parcels = stage_dir / "parcels_style.qml"
    qml_parcels.write_text(QML_PARCELS_STYLE, encoding="utf-8")
    qml_bounds = stage_dir / "boundaries_style.qml"
    qml_bounds.write_text(QML_BOUNDARIES_STYLE, encoding="utf-8")
    exported_files.extend([qml_parcels.name, qml_bounds.name])

    # 7. Optional GeoTIFF copy
    if extra_raster_path and Path(extra_raster_path).is_file():
        dst_tif = stage_dir / Path(extra_raster_path).name
        shutil.copy2(extra_raster_path, dst_tif)
        exported_files.append(dst_tif.name)

    # 8. Manifest with strict legal & state metadata
    manifest = {
        "bundle_name": bundle_name,
        "legal_disclaimer": LEGAL_DISCLAIMER,
        "boundary_states": [s.value for s in BoundaryState],
        "dataset_tag": dataset_tag or "USER_UPLOADED_DATA",
        "files": exported_files,
    }
    manifest_path = stage_dir / "EXPORT_MANIFEST.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Package ZIP
    zip_path = out_dir / f"{bundle_name}.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_p in stage_dir.rglob("*"):
            if file_p.is_file():
                zf.write(file_p, arcname=file_p.relative_to(stage_dir))

    return {
        "zip_path": str(zip_path),
        "stage_dir": str(stage_dir),
        "files": exported_files,
        "manifest": manifest,
    }
