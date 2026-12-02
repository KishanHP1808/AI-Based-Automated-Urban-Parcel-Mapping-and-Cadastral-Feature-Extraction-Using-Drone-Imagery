# Real-World UAV & Open-License Cadastral Data Guide

## 1. Real-World UAV Imagery Acquisition Protocol
To produce survey-grade orthomosaics and Digital Surface Models (DSM) compatible with **Urban Cadastral AI** (adapted from Mirzapour et al., 2026 & Suwardhi et al., 2025):

1. **Flight Planning:**
   - **Altitude:** 60–90 m AGL (yielding 2–4 cm/px Ground Sample Distance on a 20 MP RGB sensor).
   - **Overlap:** **75–80% forward overlap**, **65–70% side overlap** (critical for dense urban rooflines and narrow alleyways).
   - **Camera Angle:** Nadir (`-90°`) primary grid; optional `-70°` oblique cross-grid for improved building facade / overhang reconstruction.
   - **Lighting:** Solar elevation > 35° (avoiding long early-morning/late-evening shadows that degrade boundary visibility).
2. **Ground Control Points (GCPs) & Held-Out Checkpoints:**
   - Place high-contrast checkerboard targets evenly across the perimeter and interior of the study block.
   - Survey targets with RTK-GNSS / Total Station in a projected metric CRS (e.g., `EPSG:32643` UTM Zone 43N for Karnataka).
   - Reserve **at least 25–30% of targets as independent held-out checkpoints** (`is_checkpoint = true`) so horizontal `RMSE_xy` is measured honestly without data leakage.
3. **Orthomosaic & DSM Generation (OpenDroneMap / WebODM):**
   - Run WebODM / ODM with `--dsm --dtm --orthophoto-resolution 3.0` and import the GCP list (`gcp_list.txt`).
   - Export:
     - `odm_orthophoto.tif` (GeoTIFF, projected CRS)
     - `dsm.tif` (GeoTIFF elevation raster for nDSM overhang & building-height filtering)

---

## 2. Open-License Fallback Datasets (No Drone Required)
When local UAV flight permission is unavailable, use open-license datasets while preserving exact licensing attribution:

1. **OpenAerialMap (OAM):**
   - Portal: https://map.openaerialmap.org
   - Filter by **CC-BY 4.0** / **CC0** high-resolution UAV orthophotos (`<= 10 cm/px`) over urban/semi-urban blocks.
   - Download the GeoTIFF directly (`EPSG:4326` or UTM — `preprocessing.py` will automatically detect and reproject to your project CRS).
2. **CadastreVision / CadNet Benchmark (Grift, Persello, & Koeva, 2026):**
   - Provides open aerial/UAV RGB orthophotos paired with vectorized parcel polygons for evaluating `IoU`, `Boundary F1 @0.5m`, and `Boundary F1 @1.0m`.
3. **Municipal Open GIS / OSM Building & Parcel Layers:**
   - Export public building footprints or municipal ward maps as GeoJSON/GeoPackage, then introduce controlled test shifts/rotations to benchmark Module 4 (ICP + LSA) if legacy survey maps are confidential.

---

## 3. Legacy Cadastral Map Preparation
Supported vector formats:
- **ESRI Shapefile ZIP:** Must contain `.shp`, `.shx`, `.dbf`, and `.prj` (missing `.prj` is rejected rather than silently guessing CRS).
- **GeoJSON / GeoPackage (`.geojson`, `.gpkg`):** Must embed valid CRS metadata.
- **KML / CSV:** CSV requires `wkt` or `(lon, lat)` or `(x, y)` + `crs`.

---

## 4. Synthetic Test Dataset (`SYNTHETIC_TEST_ONLY`)
Run `python scripts/generate_synthetic_data.py --out ./data/synthetic_test_bundle` (or click **Load SYNTHETIC_TEST_ONLY** in the Web UI).
All generated files carry explicit `SYNTHETIC_TEST_ONLY` tags in GeoTIFF tags, GeoJSON properties, Shapefile attributes, and manifests so they are **never** confused with real-world UAV research findings.
