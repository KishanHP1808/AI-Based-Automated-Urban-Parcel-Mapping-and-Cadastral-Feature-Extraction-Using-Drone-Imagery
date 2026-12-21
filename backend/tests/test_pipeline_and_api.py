"""Comprehensive unit, integration, and API end-to-end tests for Urban Cadastral AI."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
from fastapi.testclient import TestClient
from shapely.geometry import Polygon

from core_pipeline.alignment import georeference_raster_with_gcps
from core_pipeline.classification import FEATURE_NAMES, train_random_forest_classifier
from core_pipeline.config import BoundaryState, PipelineConfig, detect_hardware, seed_everything
from core_pipeline.evaluation import evaluate_against_ground_truth, run_comparative_experiments
from core_pipeline.pipeline import run_full_pipeline
from core_pipeline.preprocessing import inspect_raster, load_and_reproject_vector, read_rgb_and_transform
from core_pipeline.vectorization import conditional_orthogonalize_polygon
from scripts.generate_synthetic_data import SYNTHETIC_TAG, generate_synthetic_bundle


@pytest.fixture(scope="session")
def synthetic_bundle(tmp_path_factory) -> dict:
    out_dir = tmp_path_factory.mktemp("synth_bundle")
    return generate_synthetic_bundle(out_dir, seed=42)


def test_five_boundary_states_defined():
    states = {s.value for s in BoundaryState}
    assert states == {
        "existing_cadastral",
        "ai_detected",
        "inferred_occluded",
        "auto_adjusted",
        "manually_verified",
    }


def test_missing_crs_detected_never_assumed(synthetic_bundle):
    meta = inspect_raster(synthetic_bundle["ungeoreferenced_png"])
    assert meta.georeferenced is False
    assert meta.georeferencing_required is True
    assert meta.crs is None


def test_gcp_georeferencing_and_checkpoint_rmse(synthetic_bundle, tmp_path):
    gcp_payload = json.loads(Path(synthetic_bundle["gcps_json"]).read_text(encoding="utf-8"))
    out_tif = tmp_path / "georef_out.tif"
    res = georeference_raster_with_gcps(
        input_raster_path=synthetic_bundle["ungeoreferenced_png"],
        output_raster_path=out_tif,
        gcps=gcp_payload["gcps"],
        target_crs="EPSG:32643",
    )
    assert out_tif.is_file()
    assert res.checkpoint_count == 2
    assert res.checkpoint_rmse_xy_m is not None
    assert res.checkpoint_rmse_xy_m < 0.25
    meta = inspect_raster(out_tif)
    assert meta.georeferenced is True
    assert meta.crs == "EPSG:32643"


def test_shapefile_zip_validation_and_reprojection(synthetic_bundle):
    gdf, info = load_and_reproject_vector(synthetic_bundle["legacy_shapefile_zip"], "EPSG:32643")
    assert len(gdf) >= 10
    assert info["target_crs"] == "EPSG:32643"


def test_conditional_orthogonalization_preserves_triangles():
    # Near-rectangular noisy quadrilateral should snap cleanly
    rect_noisy = Polygon([(0, 0), (10.1, 0.3), (9.9, 10.2), (-0.2, 10.0)])
    ortho_rect = conditional_orthogonalize_polygon(rect_noisy, angle_tolerance_deg=12.0)
    assert ortho_rect.is_valid and ortho_rect.area > 90.0

    # Non-rectangular triangle (60-deg corner) must NOT be forced into a rectangle
    tri = Polygon([(0, 0), (10, 0), (5, 8.66)])
    ortho_tri = conditional_orthogonalize_polygon(tri, angle_tolerance_deg=12.0)
    assert len(list(ortho_tri.exterior.coords)) == 4
    assert abs(ortho_tri.area - tri.area) < 1e-3


def test_honest_evaluation_without_ground_truth():
    gdf = gpd.GeoDataFrame({"parcel_id": ["P1"], "geometry": [Polygon([(0, 0), (10, 0), (10, 10), (0, 10)])]}, crs="EPSG:32643")
    res = evaluate_against_ground_truth(gdf, None)
    assert res["available"] is False
    assert "Unavailable (reference dataset required)" in res["status"]


def test_random_forest_training_and_metrics(tmp_path):
    rng = np.random.default_rng(7)
    X = np.vstack([rng.normal(0.6, 0.05, (20, len(FEATURE_NAMES))), rng.normal(0.2, 0.05, (20, len(FEATURE_NAMES)))])
    y = np.array(["building"] * 20 + ["tree_canopy"] * 20)
    res = train_random_forest_classifier(X, y, tmp_path / "rf_test.joblib", version_name="rf_test_v1")
    assert res["test_accuracy"] >= 0.85
    assert len(res["confusion_matrix"]) == 2
    assert Path(res["artifact_path"]).is_file()


def test_full_pipeline_synthetic_end_to_end(synthetic_bundle, tmp_path):
    seed_everything(42)
    cfg = PipelineConfig(sam_checkpoint_path="./nonexistent_sam_weights.pth")
    hw = detect_hardware(cfg.sam_checkpoint_path)
    assert hw.sam_checkpoint_exists is False

    out_dir = tmp_path / "run_out"
    res = run_full_pipeline(
        orthophoto_path=synthetic_bundle["orthophoto"],
        output_dir=out_dir,
        config=cfg,
        legacy_cadastral_path=synthetic_bundle["legacy_geojson"],
        ground_truth_path=synthetic_bundle["ground_truth_geojson"],
        dsm_path=synthetic_bundle["dsm"],
        dataset_tag=SYNTHETIC_TAG,
        run_id="TEST-001",
    )
    summary = res["summary"]
    # Honest SAM fallback disclosure
    assert summary["segmentation"]["sam_used"] is False
    assert summary["segmentation"]["execution_mode"] == "classical_watershed_fallback"
    assert summary["vectorization"]["valid_parcels"] >= 8
    assert summary["occlusion"]["occluded_segments"] > 0
    assert summary["alignment"]["post_mean_displacement_m"] <= summary["alignment"]["pre_mean_displacement_m"] + 1e-4
    assert summary["evaluation"]["available"] is True
    assert Path(summary["reports"]["pdf_path"]).is_file()
    assert Path(summary["reports"]["csv_path"]).is_file()
    zip_path = Path(summary["exports"]["zip_path"])
    assert zip_path.is_file()
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = set(zf.namelist())
        assert "parcels_style.qml" in names
        assert "EXPORT_MANIFEST.json" in names
        assert any(n.endswith(".geojson") for n in names)
        assert any(n.endswith(".gpkg") for n in names)
        assert any(n.endswith(".shp") for n in names)
        assert any(n.endswith(".csv") for n in names)


def test_comparative_experiments_runner(synthetic_bundle):
    rgb, transform, crs_str = read_rgb_and_transform(synthetic_bundle["orthophoto"])
    legacy_gdf, _ = load_and_reproject_vector(synthetic_bundle["legacy_geojson"], crs_str)
    gt_gdf, _ = load_and_reproject_vector(synthetic_bundle["ground_truth_geojson"], crs_str)
    cfg = PipelineConfig(sam_checkpoint_path="./nonexistent.pth")
    bench = run_comparative_experiments(rgb, transform, crs_str, cfg, legacy_gdf=legacy_gdf, ground_truth_gdf=gt_gdf)
    keys = {e["experiment"] for e in bench["experiments"]}
    assert {"baseline_canny_hough", "segmentation_only", "segmentation_plus_rf", "full_system"}.issubset(keys)


def test_fastapi_end_to_end_workflow():
    from backend.main import app

    with TestClient(app) as client:
        # 1. Login seeded user
        r = client.post("/api/auth/login-json", json={"email": "analyst@mitvtu.edu.in", "password": "cadastral2026"})
        assert r.status_code == 200
        token = r.json()["access_token"]
        headers = {"Authorization": f"Bearer {token}"}

        # 2. System hardware endpoint
        r_hw = client.get("/api/system/hardware", headers=headers)
        assert r_hw.status_code == 200
        assert len(r_hw.json()["boundary_states"]) == 5

        # 3. Create project (with blank + duplicate validation)
        r_blank = client.post(
            "/api/projects",
            json={"name": "   ", "study_area": "Thandavapura", "location": "Mysuru", "target_crs": "EPSG:32643"},
            headers=headers,
        )
        assert r_blank.status_code == 400

        r_proj = client.post(
            "/api/projects",
            json={"name": "VTU Ward-12 Pilot", "study_area": "Thandavapura", "location": "Mysuru, Karnataka", "target_crs": "EPSG:32643"},
            headers=headers,
        )
        assert r_proj.status_code == 200
        pid = r_proj.json()["id"]

        r_dup = client.post(
            "/api/projects",
            json={"name": "VTU Ward-12 Pilot", "study_area": "Thandavapura", "location": "Mysuru", "target_crs": "EPSG:32643"},
            headers=headers,
        )
        assert r_dup.status_code == 409

        r_list = client.get("/api/projects", headers=headers)
        assert r_list.status_code == 200
        assert any(p["id"] == pid and p["name"] == "VTU Ward-12 Pilot" for p in r_list.json())

        # 4. Load SYNTHETIC_TEST_ONLY bundle
        r_syn = client.post(f"/api/projects/{pid}/load-synthetic", headers=headers)
        assert r_syn.status_code == 200
        ds_list = r_syn.json()["datasets"]
        ds_by_kind = {d["dataset_kind"]: d["id"] for d in ds_list}

        # 5. Execute pipeline synchronously via job service for deterministic test check
        r_run = client.post(
            f"/api/projects/{pid}/runs",
            json={
                "orthophoto_dataset_id": ds_by_kind["orthophoto"],
                "legacy_dataset_id": ds_by_kind["legacy_cadastral"],
                "dsm_dataset_id": ds_by_kind["dsm"],
                "ground_truth_dataset_id": ds_by_kind["ground_truth"],
                "seed": 42,
            },
            headers=headers,
        )
        assert r_run.status_code == 200
        run_id = r_run.json()["id"]

        # Wait for background thread to complete (typically ~2-4s)
        import time

        status_val = "queued"
        for _ in range(120):
            rr = client.get(f"/api/runs/{run_id}", headers=headers)
            assert rr.status_code == 200
            status_val = rr.json()["status"]
            if status_val in {"completed", "failed"}:
                break
            time.sleep(0.5)
        assert status_val == "completed"

        # 6. Map bundle & HITL edit + undo
        r_map = client.get(f"/api/runs/{run_id}/map-bundle", headers=headers)
        assert r_map.status_code == 200
        features = r_map.json()["layers"]["parcels_final"]["features"]
        assert len(features) >= 1
        pcode = features[0]["properties"]["parcel_code"]

        r_edit = client.patch(
            f"/api/runs/{run_id}/parcels/{pcode}",
            json={"boundary_state": "manually_verified", "notes": "Verified via API test"},
            headers=headers,
        )
        assert r_edit.status_code == 200
        assert r_edit.json()["boundary_state"] == "manually_verified"

        r_undo = client.post(f"/api/runs/{run_id}/parcels/{pcode}/undo", headers=headers)
        assert r_undo.status_code == 200
        assert r_undo.json()["undone"] is True

        # 7. Preview image requires authentication
        ortho_id = ds_by_kind["orthophoto"]
        assert client.get(f"/api/datasets/{ortho_id}/preview-image").status_code == 401
        assert client.get(f"/api/datasets/{ortho_id}/preview-image?token={token}").status_code == 200

        # 8. Repeated split creates unique -S2, -S3 codes cleanly
        geom0 = features[0]["geometry"]
        coords0 = geom0["coordinates"][0]
        xs = [pt[0] for pt in coords0]
        ys = [pt[1] for pt in coords0]
        minx, maxx = min(xs), max(xs)
        miny, maxy = min(ys), max(ys)
        y_cut_1 = miny + (maxy - miny) * 0.50

        r_sp1 = client.post(
            f"/api/runs/{run_id}/parcels/split",
            json={
                "parcel_code": pcode,
                "cut_line_wgs84": {
                    "type": "LineString",
                    "coordinates": [[minx - 0.0005, y_cut_1], [maxx + 0.0005, y_cut_1]],
                },
            },
            headers=headers,
        )
        assert r_sp1.status_code == 200
        assert r_sp1.json()["parcels"][1] == f"{pcode}-S2"

        # Fetch updated parcel A bbox and split again -> unique -S3 suffix
        r_map_after = client.get(f"/api/runs/{run_id}/map-bundle", headers=headers)
        feat_a = next(
            f for f in r_map_after.json()["layers"]["parcels_final"]["features"]
            if f["properties"]["parcel_code"] == pcode
        )
        a_coords = feat_a["geometry"]["coordinates"][0]
        a_xs = [pt[0] for pt in a_coords]
        a_ys = [pt[1] for pt in a_coords]
        a_mid_x = (min(a_xs) + max(a_xs)) / 2.0
        r_sp2 = client.post(
            f"/api/runs/{run_id}/parcels/split",
            json={
                "parcel_code": pcode,
                "cut_line_wgs84": {
                    "type": "LineString",
                    "coordinates": [[a_mid_x, min(a_ys) - 0.0005], [a_mid_x, max(a_ys) + 0.0005]],
                },
            },
            headers=headers,
        )
        assert r_sp2.status_code == 200
        assert r_sp2.json()["parcels"][1] == f"{pcode}-S3"

        # Verify ReportLab PDF escaping with special characters (&, <, >) via parcel note
        client.patch(
            f"/api/runs/{run_id}/parcels/{pcode}",
            json={"notes": "Owner A & B <verified>"},
            headers=headers,
        )
        assert client.get(f"/api/runs/{run_id}/parcels/{pcode}/report-pdf", headers=headers).status_code == 200

        # 9. Download PDF & ZIP
        assert client.get(f"/api/runs/{run_id}/reports/pdf", headers=headers).status_code == 200
        assert client.get(f"/api/runs/{run_id}/exports/zip", headers=headers).status_code == 200

        # 10. Cascade project delete succeeds with zero SQLAlchemy SAWarning
        import warnings
        from sqlalchemy.exc import SAWarning

        with warnings.catch_warnings():
            warnings.simplefilter("error", SAWarning)
            r_del = client.delete(f"/api/projects/{pid}", headers=headers)
            assert r_del.status_code == 200
        r_after_del = client.get("/api/projects", headers=headers)
        assert not any(p["id"] == pid for p in r_after_del.json())


def test_fast_segmentation_crop_mask_stitch_compatibility():
    import numpy as np
    from affine import Affine
    from core_pipeline.config import PipelineConfig
    from core_pipeline.preprocessing import TileSpec, stitch_tile_masks
    from core_pipeline.segmentation import Segmenter

    img = np.zeros((256, 256, 3), dtype=np.uint8)
    img[24:120, 24:120] = (210, 90, 75)
    img[140:228, 120:228] = (75, 160, 85)

    seg = Segmenter(PipelineConfig(sam_model_type="classical_fallback", tile_size=256, min_mask_area_px=200))
    res = seg.segment_image(img, Affine.identity())
    assert len(res.masks) >= 1
    assert all("crop_mask" in m and "bbox_xyxy" in m for m in res.masks)

    # Verify stitch_tile_masks still accepts legacy full-tile 'mask' payloads
    tile = TileSpec("tile_0_0", row_idx=0, col_idx=0, x_off=0, y_off=0, width=64, height=64, transform=Affine.identity())
    legacy_mask = np.zeros((64, 64), dtype=bool)
    legacy_mask[10:30, 10:30] = True
    stitched = stitch_tile_masks([{"tile": tile, "mask": legacy_mask, "score": 0.9, "source": "unit"}], (64, 64))
    assert len(stitched) == 1
    assert stitched[0]["area"] == 400
    assert stitched[0]["bbox_xyxy"] == (10, 10, 30, 30)


def test_custom_detector_hardware_detection_and_missing_fallback(tmp_path):
    from affine import Affine
    from core_pipeline.config import PipelineConfig, detect_hardware
    from core_pipeline.segmentation import Segmenter

    missing_det = tmp_path / "missing_detector.pth"
    hw_none = detect_hardware("./nonexistent_sam.pth", str(missing_det))
    assert hw_none.detector_checkpoint_exists is False
    assert hw_none.recommended_execution_mode == "classical_watershed_fallback"

    # Dummy checkpoint path triggers detector_checkpoint_exists=True and graceful fallback on invalid file
    bad_det = tmp_path / "corrupt_detector.pth"
    bad_det.write_bytes(b"not-a-checkpoint")
    hw_det = detect_hardware("./nonexistent_sam.pth", str(bad_det))
    assert hw_det.detector_checkpoint_exists is True
    assert hw_det.recommended_execution_mode.startswith("custom_detector_")

    seg = Segmenter(
        PipelineConfig(
            sam_checkpoint_path="./nonexistent_sam.pth",
            detector_checkpoint_path=str(bad_det),
            tile_size=256,
            min_mask_area_px=200,
        )
    )
    assert seg.detector_used is False
    assert seg.execution_mode == "classical_watershed_fallback"
    img = np.zeros((128, 128, 3), dtype=np.uint8)
    img[20:90, 20:90] = (200, 110, 80)
    res = seg.segment_image(img, Affine.identity())
    assert res.execution_mode == "classical_watershed_fallback"


def test_training_database_library_and_sample_import():
    import io
    from PIL import Image
    from backend.db.database import SessionLocal
    from backend.db.models import TrainingDataset, TrainingSample
    from backend.main import app

    with TestClient(app) as client:
        r = client.post("/api/auth/login-json", json={"email": "analyst@mitvtu.edu.in", "password": "cadastral2026"})
        assert r.status_code == 200
        headers = {"Authorization": f"Bearer {r.json()['access_token']}"}

        # Seed one sample directly into TrainingDataset / TrainingSample
        buf_img = io.BytesIO()
        Image.new("RGB", (256, 256), color=(140, 120, 110)).save(buf_img, format="JPEG")
        buf_msk = io.BytesIO()
        Image.new("L", (256, 256), color=1).save(buf_msk, format="PNG")

        db = SessionLocal()
        try:
            ds = TrainingDataset(
                slug="unit_test_udd_ds",
                name="Unit Test DB Drone Dataset",
                description="Unit test dataset",
                dataset_type="semantic_segmentation",
                total_samples=1,
                train_count=1,
                val_count=0,
                total_annotations=1,
                class_schema_json={"classes": ["building"]},
                summary_json={},
            )
            db.add(ds)
            db.commit()
            db.refresh(ds)

            samp = TrainingSample(
                dataset_id=ds.id,
                sample_code="UNIT-0001",
                source_group="udd6",
                split="train",
                filename="unit_sample.jpg",
                mime_type="image/jpeg",
                width_px=256,
                height_px=256,
                annotation_format="udd_mask_png",
                annotation_filename="unit_sample.png",
                annotation_raw="{}",
                annotations_json=[{"label": "building", "xmin": 30, "ymin": 30, "xmax": 180, "ymax": 180}],
                box_count=1,
                label_summary_json={"building": 100.0},
                image_bytes=buf_img.getvalue(),
                mask_bytes=buf_msk.getvalue(),
            )
            db.add(samp)
            db.commit()
            db.refresh(samp)
            ds_id, samp_id = ds.id, samp.id
        finally:
            db.close()

        r_ds = client.get("/api/training/datasets", headers=headers)
        assert r_ds.status_code == 200
        assert any(d["slug"] == "unit_test_udd_ds" for d in r_ds.json()["datasets"])

        r_list = client.get(f"/api/training/datasets/{ds_id}/samples", headers=headers)
        assert r_list.status_code == 200
        assert r_list.json()["total"] == 1
        assert r_list.json()["items"][0]["sample_code"] == "UNIT-0001"

        assert client.get(f"/api/training/samples/{samp_id}/image?overlay=true", headers=headers).status_code == 200
        assert client.get(f"/api/training/samples/{samp_id}/mask", headers=headers).status_code == 200
        r_ann = client.get(f"/api/training/samples/{samp_id}/annotation", headers=headers)
        assert r_ann.status_code == 200
        assert r_ann.json()["box_count"] == 1

        r_proj = client.post(
            "/api/projects",
            json={"name": "DB Import Test Project", "study_area": "Block DB", "location": "Mysuru", "target_crs": "EPSG:32643"},
            headers=headers,
        )
        assert r_proj.status_code == 200
        pid = r_proj.json()["id"]

        r_imp = client.post(
            f"/api/training/samples/{samp_id}/import-to-project",
            json={"project_id": pid, "auto_georeference": True, "auto_run": False},
            headers=headers,
        )
        assert r_imp.status_code == 200
        assert r_imp.json()["imported"] is True
        assert r_imp.json()["dataset"]["georeferenced"] is True
        assert client.delete(f"/api/projects/{pid}", headers=headers).status_code == 200
