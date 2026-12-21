"""Background pipeline execution service, DB persistence, and Leaflet GeoJSON serialization."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import gc
import threading
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import geopandas as gpd
from pyproj import Transformer
from shapely import make_valid
from shapely.geometry import LineString, MultiPolygon, Polygon, mapping
from shapely.ops import unary_union

from core_pipeline.config import BoundaryState, PipelineConfig, reproject_geometry, to_serializable
from core_pipeline.pipeline import run_full_pipeline

from ..db.database import SessionLocal
from ..db.models import (
    AlignmentLog,
    BoundarySegment,
    Dataset,
    ExportFile,
    LandFeature,
    MismatchError,
    ModelVersion,
    ParcelAdjusted,
    ParcelBlock,
    ParcelExtracted,
    ParcelFinal,
    ParcelOld,
    ProcessingRun,
    ProcessingStage,
    Project,
    ReportRecord,
    db_to_geom,
    geom_to_db,
)
from ..settings import settings


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _persist_run_outputs(run_id: int, result: Dict[str, Any], db_session) -> None:
    """Persist all pipeline GeoDataFrames, metrics, reports, and exports into DB tables."""
    summary = result["summary"]
    layers = result["layers"]

    # Clear prior artifacts if retrying a run
    for model_cls in [
        ParcelBlock,
        ParcelOld,
        ParcelExtracted,
        ParcelAdjusted,
        ParcelFinal,
        BoundarySegment,
        LandFeature,
        MismatchError,
        AlignmentLog,
        ReportRecord,
        ExportFile,
    ]:
        db_session.query(model_cls).filter(model_cls.run_id == run_id).delete()

    # 1. Blocks & Extracted Parcels
    ai_gdf: gpd.GeoDataFrame = layers["parcels_ai_detected"]
    block_id_map: Dict[str, int] = {}
    if len(ai_gdf) > 0:
        for blk_code, grp in ai_gdf.groupby("block_id"):
            hull = unary_union(grp.geometry).convex_hull
            if isinstance(hull, MultiPolygon):
                hull = max(hull.geoms, key=lambda g: g.area)
            blk_geom = hull if isinstance(hull, Polygon) and hull.is_valid else None
            blk = ParcelBlock(
                run_id=run_id,
                block_code=str(blk_code),
                parcel_count=int(len(grp)),
                total_area_sqm=float(grp["area_sqm"].sum()),
                mean_compactness=float(grp["compactness"].mean()) if "compactness" in grp else None,
                mean_rectangularity=float(grp["rectangularity"].mean()) if "rectangularity" in grp else None,
                geom=geom_to_db(blk_geom),
            )
            db_session.add(blk)
            db_session.flush()
            block_id_map[str(blk_code)] = blk.id

        # Map parcel-level occlusion & mean confidence from boundaries
        bnd_gdf: gpd.GeoDataFrame = layers["boundaries_scored"]
        parcel_occ_map: Dict[str, bool] = {}
        parcel_conf_map: Dict[str, float] = {}
        if len(bnd_gdf) > 0:
            for pid, bgrp in bnd_gdf.groupby("parcel_code" if "parcel_code" in bnd_gdf else "parcel_id"):
                parcel_occ_map[str(pid)] = bool(bgrp["is_occluded"].any())
                parcel_conf_map[str(pid)] = float(bgrp["confidence_score"].mean())

        for _, row in ai_gdf.iterrows():
            geom = make_valid(row.geometry)
            if isinstance(geom, MultiPolygon):
                geom = max(geom.geoms, key=lambda g: g.area)
            if not isinstance(geom, Polygon):
                continue
            pid = str(row["parcel_id"])
            bcode = str(row["block_id"])
            is_occ = parcel_occ_map.get(pid, False)
            conf = parcel_conf_map.get(pid, float(row.get("rf_confidence", 0.6)))

            db_session.add(
                ParcelExtracted(
                    run_id=run_id,
                    block_id=block_id_map.get(bcode),
                    parcel_code=pid,
                    block_code=bcode,
                    land_class=str(row["land_class"]),
                    rf_confidence=float(row["rf_confidence"]),
                    boundary_state=BoundaryState.AI_DETECTED.value,
                    area_sqm=float(row["area_sqm"]),
                    perimeter_m=float(row["perimeter_m"]),
                    compactness=float(row.get("compactness", 0.0)),
                    rectangularity=float(row.get("rectangularity", 0.0)),
                    elongation=float(row.get("elongation", 1.0)),
                    vertex_count=int(row.get("vertex_count", 0)),
                    geom=geom_to_db(geom),
                )
            )
            db_session.add(
                ParcelFinal(
                    run_id=run_id,
                    parcel_code=pid,
                    block_code=bcode,
                    boundary_state=BoundaryState.INFERRED_OCCLUDED.value if is_occ else BoundaryState.AI_DETECTED.value,
                    land_class=str(row["land_class"]),
                    area_sqm=float(row["area_sqm"]),
                    perimeter_m=float(row["perimeter_m"]),
                    confidence_score=round(conf, 4),
                    requires_field_verification=bool(is_occ or conf < 0.55),
                    is_occluded=is_occ,
                    geom=geom_to_db(geom),
                )
            )

    # 2. Legacy Parcels (existing_cadastral)
    legacy_gdf = layers.get("parcels_existing_cadastral")
    if legacy_gdf is not None and len(legacy_gdf) > 0:
        for idx, row in legacy_gdf.iterrows():
            geom = make_valid(row.geometry)
            if geom is None or geom.is_empty:
                continue
            attrs = {
                k: to_serializable(v)
                for k, v in row.drop(labels=["geometry"]).items()
            }
            db_session.add(
                ParcelOld(
                    run_id=run_id,
                    parcel_code=str(row.get("parcel_id", f"LEG-{idx + 1:04d}")),
                    boundary_state=BoundaryState.EXISTING_CADASTRAL.value,
                    area_sqm=float(geom.area),
                    attributes_json=attrs,
                    geom=geom_to_db(geom),
                )
            )

    # 3. Auto-Adjusted Legacy Parcels (auto_adjusted)
    adj_gdf = layers.get("parcels_auto_adjusted")
    disp_gdf = layers.get("displacement_vectors")
    disp_map = {}
    if disp_gdf is not None and len(disp_gdf) > 0:
        disp_map = {str(r["parcel_id"]): float(r["displacement_m"]) for _, r in disp_gdf.iterrows()}
    if adj_gdf is not None and len(adj_gdf) > 0:
        for idx, row in adj_gdf.iterrows():
            geom = make_valid(row.geometry)
            if geom is None or geom.is_empty:
                continue
            pcode = str(row.get("parcel_id", f"LEG-{idx + 1:04d}"))
            db_session.add(
                ParcelAdjusted(
                    run_id=run_id,
                    parcel_code=pcode,
                    boundary_state=BoundaryState.AUTO_ADJUSTED.value,
                    displacement_m=disp_map.get(pcode),
                    area_sqm=float(geom.area),
                    geom=geom_to_db(geom),
                )
            )

    # 4. Scored Boundary Segments & Inferred Bridges
    bnd_gdf = layers.get("boundaries_scored")
    if bnd_gdf is not None and len(bnd_gdf) > 0:
        for _, row in bnd_gdf.iterrows():
            geom = row.geometry
            if not isinstance(geom, LineString) or geom.is_empty:
                continue
            db_session.add(
                BoundarySegment(
                    run_id=run_id,
                    boundary_code=str(row["boundary_id"]),
                    parcel_code=str(row["parcel_id"]),
                    block_code=str(row.get("block_code", "")),
                    boundary_state=str(row["boundary_state"]),
                    confidence_score=float(row["confidence_score"]),
                    confidence_status=str(row["confidence_status"]),
                    edge_support=float(row.get("edge_support", 0.0)),
                    occlusion_overlap=float(row.get("occlusion_overlap", 0.0)),
                    is_occluded=bool(row.get("is_occluded", False)),
                    occlusion_reason=row.get("occlusion_reason"),
                    requires_human_review=bool(row.get("requires_human_review", False)),
                    length_m=float(row["length_m"]),
                    geom=geom_to_db(geom),
                )
            )

    brg_gdf = layers.get("boundaries_inferred_occluded")
    if brg_gdf is not None and len(brg_gdf) > 0:
        for _, row in brg_gdf.iterrows():
            geom = row.geometry
            if not isinstance(geom, LineString) or geom.is_empty:
                continue
            db_session.add(
                BoundarySegment(
                    run_id=run_id,
                    boundary_code=str(row["bridge_id"]),
                    parcel_code=str(row["parcel_id"]),
                    block_code=str(row.get("block_code", "")),
                    boundary_state=BoundaryState.INFERRED_OCCLUDED.value,
                    confidence_score=float(row["confidence_score"]),
                    confidence_status="occluded",
                    edge_support=0.0,
                    occlusion_overlap=1.0,
                    is_occluded=True,
                    occlusion_reason=str(row.get("occlusion_reason", "occluded")),
                    requires_human_review=True,
                    length_m=float(row["length_m"]),
                    geom=geom_to_db(geom),
                )
            )

    # 5. Land Features
    feat_gdf = layers.get("land_features")
    if feat_gdf is not None and len(feat_gdf) > 0:
        seg_probs = {
            s.get("segment_id"): s.get("class_probabilities", {})
            for s in result.get("classified_segments", [])
        }
        for idx, row in feat_gdf.iterrows():
            geom = make_valid(row.geometry)
            if isinstance(geom, MultiPolygon):
                geom = max(geom.geoms, key=lambda g: g.area)
            if not isinstance(geom, Polygon) or geom.is_empty:
                continue
            scode = str(row.get("segment_id") or f"SEG-{idx + 1:04d}")
            db_session.add(
                LandFeature(
                    run_id=run_id,
                    segment_code=scode,
                    land_class=str(row["land_class"]),
                    rf_confidence=float(row["rf_confidence"]),
                    is_parcel_candidate=bool(row.get("is_parcel_candidate", False)),
                    area_sqm=float(row["area_sqm"]),
                    class_probs_json=seg_probs.get(scode, {}),
                    geom=geom_to_db(geom),
                )
            )

    # 6. Mismatches & Encroachments
    enc_gdf = layers.get("encroachments")
    enc_geom_map = {}
    if enc_gdf is not None and len(enc_gdf) > 0:
        for _, erow in enc_gdf.iterrows():
            enc_geom_map[str(erow["source_segment_id"])] = erow.geometry

    for m in summary.get("mismatches", []):
        m_geom = enc_geom_map.get(str(m.get("ai_parcel_code")))
        db_session.add(
            MismatchError(
                run_id=run_id,
                mismatch_code=str(m["mismatch_id"]),
                legacy_parcel_code=m.get("legacy_parcel_id"),
                ai_parcel_code=m.get("ai_parcel_id"),
                mismatch_type=str(m["mismatch_type"]),
                severity=str(m["severity"]),
                displacement_m=m.get("centroid_shift_m"),
                iou=m.get("iou"),
                hausdorff_m=m.get("hausdorff_m"),
                area_diff_pct=m.get("area_diff_pct"),
                encroachment_area_sqm=float(m.get("encroachment_area_sqm") or 0.0),
                status="open",
                suggested_action=m.get("suggested_action"),
                geom=geom_to_db(make_valid(m_geom)) if m_geom is not None else None,
            )
        )

    # 7. Alignment Logs
    for slog in summary.get("alignment", {}).get("stage_logs", []):
        db_session.add(
            AlignmentLog(
                run_id=run_id,
                stage=str(slog["stage"]),
                transform_matrix_json=slog.get("matrix", []),
                pre_mean_displacement_m=slog.get("pre_mean_displacement_m"),
                post_mean_displacement_m=slog.get("post_mean_displacement_m"),
                checkpoint_rmse_m=slog.get("rmse_m"),
                residuals_json={"notes": slog.get("notes"), "outliers_suppressed": slog.get("outliers_suppressed", 0)},
            )
        )

    # 8. Reports & Exports
    rep = summary.get("reports", {})
    if rep.get("pdf_path"):
        db_session.add(ReportRecord(run_id=run_id, report_type="job_pdf", file_path=rep["pdf_path"]))
    if rep.get("csv_path"):
        db_session.add(ReportRecord(run_id=run_id, report_type="job_csv", file_path=rep["csv_path"]))

    exp = summary.get("exports", {})
    if exp.get("zip_path"):
        db_session.add(
            ExportFile(
                run_id=run_id,
                export_format="zip_bundle",
                file_path=exp["zip_path"],
                manifest_json=to_serializable(exp.get("manifest", {})),
            )
        )


def execute_pipeline_job_sync(run_id: int) -> None:
    """Execute a ProcessingRun synchronously inside a background worker thread."""
    db = SessionLocal()
    try:
        run = db.query(ProcessingRun).filter(ProcessingRun.id == run_id).first()
        if not run:
            return
        project = db.query(Project).filter(Project.id == run.project_id).first()
        ortho_ds = db.query(Dataset).filter(Dataset.id == run.orthophoto_dataset_id).first()
        legacy_ds = db.query(Dataset).filter(Dataset.id == run.legacy_dataset_id).first() if run.legacy_dataset_id else None
        dsm_ds = db.query(Dataset).filter(Dataset.id == run.dsm_dataset_id).first() if run.dsm_dataset_id else None
        gt_ds = db.query(Dataset).filter(Dataset.id == run.ground_truth_dataset_id).first() if run.ground_truth_dataset_id else None

        run.status = "running"
        run.started_at = _utcnow()
        run.progress_pct = 5
        run.current_stage = "initializing"
        run.error_message = None
        db.commit()

        cfg_dict = dict(run.config_json or {})
        cfg_dict.setdefault("seed", run.seed)
        cfg_dict.setdefault("target_crs", project.target_crs if project else settings.DEFAULT_TARGET_CRS)
        cfg_dict.setdefault("sam_checkpoint_path", settings.SAM_CHECKPOINT_PATH)

        # Resolve active trained models from database ModelVersion registry first, then settings fallback
        if not cfg_dict.get("rf_model_path"):
            active_rf = (
                db.query(ModelVersion)
                .filter(ModelVersion.model_type == "random_forest", ModelVersion.is_active == True)  # noqa: E712
                .order_by(ModelVersion.id.desc())
                .first()
            )
            rf_cand = active_rf.artifact_path if active_rf and active_rf.artifact_path else settings.RF_MODEL_PATH
            if rf_cand and Path(rf_cand).is_file():
                cfg_dict["rf_model_path"] = rf_cand
                if run.model_version_id is None and active_rf is not None:
                    run.model_version_id = active_rf.id

        if not cfg_dict.get("detector_checkpoint_path") and (not ortho_ds or ortho_ds.dataset_tag != "SYNTHETIC_TEST_ONLY"):
            active_det = (
                db.query(ModelVersion)
                .filter(ModelVersion.model_type == "custom_detector", ModelVersion.is_active == True)  # noqa: E712
                .order_by(ModelVersion.id.desc())
                .first()
            )
            det_cand = active_det.artifact_path if active_det and active_det.artifact_path else settings.DRONE_DETECTOR_PATH
            if det_cand and Path(det_cand).is_file():
                cfg_dict["detector_checkpoint_path"] = det_cand
        cfg = PipelineConfig(**cfg_dict)

        out_dir = Path(settings.OUTPUT_DIR) / f"run_{run.id}"

        def _stage_cb(stage_name: str, pct: int, msg: str, payload: Dict[str, Any]) -> None:
            r = db.query(ProcessingRun).filter(ProcessingRun.id == run_id).first()
            if r:
                r.current_stage = stage_name
                r.progress_pct = pct
            db.add(
                ProcessingStage(
                    run_id=run_id,
                    stage_name=stage_name,
                    status="completed" if pct == 100 else "running",
                    progress_pct=pct,
                    log_text=msg,
                    ended_at=_utcnow() if pct == 100 else None,
                )
            )
            db.commit()

        result = run_full_pipeline(
            orthophoto_path=ortho_ds.file_path,
            output_dir=out_dir,
            config=cfg,
            legacy_cadastral_path=legacy_ds.file_path if legacy_ds else None,
            ground_truth_path=gt_ds.file_path if gt_ds else None,
            dsm_path=dsm_ds.file_path if dsm_ds else None,
            project_name=project.name if project else "Project",
            location=project.location if project else "Unknown",
            run_id=f"RUN-{run.id:04d}",
            dataset_tag=ortho_ds.dataset_tag if ortho_ds else "USER_DATASET",
            stage_callback=_stage_cb,
        )

        _persist_run_outputs(run_id, result, db)
        summary = result["summary"]

        run = db.query(ProcessingRun).filter(ProcessingRun.id == run_id).first()
        run.status = "completed"
        run.progress_pct = 100
        run.current_stage = "completed"
        run.completed_at = _utcnow()
        run.execution_mode = summary["segmentation"]["execution_mode"]
        run.sam_used = bool(summary["segmentation"]["sam_used"])
        run.hardware_json = to_serializable(summary["hardware"])
        run.summary_json = to_serializable(summary)
        run.duration_sec = float(summary["hitl"]["automated_runtime_sec"])
        run.manual_baseline_sec = float(summary["hitl"]["manual_baseline_sec"])
        run.time_saved_sec = float(summary["hitl"]["time_saved_sec"])
        db.commit()

    except Exception as exc:
        tb = traceback.format_exc()
        run = db.query(ProcessingRun).filter(ProcessingRun.id == run_id).first()
        if run:
            run.status = "failed"
            run.current_stage = "failed"
            run.error_message = str(exc)
            run.completed_at = _utcnow()
        db.add(
            ProcessingStage(
                run_id=run_id,
                stage_name="failed",
                status="failed",
                progress_pct=run.progress_pct if run else 0,
                log_text=str(exc),
                error_trace=tb,
                ended_at=_utcnow(),
            )
        )
        db.commit()
    finally:
        db.close()
        gc.collect()


_EXECUTOR_LOCK = threading.Lock()
_PIPELINE_EXECUTOR: Optional[ThreadPoolExecutor] = None


def _get_pipeline_executor() -> ThreadPoolExecutor:
    global _PIPELINE_EXECUTOR
    with _EXECUTOR_LOCK:
        if _PIPELINE_EXECUTOR is None:
            workers = max(1, int(settings.PIPELINE_MAX_WORKERS or 1))
            _PIPELINE_EXECUTOR = ThreadPoolExecutor(
                max_workers=workers,
                thread_name_prefix="cadastral_pipeline",
            )
        return _PIPELINE_EXECUTOR


def shutdown_pipeline_executor() -> None:
    """Cleanly tear down the bounded pipeline worker pool on shutdown."""
    global _PIPELINE_EXECUTOR
    with _EXECUTOR_LOCK:
        if _PIPELINE_EXECUTOR is not None:
            _PIPELINE_EXECUTOR.shutdown(wait=False, cancel_futures=True)
            _PIPELINE_EXECUTOR = None


def launch_pipeline_job_async(run_id: int) -> None:
    """Submit ProcessingRun to a bounded worker pool to prevent memory exhaustion under concurrency."""
    _get_pipeline_executor().submit(execute_pipeline_job_sync, run_id)


def build_leaflet_geojson_bundle(run_id: int, db) -> Dict[str, Any]:
    """Serialize all spatial layers of a run into EPSG:4326 GeoJSON FeatureCollections for Leaflet."""
    run = db.query(ProcessingRun).filter(ProcessingRun.id == run_id).first()
    if not run:
        return {}
    project = db.query(Project).filter(Project.id == run.project_id).first()
    src_crs = (
        (run.summary_json or {}).get("dataset", {}).get("target_crs")
        or (project.target_crs if project else settings.DEFAULT_TARGET_CRS)
    )
    transformer = Transformer.from_crs(src_crs, "EPSG:4326", always_xy=True)

    def _to_wgs84(geom):
        if geom is None or geom.is_empty:
            return None
        return reproject_geometry(geom, transformer)

    def _fc(features: List[Dict[str, Any]]) -> Dict[str, Any]:
        return {"type": "FeatureCollection", "features": features}

    # Parcels Final (AI + Manually Verified + Occluded states)
    final_features = []
    for p in db.query(ParcelFinal).filter(ParcelFinal.run_id == run_id).all():
        proj_geom = db_to_geom(p.geom)
        g = _to_wgs84(proj_geom)
        if g is None:
            continue
        proj_c = proj_geom.centroid if proj_geom is not None else None
        wgs_c = g.centroid
        final_features.append(
            {
                "type": "Feature",
                "id": p.parcel_code,
                "properties": {
                    "id": p.id,
                    "parcel_code": p.parcel_code,
                    "block_code": p.block_code,
                    "boundary_state": p.boundary_state,
                    "land_class": p.land_class,
                    "area_sqm": round(float(p.area_sqm), 3) if p.area_sqm is not None else None,
                    "perimeter_m": round(float(p.perimeter_m), 3) if p.perimeter_m is not None else None,
                    "confidence_score": round(float(p.confidence_score), 4) if p.confidence_score is not None else None,
                    "centroid_lat": round(float(wgs_c.y), 7),
                    "centroid_lon": round(float(wgs_c.x), 7),
                    "metric_centroid_x": round(float(proj_c.x), 3) if proj_c is not None else None,
                    "metric_centroid_y": round(float(proj_c.y), 3) if proj_c is not None else None,
                    "requires_field_verification": p.requires_field_verification,
                    "is_occluded": p.is_occluded,
                    "notes": p.notes,
                },
                "geometry": mapping(g),
            }
        )

    # Legacy (existing_cadastral)
    old_features = []
    for p in db.query(ParcelOld).filter(ParcelOld.run_id == run_id).all():
        g = _to_wgs84(db_to_geom(p.geom))
        if g is None:
            continue
        old_features.append(
            {
                "type": "Feature",
                "properties": {
                    "parcel_code": p.parcel_code,
                    "boundary_state": p.boundary_state,
                    "area_sqm": p.area_sqm,
                },
                "geometry": mapping(g),
            }
        )

    # Auto-Adjusted (auto_adjusted)
    adj_features = []
    for p in db.query(ParcelAdjusted).filter(ParcelAdjusted.run_id == run_id).all():
        g = _to_wgs84(db_to_geom(p.geom))
        if g is None:
            continue
        adj_features.append(
            {
                "type": "Feature",
                "properties": {
                    "parcel_code": p.parcel_code,
                    "boundary_state": p.boundary_state,
                    "displacement_m": p.displacement_m,
                    "area_sqm": p.area_sqm,
                },
                "geometry": mapping(g),
            }
        )

    # Boundaries (scored segments + inferred_occluded dashed lines)
    bnd_features = []
    for b in db.query(BoundarySegment).filter(BoundarySegment.run_id == run_id).all():
        g = _to_wgs84(db_to_geom(b.geom))
        if g is None:
            continue
        bnd_features.append(
            {
                "type": "Feature",
                "properties": {
                    "boundary_code": b.boundary_code,
                    "parcel_code": b.parcel_code,
                    "block_code": b.block_code,
                    "boundary_state": b.boundary_state,
                    "confidence_score": b.confidence_score,
                    "confidence_status": b.confidence_status,
                    "is_occluded": b.is_occluded,
                    "occlusion_reason": b.occlusion_reason,
                    "requires_human_review": b.requires_human_review,
                    "length_m": b.length_m,
                },
                "geometry": mapping(g),
            }
        )

    # Encroachments & Mismatches
    enc_features = []
    for m in db.query(MismatchError).filter(MismatchError.run_id == run_id).all():
        if m.geom is None:
            continue
        g = _to_wgs84(db_to_geom(m.geom))
        if g is None:
            continue
        enc_features.append(
            {
                "type": "Feature",
                "properties": {
                    "mismatch_code": m.mismatch_code,
                    "mismatch_type": m.mismatch_type,
                    "severity": m.severity,
                    "encroachment_area_sqm": m.encroachment_area_sqm,
                    "legacy_parcel_code": m.legacy_parcel_code,
                    "ai_parcel_code": m.ai_parcel_code,
                    "suggested_action": m.suggested_action,
                },
                "geometry": mapping(g),
            }
        )

    # Land features (buildings, roads, trees, etc.)
    feat_features = []
    for lf in db.query(LandFeature).filter(LandFeature.run_id == run_id).all():
        g = _to_wgs84(db_to_geom(lf.geom))
        if g is None:
            continue
        feat_features.append(
            {
                "type": "Feature",
                "properties": {
                    "segment_code": lf.segment_code,
                    "land_class": lf.land_class,
                    "rf_confidence": lf.rf_confidence,
                    "is_parcel_candidate": lf.is_parcel_candidate,
                    "area_sqm": lf.area_sqm,
                },
                "geometry": mapping(g),
            }
        )

    # Orthophoto bounds in WGS84
    ortho_ds = db.query(Dataset).filter(Dataset.id == run.orthophoto_dataset_id).first()
    wgs84_bounds = (ortho_ds.metadata_json or {}).get("wgs84_bounds") if ortho_ds else None

    return {
        "run_id": run_id,
        "source_crs": src_crs,
        "wgs84_bounds": wgs84_bounds,
        "orthophoto_preview_url": f"/api/datasets/{run.orthophoto_dataset_id}/preview-image" if ortho_ds else None,
        "layers": {
            "parcels_final": _fc(final_features),
            "parcels_existing_cadastral": _fc(old_features),
            "parcels_auto_adjusted": _fc(adj_features),
            "boundaries": _fc(bnd_features),
            "encroachments": _fc(enc_features),
            "land_features": _fc(feat_features),
        },
    }
