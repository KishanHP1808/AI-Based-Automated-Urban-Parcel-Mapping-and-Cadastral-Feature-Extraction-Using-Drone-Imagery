"""Shared non-HTTP workflow helpers reused by both FastAPI routes and the Python Streamlit app."""

from __future__ import annotations

import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from pyproj import Transformer
from shapely import make_valid
from shapely.geometry import LineString, MultiPolygon, Polygon, shape
from shapely.ops import split as shapely_split, unary_union
from sqlalchemy import func
from sqlalchemy.orm import Session

from core_pipeline.alignment import georeference_raster_with_gcps
from core_pipeline.classification import FEATURE_NAMES, train_random_forest_classifier
from core_pipeline.config import BoundaryState, PipelineConfig, detect_hardware, reproject_geometry, to_serializable
from core_pipeline.evaluation import run_comparative_experiments
from core_pipeline.preprocessing import load_and_reproject_vector, read_rgb_and_transform, reproject_raster
from core_pipeline.reports import generate_parcel_pdf_report
from scripts.generate_synthetic_data import generate_synthetic_bundle

from ..db.models import (
    Dataset,
    EditHistory,
    Experiment,
    ExperimentResult,
    GCP,
    MismatchError,
    ModelVersion,
    ParcelFinal,
    ProcessingRun,
    Project,
    User,
    db_to_geom,
    geom_to_db,
)
from ..settings import settings
from .pipeline_service import execute_pipeline_job_sync
from .storage_service import ALLOWED_ALL_EXTS, inspect_uploaded_dataset


class WorkflowError(Exception):
    """Domain error translated to HTTPException in FastAPI or UI alerts in Streamlit."""

    def __init__(self, detail: str, status_code: int = 400) -> None:
        super().__init__(detail)
        self.detail = detail
        self.status_code = status_code


_CRS_RE = re.compile(r"^(EPSG:\d{4,6}|[A-Za-z0-9_+:=.,/\-\s]{3,64})$")


def create_project_record(
    db: Session,
    *,
    owner_id: int,
    name: str,
    study_area: str,
    location: str,
    target_crs: str = "EPSG:32643",
    description: Optional[str] = None,
    config_json: Optional[Dict[str, Any]] = None,
) -> Project:
    """Validate, check duplicates for the same owner, and create a Project record in one round-trip."""
    clean_name = (name or "").strip()
    clean_area = (study_area or "").strip()
    clean_loc = (location or "").strip()
    clean_crs = (target_crs or "EPSG:32643").strip().upper()
    clean_desc = description.strip() if isinstance(description, str) and description.strip() else None

    if len(clean_name) < 2:
        raise WorkflowError("Project Name must be at least 2 characters.", status_code=400)
    if len(clean_area) < 2:
        raise WorkflowError("Study Area must be at least 2 characters.", status_code=400)
    if len(clean_loc) < 2:
        raise WorkflowError("Location must be at least 2 characters.", status_code=400)
    if not _CRS_RE.match(clean_crs):
        raise WorkflowError("Invalid Target CRS format (expected e.g. EPSG:32643).", status_code=400)

    dup = (
        db.query(Project.id)
        .filter(Project.owner_id == owner_id, func.lower(Project.name) == clean_name.lower())
        .first()
    )
    if dup:
        raise WorkflowError(
            f"A project named '{clean_name}' already exists. Choose a distinct name or select the existing project.",
            status_code=409,
        )

    p = Project(
        owner_id=owner_id,
        name=clean_name,
        study_area=clean_area,
        location=clean_loc,
        target_crs=clean_crs,
        description=clean_desc,
        config_json=config_json or {},
    )
    db.add(p)
    db.commit()
    db.refresh(p)
    return p


def _safe_filename(filename: str) -> str:
    base = Path(filename).name
    clean = "".join(ch if (ch.isalnum() or ch in "._-") else "_" for ch in base)
    return clean or f"upload_{uuid.uuid4().hex[:8]}"


def save_bytes_for_dataset(filename: str, payload: bytes, project_id: int, dataset_kind: str) -> Path:
    """Validate uploaded raw bytes from Python UI/scripts and store under project upload dir."""
    if not filename:
        raise WorkflowError("Missing uploaded filename.", status_code=400)
    if dataset_kind not in {"orthophoto", "dsm", "legacy_cadastral", "ground_truth", "training_tile"}:
        raise WorkflowError("Invalid dataset_kind.", status_code=400)

    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_ALL_EXTS:
        raise WorkflowError(
            f"Unsupported file extension '{ext}'. Allowed: {sorted(ALLOWED_ALL_EXTS)}",
            status_code=400,
        )

    max_bytes = settings.MAX_UPLOAD_MB * 1024 * 1024
    if len(payload) > max_bytes:
        raise WorkflowError(
            f"File exceeds maximum allowed size ({settings.MAX_UPLOAD_MB} MB).",
            status_code=413,
        )

    dest_dir = Path(settings.UPLOAD_DIR) / f"project_{project_id}" / dataset_kind
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_path = dest_dir / f"{uuid.uuid4().hex[:8]}_{_safe_filename(filename)}"
    dest_path.write_bytes(payload)
    return dest_path


def register_dataset_from_path(
    db: Session,
    *,
    project_id: int,
    dataset_kind: str,
    file_path: Path,
    target_crs: str,
    name: Optional[str] = None,
    dataset_tag: str = "USER_DATASET",
) -> Dataset:
    """Inspect an already-saved dataset file and persist its Dataset DB row."""
    if dataset_kind not in {"orthophoto", "dsm", "legacy_cadastral", "ground_truth", "training_tile"}:
        raise WorkflowError("Invalid dataset_kind.", status_code=400)

    try:
        meta = inspect_uploaded_dataset(file_path, dataset_kind, target_crs)
    except Exception as exc:
        detail = getattr(exc, "detail", str(exc))
        status_code = getattr(exc, "status_code", 400)
        raise WorkflowError(str(detail), status_code=int(status_code)) from exc

    effective_tag = "SYNTHETIC_TEST_ONLY" if meta["dataset_tag"] == "SYNTHETIC_TEST_ONLY" else dataset_tag
    ds = Dataset(
        project_id=project_id,
        name=name or file_path.name,
        dataset_kind=dataset_kind,
        dataset_tag=effective_tag,
        file_path=str(file_path),
        file_format=meta["file_format"],
        crs=meta["crs"],
        georeferenced=meta["georeferenced"],
        georeferencing_required=meta["georeferencing_required"],
        width_px=meta["width_px"],
        height_px=meta["height_px"],
        bands=meta["bands"],
        resolution_m=meta["resolution_m"],
        feature_count=meta["feature_count"],
        quality_metrics_json=meta["quality_metrics_json"],
        metadata_json=meta["metadata_json"],
    )
    db.add(ds)
    db.commit()
    db.refresh(ds)
    return ds


def serialize_dataset(d: Dataset) -> Dict[str, Any]:
    return {
        "id": d.id,
        "project_id": d.project_id,
        "name": d.name,
        "dataset_kind": d.dataset_kind,
        "dataset_tag": d.dataset_tag,
        "file_path": d.file_path,
        "file_format": d.file_format,
        "crs": d.crs,
        "georeferenced": d.georeferenced,
        "georeferencing_required": d.georeferencing_required,
        "width_px": d.width_px,
        "height_px": d.height_px,
        "bands": d.bands,
        "resolution_m": d.resolution_m,
        "feature_count": d.feature_count,
        "quality_metrics_json": d.quality_metrics_json,
        "metadata_json": d.metadata_json,
        "created_at": d.created_at.isoformat(),
    }


def apply_dataset_gcps(
    db: Session,
    *,
    ds: Dataset,
    target_crs: str,
    gcps_data: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Apply affine GCP georeferencing to an uploaded raster dataset and persist residuals."""
    non_cp = [g for g in gcps_data if not g.get("is_checkpoint", False)]
    if len(non_cp) < 3:
        raise WorkflowError("Provide at least 3 non-checkpoint GCPs.", status_code=400)

    src_path = Path(ds.file_path)
    out_tif = src_path.parent / f"{src_path.stem}_georef.tif"
    try:
        res = georeference_raster_with_gcps(
            input_raster_path=src_path,
            output_raster_path=out_tif,
            gcps=gcps_data,
            target_crs=target_crs,
        )
    except Exception as exc:
        raise WorkflowError(f"Georeferencing failed: {exc}", status_code=400) from exc

    db.query(GCP).filter(GCP.dataset_id == ds.id).delete()
    res_map = {r["id"]: r["error_m"] for r in res.residuals}
    for g in gcps_data:
        db.add(
            GCP(
                dataset_id=ds.id,
                label=g["label"],
                pixel_x=float(g["pixel_x"]),
                pixel_y=float(g["pixel_y"]),
                world_x=float(g["world_x"]),
                world_y=float(g["world_y"]),
                world_z=float(g["world_z"]) if g.get("world_z") is not None else None,
                crs=target_crs,
                is_checkpoint=bool(g.get("is_checkpoint", False)),
                residual_m=res_map.get(g["label"]),
            )
        )

    meta = inspect_uploaded_dataset(Path(res.output_raster_path), ds.dataset_kind, target_crs)
    ds.file_path = res.output_raster_path
    ds.file_format = "tif"
    ds.crs = meta["crs"]
    ds.georeferenced = meta["georeferenced"]
    ds.georeferencing_required = meta["georeferencing_required"]
    ds.resolution_m = meta["resolution_m"]
    ds.metadata_json = {
        **(meta["metadata_json"] or {}),
        "gcp_rmse_m": res.gcp_rmse_m,
        "checkpoint_rmse_xy_m": res.checkpoint_rmse_xy_m,
    }
    db.commit()
    db.refresh(ds)

    return {
        "dataset": serialize_dataset(ds),
        "georeference_result": {
            "gcp_rmse_m": res.gcp_rmse_m,
            "checkpoint_rmse_x_m": res.checkpoint_rmse_x_m,
            "checkpoint_rmse_y_m": res.checkpoint_rmse_y_m,
            "checkpoint_rmse_xy_m": res.checkpoint_rmse_xy_m,
            "residuals": res.residuals,
            "affine_transform": res.affine_transform,
        },
    }


def attach_synthetic_bundle(db: Session, *, project: Project, seed: int = 42) -> Dict[str, Any]:
    """Generate and register a SYNTHETIC_TEST_ONLY test package onto a Project."""
    synth_dir = Path(settings.UPLOAD_DIR) / f"project_{project.id}" / "synthetic_test_bundle"
    manifest = generate_synthetic_bundle(synth_dir, seed=seed)

    created = []
    for name, kind, fpath in [
        ("Synthetic Urban Orthophoto (SYNTHETIC_TEST_ONLY)", "orthophoto", manifest["orthophoto"]),
        ("Synthetic DSM (SYNTHETIC_TEST_ONLY)", "dsm", manifest["dsm"]),
        ("Synthetic Shifted Legacy Cadastral (SYNTHETIC_TEST_ONLY)", "legacy_cadastral", manifest["legacy_geojson"]),
        ("Synthetic Ground Truth Polygons (SYNTHETIC_TEST_ONLY)", "ground_truth", manifest["ground_truth_geojson"]),
    ]:
        ds = register_dataset_from_path(
            db,
            project_id=project.id,
            dataset_kind=kind,
            file_path=Path(fpath),
            target_crs=project.target_crs,
            name=name,
            dataset_tag="SYNTHETIC_TEST_ONLY",
        )
        created.append(serialize_dataset(ds))

    return {"dataset_tag": "SYNTHETIC_TEST_ONLY", "datasets": created, "manifest": manifest}


def create_and_execute_pipeline_run_sync(
    db: Session,
    *,
    project: Project,
    orthophoto_dataset_id: int,
    legacy_dataset_id: Optional[int] = None,
    dsm_dataset_id: Optional[int] = None,
    ground_truth_dataset_id: Optional[int] = None,
    seed: int = 42,
    config: Optional[Dict[str, Any]] = None,
) -> ProcessingRun:
    """Create a ProcessingRun record and execute the full 6-module AI/GIS pipeline synchronously."""
    ortho = (
        db.query(Dataset)
        .filter(Dataset.id == orthophoto_dataset_id, Dataset.project_id == project.id)
        .first()
    )
    if not ortho:
        raise WorkflowError("Orthophoto dataset not found in project.", status_code=404)
    if ortho.georeferencing_required:
        raise WorkflowError(
            "Orthophoto is ungeoreferenced. Complete GCP georeferencing before running the pipeline.",
            status_code=400,
        )

    hw = detect_hardware(settings.SAM_CHECKPOINT_PATH)
    run = ProcessingRun(
        project_id=project.id,
        orthophoto_dataset_id=orthophoto_dataset_id,
        legacy_dataset_id=legacy_dataset_id,
        dsm_dataset_id=dsm_dataset_id,
        ground_truth_dataset_id=ground_truth_dataset_id,
        status="queued",
        progress_pct=0,
        current_stage="Queued",
        seed=seed,
        execution_mode=hw.recommended_execution_mode,
        sam_used=bool(hw.sam_package_installed and hw.sam_checkpoint_exists),
        config_json=config or {},
        hardware_json=hw.model_dump(),
    )
    db.add(run)
    db.commit()
    db.refresh(run)

    run_id = run.id
    execute_pipeline_job_sync(run_id)
    db.expire_all()
    refreshed = db.query(ProcessingRun).filter(ProcessingRun.id == run_id).first()
    return refreshed or run


def run_ablation_benchmark(
    db: Session,
    *,
    project: Project,
    name: str,
    orthophoto_dataset_id: int,
    legacy_dataset_id: Optional[int] = None,
    ground_truth_dataset_id: Optional[int] = None,
    study_area_b_orthophoto_id: Optional[int] = None,
    study_area_b_gt_id: Optional[int] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run comparative ablation experiments and persist results into DB."""
    ortho = (
        db.query(Dataset)
        .filter(Dataset.id == orthophoto_dataset_id, Dataset.project_id == project.id)
        .first()
    )
    if not ortho or ortho.georeferencing_required:
        raise WorkflowError("Valid georeferenced orthophoto dataset required.", status_code=400)

    cfg = PipelineConfig(target_crs=project.target_crs, seed=seed, sam_checkpoint_path=settings.SAM_CHECKPOINT_PATH)
    tmp_dir = Path(settings.OUTPUT_DIR) / f"exp_proj_{project.id}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    reproj_path = tmp_dir / f"ortho_{ortho.id}.tif"
    reproject_raster(ortho.file_path, reproj_path, project.target_crs)
    rgb, transform, crs_str = read_rgb_and_transform(reproj_path)

    legacy_gdf = None
    if legacy_dataset_id:
        lds = db.query(Dataset).filter(Dataset.id == legacy_dataset_id).first()
        if lds:
            legacy_gdf, _ = load_and_reproject_vector(lds.file_path, project.target_crs)

    gt_gdf = None
    if ground_truth_dataset_id:
        gds = db.query(Dataset).filter(Dataset.id == ground_truth_dataset_id).first()
        if gds:
            gt_gdf, _ = load_and_reproject_vector(gds.file_path, project.target_crs)

    bench = run_comparative_experiments(
        rgb=rgb,
        full_transform=transform,
        crs=crs_str or project.target_crs,
        config=cfg,
        legacy_gdf=legacy_gdf,
        ground_truth_gdf=gt_gdf,
    )

    exp = Experiment(
        project_id=project.id,
        name=name,
        description=f"Execution mode: {bench['execution_mode']} | Ground truth provided: {bench['ground_truth_provided']}",
        status="completed",
    )
    db.add(exp)
    db.commit()
    db.refresh(exp)

    for item in bench["experiments"]:
        db.add(
            ExperimentResult(
                experiment_id=exp.id,
                method_key=item["experiment"],
                label=item["label"],
                execution_mode=item["execution_mode"],
                sam_used=bool(item.get("sam_used", False)),
                runtime_sec=float(item["runtime_sec"]),
                metrics_json=to_serializable(item),
            )
        )

    if study_area_b_orthophoto_id:
        b_ortho = db.query(Dataset).filter(Dataset.id == study_area_b_orthophoto_id).first()
        if b_ortho and not b_ortho.georeferencing_required:
            b_reproj = tmp_dir / f"ortho_b_{b_ortho.id}.tif"
            reproject_raster(b_ortho.file_path, b_reproj, project.target_crs)
            b_rgb, b_tf, b_crs = read_rgb_and_transform(b_reproj)
            b_gt = None
            if study_area_b_gt_id:
                bgds = db.query(Dataset).filter(Dataset.id == study_area_b_gt_id).first()
                if bgds:
                    b_gt, _ = load_and_reproject_vector(bgds.file_path, project.target_crs)
            bench_b = run_comparative_experiments(b_rgb, b_tf, b_crs or project.target_crs, cfg, ground_truth_gdf=b_gt)
            full_b = next((x for x in bench_b["experiments"] if x["experiment"] == "full_system"), None)
            if full_b:
                db.add(
                    ExperimentResult(
                        experiment_id=exp.id,
                        method_key="domain_adaptation_study_area_b",
                        label="Domain Adaptation (Study Area B Transfer)",
                        execution_mode=full_b["execution_mode"],
                        sam_used=bool(full_b.get("sam_used", False)),
                        runtime_sec=float(full_b["runtime_sec"]),
                        metrics_json=to_serializable(full_b),
                    )
                )

    db.commit()
    return {"experiment_id": exp.id, **bench}


def train_and_register_rf_model(
    db: Session,
    *,
    version_name: str,
    samples: List[Dict[str, Any]],
    n_estimators: int = 180,
    seed: int = 42,
) -> Dict[str, Any]:
    """Train and version a Random Forest classifier into the DB ModelVersion registry."""
    if not samples:
        raise WorkflowError(
            f"Provide at least 12 labeled feature samples with {len(FEATURE_NAMES)} features matching: {FEATURE_NAMES}.",
            status_code=400,
        )

    X_list = []
    y_list = []
    for s in samples:
        feats = s.get("features")
        lbl = s.get("label")
        if not isinstance(feats, list) or len(feats) != len(FEATURE_NAMES) or not lbl:
            raise WorkflowError(
                f"Each sample requires 'label' and {len(FEATURE_NAMES)} 'features'.",
                status_code=400,
            )
        X_list.append(feats)
        y_list.append(str(lbl))

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list)
    artifact_path = Path(settings.MODEL_DIR) / f"{version_name}.joblib"

    try:
        res = train_random_forest_classifier(
            X=X,
            y=y,
            output_path=artifact_path,
            version_name=version_name,
            n_estimators=n_estimators,
            seed=seed,
        )
    except ValueError as exc:
        raise WorkflowError(str(exc), status_code=400) from exc

    mv = ModelVersion(
        name=f"RandomForest-{version_name}",
        model_type="random_forest",
        version_tag=version_name,
        artifact_path=str(artifact_path),
        metrics_json={
            "train_samples": res["train_samples"],
            "val_samples": res["val_samples"],
            "test_samples": res["test_samples"],
            "val_accuracy": res["val_accuracy"],
            "val_macro_f1": res["val_macro_f1"],
            "test_accuracy": res["test_accuracy"],
            "test_macro_f1": res["test_macro_f1"],
            "labels": res["labels"],
            "confusion_matrix": res["confusion_matrix"],
        },
        feature_importances_json=res["feature_importances"],
        is_active=True,
    )
    db.add(mv)
    db.commit()
    db.refresh(mv)
    return {"model_id": mv.id, **res}


def build_and_save_parcel_pdf(db: Session, *, run_id: int, parcel_code: str) -> Path:
    """Render an individual Parcel Record PDF onto disk and return its Path."""
    parcel = (
        db.query(ParcelFinal)
        .filter(ParcelFinal.run_id == run_id, ParcelFinal.parcel_code == parcel_code)
        .first()
    )
    if not parcel:
        raise WorkflowError(f"Parcel {parcel_code} not found.", status_code=404)

    mismatch = (
        db.query(MismatchError)
        .filter(MismatchError.run_id == run_id, MismatchError.ai_parcel_code == parcel_code)
        .first()
    )
    out_pdf = Path(settings.OUTPUT_DIR) / f"run_{run_id}" / "reports" / f"{parcel_code}_record.pdf"
    generate_parcel_pdf_report(
        {
            "parcel_id": parcel.parcel_code,
            "block_id": parcel.block_code,
            "boundary_state": parcel.boundary_state,
            "land_class": parcel.land_class,
            "area_sqm": parcel.area_sqm,
            "perimeter_m": parcel.perimeter_m,
            "confidence_score": parcel.confidence_score,
            "mismatch_type": mismatch.mismatch_type if mismatch else "Matched/Unflagged",
            "encroachment_area_sqm": mismatch.encroachment_area_sqm if mismatch else 0.0,
            "notes": parcel.notes or "None",
        },
        out_pdf,
    )
    return out_pdf


def apply_parcel_hitl_update(
    db: Session,
    *,
    run_id: int,
    parcel_code: str,
    src_crs: str,
    editor: User,
    geometry_wgs84: Optional[Dict[str, Any]] = None,
    boundary_state: Optional[str] = None,
    requires_field_verification: Optional[bool] = None,
    is_occluded: Optional[bool] = None,
    notes: Optional[str] = None,
    action: str = "manual_edit",
) -> Dict[str, Any]:
    """Apply HITL geometry/state/notes edits and log full EditHistory."""
    parcel = (
        db.query(ParcelFinal)
        .filter(ParcelFinal.run_id == run_id, ParcelFinal.parcel_code == parcel_code)
        .first()
    )
    if not parcel:
        raise WorkflowError(f"Parcel {parcel_code} not found.", status_code=404)

    orig_geom = db_to_geom(parcel.geom)
    prev_state = parcel.boundary_state
    updated_geom = orig_geom

    if geometry_wgs84 is not None:
        try:
            wgs_geom = make_valid(shape(geometry_wgs84))
        except Exception as exc:
            raise WorkflowError(f"Invalid GeoJSON geometry: {exc}", status_code=400) from exc
        to_proj = Transformer.from_crs("EPSG:4326", src_crs, always_xy=True)
        proj_geom = reproject_geometry(wgs_geom, to_proj)
        if isinstance(proj_geom, MultiPolygon):
            proj_geom = max(proj_geom.geoms, key=lambda g: g.area)
        if not isinstance(proj_geom, Polygon) or not proj_geom.is_valid:
            raise WorkflowError("Edited geometry is not a valid Polygon.", status_code=400)
        updated_geom = proj_geom
        parcel.geom = geom_to_db(updated_geom)
        parcel.area_sqm = round(float(updated_geom.area), 3)
        parcel.perimeter_m = round(float(updated_geom.length), 3)

    if boundary_state is not None:
        valid_states = {s.value for s in BoundaryState}
        if boundary_state not in valid_states:
            raise WorkflowError(
                f"Invalid boundary_state. Must be one of {sorted(valid_states)}",
                status_code=400,
            )
        parcel.boundary_state = boundary_state
        if boundary_state == BoundaryState.MANUALLY_VERIFIED.value:
            parcel.verified_by = editor.id
            parcel.verified_at = datetime.now(timezone.utc)
            parcel.requires_field_verification = False

    if requires_field_verification is not None:
        parcel.requires_field_verification = requires_field_verification
    if is_occluded is not None:
        parcel.is_occluded = is_occluded
    if notes is not None:
        parcel.notes = notes

    db.add(
        EditHistory(
            run_id=run_id,
            parcel_code=parcel_code,
            editor_id=editor.id,
            action=action,
            previous_state=prev_state,
            new_state=parcel.boundary_state,
            notes=notes,
            original_geom=geom_to_db(orig_geom),
            updated_geom=geom_to_db(updated_geom),
        )
    )
    db.commit()
    db.refresh(parcel)

    return {
        "parcel_code": parcel.parcel_code,
        "boundary_state": parcel.boundary_state,
        "area_sqm": parcel.area_sqm,
        "perimeter_m": parcel.perimeter_m,
        "requires_field_verification": parcel.requires_field_verification,
        "notes": parcel.notes,
    }


def undo_parcel_hitl_edit(db: Session, *, run_id: int, parcel_code: str, editor: User) -> Dict[str, Any]:
    """Revert the most recent HITL edit on a parcel."""
    last_edit = (
        db.query(EditHistory)
        .filter(EditHistory.run_id == run_id, EditHistory.parcel_code == parcel_code)
        .order_by(EditHistory.id.desc())
        .first()
    )
    if not last_edit:
        raise WorkflowError("No edit history available to undo.", status_code=404)

    parcel = (
        db.query(ParcelFinal)
        .filter(ParcelFinal.run_id == run_id, ParcelFinal.parcel_code == parcel_code)
        .first()
    )
    if not parcel:
        raise WorkflowError("Parcel not found.", status_code=404)

    curr_geom = db_to_geom(parcel.geom)
    curr_state = parcel.boundary_state
    if last_edit.original_geom is not None:
        restored = db_to_geom(last_edit.original_geom)
        parcel.geom = geom_to_db(restored)
        parcel.area_sqm = round(float(restored.area), 3)
        parcel.perimeter_m = round(float(restored.length), 3)
    if last_edit.previous_state:
        parcel.boundary_state = last_edit.previous_state

    db.add(
        EditHistory(
            run_id=run_id,
            parcel_code=parcel_code,
            editor_id=editor.id,
            action="undo",
            previous_state=curr_state,
            new_state=parcel.boundary_state,
            notes=f"Reverted edit #{last_edit.id}",
            original_geom=geom_to_db(curr_geom),
            updated_geom=last_edit.original_geom,
        )
    )
    db.commit()
    return {"undone": True, "parcel_code": parcel_code, "boundary_state": parcel.boundary_state}


def split_parcel_by_cut_line(
    db: Session,
    *,
    run_id: int,
    parcel_code: str,
    src_crs: str,
    cut_line_wgs84: Dict[str, Any],
    editor: User,
) -> Dict[str, Any]:
    """Split a parcel polygon using a WGS84 GeoJSON LineString."""
    parcel = (
        db.query(ParcelFinal)
        .filter(ParcelFinal.run_id == run_id, ParcelFinal.parcel_code == parcel_code)
        .first()
    )
    if not parcel:
        raise WorkflowError("Parcel not found.", status_code=404)

    to_proj = Transformer.from_crs("EPSG:4326", src_crs, always_xy=True)
    try:
        cut_line = reproject_geometry(shape(cut_line_wgs84), to_proj)
    except Exception as exc:
        raise WorkflowError(f"Invalid cut_line_wgs84 GeoJSON: {exc}", status_code=400) from exc
    if not isinstance(cut_line, LineString):
        raise WorkflowError("cut_line_wgs84 must be a LineString.", status_code=400)

    poly = db_to_geom(parcel.geom)
    pieces = list(shapely_split(poly, cut_line).geoms)
    polys = [g for g in pieces if isinstance(g, Polygon) and g.area > 1.0]
    if len(polys) < 2:
        raise WorkflowError("Cut line did not split the parcel into two valid polygons.", status_code=400)

    existing_codes = {
        row[0]
        for row in db.query(ParcelFinal.parcel_code).filter(ParcelFinal.run_id == run_id).all()
    }
    split_idx = 2
    while f"{parcel.parcel_code}-S{split_idx}" in existing_codes:
        split_idx += 1
    new_code = f"{parcel.parcel_code}-S{split_idx}"

    orig_geom = poly
    p_a, p_b = polys[0], polys[1]
    parcel.geom = geom_to_db(p_a)
    parcel.area_sqm = round(float(p_a.area), 3)
    parcel.perimeter_m = round(float(p_a.length), 3)
    parcel.boundary_state = BoundaryState.MANUALLY_VERIFIED.value
    db.add(
        ParcelFinal(
            run_id=run_id,
            parcel_code=new_code,
            block_code=parcel.block_code,
            boundary_state=BoundaryState.MANUALLY_VERIFIED.value,
            land_class=parcel.land_class,
            area_sqm=round(float(p_b.area), 3),
            perimeter_m=round(float(p_b.length), 3),
            confidence_score=parcel.confidence_score,
            requires_field_verification=False,
            is_occluded=parcel.is_occluded,
            notes=f"Split from {parcel.parcel_code}",
            verified_by=editor.id,
            verified_at=datetime.now(timezone.utc),
            geom=geom_to_db(p_b),
        )
    )
    db.add(
        EditHistory(
            run_id=run_id,
            parcel_code=parcel.parcel_code,
            editor_id=editor.id,
            action="split",
            previous_state=BoundaryState.AI_DETECTED.value,
            new_state=BoundaryState.MANUALLY_VERIFIED.value,
            notes=f"Split into {parcel.parcel_code} and {new_code}",
            original_geom=geom_to_db(orig_geom),
            updated_geom=geom_to_db(p_a),
        )
    )
    db.commit()
    return {"split": True, "parcels": [parcel.parcel_code, new_code]}


def merge_parcels_by_codes(
    db: Session,
    *,
    run_id: int,
    parcel_codes: List[str],
    editor: User,
    notes: Optional[str] = None,
) -> Dict[str, Any]:
    """Merge 2+ parcel polygons into the primary parcel code."""
    if len(parcel_codes) < 2:
        raise WorkflowError("Select at least 2 parcels to merge.", status_code=400)

    rows = (
        db.query(ParcelFinal)
        .filter(ParcelFinal.run_id == run_id, ParcelFinal.parcel_code.in_(parcel_codes))
        .all()
    )
    if len(rows) < 2:
        raise WorkflowError("Could not find all specified parcels.", status_code=404)

    geoms = [db_to_geom(r.geom) for r in rows]
    merged = make_valid(unary_union(geoms))
    if isinstance(merged, MultiPolygon):
        merged = max(merged.geoms, key=lambda g: g.area)
    if not isinstance(merged, Polygon):
        raise WorkflowError("Merged geometry did not form a contiguous Polygon.", status_code=400)

    primary = rows[0]
    orig_geom = db_to_geom(primary.geom)
    primary.geom = geom_to_db(merged)
    primary.area_sqm = round(float(merged.area), 3)
    primary.perimeter_m = round(float(merged.length), 3)
    primary.boundary_state = BoundaryState.MANUALLY_VERIFIED.value
    primary.notes = notes or f"Merged {', '.join(parcel_codes)}"

    for other in rows[1:]:
        db.delete(other)

    db.add(
        EditHistory(
            run_id=run_id,
            parcel_code=primary.parcel_code,
            editor_id=editor.id,
            action="merge",
            previous_state=BoundaryState.AI_DETECTED.value,
            new_state=BoundaryState.MANUALLY_VERIFIED.value,
            notes=primary.notes,
            original_geom=geom_to_db(orig_geom),
            updated_geom=geom_to_db(merged),
        )
    )
    db.commit()
    return {"merged": True, "parcel_code": primary.parcel_code, "area_sqm": primary.area_sqm}
