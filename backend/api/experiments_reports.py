"""Experiments, Ablation Studies, Random Forest Training, Exports, and Reports."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel
from sqlalchemy.orm import Session

from core_pipeline.classification import FEATURE_NAMES, train_random_forest_classifier
from core_pipeline.config import PipelineConfig, to_serializable
from core_pipeline.evaluation import run_comparative_experiments
from core_pipeline.preprocessing import load_and_reproject_vector, read_rgb_and_transform, reproject_raster
from core_pipeline.reports import generate_parcel_pdf_report

from ..db.database import get_db
from ..db.models import (
    Dataset,
    Experiment,
    ExperimentResult,
    ExportFile,
    MismatchError,
    ModelVersion,
    ParcelFinal,
    ProcessingRun,
    ReportRecord,
    User,
)
from ..services.auth_service import get_current_user, verify_project_access
from ..settings import settings

router = APIRouter(tags=["experiments-reports-exports"])


class ExperimentRunRequest(BaseModel):
    name: str = "Comparative Ablation Benchmark"
    orthophoto_dataset_id: int
    legacy_dataset_id: Optional[int] = None
    ground_truth_dataset_id: Optional[int] = None
    study_area_b_orthophoto_id: Optional[int] = None
    study_area_b_gt_id: Optional[int] = None
    seed: int = 42


class TrainRFRequest(BaseModel):
    version_name: str = "rf_custom_v1"
    run_id: Optional[int] = None  # Optionally extract labeled features from a completed run + GT or class overrides
    samples: Optional[List[Dict[str, Any]]] = None  # List of {"features": [...], "label": "building"}
    n_estimators: int = 180
    seed: int = 42


@router.get("/api/projects/{project_id}/experiments")
def list_experiments(
    project_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    verify_project_access(project_id, current_user, db)
    exps = db.query(Experiment).filter(Experiment.project_id == project_id).order_by(Experiment.id.desc()).all()
    out = []
    for e in exps:
        out.append(
            {
                "id": e.id,
                "name": e.name,
                "description": e.description,
                "status": e.status,
                "created_at": e.created_at.isoformat(),
                "results": [
                    {
                        "id": r.id,
                        "method_key": r.method_key,
                        "label": r.label,
                        "execution_mode": r.execution_mode,
                        "sam_used": r.sam_used,
                        "runtime_sec": r.runtime_sec,
                        "metrics": r.metrics_json,
                    }
                    for r in e.results
                ],
            }
        )
    return out


@router.post("/api/projects/{project_id}/experiments")
def create_and_run_experiment(
    project_id: int,
    req: ExperimentRunRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    project = verify_project_access(project_id, current_user, db)
    ortho = db.query(Dataset).filter(Dataset.id == req.orthophoto_dataset_id, Dataset.project_id == project_id).first()
    if not ortho or ortho.georeferencing_required:
        raise HTTPException(status_code=400, detail="Valid georeferenced orthophoto dataset required.")

    cfg = PipelineConfig(target_crs=project.target_crs, seed=req.seed, sam_checkpoint_path=settings.SAM_CHECKPOINT_PATH)
    tmp_dir = Path(settings.OUTPUT_DIR) / f"exp_proj_{project_id}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    reproj_path = tmp_dir / f"ortho_{ortho.id}.tif"
    reproject_raster(ortho.file_path, reproj_path, project.target_crs)
    rgb, transform, crs_str = read_rgb_and_transform(reproj_path)

    legacy_gdf = None
    if req.legacy_dataset_id:
        lds = db.query(Dataset).filter(Dataset.id == req.legacy_dataset_id).first()
        if lds:
            legacy_gdf, _ = load_and_reproject_vector(lds.file_path, project.target_crs)

    gt_gdf = None
    if req.ground_truth_dataset_id:
        gds = db.query(Dataset).filter(Dataset.id == req.ground_truth_dataset_id).first()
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
        project_id=project_id,
        name=req.name,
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

    # Optional Domain Adaptation evaluation on Study Area B
    if req.study_area_b_orthophoto_id:
        b_ortho = db.query(Dataset).filter(Dataset.id == req.study_area_b_orthophoto_id).first()
        if b_ortho and not b_ortho.georeferencing_required:
            b_reproj = tmp_dir / f"ortho_b_{b_ortho.id}.tif"
            reproject_raster(b_ortho.file_path, b_reproj, project.target_crs)
            b_rgb, b_tf, b_crs = read_rgb_and_transform(b_reproj)
            b_gt = None
            if req.study_area_b_gt_id:
                bgds = db.query(Dataset).filter(Dataset.id == req.study_area_b_gt_id).first()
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


@router.get("/api/models")
def list_models(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    models = db.query(ModelVersion).order_by(ModelVersion.id.desc()).all()
    return [
        {
            "id": m.id,
            "name": m.name,
            "model_type": m.model_type,
            "version_tag": m.version_tag,
            "artifact_path": m.artifact_path,
            "metrics": m.metrics_json,
            "feature_importances": m.feature_importances_json,
            "is_active": m.is_active,
            "created_at": m.created_at.isoformat(),
        }
        for m in models
    ]


@router.post("/api/training/random-forest")
def train_rf_endpoint(
    req: TrainRFRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Train & version a Random Forest classifier with train/val/test split and confusion matrix."""
    if not req.samples:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Provide at least 12 labeled feature samples with {len(FEATURE_NAMES)} features matching: {FEATURE_NAMES}."
            ),
        )

    X_list = []
    y_list = []
    for s in req.samples:
        feats = s.get("features")
        lbl = s.get("label")
        if not isinstance(feats, list) or len(feats) != len(FEATURE_NAMES) or not lbl:
            raise HTTPException(status_code=400, detail=f"Each sample requires 'label' and {len(FEATURE_NAMES)} 'features'.")
        X_list.append(feats)
        y_list.append(str(lbl))

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list)
    artifact_path = Path(settings.MODEL_DIR) / f"{req.version_name}.joblib"

    try:
        res = train_random_forest_classifier(
            X=X,
            y=y,
            output_path=artifact_path,
            version_name=req.version_name,
            n_estimators=req.n_estimators,
            seed=req.seed,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    mv = ModelVersion(
        name=f"RandomForest-{req.version_name}",
        model_type="random_forest",
        version_tag=req.version_name,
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


@router.get("/api/runs/{run_id}/exports/zip")
def download_export_zip(
    run_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    run = db.query(ProcessingRun).filter(ProcessingRun.id == run_id).first()
    if not run:
        raise HTTPException(status_code=404, detail="Run not found.")
    verify_project_access(run.project_id, current_user, db)
    exp = db.query(ExportFile).filter(ExportFile.run_id == run_id, ExportFile.export_format == "zip_bundle").first()
    if not exp or not Path(exp.file_path).is_file():
        raise HTTPException(status_code=404, detail="Export ZIP bundle not found for this run.")
    return FileResponse(exp.file_path, media_type="application/zip", filename=Path(exp.file_path).name)


@router.get("/api/runs/{run_id}/reports/pdf")
def download_job_pdf(
    run_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    run = db.query(ProcessingRun).filter(ProcessingRun.id == run_id).first()
    if not run:
        raise HTTPException(status_code=404, detail="Run not found.")
    verify_project_access(run.project_id, current_user, db)
    rep = db.query(ReportRecord).filter(ReportRecord.run_id == run_id, ReportRecord.report_type == "job_pdf").first()
    if not rep or not Path(rep.file_path).is_file():
        raise HTTPException(status_code=404, detail="Job PDF report not found.")
    return FileResponse(rep.file_path, media_type="application/pdf", filename=Path(rep.file_path).name)


@router.get("/api/runs/{run_id}/reports/csv")
def download_job_csv(
    run_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    run = db.query(ProcessingRun).filter(ProcessingRun.id == run_id).first()
    if not run:
        raise HTTPException(status_code=404, detail="Run not found.")
    verify_project_access(run.project_id, current_user, db)
    rep = db.query(ReportRecord).filter(ReportRecord.run_id == run_id, ReportRecord.report_type == "job_csv").first()
    if not rep or not Path(rep.file_path).is_file():
        raise HTTPException(status_code=404, detail="Job CSV report not found.")
    return FileResponse(rep.file_path, media_type="text/csv", filename=Path(rep.file_path).name)


@router.get("/api/runs/{run_id}/parcels/{parcel_code}/report-pdf")
def download_parcel_pdf(
    run_id: int,
    parcel_code: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    run = db.query(ProcessingRun).filter(ProcessingRun.id == run_id).first()
    if not run:
        raise HTTPException(status_code=404, detail="Run not found.")
    verify_project_access(run.project_id, current_user, db)
    parcel = db.query(ParcelFinal).filter(ParcelFinal.run_id == run_id, ParcelFinal.parcel_code == parcel_code).first()
    if not parcel:
        raise HTTPException(status_code=404, detail=f"Parcel {parcel_code} not found.")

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
    return FileResponse(str(out_pdf), media_type="application/pdf", filename=out_pdf.name)
