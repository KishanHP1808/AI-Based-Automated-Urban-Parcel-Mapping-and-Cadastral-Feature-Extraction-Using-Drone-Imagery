"""Experiments, Ablation Studies, Random Forest Training, Exports, and Reports."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel
from sqlalchemy.orm import Session

from ..db.database import get_db
from ..db.models import (
    Experiment,
    ExportFile,
    ModelVersion,
    ProcessingRun,
    ReportRecord,
    User,
)
from ..services.auth_service import get_current_user, verify_project_access
from ..services.workflow_service import (
    WorkflowError,
    build_and_save_parcel_pdf,
    run_ablation_benchmark,
    train_and_register_rf_model,
)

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
    request: Request,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    verify_project_access(project_id, current_user, db, request=request)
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
    request: Request,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    project = verify_project_access(project_id, current_user, db, request=request)
    try:
        return run_ablation_benchmark(
            db,
            project=project,
            name=req.name,
            orthophoto_dataset_id=req.orthophoto_dataset_id,
            legacy_dataset_id=req.legacy_dataset_id,
            ground_truth_dataset_id=req.ground_truth_dataset_id,
            study_area_b_orthophoto_id=req.study_area_b_orthophoto_id,
            study_area_b_gt_id=req.study_area_b_gt_id,
            seed=req.seed,
        )
    except WorkflowError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail)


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
    try:
        return train_and_register_rf_model(
            db,
            version_name=req.version_name,
            samples=req.samples or [],
            n_estimators=req.n_estimators,
            seed=req.seed,
        )
    except WorkflowError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail)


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
    try:
        out_pdf = build_and_save_parcel_pdf(db, run_id=run_id, parcel_code=parcel_code)
    except WorkflowError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail)
    return FileResponse(str(out_pdf), media_type="application/pdf", filename=out_pdf.name)
