"""Project CRUD and Real Database-Driven Dashboard Metrics."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy import func
from sqlalchemy.orm import Session

from core_pipeline.config import detect_hardware

from ..db.database import get_db
from ..db.models import Dataset, ParcelFinal, ProcessingRun, Project, User
from ..services.auth_service import get_current_user, verify_project_access
from ..services.workflow_service import WorkflowError, create_project_record
from ..settings import settings

router = APIRouter(tags=["projects"])


class ProjectCreate(BaseModel):
    name: str
    study_area: str
    location: str
    target_crs: str = "EPSG:32643"
    description: Optional[str] = None
    config_json: Dict[str, Any] = {}


class ProjectUpdate(BaseModel):
    name: Optional[str] = None
    study_area: Optional[str] = None
    location: Optional[str] = None
    target_crs: Optional[str] = None
    description: Optional[str] = None
    config_json: Optional[Dict[str, Any]] = None


def _format_project_dict(
    p: Project,
    *,
    dataset_count: int = 0,
    run_count: int = 0,
    latest_run_id: Optional[int] = None,
    latest_run_status: Optional[str] = None,
    mapped_parcels: int = 0,
) -> Dict[str, Any]:
    return {
        "id": p.id,
        "owner_id": p.owner_id,
        "name": p.name,
        "study_area": p.study_area,
        "location": p.location,
        "target_crs": p.target_crs,
        "description": p.description,
        "config_json": p.config_json,
        "dataset_count": int(dataset_count),
        "run_count": int(run_count),
        "latest_run_id": latest_run_id,
        "latest_run_status": latest_run_status,
        "mapped_parcels": int(mapped_parcels),
        "created_at": p.created_at.isoformat(),
        "updated_at": p.updated_at.isoformat(),
    }


def _serialize_project(p: Project, db: Session) -> Dict[str, Any]:
    ds_count = db.query(func.count(Dataset.id)).filter(Dataset.project_id == p.id).scalar() or 0
    run_count = db.query(func.count(ProcessingRun.id)).filter(ProcessingRun.project_id == p.id).scalar() or 0
    latest_run = (
        db.query(ProcessingRun)
        .filter(ProcessingRun.project_id == p.id)
        .order_by(ProcessingRun.created_at.desc(), ProcessingRun.id.desc())
        .first()
    )
    parcel_count = 0
    if latest_run:
        parcel_count = (
            db.query(func.count(ParcelFinal.id))
            .filter(ParcelFinal.run_id == latest_run.id)
            .scalar()
            or 0
        )
    return _format_project_dict(
        p,
        dataset_count=int(ds_count),
        run_count=int(run_count),
        latest_run_id=latest_run.id if latest_run else None,
        latest_run_status=latest_run.status if latest_run else None,
        mapped_parcels=int(parcel_count),
    )


def _serialize_projects_bulk(items: List[Project], db: Session) -> List[Dict[str, Any]]:
    """Serialize all projects with O(1) batched aggregation queries (no N+1 SQL round-trips)."""
    if not items:
        return []
    p_ids = [p.id for p in items]

    ds_counts = dict(
        db.query(Dataset.project_id, func.count(Dataset.id))
        .filter(Dataset.project_id.in_(p_ids))
        .group_by(Dataset.project_id)
        .all()
    )
    run_counts = dict(
        db.query(ProcessingRun.project_id, func.count(ProcessingRun.id))
        .filter(ProcessingRun.project_id.in_(p_ids))
        .group_by(ProcessingRun.project_id)
        .all()
    )

    latest_by_proj: Dict[int, ProcessingRun] = {}
    all_runs = (
        db.query(ProcessingRun)
        .filter(ProcessingRun.project_id.in_(p_ids))
        .order_by(ProcessingRun.created_at.desc(), ProcessingRun.id.desc())
        .all()
    )
    for r in all_runs:
        if r.project_id not in latest_by_proj:
            latest_by_proj[r.project_id] = r

    latest_run_ids = [r.id for r in latest_by_proj.values()]
    parcel_counts = (
        dict(
            db.query(ParcelFinal.run_id, func.count(ParcelFinal.id))
            .filter(ParcelFinal.run_id.in_(latest_run_ids))
            .group_by(ParcelFinal.run_id)
            .all()
        )
        if latest_run_ids
        else {}
    )

    out: List[Dict[str, Any]] = []
    for p in items:
        lr = latest_by_proj.get(p.id)
        out.append(
            _format_project_dict(
                p,
                dataset_count=int(ds_counts.get(p.id, 0)),
                run_count=int(run_counts.get(p.id, 0)),
                latest_run_id=lr.id if lr else None,
                latest_run_status=lr.status if lr else None,
                mapped_parcels=int(parcel_counts.get(lr.id, 0)) if lr else 0,
            )
        )
    return out


@router.get("/api/dashboard/stats")
def dashboard_stats(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    project_q = db.query(Project)
    if current_user.role != "admin":
        project_q = project_q.filter(Project.owner_id == current_user.id)
    projects = project_q.all()
    p_ids = [p.id for p in projects] or [-1]

    processed_images = (
        db.query(func.count(Dataset.id))
        .filter(Dataset.project_id.in_(p_ids), Dataset.dataset_kind == "orthophoto")
        .scalar()
        or 0
    )

    runs = db.query(ProcessingRun).filter(ProcessingRun.project_id.in_(p_ids)).all()
    run_ids = [r.id for r in runs] or [-1]
    active_jobs = sum(1 for r in runs if r.status in {"queued", "running"})
    completed_jobs = sum(1 for r in runs if r.status == "completed")
    failed_jobs = sum(1 for r in runs if r.status == "failed")

    mapped_parcels = (
        db.query(func.count(ParcelFinal.id)).filter(ParcelFinal.run_id.in_(run_ids)).scalar() or 0
    )
    review_required = (
        db.query(func.count(ParcelFinal.id))
        .filter(ParcelFinal.run_id.in_(run_ids), ParcelFinal.requires_field_verification == True)  # noqa: E712
        .scalar()
        or 0
    )
    durations = [r.duration_sec for r in runs if r.status == "completed" and r.duration_sec is not None]
    avg_time = round(sum(durations) / len(durations), 2) if durations else None

    hw = detect_hardware(settings.SAM_CHECKPOINT_PATH, settings.DRONE_DETECTOR_PATH)
    return {
        "total_projects": len(projects),
        "processed_images": int(processed_images),
        "mapped_parcels": int(mapped_parcels),
        "active_jobs": active_jobs,
        "completed_jobs": completed_jobs,
        "failed_jobs": failed_jobs,
        "parcels_requiring_review": int(review_required),
        "avg_processing_time_sec": avg_time,
        "hardware": hw.model_dump(),
    }


@router.get("/api/projects")
def list_projects(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    q = db.query(Project)
    if current_user.role != "admin":
        q = q.filter(Project.owner_id == current_user.id)
    items = q.order_by(Project.updated_at.desc()).all()
    return _serialize_projects_bulk(items, db)


@router.post("/api/projects")
def create_project(
    req: ProjectCreate,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    try:
        p = create_project_record(
            db,
            owner_id=current_user.id,
            name=req.name,
            study_area=req.study_area,
            location=req.location,
            target_crs=req.target_crs,
            description=req.description,
            config_json=req.config_json,
        )
    except WorkflowError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail)
    return _format_project_dict(p)


@router.get("/api/projects/{project_id}")
def get_project(
    project_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    p = verify_project_access(project_id, current_user, db, auto_recover=False)
    return _serialize_project(p, db)


@router.patch("/api/projects/{project_id}")
def update_project(
    project_id: int,
    req: ProjectUpdate,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    p = verify_project_access(project_id, current_user, db, auto_recover=False)
    for field in ["name", "study_area", "location", "target_crs", "description", "config_json"]:
        val = getattr(req, field)
        if val is not None:
            setattr(p, field, val)
    db.commit()
    db.refresh(p)
    return _serialize_project(p, db)


@router.delete("/api/projects/{project_id}")
def delete_project(
    project_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    p = verify_project_access(project_id, current_user, db, auto_recover=False)
    db.delete(p)
    db.commit()
    return {"deleted": True, "project_id": project_id}
