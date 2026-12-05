"""Interactive GIS Map Bundle, HITL Parcel Editing, Split/Merge, Undo/Redo, & Audit Logs."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session

from ..db.database import get_db
from ..db.models import (
    AlignmentLog,
    Dataset,
    EditHistory,
    MismatchError,
    ProcessingRun,
    User,
)
from ..services.auth_service import get_current_user, verify_project_access
from ..services.pipeline_service import build_leaflet_geojson_bundle
from ..services.workflow_service import (
    WorkflowError,
    apply_parcel_hitl_update,
    merge_parcels_by_codes,
    split_parcel_by_cut_line,
    undo_parcel_hitl_edit,
)
from ..settings import settings

router = APIRouter(tags=["map-and-hitl"])


class ParcelPatchRequest(BaseModel):
    geometry_wgs84: Optional[Dict[str, Any]] = None
    boundary_state: Optional[str] = None
    requires_field_verification: Optional[bool] = None
    is_occluded: Optional[bool] = None
    notes: Optional[str] = None
    action: str = "manual_edit"


class SplitParcelRequest(BaseModel):
    parcel_code: str
    cut_line_wgs84: Dict[str, Any]  # GeoJSON LineString


class MergeParcelsRequest(BaseModel):
    parcel_codes: List[str]
    notes: Optional[str] = None


class MismatchStatusRequest(BaseModel):
    status: str  # open | reviewed | resolved


def _get_run_and_crs(run_id: int, user: User, db: Session):
    run = db.query(ProcessingRun).filter(ProcessingRun.id == run_id).first()
    if not run:
        raise HTTPException(status_code=404, detail="Processing run not found.")
    project = verify_project_access(run.project_id, user, db)
    crs = (run.summary_json or {}).get("dataset", {}).get("target_crs") or project.target_crs or settings.DEFAULT_TARGET_CRS
    return run, project, crs


@router.get("/api/runs/{run_id}/map-bundle")
def get_map_bundle(
    run_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    _get_run_and_crs(run_id, current_user, db)
    return build_leaflet_geojson_bundle(run_id, db)


@router.get("/api/runs/{run_id}/dsm-grid")
def get_dsm_elevation_grid(
    run_id: int,
    grid_size: int = 40,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Return downsampled elevation grid for lightweight 3D terrain/building + parcel preview."""
    run, _, _ = _get_run_and_crs(run_id, current_user, db)
    if not run.dsm_dataset_id:
        return {"available": False, "message": "No DSM dataset attached to this run."}
    dsm_ds = db.query(Dataset).filter(Dataset.id == run.dsm_dataset_id).first()
    if not dsm_ds:
        return {"available": False, "message": "DSM dataset missing."}

    import cv2
    import numpy as np
    import rasterio

    with rasterio.open(dsm_ds.file_path) as src:
        arr = src.read(1).astype(np.float32)
        g = max(10, min(grid_size, 80))
        small = cv2.resize(arr, (g, g), interpolation=cv2.INTER_AREA)
        base = float(np.percentile(small, 10))
        rel = np.maximum(small - base, 0.0)
        return {
            "available": True,
            "grid_size": g,
            "min_elevation_m": round(float(small.min()), 2),
            "max_elevation_m": round(float(small.max()), 2),
            "max_relative_height_m": round(float(rel.max()), 2),
            "heights": [[round(float(v), 2) for v in row] for row in rel],
        }


@router.get("/api/runs/{run_id}/mismatches")
def list_mismatches(
    run_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    _get_run_and_crs(run_id, current_user, db)
    rows = db.query(MismatchError).filter(MismatchError.run_id == run_id).order_by(MismatchError.id).all()
    return [
        {
            "id": m.id,
            "mismatch_code": m.mismatch_code,
            "legacy_parcel_code": m.legacy_parcel_code,
            "ai_parcel_code": m.ai_parcel_code,
            "mismatch_type": m.mismatch_type,
            "severity": m.severity,
            "displacement_m": m.displacement_m,
            "iou": m.iou,
            "hausdorff_m": m.hausdorff_m,
            "area_diff_pct": m.area_diff_pct,
            "encroachment_area_sqm": m.encroachment_area_sqm,
            "status": m.status,
            "suggested_action": m.suggested_action,
        }
        for m in rows
    ]


@router.patch("/api/runs/{run_id}/mismatches/{mismatch_id}")
def update_mismatch_status(
    run_id: int,
    mismatch_id: int,
    req: MismatchStatusRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    _get_run_and_crs(run_id, current_user, db)
    m = db.query(MismatchError).filter(MismatchError.id == mismatch_id, MismatchError.run_id == run_id).first()
    if not m:
        raise HTTPException(status_code=404, detail="Mismatch not found.")
    if req.status not in {"open", "reviewed", "resolved"}:
        raise HTTPException(status_code=400, detail="Invalid status.")
    m.status = req.status
    db.commit()
    return {"id": m.id, "status": m.status}


@router.get("/api/runs/{run_id}/alignment")
def get_alignment_logs(
    run_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    run, _, _ = _get_run_and_crs(run_id, current_user, db)
    logs = db.query(AlignmentLog).filter(AlignmentLog.run_id == run_id).order_by(AlignmentLog.id).all()
    return {
        "summary": (run.summary_json or {}).get("alignment", {}),
        "logs": [
            {
                "id": l.id,
                "stage": l.stage,
                "transform_matrix": l.transform_matrix_json,
                "pre_mean_displacement_m": l.pre_mean_displacement_m,
                "post_mean_displacement_m": l.post_mean_displacement_m,
                "checkpoint_rmse_m": l.checkpoint_rmse_m,
                "residuals": l.residuals_json,
            }
            for l in logs
        ],
    }


@router.get("/api/runs/{run_id}/edit-history")
def list_edit_history(
    run_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    _get_run_and_crs(run_id, current_user, db)
    rows = db.query(EditHistory).filter(EditHistory.run_id == run_id).order_by(EditHistory.id.desc()).all()
    return [
        {
            "id": e.id,
            "parcel_code": e.parcel_code,
            "editor_id": e.editor_id,
            "action": e.action,
            "previous_state": e.previous_state,
            "new_state": e.new_state,
            "notes": e.notes,
            "created_at": e.created_at.isoformat(),
        }
        for e in rows
    ]


@router.patch("/api/runs/{run_id}/parcels/{parcel_code}")
def update_parcel_hitl(
    run_id: int,
    parcel_code: str,
    req: ParcelPatchRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Apply HITL geometry/state/notes edits and log full EditHistory."""
    _, _, src_crs = _get_run_and_crs(run_id, current_user, db)
    try:
        return apply_parcel_hitl_update(
            db,
            run_id=run_id,
            parcel_code=parcel_code,
            src_crs=src_crs,
            editor=current_user,
            geometry_wgs84=req.geometry_wgs84,
            boundary_state=req.boundary_state,
            requires_field_verification=req.requires_field_verification,
            is_occluded=req.is_occluded,
            notes=req.notes,
            action=req.action,
        )
    except WorkflowError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail)


@router.post("/api/runs/{run_id}/parcels/{parcel_code}/undo")
def undo_last_parcel_edit(
    run_id: int,
    parcel_code: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    _get_run_and_crs(run_id, current_user, db)
    try:
        return undo_parcel_hitl_edit(db, run_id=run_id, parcel_code=parcel_code, editor=current_user)
    except WorkflowError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail)


@router.post("/api/runs/{run_id}/parcels/split")
def split_parcel(
    run_id: int,
    req: SplitParcelRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    _, _, src_crs = _get_run_and_crs(run_id, current_user, db)
    try:
        return split_parcel_by_cut_line(
            db,
            run_id=run_id,
            parcel_code=req.parcel_code,
            src_crs=src_crs,
            cut_line_wgs84=req.cut_line_wgs84,
            editor=current_user,
        )
    except WorkflowError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail)


@router.post("/api/runs/{run_id}/parcels/merge")
def merge_parcels(
    run_id: int,
    req: MergeParcelsRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    _get_run_and_crs(run_id, current_user, db)
    try:
        return merge_parcels_by_codes(
            db,
            run_id=run_id,
            parcel_codes=req.parcel_codes,
            editor=current_user,
            notes=req.notes,
        )
    except WorkflowError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail)
