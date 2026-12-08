"""Dataset Upload, Validation, Preview Images, GCP Georeferencing, and Synthetic Test Loader."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from fastapi import APIRouter, Depends, File, Form, Header, HTTPException, Query, Request, Response, UploadFile
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel
from sqlalchemy.orm import Session

from ..db.database import get_db
from ..db.models import Dataset, User
from ..services.auth_service import get_current_user, get_user_from_token, verify_project_access
from ..services.storage_service import render_raster_png_bytes, save_uploaded_file
from ..services.workflow_service import (
    WorkflowError,
    apply_dataset_gcps,
    attach_synthetic_bundle,
    register_dataset_from_path,
    serialize_dataset,
)

router = APIRouter(tags=["datasets"])


class GCPItem(BaseModel):
    label: str
    pixel_x: float
    pixel_y: float
    world_x: float
    world_y: float
    world_z: Optional[float] = None
    is_checkpoint: bool = False


class GeoreferenceRequest(BaseModel):
    target_crs: str = "EPSG:32643"
    gcps: List[GCPItem]


_serialize_dataset = serialize_dataset


@router.get("/api/projects/{project_id}/datasets")
def list_datasets(
    project_id: int,
    request: Request,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    verify_project_access(project_id, current_user, db, request=request)
    rows = db.query(Dataset).filter(Dataset.project_id == project_id).order_by(Dataset.created_at.desc()).all()
    return [_serialize_dataset(d) for d in rows]


@router.post("/api/projects/{project_id}/datasets")
async def upload_dataset(
    project_id: int,
    request: Request,
    dataset_kind: str = Form(...),
    name: Optional[str] = Form(None),
    dataset_tag: str = Form("USER_DATASET"),
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    project = verify_project_access(project_id, current_user, db, request=request)
    if dataset_kind not in {"orthophoto", "dsm", "legacy_cadastral", "ground_truth", "training_tile"}:
        raise HTTPException(status_code=400, detail="Invalid dataset_kind.")

    saved_path = await save_uploaded_file(file, project_id, dataset_kind)
    try:
        ds = await run_in_threadpool(
            register_dataset_from_path,
            db,
            project_id=project_id,
            dataset_kind=dataset_kind,
            file_path=saved_path,
            target_crs=project.target_crs,
            name=name or (file.filename or saved_path.name),
            dataset_tag=dataset_tag,
        )
    except WorkflowError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail)
    return _serialize_dataset(ds)


@router.get("/api/datasets/{dataset_id}/preview-image")
def dataset_preview_image(
    dataset_id: int,
    kind: str = Query("original"),  # original | enhanced | edge_map | shadow_map
    token: Optional[str] = Query(None),
    authorization: Optional[str] = Header(None),
    db: Session = Depends(get_db),
):
    raw_token = token
    if not raw_token and authorization and authorization.lower().startswith("bearer "):
        raw_token = authorization.split(" ", 1)[1].strip()
    user = get_user_from_token(raw_token, db)
    if not user:
        raise HTTPException(status_code=401, detail="Authentication required for dataset preview.")

    ds = db.query(Dataset).filter(Dataset.id == dataset_id).first()
    if not ds:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    verify_project_access(ds.project_id, user, db)

    file_p = Path(ds.file_path)
    prev_dir = file_p.parent / f"{file_p.stem}_previews"
    if kind in {"original", "enhanced", "edge_map", "shadow_map"}:
        cand = prev_dir / f"{kind}.png"
        if cand.is_file():
            return Response(
                content=cand.read_bytes(),
                media_type="image/png",
                headers={"Cache-Control": "private, max-age=300"},
            )

    png_bytes = render_raster_png_bytes(file_p)
    return Response(
        content=png_bytes,
        media_type="image/png",
        headers={"Cache-Control": "private, max-age=300"},
    )


@router.post("/api/datasets/{dataset_id}/georeference")
def georeference_dataset(
    dataset_id: int,
    req: GeoreferenceRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    ds = db.query(Dataset).filter(Dataset.id == dataset_id).first()
    if not ds:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    verify_project_access(ds.project_id, current_user, db)

    try:
        return apply_dataset_gcps(
            db,
            ds=ds,
            target_crs=req.target_crs,
            gcps_data=[g.model_dump() for g in req.gcps],
        )
    except WorkflowError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail)


@router.post("/api/projects/{project_id}/load-synthetic")
def load_synthetic_dataset(
    project_id: int,
    request: Request,
    seed: int = 42,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Generate and attach a SYNTHETIC_TEST_ONLY test package to a project."""
    project = verify_project_access(project_id, current_user, db, request=request)
    try:
        return attach_synthetic_bundle(db, project=project, seed=seed)
    except WorkflowError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail)
