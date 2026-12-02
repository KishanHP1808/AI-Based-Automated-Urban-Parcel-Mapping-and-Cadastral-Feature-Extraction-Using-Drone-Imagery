"""API endpoints for environment validation, MapTiler tile proxy, and optional integrations."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Response
from pydantic import BaseModel
from sqlalchemy.orm import Session

from ..db.database import get_db
from ..db.models import User
from ..services.auth_service import get_current_user, get_user_from_token, verify_project_access
from ..services.integrations_service import (
    download_hf_model_weights,
    fetch_maptiler_tile,
    get_all_integrations_status,
    get_basemap_client_config,
    import_roboflow_dataset,
)

router = APIRouter(tags=["integrations-and-basemaps"])


class HFDownloadRequest(BaseModel):
    repo_id: Optional[str] = None
    filename: Optional[str] = None
    revision: str = "main"


class RoboflowImportRequest(BaseModel):
    project_id: int
    workspace: Optional[str] = None
    rf_project: Optional[str] = None
    version: Optional[str] = None
    export_format: str = "coco"


def _resolve_tile_user(
    token: Optional[str],
    authorization: Optional[str],
    db: Session,
) -> User:
    raw_token = token
    if not raw_token and authorization and authorization.lower().startswith("bearer "):
        raw_token = authorization.split(" ", 1)[1].strip()
    user = get_user_from_token(raw_token, db)
    if not user:
        raise HTTPException(status_code=401, detail="Authentication required for MapTiler proxy.")
    return user


@router.get("/api/integrations/status")
def integrations_status(current_user: User = Depends(get_current_user)):
    """Return non-secret configuration and validation status for DB, local engine, and optional APIs."""
    return get_all_integrations_status(live=False)


@router.post("/api/integrations/validate")
def integrations_validate(current_user: User = Depends(get_current_user)):
    """Actively test configured API keys and database connectivity, returning meaningful diagnostics."""
    return get_all_integrations_status(live=True)


@router.get("/api/basemaps/config")
def basemap_config(current_user: User = Depends(get_current_user)):
    """Return safe MapTiler availability and fallback config (never returns API keys)."""
    return get_basemap_client_config()


@router.get("/api/basemaps/maptiler/{style}/{z}/{x}/{y}")
async def proxy_maptiler_tile(
    style: str,
    z: int,
    x: int,
    y: int,
    token: Optional[str] = Query(None),
    authorization: Optional[str] = Header(None),
    db: Session = Depends(get_db),
):
    """Serve MapTiler raster tiles via backend proxy so MAPTILER_API_KEY never reaches the frontend."""
    _resolve_tile_user(token, authorization, db)
    content, media_type = await fetch_maptiler_tile(style, z, x, y)
    if not content:
        return Response(status_code=204)
    return Response(
        content=content,
        media_type=media_type,
        headers={"Cache-Control": "public, max-age=3600"},
    )


@router.post("/api/integrations/huggingface/download-weights")
def hf_download_weights(
    req: HFDownloadRequest,
    current_user: User = Depends(get_current_user),
):
    """Optionally download SAM / model weights from Hugging Face Hub."""
    return download_hf_model_weights(
        repo_id=req.repo_id,
        filename=req.filename,
        revision=req.revision,
    )


@router.post("/api/integrations/roboflow/import-dataset")
def roboflow_import_dataset(
    req: RoboflowImportRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Optionally download & attach a Roboflow dataset version to a project."""
    project = verify_project_access(req.project_id, current_user, db)
    return import_roboflow_dataset(
        project_id=project.id,
        target_crs=project.target_crs,
        db=db,
        workspace=req.workspace,
        rf_project=req.rf_project,
        version=req.version,
        export_format=req.export_format,
    )
