"""API endpoints for environment validation, MapTiler tile proxy, and optional integrations."""

from __future__ import annotations

from typing import Any, Dict, Optional

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request, Response
from pydantic import BaseModel
from sqlalchemy.orm import Session

from ..db.database import get_db
from ..db.models import User
from ..services.auth_service import get_current_user, get_user_from_token, verify_project_access
from ..services.integrations_service import (
    analyze_with_nvidia_nim,
    download_hf_model_weights,
    fetch_google_maps_js_sdk,
    fetch_maptiler_tile,
    fetch_nearby_surroundings_unified,
    geolocate_ip_geoapify,
    get_all_integrations_status,
    get_basemap_client_config,
    get_google_maps_js_client_config,
    import_roboflow_dataset,
    reverse_geocode_geoapify,
    search_location_unified,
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


class NvidiaAnalyzeRequest(BaseModel):
    prompt: str
    context: Optional[Dict[str, Any]] = None
    model: Optional[str] = None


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
    request: Request,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Optionally download & attach a Roboflow dataset version to a project."""
    project = verify_project_access(req.project_id, current_user, db, request=request)
    return import_roboflow_dataset(
        project_id=project.id,
        target_crs=project.target_crs,
        db=db,
        workspace=req.workspace,
        rf_project=req.rf_project,
        version=req.version,
        export_format=req.export_format,
    )


@router.post("/api/integrations/nvidia/analyze")
async def nvidia_analyze(
    req: NvidiaAnalyzeRequest,
    current_user: User = Depends(get_current_user),
):
    """Run optional server-side advisory cadastral analysis using NVIDIA NIM."""
    return await analyze_with_nvidia_nim(
        prompt=req.prompt,
        context=req.context,
        model=req.model,
    )


@router.get("/api/location/search")
async def location_search(
    q: str = Query(..., min_length=1, max_length=200),
    limit: int = Query(5, ge=1, le=10),
    current_user: User = Depends(get_current_user),
):
    """Search places/addresses via Google Places and Geoapify Geocoding APIs server-side."""
    return await search_location_unified(query=q, max_results=limit)


@router.get("/api/location/reverse")
async def location_reverse(
    lat: float = Query(..., ge=-90.0, le=90.0),
    lon: float = Query(..., ge=-180.0, le=180.0),
    current_user: User = Depends(get_current_user),
):
    """Reverse geocode (lat, lon) into locality & city names via server-side Geoapify."""
    return await reverse_geocode_geoapify(lat=lat, lon=lon)


@router.get("/api/location/nearby")
async def location_nearby(
    lat: float = Query(..., ge=-90.0, le=90.0),
    lon: float = Query(..., ge=-180.0, le=180.0),
    radius_m: float = Query(450.0, ge=100.0, le=2500.0),
    current_user: User = Depends(get_current_user),
):
    """Fetch nearby surrounding landmarks & locality label via Google Places & Geoapify."""
    return await fetch_nearby_surroundings_unified(lat=lat, lon=lon, radius_m=radius_m)


@router.get("/api/location/ip-locate")
async def location_ip_locate(
    request: Request,
    current_user: User = Depends(get_current_user),
):
    """Resolve approximate city/coordinates via Geoapify IP geolocation when browser GPS is unavailable."""
    fwd = (request.headers.get("x-forwarded-for") or "").split(",")[0].strip()
    real_ip = (request.headers.get("x-real-ip") or "").strip()
    client_host = request.client.host if request.client else ""
    candidate = fwd or real_ip or client_host
    return await geolocate_ip_geoapify(forwarded_ip=candidate)


@router.get("/api/location/maps-js-config")
def location_maps_js_config(current_user: User = Depends(get_current_user)):
    """Return authenticated backend-proxied Google Maps JS script config (zero key in JSON)."""
    return get_google_maps_js_client_config()


@router.get("/api/location/maps-js-sdk")
async def location_maps_js_sdk(
    token: Optional[str] = Query(None),
    authorization: Optional[str] = Header(None),
    db: Session = Depends(get_db),
):
    """Proxy Google Maps JavaScript SDK server-side so GOOGLE_MAPS_JS_API_KEY stays off script src tags."""
    _resolve_tile_user(token, authorization, db)
    script_body = await fetch_google_maps_js_sdk()
    return Response(
        content=script_body,
        media_type="application/javascript",
        headers={"Cache-Control": "private, max-age=1800"},
    )
