"""Dataset Upload, Validation, Preview Images, GCP Georeferencing, and Synthetic Test Loader."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, File, Form, Header, HTTPException, Query, Response, UploadFile
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel
from sqlalchemy.orm import Session

from core_pipeline.alignment import georeference_raster_with_gcps
from scripts.generate_synthetic_data import generate_synthetic_bundle

from ..db.database import get_db
from ..db.models import GCP, Dataset, User
from ..services.auth_service import get_current_user, get_user_from_token, verify_project_access
from ..services.storage_service import inspect_uploaded_dataset, render_raster_png_bytes, save_uploaded_file
from ..settings import settings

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


def _serialize_dataset(d: Dataset) -> Dict[str, Any]:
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


@router.get("/api/projects/{project_id}/datasets")
def list_datasets(
    project_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    verify_project_access(project_id, current_user, db)
    rows = db.query(Dataset).filter(Dataset.project_id == project_id).order_by(Dataset.created_at.desc()).all()
    return [_serialize_dataset(d) for d in rows]


@router.post("/api/projects/{project_id}/datasets")
async def upload_dataset(
    project_id: int,
    dataset_kind: str = Form(...),
    name: Optional[str] = Form(None),
    dataset_tag: str = Form("USER_DATASET"),
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    project = verify_project_access(project_id, current_user, db)
    if dataset_kind not in {"orthophoto", "dsm", "legacy_cadastral", "ground_truth", "training_tile"}:
        raise HTTPException(status_code=400, detail="Invalid dataset_kind.")

    saved_path = await save_uploaded_file(file, project_id, dataset_kind)
    meta = await run_in_threadpool(inspect_uploaded_dataset, saved_path, dataset_kind, project.target_crs)

    effective_tag = "SYNTHETIC_TEST_ONLY" if meta["dataset_tag"] == "SYNTHETIC_TEST_ONLY" else dataset_tag
    ds = Dataset(
        project_id=project_id,
        name=name or (file.filename or saved_path.name),
        dataset_kind=dataset_kind,
        dataset_tag=effective_tag,
        file_path=str(saved_path),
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

    if len([g for g in req.gcps if not g.is_checkpoint]) < 3:
        raise HTTPException(status_code=400, detail="Provide at least 3 non-checkpoint GCPs.")

    src_path = Path(ds.file_path)
    out_tif = src_path.parent / f"{src_path.stem}_georef.tif"
    try:
        res = georeference_raster_with_gcps(
            input_raster_path=src_path,
            output_raster_path=out_tif,
            gcps=[g.model_dump() for g in req.gcps],
            target_crs=req.target_crs,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Georeferencing failed: {exc}")

    # Persist GCPs and residuals
    db.query(GCP).filter(GCP.dataset_id == dataset_id).delete()
    res_map = {r["id"]: r["error_m"] for r in res.residuals}
    for g in req.gcps:
        db.add(
            GCP(
                dataset_id=dataset_id,
                label=g.label,
                pixel_x=g.pixel_x,
                pixel_y=g.pixel_y,
                world_x=g.world_x,
                world_y=g.world_y,
                world_z=g.world_z,
                crs=req.target_crs,
                is_checkpoint=g.is_checkpoint,
                residual_m=res_map.get(g.label),
            )
        )

    meta = inspect_uploaded_dataset(Path(res.output_raster_path), ds.dataset_kind, req.target_crs)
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
        "dataset": _serialize_dataset(ds),
        "georeference_result": {
            "gcp_rmse_m": res.gcp_rmse_m,
            "checkpoint_rmse_x_m": res.checkpoint_rmse_x_m,
            "checkpoint_rmse_y_m": res.checkpoint_rmse_y_m,
            "checkpoint_rmse_xy_m": res.checkpoint_rmse_xy_m,
            "residuals": res.residuals,
            "affine_transform": res.affine_transform,
        },
    }


@router.post("/api/projects/{project_id}/load-synthetic")
def load_synthetic_dataset(
    project_id: int,
    seed: int = 42,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Generate and attach a SYNTHETIC_TEST_ONLY test package to a project."""
    project = verify_project_access(project_id, current_user, db)
    synth_dir = Path(settings.UPLOAD_DIR) / f"project_{project_id}" / "synthetic_test_bundle"
    manifest = generate_synthetic_bundle(synth_dir, seed=seed)

    created = []
    for name, kind, fpath in [
        ("Synthetic Urban Orthophoto (SYNTHETIC_TEST_ONLY)", "orthophoto", manifest["orthophoto"]),
        ("Synthetic DSM (SYNTHETIC_TEST_ONLY)", "dsm", manifest["dsm"]),
        ("Synthetic Shifted Legacy Cadastral (SYNTHETIC_TEST_ONLY)", "legacy_cadastral", manifest["legacy_geojson"]),
        ("Synthetic Ground Truth Polygons (SYNTHETIC_TEST_ONLY)", "ground_truth", manifest["ground_truth_geojson"]),
    ]:
        p = Path(fpath)
        meta = inspect_uploaded_dataset(p, kind, project.target_crs)
        ds = Dataset(
            project_id=project_id,
            name=name,
            dataset_kind=kind,
            dataset_tag="SYNTHETIC_TEST_ONLY",
            file_path=str(p),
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
        created.append(_serialize_dataset(ds))

    return {"dataset_tag": "SYNTHETIC_TEST_ONLY", "datasets": created, "manifest": manifest}
