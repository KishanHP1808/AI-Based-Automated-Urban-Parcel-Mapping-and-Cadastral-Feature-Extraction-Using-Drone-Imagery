"""Pipeline Execution, Stage Monitoring, Retry, and Interactive Promptable Segmentation."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel
from shapely import make_valid
from shapely.geometry import MultiPolygon, Polygon, mapping
from pyproj import Transformer
from sqlalchemy.orm import Session

from core_pipeline.config import PipelineConfig, reproject_geometry
from core_pipeline.preprocessing import read_rgb_and_transform
from core_pipeline.segmentation import Segmenter
from core_pipeline.vectorization import conditional_orthogonalize_polygon

from ..db.database import get_db
from ..db.models import Dataset, ProcessingRun, ProcessingStage, User
from ..services.auth_service import get_current_user, verify_project_access
from ..services.pipeline_service import execute_pipeline_job_sync, launch_pipeline_job_async
from ..settings import settings

router = APIRouter(tags=["pipeline-jobs"])


class RunCreateRequest(BaseModel):
    orthophoto_dataset_id: int
    legacy_dataset_id: Optional[int] = None
    dsm_dataset_id: Optional[int] = None
    ground_truth_dataset_id: Optional[int] = None
    seed: int = 42
    config: Dict[str, Any] = {}


class InteractivePromptRequest(BaseModel):
    lon: Optional[float] = None
    lat: Optional[float] = None
    box_wgs84: Optional[List[float]] = None  # [min_lon, min_lat, max_lon, max_lat]


def _serialize_run(r: ProcessingRun, include_stages: bool = False) -> Dict[str, Any]:
    out = {
        "id": r.id,
        "project_id": r.project_id,
        "orthophoto_dataset_id": r.orthophoto_dataset_id,
        "legacy_dataset_id": r.legacy_dataset_id,
        "dsm_dataset_id": r.dsm_dataset_id,
        "ground_truth_dataset_id": r.ground_truth_dataset_id,
        "status": r.status,
        "progress_pct": r.progress_pct,
        "current_stage": r.current_stage,
        "seed": r.seed,
        "execution_mode": r.execution_mode,
        "sam_used": r.sam_used,
        "config_json": r.config_json,
        "hardware_json": r.hardware_json,
        "summary_json": r.summary_json,
        "error_message": r.error_message,
        "started_at": r.started_at.isoformat() if r.started_at else None,
        "completed_at": r.completed_at.isoformat() if r.completed_at else None,
        "duration_sec": r.duration_sec,
        "manual_baseline_sec": r.manual_baseline_sec,
        "time_saved_sec": r.time_saved_sec,
        "created_at": r.created_at.isoformat(),
    }
    if include_stages:
        out["stages"] = [
            {
                "id": s.id,
                "stage_name": s.stage_name,
                "status": s.status,
                "progress_pct": s.progress_pct,
                "log_text": s.log_text,
                "error_trace": s.error_trace,
                "started_at": s.started_at.isoformat() if s.started_at else None,
                "ended_at": s.ended_at.isoformat() if s.ended_at else None,
            }
            for s in sorted(r.stages, key=lambda st: st.id)
        ]
    return out


@router.get("/api/projects/{project_id}/runs")
def list_runs(
    project_id: int,
    request: Request,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    verify_project_access(project_id, current_user, db, request=request)
    runs = (
        db.query(ProcessingRun)
        .filter(ProcessingRun.project_id == project_id)
        .order_by(ProcessingRun.created_at.desc())
        .all()
    )
    return [_serialize_run(r, include_stages=False) for r in runs]


@router.post("/api/projects/{project_id}/runs")
def start_run(
    project_id: int,
    req: RunCreateRequest,
    request: Request,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    project = verify_project_access(project_id, current_user, db, request=request)
    ortho = db.query(Dataset).filter(Dataset.id == req.orthophoto_dataset_id, Dataset.project_id == project_id).first()
    if not ortho:
        raise HTTPException(status_code=404, detail="Orthophoto dataset not found in this project.")
    if ortho.georeferencing_required or not ortho.georeferenced:
        raise HTTPException(
            status_code=400,
            detail="GEOREFERENCING_REQUIRED: Orthophoto must be georeferenced with GCPs before running pipeline.",
        )

    for opt_id, opt_label in (
        (req.legacy_dataset_id, "Legacy cadastral"),
        (req.dsm_dataset_id, "DSM"),
        (req.ground_truth_dataset_id, "Ground truth"),
    ):
        if opt_id is not None:
            ds_row = db.query(Dataset).filter(Dataset.id == opt_id, Dataset.project_id == project_id).first()
            if not ds_row:
                raise HTTPException(
                    status_code=404,
                    detail=f"{opt_label} dataset not found in this project.",
                )

    cfg = {**project.config_json, **req.config, "seed": req.seed, "target_crs": project.target_crs}
    run = ProcessingRun(
        project_id=project_id,
        orthophoto_dataset_id=req.orthophoto_dataset_id,
        legacy_dataset_id=req.legacy_dataset_id,
        dsm_dataset_id=req.dsm_dataset_id,
        ground_truth_dataset_id=req.ground_truth_dataset_id,
        status="queued",
        progress_pct=0,
        current_stage="queued",
        seed=req.seed,
        config_json=cfg,
    )
    db.add(run)
    db.commit()
    db.refresh(run)

    if settings.is_vercel:
        # Vercel serverless freezes background threads once the HTTP response returns
        execute_pipeline_job_sync(run.id)
        db.expire_all()
        run = db.query(ProcessingRun).filter(ProcessingRun.id == run.id).first() or run
    else:
        launch_pipeline_job_async(run.id)
    return _serialize_run(run, include_stages=True)


@router.get("/api/runs/{run_id}")
def get_run(
    run_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    run = db.query(ProcessingRun).filter(ProcessingRun.id == run_id).first()
    if not run:
        raise HTTPException(status_code=404, detail="Processing run not found.")
    verify_project_access(run.project_id, current_user, db)
    return _serialize_run(run, include_stages=True)


@router.post("/api/runs/{run_id}/retry")
def retry_run(
    run_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    run = db.query(ProcessingRun).filter(ProcessingRun.id == run_id).first()
    if not run:
        raise HTTPException(status_code=404, detail="Processing run not found.")
    verify_project_access(run.project_id, current_user, db)

    db.query(ProcessingStage).filter(ProcessingStage.run_id == run_id).delete()
    run.status = "queued"
    run.progress_pct = 0
    run.current_stage = "queued"
    run.error_message = None
    run.started_at = None
    run.completed_at = None
    db.commit()
    db.refresh(run)

    if settings.is_vercel:
        execute_pipeline_job_sync(run.id)
        db.expire_all()
        run = db.query(ProcessingRun).filter(ProcessingRun.id == run.id).first() or run
    else:
        launch_pipeline_job_async(run.id)
    return _serialize_run(run, include_stages=True)


@router.post("/api/runs/{run_id}/interactive-segment")
def interactive_prompt_segment(
    run_id: int,
    req: InteractivePromptRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Run SAM ViT-B (or GrabCut fallback) interactive point/box segmentation on map click."""
    run = db.query(ProcessingRun).filter(ProcessingRun.id == run_id).first()
    if not run:
        raise HTTPException(status_code=404, detail="Run not found.")
    project = verify_project_access(run.project_id, current_user, db)
    ortho = db.query(Dataset).filter(Dataset.id == run.orthophoto_dataset_id).first()
    if not ortho:
        raise HTTPException(status_code=404, detail="Orthophoto dataset missing.")

    rgb, transform, crs_str = read_rgb_and_transform(ortho.file_path)
    proj_crs = crs_str or project.target_crs
    to_proj = Transformer.from_crs("EPSG:4326", proj_crs, always_xy=True)
    to_wgs84 = Transformer.from_crs(proj_crs, "EPSG:4326", always_xy=True)
    inv_t = ~transform

    point_coords: Optional[List[Tuple[float, float]]] = None
    point_labels: Optional[List[int]] = None
    box_px: Optional[Tuple[float, float, float, float]] = None

    if req.lon is not None and req.lat is not None:
        wx, wy = to_proj.transform(req.lon, req.lat)
        px, py = inv_t @ (wx, wy)
        point_coords = [(float(px), float(py))]
        point_labels = [1]
    elif req.box_wgs84 and len(req.box_wgs84) == 4:
        wx0, wy0 = to_proj.transform(req.box_wgs84[0], req.box_wgs84[1])
        wx1, wy1 = to_proj.transform(req.box_wgs84[2], req.box_wgs84[3])
        px0, py0 = inv_t @ (wx0, wy0)
        px1, py1 = inv_t @ (wx1, wy1)
        box_px = (min(px0, px1), min(py0, py1), max(px0, px1), max(py0, py1))
    else:
        raise HTTPException(status_code=400, detail="Provide lon/lat or box_wgs84.")

    cfg = PipelineConfig(sam_checkpoint_path=settings.SAM_CHECKPOINT_PATH, seed=run.seed)
    seg = Segmenter(cfg)
    out = seg.segment_interactive_prompt(rgb, point_coords=point_coords, point_labels=point_labels, box_xyxy=box_px)
    mask_u8 = out["mask"].astype(np.uint8)
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise HTTPException(status_code=400, detail="No segment contour extracted at prompt location.")
    cnt = max(contours, key=cv2.contourArea)
    world_pts = [transform @ (float(pt[0][0]), float(pt[0][1])) for pt in cnt]
    if len(world_pts) < 3:
        raise HTTPException(status_code=400, detail="Prompted contour has fewer than 3 vertices.")
    raw_poly = make_valid(Polygon(world_pts))
    if isinstance(raw_poly, MultiPolygon):
        raw_poly = max(raw_poly.geoms, key=lambda g: g.area)
    if not isinstance(raw_poly, Polygon) or raw_poly.is_empty:
        raise HTTPException(status_code=400, detail="Prompted contour did not form a valid parcel polygon.")
    poly = conditional_orthogonalize_polygon(raw_poly.simplify(0.35, preserve_topology=True))
    poly_wgs = reproject_geometry(poly, to_wgs84)

    return {
        "execution_mode": out["execution_mode"],
        "sam_used": out["sam_used"],
        "score": out["score"],
        "area_sqm": round(float(poly.area), 3),
        "feature": {
            "type": "Feature",
            "properties": {"boundary_state": "ai_detected", "area_sqm": round(float(poly.area), 3)},
            "geometry": mapping(poly_wgs),
        },
    }
