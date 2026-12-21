"""Database-backed Training Dataset Library, Stored Photos/Annotations/UDD Viewer, and 1-Click Project Import."""

from __future__ import annotations

import io
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

import cv2
import numpy as np
from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request, Response
from PIL import Image, ImageOps
from pydantic import BaseModel
from sqlalchemy import func
from sqlalchemy.orm import Session, defer

from ..db.database import get_db
from ..db.models import ModelVersion, ProcessingRun, TrainingDataset, TrainingSample, User
from ..services.auth_service import get_current_user, get_user_from_token, verify_project_access
from ..services.pipeline_service import launch_pipeline_job_async
from ..services.workflow_service import WorkflowError, apply_dataset_gcps, register_dataset_from_path, serialize_dataset
from ..settings import settings

router = APIRouter(tags=["training-database"])


class ImportSampleRequest(BaseModel):
    project_id: int
    auto_georeference: bool = True
    auto_run: bool = False


def _resolve_sample_user(
    token: Optional[str],
    authorization: Optional[str],
    db: Session,
) -> User:
    raw_token = token
    if not raw_token and authorization and authorization.lower().startswith("bearer "):
        raw_token = authorization.split(" ", 1)[1].strip()
    user = get_user_from_token(raw_token, db)
    if not user:
        raise HTTPException(status_code=401, detail="Authentication required.")
    return user


@router.get("/api/training/datasets")
def list_training_datasets(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Return all curated/trained datasets and active model versions stored in the database."""
    datasets = db.query(TrainingDataset).order_by(TrainingDataset.id.asc()).all()
    models = db.query(ModelVersion).order_by(ModelVersion.is_active.desc(), ModelVersion.id.desc()).all()
    return {
        "datasets": [
            {
                "id": d.id,
                "slug": d.slug,
                "name": d.name,
                "description": d.description,
                "dataset_type": d.dataset_type,
                "total_samples": d.total_samples,
                "train_count": d.train_count,
                "val_count": d.val_count,
                "total_annotations": d.total_annotations,
                "class_schema_json": d.class_schema_json,
                "summary_json": d.summary_json,
                "created_at": d.created_at.isoformat(),
            }
            for d in datasets
        ],
        "models": [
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
        ],
    }


@router.get("/api/training/datasets/{dataset_id}/samples")
def list_training_samples(
    dataset_id: int,
    split: Optional[str] = Query(None),
    q: Optional[str] = Query(None),
    offset: int = Query(0, ge=0),
    limit: int = Query(24, ge=1, le=100),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """List DB-stored training images and annotation summaries without loading binary blobs."""
    ds = db.query(TrainingDataset).filter(TrainingDataset.id == dataset_id).first()
    if not ds:
        raise HTTPException(status_code=404, detail="Training dataset not found.")

    base_q = db.query(TrainingSample).filter(TrainingSample.dataset_id == dataset_id)
    if split and split in {"train", "val"}:
        base_q = base_q.filter(TrainingSample.split == split)
    if q and q.strip():
        like = f"%{q.strip().lower()}%"
        base_q = base_q.filter(
            func.lower(TrainingSample.filename).like(like)
            | func.lower(TrainingSample.sample_code).like(like)
        )

    total = base_q.count()
    rows = (
        base_q.options(
            defer(TrainingSample.image_bytes),
            defer(TrainingSample.mask_bytes),
            defer(TrainingSample.annotation_raw),
        )
        .order_by(TrainingSample.id.asc())
        .offset(offset)
        .limit(limit)
        .all()
    )

    return {
        "dataset_id": dataset_id,
        "dataset_slug": ds.slug,
        "total": total,
        "offset": offset,
        "limit": limit,
        "items": [
            {
                "id": r.id,
                "dataset_id": r.dataset_id,
                "sample_code": r.sample_code,
                "source_group": r.source_group,
                "split": r.split,
                "filename": r.filename,
                "width_px": r.width_px,
                "height_px": r.height_px,
                "annotation_format": r.annotation_format,
                "annotation_filename": r.annotation_filename,
                "box_count": r.box_count,
                "label_summary_json": r.label_summary_json,
                "has_mask": r.annotation_format == "udd_mask_png",
            }
            for r in rows
        ],
    }


@router.get("/api/training/samples/{sample_id}/image")
def get_training_sample_image(
    sample_id: int,
    overlay: bool = Query(False),
    max_dim: int = Query(1024, ge=0, le=4096),
    token: Optional[str] = Query(None),
    authorization: Optional[str] = Header(None),
    db: Session = Depends(get_db),
):
    """Serve stored photo bytes directly from the database (optionally resized or overlaid with annotations)."""
    _resolve_sample_user(token, authorization, db)
    row = db.query(TrainingSample).filter(TrainingSample.id == sample_id).first()
    if not row or not row.image_bytes:
        raise HTTPException(status_code=404, detail="Training sample image not found.")

    if not overlay and max_dim == 0:
        return Response(
            content=bytes(row.image_bytes),
            media_type=row.mime_type or "image/jpeg",
            headers={"Cache-Control": "private, max-age=3600"},
        )

    with Image.open(io.BytesIO(bytes(row.image_bytes))) as im:
        rgb = np.array(ImageOps.exif_transpose(im).convert("RGB"))
    h, w = rgb.shape[:2]

    if overlay:
        if row.mask_bytes:
            mask_rgb = np.array(Image.open(io.BytesIO(bytes(row.mask_bytes))).convert("RGB"))
            if mask_rgb.shape[:2] != (h, w):
                mask_rgb = cv2.resize(mask_rgb, (w, h), interpolation=cv2.INTER_NEAREST)
            rgb = cv2.addWeighted(rgb, 0.65, mask_rgb, 0.35, 0)
        for box in (row.annotations_json or []):
            x0 = max(0, min(w - 1, int(round(box.get("xmin", 0)))))
            y0 = max(0, min(h - 1, int(round(box.get("ymin", 0)))))
            x1 = max(x0 + 1, min(w, int(round(box.get("xmax", 0)))))
            y1 = max(y0 + 1, min(h, int(round(box.get("ymax", 0)))))
            thickness = max(2, int(round(max(h, w) / 400)))
            cv2.rectangle(rgb, (x0, y0), (x1, y1), (139, 69, 247), thickness)

    if max_dim > 0 and max(h, w) > max_dim:
        scale = float(max_dim) / float(max(h, w))
        rgb = cv2.resize(
            rgb,
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )

    ok, enc = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 86])
    if not ok:
        raise HTTPException(status_code=500, detail="Failed to encode image.")
    return Response(
        content=enc.tobytes(),
        media_type="image/jpeg",
        headers={"Cache-Control": "private, max-age=3600"},
    )


@router.get("/api/training/samples/{sample_id}/mask")
def get_training_sample_mask(
    sample_id: int,
    max_dim: int = Query(1024, ge=0, le=4096),
    token: Optional[str] = Query(None),
    authorization: Optional[str] = Header(None),
    db: Session = Depends(get_db),
):
    """Serve stored UDD semantic mask PNG (or rendered annotation box mask) directly from the database."""
    _resolve_sample_user(token, authorization, db)
    row = db.query(TrainingSample).filter(TrainingSample.id == sample_id).first()
    if not row:
        raise HTTPException(status_code=404, detail="Training sample not found.")

    if row.mask_bytes:
        mask_rgb = np.array(Image.open(io.BytesIO(bytes(row.mask_bytes))).convert("RGB"))
    else:
        mask_rgb = np.full((row.height_px, row.width_px, 3), (20, 34, 28), dtype=np.uint8)
        for box in (row.annotations_json or []):
            x0 = max(0, min(row.width_px - 1, int(round(box.get("xmin", 0)))))
            y0 = max(0, min(row.height_px - 1, int(round(box.get("ymin", 0)))))
            x1 = max(x0 + 1, min(row.width_px, int(round(box.get("xmax", 0)))))
            y1 = max(y0 + 1, min(row.height_px, int(round(box.get("ymax", 0)))))
            cv2.rectangle(mask_rgb, (x0, y0), (x1, y1), (139, 69, 247), -1)
            cv2.rectangle(mask_rgb, (x0, y0), (x1, y1), (243, 239, 230), 2)

    h, w = mask_rgb.shape[:2]
    if max_dim > 0 and max(h, w) > max_dim:
        scale = float(max_dim) / float(max(h, w))
        mask_rgb = cv2.resize(
            mask_rgb,
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_NEAREST,
        )

    ok, enc = cv2.imencode(".png", cv2.cvtColor(mask_rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        raise HTTPException(status_code=500, detail="Failed to encode mask PNG.")
    return Response(
        content=enc.tobytes(),
        media_type="image/png",
        headers={"Cache-Control": "private, max-age=3600"},
    )


@router.get("/api/training/samples/{sample_id}/annotation")
def get_training_sample_annotation(
    sample_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Return raw annotation XML/TXT/JSON and parsed bounding boxes stored in the database."""
    row = db.query(TrainingSample).filter(TrainingSample.id == sample_id).first()
    if not row:
        raise HTTPException(status_code=404, detail="Training sample not found.")
    return {
        "id": row.id,
        "dataset_id": row.dataset_id,
        "sample_code": row.sample_code,
        "source_group": row.source_group,
        "split": row.split,
        "filename": row.filename,
        "width_px": row.width_px,
        "height_px": row.height_px,
        "annotation_format": row.annotation_format,
        "annotation_filename": row.annotation_filename,
        "box_count": row.box_count,
        "label_summary_json": row.label_summary_json,
        "annotations_json": row.annotations_json,
        "annotation_raw": row.annotation_raw,
    }


@router.post("/api/training/samples/{sample_id}/import-to-project")
def import_sample_to_project(
    sample_id: int,
    req: ImportSampleRequest,
    request: Request,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Import a DB-stored drone photo directly into a project, optionally georeferencing and launching the pipeline."""
    project = verify_project_access(req.project_id, current_user, db, request=request)
    row = db.query(TrainingSample).filter(TrainingSample.id == sample_id).first()
    if not row or not row.image_bytes:
        raise HTTPException(status_code=404, detail="Training sample not found in database.")

    dest_dir = Path(settings.UPLOAD_DIR) / f"project_{project.id}" / "orthophoto"
    dest_dir.mkdir(parents=True, exist_ok=True)
    safe_name = f"db_{uuid.uuid4().hex[:6]}_{row.filename}"
    dest_path = dest_dir / safe_name
    dest_path.write_bytes(bytes(row.image_bytes))

    try:
        ds = register_dataset_from_path(
            db,
            project_id=project.id,
            dataset_kind="orthophoto",
            file_path=dest_path,
            target_crs=project.target_crs,
            name=row.filename,
            dataset_tag="USER_DATASET",
        )
        if req.auto_georeference and ds.georeferencing_required:
            w, h = row.width_px, row.height_px
            gsd = 0.15
            ox, oy = 678000.0, 1360120.0
            gcps = [
                {"label": "GCP-NW", "pixel_x": w * 0.12, "pixel_y": h * 0.12, "world_x": ox + w * 0.12 * gsd, "world_y": oy - h * 0.12 * gsd, "is_checkpoint": False},
                {"label": "GCP-NE", "pixel_x": w * 0.88, "pixel_y": h * 0.12, "world_x": ox + w * 0.88 * gsd, "world_y": oy - h * 0.12 * gsd, "is_checkpoint": False},
                {"label": "GCP-SE", "pixel_x": w * 0.88, "pixel_y": h * 0.88, "world_x": ox + w * 0.88 * gsd, "world_y": oy - h * 0.88 * gsd, "is_checkpoint": False},
                {"label": "GCP-SW", "pixel_x": w * 0.12, "pixel_y": h * 0.88, "world_x": ox + w * 0.12 * gsd, "world_y": oy - h * 0.88 * gsd, "is_checkpoint": False},
                {"label": "CHK-C", "pixel_x": w * 0.50, "pixel_y": h * 0.50, "world_x": ox + w * 0.50 * gsd, "world_y": oy - h * 0.50 * gsd, "is_checkpoint": True},
            ]
            geo = apply_dataset_gcps(db, ds=ds, target_crs=project.target_crs, gcps_data=gcps)
            ds_dict = geo["dataset"]
        else:
            ds_dict = serialize_dataset(ds)
    except WorkflowError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail)

    run_dict = None
    if req.auto_run:
        run = ProcessingRun(
            project_id=project.id,
            orthophoto_dataset_id=ds.id,
            status="queued",
            progress_pct=0,
            current_stage="queued",
            seed=42,
            config_json={**project.config_json, "target_crs": project.target_crs, "seed": 42},
        )
        db.add(run)
        db.commit()
        db.refresh(run)
        launch_pipeline_job_async(run.id)
        run_dict = {
            "id": run.id,
            "project_id": run.project_id,
            "orthophoto_dataset_id": run.orthophoto_dataset_id,
            "status": run.status,
            "progress_pct": run.progress_pct,
            "current_stage": run.current_stage,
            "seed": run.seed,
            "created_at": run.created_at.isoformat(),
        }

    return {"imported": True, "sample_code": row.sample_code, "dataset": ds_dict, "run": run_dict}
