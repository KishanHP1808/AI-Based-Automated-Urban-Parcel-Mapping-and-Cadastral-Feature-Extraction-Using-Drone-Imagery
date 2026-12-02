"""Interactive GIS Map Bundle, HITL Parcel Editing, Split/Merge, Undo/Redo, & Audit Logs."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from pyproj import Transformer
from shapely import make_valid
from shapely.geometry import LineString, MultiPolygon, Polygon, shape
from shapely.ops import split as shapely_split, unary_union
from sqlalchemy.orm import Session

from core_pipeline.config import BoundaryState, reproject_geometry

from ..db.database import get_db
from ..db.models import (
    AlignmentLog,
    Dataset,
    EditHistory,
    MismatchError,
    ParcelFinal,
    ProcessingRun,
    Project,
    User,
    db_to_geom,
    geom_to_db,
)
from ..services.auth_service import get_current_user, verify_project_access
from ..services.pipeline_service import build_leaflet_geojson_bundle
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
    parcel = (
        db.query(ParcelFinal)
        .filter(ParcelFinal.run_id == run_id, ParcelFinal.parcel_code == parcel_code)
        .first()
    )
    if not parcel:
        raise HTTPException(status_code=404, detail=f"Parcel {parcel_code} not found.")

    orig_geom = db_to_geom(parcel.geom)
    prev_state = parcel.boundary_state
    updated_geom = orig_geom

    if req.geometry_wgs84 is not None:
        try:
            wgs_geom = make_valid(shape(req.geometry_wgs84))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid GeoJSON geometry: {exc}")
        to_proj = Transformer.from_crs("EPSG:4326", src_crs, always_xy=True)
        proj_geom = reproject_geometry(wgs_geom, to_proj)
        if isinstance(proj_geom, MultiPolygon):
            proj_geom = max(proj_geom.geoms, key=lambda g: g.area)
        if not isinstance(proj_geom, Polygon) or not proj_geom.is_valid:
            raise HTTPException(status_code=400, detail="Edited geometry is not a valid Polygon.")
        updated_geom = proj_geom
        parcel.geom = geom_to_db(updated_geom)
        parcel.area_sqm = round(float(updated_geom.area), 3)
        parcel.perimeter_m = round(float(updated_geom.length), 3)

    if req.boundary_state is not None:
        valid_states = {s.value for s in BoundaryState}
        if req.boundary_state not in valid_states:
            raise HTTPException(status_code=400, detail=f"Invalid boundary_state. Must be one of {sorted(valid_states)}")
        parcel.boundary_state = req.boundary_state
        if req.boundary_state == BoundaryState.MANUALLY_VERIFIED.value:
            parcel.verified_by = current_user.id
            parcel.verified_at = datetime.now(timezone.utc)
            parcel.requires_field_verification = False

    if req.requires_field_verification is not None:
        parcel.requires_field_verification = req.requires_field_verification
    if req.is_occluded is not None:
        parcel.is_occluded = req.is_occluded
    if req.notes is not None:
        parcel.notes = req.notes

    db.add(
        EditHistory(
            run_id=run_id,
            parcel_code=parcel_code,
            editor_id=current_user.id,
            action=req.action,
            previous_state=prev_state,
            new_state=parcel.boundary_state,
            notes=req.notes,
            original_geom=geom_to_db(orig_geom),
            updated_geom=geom_to_db(updated_geom),
        )
    )
    db.commit()
    db.refresh(parcel)

    return {
        "parcel_code": parcel.parcel_code,
        "boundary_state": parcel.boundary_state,
        "area_sqm": parcel.area_sqm,
        "perimeter_m": parcel.perimeter_m,
        "requires_field_verification": parcel.requires_field_verification,
        "notes": parcel.notes,
    }


@router.post("/api/runs/{run_id}/parcels/{parcel_code}/undo")
def undo_last_parcel_edit(
    run_id: int,
    parcel_code: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    _get_run_and_crs(run_id, current_user, db)
    last_edit = (
        db.query(EditHistory)
        .filter(EditHistory.run_id == run_id, EditHistory.parcel_code == parcel_code)
        .order_by(EditHistory.id.desc())
        .first()
    )
    if not last_edit:
        raise HTTPException(status_code=404, detail="No edit history available to undo.")
    parcel = (
        db.query(ParcelFinal)
        .filter(ParcelFinal.run_id == run_id, ParcelFinal.parcel_code == parcel_code)
        .first()
    )
    if not parcel:
        raise HTTPException(status_code=404, detail="Parcel not found.")

    curr_geom = db_to_geom(parcel.geom)
    curr_state = parcel.boundary_state
    if last_edit.original_geom is not None:
        restored = db_to_geom(last_edit.original_geom)
        parcel.geom = geom_to_db(restored)
        parcel.area_sqm = round(float(restored.area), 3)
        parcel.perimeter_m = round(float(restored.length), 3)
    if last_edit.previous_state:
        parcel.boundary_state = last_edit.previous_state

    db.add(
        EditHistory(
            run_id=run_id,
            parcel_code=parcel_code,
            editor_id=current_user.id,
            action="undo",
            previous_state=curr_state,
            new_state=parcel.boundary_state,
            notes=f"Reverted edit #{last_edit.id}",
            original_geom=geom_to_db(curr_geom),
            updated_geom=last_edit.original_geom,
        )
    )
    db.commit()
    return {"undone": True, "parcel_code": parcel_code, "boundary_state": parcel.boundary_state}


@router.post("/api/runs/{run_id}/parcels/split")
def split_parcel(
    run_id: int,
    req: SplitParcelRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    _, _, src_crs = _get_run_and_crs(run_id, current_user, db)
    parcel = (
        db.query(ParcelFinal)
        .filter(ParcelFinal.run_id == run_id, ParcelFinal.parcel_code == req.parcel_code)
        .first()
    )
    if not parcel:
        raise HTTPException(status_code=404, detail="Parcel not found.")

    to_proj = Transformer.from_crs("EPSG:4326", src_crs, always_xy=True)
    try:
        cut_line = reproject_geometry(shape(req.cut_line_wgs84), to_proj)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid cut_line_wgs84 GeoJSON: {exc}")
    if not isinstance(cut_line, LineString):
        raise HTTPException(status_code=400, detail="cut_line_wgs84 must be a LineString.")

    poly = db_to_geom(parcel.geom)
    pieces = list(shapely_split(poly, cut_line).geoms)
    polys = [g for g in pieces if isinstance(g, Polygon) and g.area > 1.0]
    if len(polys) < 2:
        raise HTTPException(status_code=400, detail="Cut line did not split the parcel into two valid polygons.")

    # Keep part A on existing code, create unique part B suffix (-S2, -S3, ...)
    existing_codes = {
        row[0]
        for row in db.query(ParcelFinal.parcel_code).filter(ParcelFinal.run_id == run_id).all()
    }
    split_idx = 2
    while f"{parcel.parcel_code}-S{split_idx}" in existing_codes:
        split_idx += 1
    new_code = f"{parcel.parcel_code}-S{split_idx}"

    orig_geom = poly
    p_a, p_b = polys[0], polys[1]
    parcel.geom = geom_to_db(p_a)
    parcel.area_sqm = round(float(p_a.area), 3)
    parcel.perimeter_m = round(float(p_a.length), 3)
    parcel.boundary_state = BoundaryState.MANUALLY_VERIFIED.value
    db.add(
        ParcelFinal(
            run_id=run_id,
            parcel_code=new_code,
            block_code=parcel.block_code,
            boundary_state=BoundaryState.MANUALLY_VERIFIED.value,
            land_class=parcel.land_class,
            area_sqm=round(float(p_b.area), 3),
            perimeter_m=round(float(p_b.length), 3),
            confidence_score=parcel.confidence_score,
            requires_field_verification=False,
            is_occluded=parcel.is_occluded,
            notes=f"Split from {parcel.parcel_code}",
            verified_by=current_user.id,
            verified_at=datetime.now(timezone.utc),
            geom=geom_to_db(p_b),
        )
    )
    db.add(
        EditHistory(
            run_id=run_id,
            parcel_code=parcel.parcel_code,
            editor_id=current_user.id,
            action="split",
            previous_state=BoundaryState.AI_DETECTED.value,
            new_state=BoundaryState.MANUALLY_VERIFIED.value,
            notes=f"Split into {parcel.parcel_code} and {new_code}",
            original_geom=geom_to_db(orig_geom),
            updated_geom=geom_to_db(p_a),
        )
    )
    db.commit()
    return {"split": True, "parcels": [parcel.parcel_code, new_code]}


@router.post("/api/runs/{run_id}/parcels/merge")
def merge_parcels(
    run_id: int,
    req: MergeParcelsRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    _get_run_and_crs(run_id, current_user, db)
    if len(req.parcel_codes) < 2:
        raise HTTPException(status_code=400, detail="Select at least 2 parcels to merge.")

    rows = (
        db.query(ParcelFinal)
        .filter(ParcelFinal.run_id == run_id, ParcelFinal.parcel_code.in_(req.parcel_codes))
        .all()
    )
    if len(rows) < 2:
        raise HTTPException(status_code=404, detail="Could not find all specified parcels.")

    geoms = [db_to_geom(r.geom) for r in rows]
    merged = make_valid(unary_union(geoms))
    if isinstance(merged, MultiPolygon):
        merged = max(merged.geoms, key=lambda g: g.area)
    if not isinstance(merged, Polygon):
        raise HTTPException(status_code=400, detail="Merged geometry did not form a contiguous Polygon.")

    primary = rows[0]
    orig_geom = db_to_geom(primary.geom)
    primary.geom = geom_to_db(merged)
    primary.area_sqm = round(float(merged.area), 3)
    primary.perimeter_m = round(float(merged.length), 3)
    primary.boundary_state = BoundaryState.MANUALLY_VERIFIED.value
    primary.notes = req.notes or f"Merged {', '.join(req.parcel_codes)}"

    for other in rows[1:]:
        db.delete(other)

    db.add(
        EditHistory(
            run_id=run_id,
            parcel_code=primary.parcel_code,
            editor_id=current_user.id,
            action="merge",
            previous_state=BoundaryState.AI_DETECTED.value,
            new_state=BoundaryState.MANUALLY_VERIFIED.value,
            notes=primary.notes,
            original_geom=geom_to_db(orig_geom),
            updated_geom=geom_to_db(merged),
        )
    )
    db.commit()
    return {"merged": True, "parcel_code": primary.parcel_code, "area_sqm": primary.area_sqm}
