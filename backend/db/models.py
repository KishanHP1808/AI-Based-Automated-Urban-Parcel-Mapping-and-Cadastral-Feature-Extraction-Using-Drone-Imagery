"""SQLAlchemy + GeoAlchemy2 ORM models matching schema.sql."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Optional

from geoalchemy2 import Geometry
from geoalchemy2.shape import from_shape, to_shape
from shapely import wkt as shapely_wkt
from shapely.geometry.base import BaseGeometry
from sqlalchemy import (
    JSON,
    Boolean,
    Column,
    DateTime,
    Enum as SAEnum,
    Float,
    ForeignKey,
    Integer,
    LargeBinary,
    String,
    Text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import relationship

from core_pipeline.config import BoundaryState

from .database import IS_POSTGRES, Base


def _json_type():
    return JSONB if IS_POSTGRES else JSON


def _geom_col(geom_type: str = "GEOMETRY", nullable: bool = False):
    if IS_POSTGRES:
        return Column(Geometry(geometry_type=geom_type, srid=0, spatial_index=True), nullable=nullable)
    return Column(Text, nullable=nullable)


def geom_to_db(geom: Optional[BaseGeometry]) -> Any:
    """Convert Shapely geometry into DB column representation (WKBElement for PostGIS or WKT for SQLite)."""
    if geom is None:
        return None
    if IS_POSTGRES:
        return from_shape(geom, srid=0)
    return geom.wkt


def db_to_geom(val: Any) -> Optional[BaseGeometry]:
    """Convert DB geometry value back into a Shapely geometry."""
    if val is None:
        return None
    if isinstance(val, str):
        return shapely_wkt.loads(val)
    return to_shape(val)


BOUNDARY_STATE_ENUM = SAEnum(
    *[s.value for s in BoundaryState],
    name="boundary_state_enum",
    create_type=True,
)


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    email = Column(String(255), unique=True, nullable=False, index=True)
    full_name = Column(String(255), nullable=False)
    hashed_password = Column(String(255), nullable=False)
    role = Column(String(50), nullable=False, default="analyst")
    is_active = Column(Boolean, nullable=False, default=True)
    created_at = Column(DateTime(timezone=True), nullable=False, default=utcnow)

    projects = relationship("Project", back_populates="owner", cascade="all, delete-orphan", passive_deletes=True)
    devices = relationship("DeviceSession", back_populates="user", cascade="all, delete-orphan", passive_deletes=True)
    login_events = relationship("LoginHistory", back_populates="user", cascade="all, delete-orphan", passive_deletes=True)


class DeviceSession(Base):
    __tablename__ = "device_sessions"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    device_id = Column(String(128), nullable=False, index=True)
    device_token_hash = Column(String(128), nullable=False, index=True)
    device_name = Column(String(255), nullable=False)
    platform = Column(String(128))
    browser = Column(String(128))
    user_agent = Column(Text)
    ip_address = Column(String(64))
    auth_provider = Column(String(32), nullable=False, default="local")
    firebase_uid = Column(String(128))
    auto_login_enabled = Column(Boolean, nullable=False, default=True)
    revoked = Column(Boolean, nullable=False, default=False)
    last_seen_at = Column(DateTime(timezone=True), nullable=False, default=utcnow)
    expires_at = Column(DateTime(timezone=True), nullable=False)
    created_at = Column(DateTime(timezone=True), nullable=False, default=utcnow)

    user = relationship("User", back_populates="devices")


class LoginHistory(Base):
    __tablename__ = "login_history"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    email = Column(String(255), nullable=False)
    device_id = Column(String(128), nullable=False, index=True)
    device_name = Column(String(255), nullable=False)
    platform = Column(String(128))
    browser = Column(String(128))
    ip_address = Column(String(64))
    event_type = Column(String(32), nullable=False)
    auth_backend = Column(String(32), nullable=False, default="local_db")
    firebase_uid = Column(String(128))
    success = Column(Boolean, nullable=False, default=True)
    created_at = Column(DateTime(timezone=True), nullable=False, default=utcnow)

    user = relationship("User", back_populates="login_events")


class Project(Base):
    __tablename__ = "projects"

    id = Column(Integer, primary_key=True, index=True)
    owner_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False)
    name = Column(String(255), nullable=False)
    study_area = Column(String(255), nullable=False)
    location = Column(String(255), nullable=False)
    target_crs = Column(String(64), nullable=False, default="EPSG:32643")
    description = Column(Text)
    config_json = Column(_json_type(), nullable=False, default=dict)
    created_at = Column(DateTime(timezone=True), nullable=False, default=utcnow)
    updated_at = Column(DateTime(timezone=True), nullable=False, default=utcnow, onupdate=utcnow)

    owner = relationship("User", back_populates="projects")
    datasets = relationship("Dataset", back_populates="project", cascade="all, delete-orphan", passive_deletes=True)
    runs = relationship("ProcessingRun", back_populates="project", cascade="all, delete-orphan", passive_deletes=True)
    experiments = relationship("Experiment", back_populates="project", cascade="all, delete-orphan", passive_deletes=True)


class Dataset(Base):
    __tablename__ = "datasets"

    id = Column(Integer, primary_key=True, index=True)
    project_id = Column(Integer, ForeignKey("projects.id", ondelete="CASCADE"), nullable=False)
    name = Column(String(255), nullable=False)
    dataset_kind = Column(String(50), nullable=False)
    dataset_tag = Column(String(64), nullable=False, default="USER_DATASET")
    file_path = Column(Text, nullable=False)
    file_format = Column(String(32), nullable=False)
    crs = Column(String(64))
    georeferenced = Column(Boolean, nullable=False, default=False)
    georeferencing_required = Column(Boolean, nullable=False, default=False)
    width_px = Column(Integer)
    height_px = Column(Integer)
    bands = Column(Integer)
    resolution_m = Column(Float)
    feature_count = Column(Integer)
    quality_metrics_json = Column(_json_type(), nullable=False, default=dict)
    metadata_json = Column(_json_type(), nullable=False, default=dict)
    created_at = Column(DateTime(timezone=True), nullable=False, default=utcnow)

    project = relationship("Project", back_populates="datasets")
    gcps = relationship("GCP", back_populates="dataset", cascade="all, delete-orphan", passive_deletes=True)


class GCP(Base):
    __tablename__ = "gcps"

    id = Column(Integer, primary_key=True, index=True)
    dataset_id = Column(Integer, ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False)
    label = Column(String(64), nullable=False)
    pixel_x = Column(Float, nullable=False)
    pixel_y = Column(Float, nullable=False)
    world_x = Column(Float, nullable=False)
    world_y = Column(Float, nullable=False)
    world_z = Column(Float)
    crs = Column(String(64), nullable=False)
    is_checkpoint = Column(Boolean, nullable=False, default=False)
    residual_m = Column(Float)
    created_at = Column(DateTime(timezone=True), nullable=False, default=utcnow)

    dataset = relationship("Dataset", back_populates="gcps")


class ModelVersion(Base):
    __tablename__ = "model_versions"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(128), nullable=False)
    model_type = Column(String(64), nullable=False)
    version_tag = Column(String(64), nullable=False)
    artifact_path = Column(Text)
    metrics_json = Column(_json_type(), nullable=False, default=dict)
    feature_importances_json = Column(_json_type(), nullable=False, default=dict)
    is_active = Column(Boolean, nullable=False, default=True)
    created_at = Column(DateTime(timezone=True), nullable=False, default=utcnow)


class ProcessingRun(Base):
    __tablename__ = "processing_runs"

    id = Column(Integer, primary_key=True, index=True)
    project_id = Column(Integer, ForeignKey("projects.id", ondelete="CASCADE"), nullable=False)
    orthophoto_dataset_id = Column(Integer, ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False)
    legacy_dataset_id = Column(Integer, ForeignKey("datasets.id", ondelete="SET NULL"))
    dsm_dataset_id = Column(Integer, ForeignKey("datasets.id", ondelete="SET NULL"))
    ground_truth_dataset_id = Column(Integer, ForeignKey("datasets.id", ondelete="SET NULL"))
    model_version_id = Column(Integer, ForeignKey("model_versions.id", ondelete="SET NULL"))
    status = Column(String(32), nullable=False, default="queued")
    progress_pct = Column(Integer, nullable=False, default=0)
    current_stage = Column(String(64))
    seed = Column(Integer, nullable=False, default=42)
    execution_mode = Column(String(64))
    sam_used = Column(Boolean, nullable=False, default=False)
    config_json = Column(_json_type(), nullable=False, default=dict)
    hardware_json = Column(_json_type(), nullable=False, default=dict)
    summary_json = Column(_json_type(), nullable=False, default=dict)
    error_message = Column(Text)
    started_at = Column(DateTime(timezone=True))
    completed_at = Column(DateTime(timezone=True))
    duration_sec = Column(Float)
    manual_baseline_sec = Column(Float)
    time_saved_sec = Column(Float)
    created_at = Column(DateTime(timezone=True), nullable=False, default=utcnow)

    project = relationship("Project", back_populates="runs")
    stages = relationship("ProcessingStage", back_populates="run", cascade="all, delete-orphan", passive_deletes=True)


class ProcessingStage(Base):
    __tablename__ = "processing_stages"

    id = Column(Integer, primary_key=True, index=True)
    run_id = Column(Integer, ForeignKey("processing_runs.id", ondelete="CASCADE"), nullable=False)
    stage_name = Column(String(64), nullable=False)
    status = Column(String(32), nullable=False)
    progress_pct = Column(Integer, nullable=False, default=0)
    log_text = Column(Text)
    error_trace = Column(Text)
    started_at = Column(DateTime(timezone=True), nullable=False, default=utcnow)
    ended_at = Column(DateTime(timezone=True))

    run = relationship("ProcessingRun", back_populates="stages")


class ParcelBlock(Base):
    __tablename__ = "parcel_blocks"

    id = Column(Integer, primary_key=True, index=True)
    run_id = Column(Integer, ForeignKey("processing_runs.id", ondelete="CASCADE"), nullable=False)
    block_code = Column(String(32), nullable=False)
    parcel_count = Column(Integer, nullable=False, default=0)
    total_area_sqm = Column(Float, nullable=False, default=0.0)
    mean_compactness = Column(Float)
    mean_rectangularity = Column(Float)
    geom = _geom_col("POLYGON", nullable=True)


class ParcelOld(Base):
    __tablename__ = "parcels_old"

    id = Column(Integer, primary_key=True, index=True)
    run_id = Column(Integer, ForeignKey("processing_runs.id", ondelete="CASCADE"), nullable=False)
    parcel_code = Column(String(64), nullable=False)
    boundary_state = Column(BOUNDARY_STATE_ENUM, nullable=False, default=BoundaryState.EXISTING_CADASTRAL.value)
    area_sqm = Column(Float)
    attributes_json = Column(_json_type(), nullable=False, default=dict)
    geom = _geom_col("GEOMETRY", nullable=False)


class ParcelExtracted(Base):
    __tablename__ = "parcels_extracted"

    id = Column(Integer, primary_key=True, index=True)
    run_id = Column(Integer, ForeignKey("processing_runs.id", ondelete="CASCADE"), nullable=False)
    block_id = Column(Integer, ForeignKey("parcel_blocks.id", ondelete="SET NULL"))
    parcel_code = Column(String(64), nullable=False)
    block_code = Column(String(32))
    land_class = Column(String(32), nullable=False)
    rf_confidence = Column(Float, nullable=False)
    boundary_state = Column(BOUNDARY_STATE_ENUM, nullable=False, default=BoundaryState.AI_DETECTED.value)
    area_sqm = Column(Float, nullable=False)
    perimeter_m = Column(Float, nullable=False)
    compactness = Column(Float)
    rectangularity = Column(Float)
    elongation = Column(Float)
    vertex_count = Column(Integer)
    geom = _geom_col("POLYGON", nullable=False)


class ParcelAdjusted(Base):
    __tablename__ = "parcels_adjusted"

    id = Column(Integer, primary_key=True, index=True)
    run_id = Column(Integer, ForeignKey("processing_runs.id", ondelete="CASCADE"), nullable=False)
    parcel_code = Column(String(64), nullable=False)
    boundary_state = Column(BOUNDARY_STATE_ENUM, nullable=False, default=BoundaryState.AUTO_ADJUSTED.value)
    displacement_m = Column(Float)
    area_sqm = Column(Float)
    geom = _geom_col("GEOMETRY", nullable=False)


class ParcelFinal(Base):
    __tablename__ = "parcels_final"

    id = Column(Integer, primary_key=True, index=True)
    run_id = Column(Integer, ForeignKey("processing_runs.id", ondelete="CASCADE"), nullable=False)
    parcel_code = Column(String(64), nullable=False)
    block_code = Column(String(32))
    boundary_state = Column(BOUNDARY_STATE_ENUM, nullable=False, default=BoundaryState.AI_DETECTED.value)
    land_class = Column(String(32))
    area_sqm = Column(Float, nullable=False)
    perimeter_m = Column(Float, nullable=False)
    confidence_score = Column(Float)
    requires_field_verification = Column(Boolean, nullable=False, default=False)
    is_occluded = Column(Boolean, nullable=False, default=False)
    notes = Column(Text)
    verified_by = Column(Integer, ForeignKey("users.id", ondelete="SET NULL"))
    verified_at = Column(DateTime(timezone=True))
    geom = _geom_col("POLYGON", nullable=False)


class BoundarySegment(Base):
    __tablename__ = "boundaries"

    id = Column(Integer, primary_key=True, index=True)
    run_id = Column(Integer, ForeignKey("processing_runs.id", ondelete="CASCADE"), nullable=False)
    boundary_code = Column(String(64), nullable=False)
    parcel_code = Column(String(64), nullable=False)
    block_code = Column(String(32))
    boundary_state = Column(BOUNDARY_STATE_ENUM, nullable=False)
    confidence_score = Column(Float, nullable=False)
    confidence_status = Column(String(32), nullable=False)
    edge_support = Column(Float)
    occlusion_overlap = Column(Float)
    is_occluded = Column(Boolean, nullable=False, default=False)
    occlusion_reason = Column(String(64))
    requires_human_review = Column(Boolean, nullable=False, default=False)
    length_m = Column(Float, nullable=False)
    geom = _geom_col("LINESTRING", nullable=False)


class LandFeature(Base):
    __tablename__ = "land_features"

    id = Column(Integer, primary_key=True, index=True)
    run_id = Column(Integer, ForeignKey("processing_runs.id", ondelete="CASCADE"), nullable=False)
    segment_code = Column(String(64), nullable=False)
    land_class = Column(String(32), nullable=False)
    rf_confidence = Column(Float, nullable=False)
    is_parcel_candidate = Column(Boolean, nullable=False, default=False)
    area_sqm = Column(Float, nullable=False)
    class_probs_json = Column(_json_type(), nullable=False, default=dict)
    geom = _geom_col("POLYGON", nullable=False)


class MismatchError(Base):
    __tablename__ = "mismatches_errors"

    id = Column(Integer, primary_key=True, index=True)
    run_id = Column(Integer, ForeignKey("processing_runs.id", ondelete="CASCADE"), nullable=False)
    mismatch_code = Column(String(64), nullable=False)
    legacy_parcel_code = Column(String(128))
    ai_parcel_code = Column(String(128))
    mismatch_type = Column(String(32), nullable=False)
    severity = Column(String(16), nullable=False)
    displacement_m = Column(Float)
    iou = Column(Float)
    hausdorff_m = Column(Float)
    area_diff_pct = Column(Float)
    encroachment_area_sqm = Column(Float, default=0.0)
    status = Column(String(32), nullable=False, default="open")
    suggested_action = Column(Text)
    geom = _geom_col("GEOMETRY", nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, default=utcnow)


class AlignmentLog(Base):
    __tablename__ = "alignment_logs"

    id = Column(Integer, primary_key=True, index=True)
    run_id = Column(Integer, ForeignKey("processing_runs.id", ondelete="CASCADE"), nullable=False)
    stage = Column(String(64), nullable=False)
    transform_matrix_json = Column(_json_type(), nullable=False)
    pre_mean_displacement_m = Column(Float)
    post_mean_displacement_m = Column(Float)
    checkpoint_rmse_m = Column(Float)
    residuals_json = Column(_json_type(), nullable=False, default=dict)
    created_at = Column(DateTime(timezone=True), nullable=False, default=utcnow)


class EditHistory(Base):
    __tablename__ = "edit_history"

    id = Column(Integer, primary_key=True, index=True)
    run_id = Column(Integer, ForeignKey("processing_runs.id", ondelete="CASCADE"), nullable=False)
    parcel_code = Column(String(64), nullable=False)
    editor_id = Column(Integer, ForeignKey("users.id", ondelete="SET NULL"))
    action = Column(String(64), nullable=False)
    previous_state = Column(BOUNDARY_STATE_ENUM)
    new_state = Column(BOUNDARY_STATE_ENUM)
    notes = Column(Text)
    original_geom = _geom_col("GEOMETRY", nullable=True)
    updated_geom = _geom_col("GEOMETRY", nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, default=utcnow)


class Experiment(Base):
    __tablename__ = "experiments"

    id = Column(Integer, primary_key=True, index=True)
    project_id = Column(Integer, ForeignKey("projects.id", ondelete="CASCADE"), nullable=False)
    name = Column(String(255), nullable=False)
    description = Column(Text)
    status = Column(String(32), nullable=False, default="completed")
    created_at = Column(DateTime(timezone=True), nullable=False, default=utcnow)

    project = relationship("Project", back_populates="experiments")
    results = relationship("ExperimentResult", back_populates="experiment", cascade="all, delete-orphan", passive_deletes=True)


class ExperimentResult(Base):
    __tablename__ = "experiment_results"

    id = Column(Integer, primary_key=True, index=True)
    experiment_id = Column(Integer, ForeignKey("experiments.id", ondelete="CASCADE"), nullable=False)
    method_key = Column(String(64), nullable=False)
    label = Column(String(255), nullable=False)
    execution_mode = Column(String(64), nullable=False)
    sam_used = Column(Boolean, nullable=False, default=False)
    runtime_sec = Column(Float, nullable=False)
    metrics_json = Column(_json_type(), nullable=False, default=dict)
    created_at = Column(DateTime(timezone=True), nullable=False, default=utcnow)

    experiment = relationship("Experiment", back_populates="results")


class ReportRecord(Base):
    __tablename__ = "reports"

    id = Column(Integer, primary_key=True, index=True)
    run_id = Column(Integer, ForeignKey("processing_runs.id", ondelete="CASCADE"), nullable=False)
    report_type = Column(String(32), nullable=False)
    parcel_code = Column(String(64))
    file_path = Column(Text, nullable=False)
    created_at = Column(DateTime(timezone=True), nullable=False, default=utcnow)


class ExportFile(Base):
    __tablename__ = "export_files"

    id = Column(Integer, primary_key=True, index=True)
    run_id = Column(Integer, ForeignKey("processing_runs.id", ondelete="CASCADE"), nullable=False)
    export_format = Column(String(32), nullable=False)
    file_path = Column(Text, nullable=False)
    manifest_json = Column(_json_type(), nullable=False, default=dict)
    created_at = Column(DateTime(timezone=True), nullable=False, default=utcnow)


class TrainingDataset(Base):
    __tablename__ = "training_datasets"

    id = Column(Integer, primary_key=True, index=True)
    slug = Column(String(128), unique=True, nullable=False, index=True)
    name = Column(String(255), nullable=False)
    description = Column(Text)
    dataset_type = Column(String(64), nullable=False)
    total_samples = Column(Integer, nullable=False, default=0)
    train_count = Column(Integer, nullable=False, default=0)
    val_count = Column(Integer, nullable=False, default=0)
    total_annotations = Column(Integer, nullable=False, default=0)
    class_schema_json = Column(_json_type(), nullable=False, default=dict)
    summary_json = Column(_json_type(), nullable=False, default=dict)
    created_at = Column(DateTime(timezone=True), nullable=False, default=utcnow)

    samples = relationship(
        "TrainingSample",
        back_populates="dataset",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class TrainingSample(Base):
    __tablename__ = "training_samples"

    id = Column(Integer, primary_key=True, index=True)
    dataset_id = Column(Integer, ForeignKey("training_datasets.id", ondelete="CASCADE"), nullable=False, index=True)
    sample_code = Column(String(128), nullable=False, index=True)
    source_group = Column(String(64), nullable=False)
    split = Column(String(32), nullable=False, index=True)
    filename = Column(String(255), nullable=False)
    mime_type = Column(String(64), nullable=False, default="image/jpeg")
    width_px = Column(Integer, nullable=False)
    height_px = Column(Integer, nullable=False)
    annotation_format = Column(String(32), nullable=False)
    annotation_filename = Column(String(255))
    annotation_raw = Column(Text)
    annotations_json = Column(_json_type(), nullable=False, default=list)
    box_count = Column(Integer, nullable=False, default=0)
    label_summary_json = Column(_json_type(), nullable=False, default=dict)
    image_bytes = Column(LargeBinary, nullable=False)
    mask_bytes = Column(LargeBinary)
    created_at = Column(DateTime(timezone=True), nullable=False, default=utcnow)

    dataset = relationship("TrainingDataset", back_populates="samples")
