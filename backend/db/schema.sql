-- =============================================================================
-- Urban Cadastral AI — PostgreSQL 15+ / PostGIS Spatial Database Schema
-- =============================================================================

CREATE EXTENSION IF NOT EXISTS postgis;

-- Five strictly enforced cadastral boundary states
DO $$ BEGIN
    CREATE TYPE boundary_state_enum AS ENUM (
        'existing_cadastral',
        'ai_detected',
        'inferred_occluded',
        'auto_adjusted',
        'manually_verified'
    );
EXCEPTION
    WHEN duplicate_object THEN null;
END $$;

CREATE TABLE IF NOT EXISTS users (
    id SERIAL PRIMARY KEY,
    email VARCHAR(255) UNIQUE NOT NULL,
    full_name VARCHAR(255) NOT NULL,
    hashed_password VARCHAR(255) NOT NULL,
    role VARCHAR(50) NOT NULL DEFAULT 'analyst',
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS device_sessions (
    id SERIAL PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    device_id VARCHAR(128) NOT NULL,
    device_token_hash VARCHAR(128) NOT NULL,
    device_name VARCHAR(255) NOT NULL,
    platform VARCHAR(128),
    browser VARCHAR(128),
    user_agent TEXT,
    ip_address VARCHAR(64),
    auth_provider VARCHAR(32) NOT NULL DEFAULT 'local',
    firebase_uid VARCHAR(128),
    auto_login_enabled BOOLEAN NOT NULL DEFAULT TRUE,
    revoked BOOLEAN NOT NULL DEFAULT FALSE,
    last_seen_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    expires_at TIMESTAMPTZ NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS login_history (
    id SERIAL PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    email VARCHAR(255) NOT NULL,
    device_id VARCHAR(128) NOT NULL,
    device_name VARCHAR(255) NOT NULL,
    platform VARCHAR(128),
    browser VARCHAR(128),
    ip_address VARCHAR(64),
    event_type VARCHAR(32) NOT NULL,
    auth_backend VARCHAR(32) NOT NULL DEFAULT 'local_db',
    firebase_uid VARCHAR(128),
    success BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS projects (
    id SERIAL PRIMARY KEY,
    owner_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    name VARCHAR(255) NOT NULL,
    study_area VARCHAR(255) NOT NULL,
    location VARCHAR(255) NOT NULL,
    target_crs VARCHAR(64) NOT NULL DEFAULT 'EPSG:32643',
    description TEXT,
    config_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS datasets (
    id SERIAL PRIMARY KEY,
    project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    name VARCHAR(255) NOT NULL,
    dataset_kind VARCHAR(50) NOT NULL, -- 'orthophoto', 'dsm', 'legacy_cadastral', 'ground_truth', 'training_tile'
    dataset_tag VARCHAR(64) NOT NULL DEFAULT 'USER_DATASET', -- e.g. 'SYNTHETIC_TEST_ONLY'
    file_path TEXT NOT NULL,
    file_format VARCHAR(32) NOT NULL,
    crs VARCHAR(64),
    georeferenced BOOLEAN NOT NULL DEFAULT FALSE,
    georeferencing_required BOOLEAN NOT NULL DEFAULT FALSE,
    width_px INTEGER,
    height_px INTEGER,
    bands INTEGER,
    resolution_m DOUBLE PRECISION,
    feature_count INTEGER,
    quality_metrics_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    metadata_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS gcps (
    id SERIAL PRIMARY KEY,
    dataset_id INTEGER NOT NULL REFERENCES datasets(id) ON DELETE CASCADE,
    label VARCHAR(64) NOT NULL,
    pixel_x DOUBLE PRECISION NOT NULL,
    pixel_y DOUBLE PRECISION NOT NULL,
    world_x DOUBLE PRECISION NOT NULL,
    world_y DOUBLE PRECISION NOT NULL,
    world_z DOUBLE PRECISION,
    crs VARCHAR(64) NOT NULL,
    is_checkpoint BOOLEAN NOT NULL DEFAULT FALSE,
    residual_m DOUBLE PRECISION,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS model_versions (
    id SERIAL PRIMARY KEY,
    name VARCHAR(128) NOT NULL,
    model_type VARCHAR(64) NOT NULL, -- 'random_forest', 'sam_vit_b'
    version_tag VARCHAR(64) NOT NULL,
    artifact_path TEXT,
    metrics_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    feature_importances_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS processing_runs (
    id SERIAL PRIMARY KEY,
    project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    orthophoto_dataset_id INTEGER NOT NULL REFERENCES datasets(id) ON DELETE CASCADE,
    legacy_dataset_id INTEGER REFERENCES datasets(id) ON DELETE SET NULL,
    dsm_dataset_id INTEGER REFERENCES datasets(id) ON DELETE SET NULL,
    ground_truth_dataset_id INTEGER REFERENCES datasets(id) ON DELETE SET NULL,
    model_version_id INTEGER REFERENCES model_versions(id) ON DELETE SET NULL,
    status VARCHAR(32) NOT NULL DEFAULT 'queued', -- queued, running, completed, failed
    progress_pct INTEGER NOT NULL DEFAULT 0,
    current_stage VARCHAR(64),
    seed INTEGER NOT NULL DEFAULT 42,
    execution_mode VARCHAR(64), -- sam_vit_b_cuda_fp16 | sam_vit_b_cpu | classical_watershed_fallback
    sam_used BOOLEAN NOT NULL DEFAULT FALSE,
    config_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    hardware_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    summary_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    error_message TEXT,
    started_at TIMESTAMPTZ,
    completed_at TIMESTAMPTZ,
    duration_sec DOUBLE PRECISION,
    manual_baseline_sec DOUBLE PRECISION,
    time_saved_sec DOUBLE PRECISION,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS processing_stages (
    id SERIAL PRIMARY KEY,
    run_id INTEGER NOT NULL REFERENCES processing_runs(id) ON DELETE CASCADE,
    stage_name VARCHAR(64) NOT NULL,
    status VARCHAR(32) NOT NULL,
    progress_pct INTEGER NOT NULL DEFAULT 0,
    log_text TEXT,
    error_trace TEXT,
    started_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    ended_at TIMESTAMPTZ
);

CREATE TABLE IF NOT EXISTS parcel_blocks (
    id SERIAL PRIMARY KEY,
    run_id INTEGER NOT NULL REFERENCES processing_runs(id) ON DELETE CASCADE,
    block_code VARCHAR(32) NOT NULL,
    parcel_count INTEGER NOT NULL DEFAULT 0,
    total_area_sqm DOUBLE PRECISION NOT NULL DEFAULT 0,
    mean_compactness DOUBLE PRECISION,
    mean_rectangularity DOUBLE PRECISION,
    geom geometry(Polygon, 0),
    CONSTRAINT chk_parcel_blocks_valid CHECK (geom IS NULL OR ST_IsValid(geom))
);

CREATE TABLE IF NOT EXISTS parcels_old (
    id SERIAL PRIMARY KEY,
    run_id INTEGER NOT NULL REFERENCES processing_runs(id) ON DELETE CASCADE,
    parcel_code VARCHAR(64) NOT NULL,
    boundary_state boundary_state_enum NOT NULL DEFAULT 'existing_cadastral',
    area_sqm DOUBLE PRECISION,
    attributes_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    geom geometry(Geometry, 0) NOT NULL,
    CONSTRAINT chk_parcels_old_valid CHECK (ST_IsValid(geom))
);

CREATE TABLE IF NOT EXISTS parcels_extracted (
    id SERIAL PRIMARY KEY,
    run_id INTEGER NOT NULL REFERENCES processing_runs(id) ON DELETE CASCADE,
    block_id INTEGER REFERENCES parcel_blocks(id) ON DELETE SET NULL,
    parcel_code VARCHAR(64) NOT NULL,
    block_code VARCHAR(32),
    land_class VARCHAR(32) NOT NULL,
    rf_confidence DOUBLE PRECISION NOT NULL,
    boundary_state boundary_state_enum NOT NULL DEFAULT 'ai_detected',
    area_sqm DOUBLE PRECISION NOT NULL,
    perimeter_m DOUBLE PRECISION NOT NULL,
    compactness DOUBLE PRECISION,
    rectangularity DOUBLE PRECISION,
    elongation DOUBLE PRECISION,
    vertex_count INTEGER,
    geom geometry(Polygon, 0) NOT NULL,
    CONSTRAINT chk_parcels_extracted_valid CHECK (ST_IsValid(geom))
);

CREATE TABLE IF NOT EXISTS parcels_adjusted (
    id SERIAL PRIMARY KEY,
    run_id INTEGER NOT NULL REFERENCES processing_runs(id) ON DELETE CASCADE,
    parcel_code VARCHAR(64) NOT NULL,
    boundary_state boundary_state_enum NOT NULL DEFAULT 'auto_adjusted',
    displacement_m DOUBLE PRECISION,
    area_sqm DOUBLE PRECISION,
    geom geometry(Geometry, 0) NOT NULL,
    CONSTRAINT chk_parcels_adjusted_valid CHECK (ST_IsValid(geom))
);

CREATE TABLE IF NOT EXISTS parcels_final (
    id SERIAL PRIMARY KEY,
    run_id INTEGER NOT NULL REFERENCES processing_runs(id) ON DELETE CASCADE,
    parcel_code VARCHAR(64) NOT NULL,
    block_code VARCHAR(32),
    boundary_state boundary_state_enum NOT NULL DEFAULT 'ai_detected',
    land_class VARCHAR(32),
    area_sqm DOUBLE PRECISION NOT NULL,
    perimeter_m DOUBLE PRECISION NOT NULL,
    confidence_score DOUBLE PRECISION,
    requires_field_verification BOOLEAN NOT NULL DEFAULT FALSE,
    is_occluded BOOLEAN NOT NULL DEFAULT FALSE,
    notes TEXT,
    verified_by INTEGER REFERENCES users(id) ON DELETE SET NULL,
    verified_at TIMESTAMPTZ,
    geom geometry(Polygon, 0) NOT NULL,
    CONSTRAINT chk_parcels_final_valid CHECK (ST_IsValid(geom))
);

CREATE TABLE IF NOT EXISTS boundaries (
    id SERIAL PRIMARY KEY,
    run_id INTEGER NOT NULL REFERENCES processing_runs(id) ON DELETE CASCADE,
    boundary_code VARCHAR(64) NOT NULL,
    parcel_code VARCHAR(64) NOT NULL,
    block_code VARCHAR(32),
    boundary_state boundary_state_enum NOT NULL,
    confidence_score DOUBLE PRECISION NOT NULL,
    confidence_status VARCHAR(32) NOT NULL,
    edge_support DOUBLE PRECISION,
    occlusion_overlap DOUBLE PRECISION,
    is_occluded BOOLEAN NOT NULL DEFAULT FALSE,
    occlusion_reason VARCHAR(64),
    requires_human_review BOOLEAN NOT NULL DEFAULT FALSE,
    length_m DOUBLE PRECISION NOT NULL,
    geom geometry(LineString, 0) NOT NULL,
    CONSTRAINT chk_boundaries_valid CHECK (ST_IsValid(geom))
);

CREATE TABLE IF NOT EXISTS land_features (
    id SERIAL PRIMARY KEY,
    run_id INTEGER NOT NULL REFERENCES processing_runs(id) ON DELETE CASCADE,
    segment_code VARCHAR(64) NOT NULL,
    land_class VARCHAR(32) NOT NULL,
    rf_confidence DOUBLE PRECISION NOT NULL,
    is_parcel_candidate BOOLEAN NOT NULL DEFAULT FALSE,
    area_sqm DOUBLE PRECISION NOT NULL,
    class_probs_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    geom geometry(Polygon, 0) NOT NULL,
    CONSTRAINT chk_land_features_valid CHECK (ST_IsValid(geom))
);

CREATE TABLE IF NOT EXISTS mismatches_errors (
    id SERIAL PRIMARY KEY,
    run_id INTEGER NOT NULL REFERENCES processing_runs(id) ON DELETE CASCADE,
    mismatch_code VARCHAR(64) NOT NULL,
    legacy_parcel_code VARCHAR(128),
    ai_parcel_code VARCHAR(128),
    mismatch_type VARCHAR(32) NOT NULL, -- Matched, Shifted, Resized, Merged, Split, Missing, Encroachment
    severity VARCHAR(16) NOT NULL,
    displacement_m DOUBLE PRECISION,
    iou DOUBLE PRECISION,
    hausdorff_m DOUBLE PRECISION,
    area_diff_pct DOUBLE PRECISION,
    encroachment_area_sqm DOUBLE PRECISION DEFAULT 0.0,
    status VARCHAR(32) NOT NULL DEFAULT 'open', -- open, reviewed, resolved
    suggested_action TEXT,
    geom geometry(Geometry, 0),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS alignment_logs (
    id SERIAL PRIMARY KEY,
    run_id INTEGER NOT NULL REFERENCES processing_runs(id) ON DELETE CASCADE,
    stage VARCHAR(64) NOT NULL,
    transform_matrix_json JSONB NOT NULL,
    pre_mean_displacement_m DOUBLE PRECISION,
    post_mean_displacement_m DOUBLE PRECISION,
    checkpoint_rmse_m DOUBLE PRECISION,
    residuals_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS edit_history (
    id SERIAL PRIMARY KEY,
    run_id INTEGER NOT NULL REFERENCES processing_runs(id) ON DELETE CASCADE,
    parcel_code VARCHAR(64) NOT NULL,
    editor_id INTEGER REFERENCES users(id) ON DELETE SET NULL,
    action VARCHAR(64) NOT NULL, -- vertex_edit, split, merge, mark_verified, mark_occluded, undo, redo
    previous_state boundary_state_enum,
    new_state boundary_state_enum,
    notes TEXT,
    original_geom geometry(Geometry, 0),
    updated_geom geometry(Geometry, 0),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS experiments (
    id SERIAL PRIMARY KEY,
    project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    name VARCHAR(255) NOT NULL,
    description TEXT,
    status VARCHAR(32) NOT NULL DEFAULT 'completed',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS experiment_results (
    id SERIAL PRIMARY KEY,
    experiment_id INTEGER NOT NULL REFERENCES experiments(id) ON DELETE CASCADE,
    method_key VARCHAR(64) NOT NULL,
    label VARCHAR(255) NOT NULL,
    execution_mode VARCHAR(64) NOT NULL,
    sam_used BOOLEAN NOT NULL DEFAULT FALSE,
    runtime_sec DOUBLE PRECISION NOT NULL,
    metrics_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS reports (
    id SERIAL PRIMARY KEY,
    run_id INTEGER NOT NULL REFERENCES processing_runs(id) ON DELETE CASCADE,
    report_type VARCHAR(32) NOT NULL, -- 'job_pdf', 'job_csv', 'parcel_pdf'
    parcel_code VARCHAR(64),
    file_path TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS export_files (
    id SERIAL PRIMARY KEY,
    run_id INTEGER NOT NULL REFERENCES processing_runs(id) ON DELETE CASCADE,
    export_format VARCHAR(32) NOT NULL, -- 'zip_bundle', 'geojson', 'gpkg', 'shapefile', 'kml', 'csv'
    file_path TEXT NOT NULL,
    manifest_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS training_datasets (
    id SERIAL PRIMARY KEY,
    slug VARCHAR(128) UNIQUE NOT NULL,
    name VARCHAR(255) NOT NULL,
    description TEXT,
    dataset_type VARCHAR(64) NOT NULL,
    total_samples INTEGER NOT NULL DEFAULT 0,
    train_count INTEGER NOT NULL DEFAULT 0,
    val_count INTEGER NOT NULL DEFAULT 0,
    total_annotations INTEGER NOT NULL DEFAULT 0,
    class_schema_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    summary_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS training_samples (
    id SERIAL PRIMARY KEY,
    dataset_id INTEGER NOT NULL REFERENCES training_datasets(id) ON DELETE CASCADE,
    sample_code VARCHAR(128) NOT NULL,
    source_group VARCHAR(64) NOT NULL,
    split VARCHAR(32) NOT NULL,
    filename VARCHAR(255) NOT NULL,
    mime_type VARCHAR(64) NOT NULL DEFAULT 'image/jpeg',
    width_px INTEGER NOT NULL,
    height_px INTEGER NOT NULL,
    annotation_format VARCHAR(32) NOT NULL,
    annotation_filename VARCHAR(255),
    annotation_raw TEXT,
    annotations_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    box_count INTEGER NOT NULL DEFAULT 0,
    label_summary_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    image_bytes BYTEA NOT NULL,
    mask_bytes BYTEA,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_training_samples_dataset_id ON training_samples (dataset_id);
CREATE INDEX IF NOT EXISTS idx_training_samples_sample_code ON training_samples (sample_code);
CREATE INDEX IF NOT EXISTS idx_training_samples_split ON training_samples (split);

CREATE INDEX IF NOT EXISTS idx_device_sessions_user_id ON device_sessions (user_id);
CREATE INDEX IF NOT EXISTS idx_device_sessions_device_id ON device_sessions (device_id);
CREATE INDEX IF NOT EXISTS idx_device_sessions_token_hash ON device_sessions (device_token_hash);
CREATE INDEX IF NOT EXISTS idx_login_history_user_id ON login_history (user_id);
CREATE INDEX IF NOT EXISTS idx_login_history_device_id ON login_history (device_id);

-- Spatial GIST Indexes
CREATE INDEX IF NOT EXISTS idx_parcel_blocks_geom ON parcel_blocks USING GIST (geom);
CREATE INDEX IF NOT EXISTS idx_parcels_old_geom ON parcels_old USING GIST (geom);
CREATE INDEX IF NOT EXISTS idx_parcels_extracted_geom ON parcels_extracted USING GIST (geom);
CREATE INDEX IF NOT EXISTS idx_parcels_adjusted_geom ON parcels_adjusted USING GIST (geom);
CREATE INDEX IF NOT EXISTS idx_parcels_final_geom ON parcels_final USING GIST (geom);
CREATE INDEX IF NOT EXISTS idx_boundaries_geom ON boundaries USING GIST (geom);
CREATE INDEX IF NOT EXISTS idx_land_features_geom ON land_features USING GIST (geom);
CREATE INDEX IF NOT EXISTS idx_mismatches_geom ON mismatches_errors USING GIST (geom);
CREATE INDEX IF NOT EXISTS idx_edit_history_updated_geom ON edit_history USING GIST (updated_geom);
