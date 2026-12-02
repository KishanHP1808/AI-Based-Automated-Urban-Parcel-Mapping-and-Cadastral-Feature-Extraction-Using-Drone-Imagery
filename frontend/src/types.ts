export type BoundaryState =
  | "existing_cadastral"
  | "ai_detected"
  | "inferred_occluded"
  | "auto_adjusted"
  | "manually_verified";

export const BOUNDARY_STATE_META: Record<
  BoundaryState,
  { label: string; color: string; dashed?: boolean; description: string }
> = {
  existing_cadastral: {
    label: "Existing Cadastral",
    color: "#6b7280",
    description: "Legacy / recorded parcel boundaries prior to alignment",
  },
  ai_detected: {
    label: "AI Detected",
    color: "#8B45F7",
    description: "AI-extracted boundaries from visible UAV features",
  },
  inferred_occluded: {
    label: "Inferred Occluded (Uncertain)",
    color: "#dc2626",
    dashed: true,
    description: "Low-confidence heuristic extrapolation under canopy/shadow/overhang",
  },
  auto_adjusted: {
    label: "Auto-Adjusted (ICP + LSA)",
    color: "#f97316",
    description: "Spatially registered boundaries after ICP + Least Squares Adjustment",
  },
  manually_verified: {
    label: "Manually Verified (HITL)",
    color: "#84cc16",
    description: "Human-in-the-loop reviewed and approved parcel boundaries",
  },
};

export interface HardwareInfo {
  platform: string;
  cpu_count: number;
  ram_total_gb: number | null;
  torch_available: boolean;
  cuda_available: boolean;
  mps_available: boolean;
  device: string;
  gpu_name: string | null;
  gpu_vram_gb: number | null;
  sam_package_installed: boolean;
  sam_checkpoint_exists: boolean;
  recommended_execution_mode: string;
}

export interface ProjectDTO {
  id: number;
  owner_id: number;
  name: string;
  study_area: string;
  location: string;
  target_crs: string;
  description?: string | null;
  config_json: Record<string, unknown>;
  dataset_count: number;
  run_count: number;
  latest_run_id: number | null;
  latest_run_status: string | null;
  mapped_parcels: number;
  created_at: string;
  updated_at: string;
}

export interface DatasetDTO {
  id: number;
  project_id: number;
  name: string;
  dataset_kind: string;
  dataset_tag: string;
  file_path: string;
  file_format: string;
  crs: string | null;
  georeferenced: boolean;
  georeferencing_required: boolean;
  width_px: number | null;
  height_px: number | null;
  bands: number | null;
  resolution_m: number | null;
  feature_count: number | null;
  quality_metrics_json: Record<string, any>;
  metadata_json: Record<string, any>;
  created_at: string;
}

export interface RunDTO {
  id: number;
  project_id: number;
  orthophoto_dataset_id: number;
  legacy_dataset_id: number | null;
  dsm_dataset_id: number | null;
  ground_truth_dataset_id: number | null;
  status: "queued" | "running" | "completed" | "failed";
  progress_pct: number;
  current_stage: string | null;
  seed: number;
  execution_mode: string | null;
  sam_used: boolean;
  config_json: Record<string, any>;
  hardware_json: Record<string, any>;
  summary_json: Record<string, any>;
  error_message: string | null;
  started_at: string | null;
  completed_at: string | null;
  duration_sec: number | null;
  manual_baseline_sec: number | null;
  time_saved_sec: number | null;
  created_at: string;
  stages?: Array<{
    id: number;
    stage_name: string;
    status: string;
    progress_pct: number;
    log_text: string | null;
    error_trace: string | null;
    started_at: string | null;
    ended_at: string | null;
  }>;
}
