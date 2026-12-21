"""Configuration, deterministic seeding, hardware inspection, and canonical constants."""

from __future__ import annotations

import logging
import os
import platform
import random
from enum import Enum
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Literal, Optional

import numpy as np
import yaml
from pydantic import BaseModel, Field


class BoundaryState(str, Enum):
    """Five strictly enforced cadastral boundary states across DB, API, UI, and exports."""

    EXISTING_CADASTRAL = "existing_cadastral"
    AI_DETECTED = "ai_detected"
    INFERRED_OCCLUDED = "inferred_occluded"
    AUTO_ADJUSTED = "auto_adjusted"
    MANUALLY_VERIFIED = "manually_verified"


LEGAL_DISCLAIMER = (
    "SCIENTIFIC & LEGAL NOTICE: AI-detected, inferred-occluded, and auto-adjusted "
    "parcel boundaries are advisory analytical drafts generated from UAV imagery and "
    "computer vision models. They are NOT legally surveyed, survey-grade, or legally "
    "binding property boundaries. Official boundary determination requires licensed "
    "cadastral surveying and statutory verification."
)


class HardwareInfo(BaseModel):
    """Detected compute capabilities for transparent execution reporting."""

    platform: str
    cpu_count: int
    ram_total_gb: Optional[float] = None
    torch_available: bool = False
    cuda_available: bool = False
    mps_available: bool = False
    device: str = "cpu"
    gpu_name: Optional[str] = None
    gpu_vram_gb: Optional[float] = None
    sam_package_installed: bool = False
    sam_checkpoint_exists: bool = False
    detector_checkpoint_exists: bool = False
    recommended_execution_mode: str = "classical_watershed_fallback"
    local_libraries: Dict[str, Any] = Field(default_factory=dict)


class PipelineConfig(BaseModel):
    """Unified pipeline configuration shared between Web Backend and Google Colab."""

    # Reproducibility & Execution
    seed: int = 42
    target_crs: str = "EPSG:32643"  # Default regional example: UTM 43N (Karnataka)
    sam_model_type: Literal["vit_b", "sam2_tiny", "classical_fallback"] = "vit_b"
    sam_checkpoint_path: Optional[str] = "./data/models/sam_vit_b_01ec64.pth"
    detector_checkpoint_path: Optional[str] = None
    detector_score_thresh: float = 0.45
    detector_nms_iou: float = 0.45
    use_fp16: bool = True
    allow_classical_fallback: bool = True

    # Module 1: Preprocessing & Tiling
    tile_size: int = Field(default=1024, ge=256, le=2048)
    tile_overlap: int = Field(default=128, ge=0, le=512)
    apply_clahe: bool = True
    apply_denoise: bool = True
    apply_edge_enhance: bool = True
    clahe_clip_limit: float = 2.0

    # Module 2: Segmentation, Classification & Vectorization
    sam_points_per_side: int = 24
    sam_pred_iou_thresh: float = 0.84
    sam_stability_score_thresh: float = 0.88
    min_mask_area_px: int = 120
    nms_iou_threshold: float = 0.65
    rf_model_path: Optional[str] = None
    rf_n_estimators: int = 150
    simplify_tolerance_m: float = 0.35
    ortho_tolerance_deg: float = 12.0
    snap_tolerance_m: float = 0.40
    min_parcel_area_sqm: float = 15.0
    block_distance_threshold_m: float = 8.0

    # Module 3: Occlusion Detection & Confidence
    exg_threshold: float = 0.12
    vari_threshold: float = 0.05
    shadow_v_threshold: int = 65
    ndsm_overhang_threshold_m: float = 2.5
    max_bridge_gap_m: float = 15.0
    bridge_collinear_angle_deg: float = 18.0
    low_confidence_threshold: float = 0.55

    # Module 4: Alignment (Coarse -> ICP -> Hierarchical LSA)
    alignment_method: Literal["coarse_icp_lsa", "icp_only", "coarse_only"] = "coarse_icp_lsa"
    icp_max_iterations: int = 50
    icp_tolerance: float = 1e-5
    icp_max_correspondence_m: float = 12.0
    lsa_outlier_sigma: float = 2.5
    use_icp: bool = True
    use_lsa: bool = True
    use_occlusion_recovery: bool = True

    # Module 5: Error Detection & Quality
    shift_threshold_m: float = 0.60
    area_change_threshold_pct: float = 8.0
    matched_iou_threshold: float = 0.72
    encroachment_min_area_sqm: float = 0.5

    # Module 6: Time-Saved Benchmark
    # Documented baseline: ~240 seconds (4 min) manual heads-up digitizing + attribute entry per urban parcel
    manual_seconds_per_parcel_baseline: float = 240.0

    @classmethod
    def from_yaml(cls, path: str | Path) -> "PipelineConfig":
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        return cls(**data)

    def to_yaml(self, path: str | Path) -> None:
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(self.model_dump(), f, sort_keys=False)


def seed_everything(seed: int = 42) -> None:
    """Fix RNG seeds across Python, NumPy, and PyTorch (when installed) for reproducibility."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError as exc:
        logging.getLogger(__name__).debug("PyTorch unavailable during deterministic seeding: %s", exc)


def _read_total_ram_gb() -> Optional[float]:
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    return round(kb / (1024 * 1024), 2)
    except OSError:
        return None
    return None


@lru_cache(maxsize=1)
def detect_local_libraries() -> Dict[str, Any]:
    """Inspect locally installed AI and GIS Python libraries (no external APIs required)."""
    libs: Dict[str, Any] = {}
    specs = [
        ("opencv", "cv2", "__version__"),
        ("pytorch", "torch", "__version__"),
        ("segment_anything", "segment_anything", "__version__"),
        ("geopandas", "geopandas", "__version__"),
        ("rasterio", "rasterio", "__version__"),
        ("shapely", "shapely", "__version__"),
        ("scipy_icp", "scipy", "__version__"),
        ("numpy_lsa", "numpy", "__version__"),
        ("scikit_learn", "sklearn", "__version__"),
    ]
    for label, mod_name, ver_attr in specs:
        try:
            mod = __import__(mod_name)
            libs[label] = {
                "installed": True,
                "version": str(getattr(mod, ver_attr, "installed")),
            }
            if mod_name == "rasterio":
                libs["gdal"] = {
                    "installed": True,
                    "version": str(getattr(mod, "__gdal_version__", "via rasterio")),
                }
        except ImportError:
            libs[label] = {"installed": False, "version": None}
            if mod_name == "rasterio":
                libs["gdal"] = {"installed": False, "version": None}

    # Check direct osgeo.gdal bindings if installed separately
    if not libs.get("gdal", {}).get("installed"):
        try:
            from osgeo import gdal  # type: ignore

            libs["gdal"] = {"installed": True, "version": str(gdal.__version__)}
        except ImportError as exc:
            logging.getLogger(__name__).debug("Direct osgeo.gdal bindings unavailable: %s", exc)
    return libs


@lru_cache(maxsize=1)
def _probe_compute_backend() -> Dict[str, Any]:
    """Probe CPU, RAM, PyTorch, CUDA/MPS, and Segment Anything availability once per process."""
    cpu_count = os.cpu_count() or 1
    ram_gb = _read_total_ram_gb()

    torch_available = False
    cuda_available = False
    mps_available = False
    device = "cpu"
    gpu_name = None
    gpu_vram_gb = None

    try:
        import torch

        torch_available = True
        cuda_available = bool(torch.cuda.is_available())
        mps_available = bool(
            hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        )
        if cuda_available:
            device = "cuda"
            gpu_name = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            gpu_vram_gb = round(props.total_memory / (1024**3), 2)
        elif mps_available:
            device = "mps"
            gpu_name = "Apple Silicon MPS"
    except ImportError as exc:
        logging.getLogger(__name__).debug("PyTorch unavailable while probing compute backend: %s", exc)

    try:
        import segment_anything  # noqa: F401

        sam_pkg = True
    except ImportError:
        sam_pkg = False

    return {
        "platform": f"{platform.system()} {platform.release()}",
        "cpu_count": cpu_count,
        "ram_total_gb": ram_gb,
        "torch_available": torch_available,
        "cuda_available": cuda_available,
        "mps_available": mps_available,
        "device": device,
        "gpu_name": gpu_name,
        "gpu_vram_gb": gpu_vram_gb,
        "sam_package_installed": sam_pkg,
        "local_libraries": detect_local_libraries(),
    }


def detect_hardware(
    sam_checkpoint_path: Optional[str] = None,
    detector_checkpoint_path: Optional[str] = None,
) -> HardwareInfo:
    """Inspect real CPU/GPU/RAM/SAM/detector availability without fabricating capabilities."""
    static = _probe_compute_backend()
    sam_pkg = bool(static["sam_package_installed"])
    cuda_available = bool(static["cuda_available"])
    mps_available = bool(static["mps_available"])
    ckpt_exists = bool(sam_checkpoint_path and Path(sam_checkpoint_path).is_file())
    det_exists = bool(detector_checkpoint_path and Path(detector_checkpoint_path).is_file())

    if sam_pkg and ckpt_exists:
        if cuda_available:
            mode = "sam_vit_b_cuda_fp16"
        elif mps_available:
            mode = "sam_vit_b_mps"
        else:
            mode = "sam_vit_b_cpu"
    elif det_exists:
        if cuda_available:
            mode = "custom_detector_cuda"
        elif mps_available:
            mode = "custom_detector_mps"
        else:
            mode = "custom_detector_cpu"
    else:
        mode = "classical_watershed_fallback"

    return HardwareInfo(
        **static,
        sam_checkpoint_exists=ckpt_exists,
        detector_checkpoint_exists=det_exists,
        recommended_execution_mode=mode,
    )


def to_serializable(obj: Any) -> Any:
    """Convert NumPy / Path types into JSON-safe Python primitives."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {k: to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [to_serializable(v) for v in obj]
    return obj


def reproject_geometry(geom: Any, transformer: Any) -> Any:
    """Reproject a Shapely geometry via Shapely 2.x vectorized coordinate transform."""
    if geom is None or geom.is_empty:
        return geom
    import shapely

    return shapely.transform(
        geom,
        lambda coords: np.column_stack(transformer.transform(coords[:, 0], coords[:, 1])) if len(coords) else coords,
    )


def sanitize_gtiff_profile(profile: Dict[str, Any]) -> Dict[str, Any]:
    """Drop conflicting driver keys (e.g. JPEG YCbCr photometric or untiled block sizes) for deflate GTiff."""
    clean = dict(profile)
    if not clean.get("tiled"):
        clean.pop("blockxsize", None)
        clean.pop("blockysize", None)
    if str(clean.get("photometric", "")).lower() in {"ycbcr", "palette"}:
        clean.pop("photometric", None)
    clean.pop("interleave", None)
    return clean
