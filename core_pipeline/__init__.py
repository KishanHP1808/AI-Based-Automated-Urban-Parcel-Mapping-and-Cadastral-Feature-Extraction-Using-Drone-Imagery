"""Shared Python AI/GIS engine for Urban Parcel Mapping and Cadastral Feature Extraction.

Used identically by both the FastAPI backend and the Google Colab notebook.
"""

from ._compat import install_lazy_loader_stub_fallback

install_lazy_loader_stub_fallback()

from .config import (
    LEGAL_DISCLAIMER,
    BoundaryState,
    HardwareInfo,
    PipelineConfig,
    detect_hardware,
    seed_everything,
)

__all__ = [
    "BoundaryState",
    "HardwareInfo",
    "LEGAL_DISCLAIMER",
    "PipelineConfig",
    "detect_hardware",
    "seed_everything",
]
