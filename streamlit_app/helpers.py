"""Shared DB session, async bridge, theme CSS, location state, and Matplotlib chart helpers."""

from __future__ import annotations

import asyncio
import concurrent.futures
import io
import logging
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import streamlit as st
from sqlalchemy.orm import Session

from backend.db.database import SessionLocal, init_db
from backend.db.models import Dataset, ProcessingRun, Project
from backend.services.auth_service import ensure_seed_user
from backend.settings import redact_secrets, settings
from core_pipeline.config import BoundaryState

logger = logging.getLogger(__name__)

DEFAULT_FALLBACK_LAT = 12.3051
DEFAULT_FALLBACK_LON = 76.6553
DEFAULT_FALLBACK_LABEL = "Mysuru Survey Area (Fallback)"

BOUNDARY_STATE_META: Dict[str, Dict[str, Any]] = {
    BoundaryState.EXISTING_CADASTRAL.value: {
        "label": "Existing Cadastral",
        "color": "#64748b",
        "dash": "6, 4",
        "weight": 2,
    },
    BoundaryState.AI_DETECTED.value: {
        "label": "AI Detected",
        "color": "#0d9488",
        "dash": None,
        "weight": 2,
    },
    BoundaryState.INFERRED_OCCLUDED.value: {
        "label": "Inferred Occluded",
        "color": "#f59e0b",
        "dash": "6, 6",
        "weight": 2.5,
    },
    BoundaryState.AUTO_ADJUSTED.value: {
        "label": "Auto-Adjusted (ICP+LSA)",
        "color": "#8b5cf6",
        "dash": "3, 3",
        "weight": 2,
    },
    BoundaryState.MANUALLY_VERIFIED.value: {
        "label": "Manually Verified (HITL)",
        "color": "#16a34a",
        "dash": None,
        "weight": 3,
    },
}


@st.cache_resource
def init_backend_once() -> bool:
    """Initialize writable directories, DB tables, and the seeded analyst account once."""
    settings.ensure_directories()
    init_db()
    db = SessionLocal()
    try:
        ensure_seed_user(db)
    finally:
        db.close()
    return True


@contextmanager
def get_db_session() -> Iterator[Session]:
    """Yield a managed SQLAlchemy session that always closes cleanly."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def run_async(coro_fn_or_coro: Any) -> Any:
    """Execute an async coroutine safely from Streamlit's sync execution thread."""
    if callable(coro_fn_or_coro):
        coro = coro_fn_or_coro()
    else:
        coro = coro_fn_or_coro

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result(timeout=45)


def safe_error(exc: Exception) -> str:
    """Redact any secret tokens or query params from exception messages before displaying."""
    detail = getattr(exc, "detail", None)
    return redact_secrets(detail if detail is not None else str(exc))


def inject_theme_css() -> None:
    """Apply clean Olive-Pine / Warm Beige / Amethyst enterprise styling to Streamlit."""
    st.markdown(
        """
        <style>
        .stApp {
            background-color: #fbf9f3;
            color: #1c2419;
        }
        [data-testid="stSidebar"] {
            background-color: #f3efe4;
            border-right: 1px solid #dfd9c8;
        }
        .cadastral-hero {
            background: linear-gradient(125deg, #2d3a1f 0%, #526430 62%, #6d4c9c 100%);
            color: #ffffff;
            padding: 1.15rem 1.4rem;
            border-radius: 12px;
            margin-bottom: 1rem;
            box-shadow: 0 4px 14px rgba(45, 58, 31, 0.12);
        }
        .cadastral-hero h2, .cadastral-hero p {
            color: #ffffff;
            margin: 0;
        }
        .cadastral-legal-banner {
            background-color: #fef3c7;
            border-left: 4px solid #d97706;
            color: #78350f;
            padding: 0.65rem 0.9rem;
            border-radius: 6px;
            font-size: 0.85rem;
            margin-bottom: 1rem;
        }
        .kpi-card {
            background: #ffffff;
            border: 1px solid #e4dfd1;
            border-radius: 10px;
            padding: 0.85rem 1rem;
            box-shadow: 0 1px 4px rgba(0,0,0,0.03);
        }
        .legend-pill {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            padding: 3px 10px;
            border-radius: 999px;
            border: 1px solid #dcd6c8;
            background: #ffffff;
            font-size: 0.80rem;
            margin-right: 6px;
            margin-bottom: 4px;
        }
        .legend-swatch {
            width: 11px;
            height: 11px;
            border-radius: 3px;
            display: inline-block;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_legal_banner() -> None:
    """Render the mandatory non-survey-grade scientific/legal notice."""
    st.markdown(
        """
        <div class="cadastral-legal-banner">
            <strong>Scientific &amp; Legal Guardrail:</strong> AI-detected, inferred-occluded, and
            auto-adjusted parcel boundaries are <strong>advisory analytical drafts only</strong> and are
            not legally binding or survey-grade property determinations.
        </div>
        """,
        unsafe_allow_html=True,
    )


def dataset_preview_bytes(ds: Dataset, kind: str = "original") -> Optional[bytes]:
    """Return PNG bytes for original, enhanced, edge_map, or shadow_map dataset previews."""
    file_p = Path(ds.file_path)
    prev_dir = file_p.parent / f"{file_p.stem}_previews"
    if kind in {"original", "enhanced", "edge_map", "shadow_map"}:
        cand = prev_dir / f"{kind}.png"
        if cand.is_file():
            return cand.read_bytes()
    if file_p.is_file():
        try:
            from backend.services.storage_service import render_raster_png_bytes

            return render_raster_png_bytes(file_p)
        except Exception:
            return None
    return None


def get_integrations_map(live: bool = False) -> Dict[str, Dict[str, Any]]:
    """Return server-side integration status items keyed by service key (secrets always masked)."""
    from backend.services.integrations_service import get_all_integrations_status

    payload = get_all_integrations_status(live=live)
    return {item["key"]: item for item in payload.get("integrations", []) if isinstance(item, dict) and "key" in item}


def init_location_state() -> Tuple[float, float, str]:
    """Resolve fast non-Berlin initial map coordinates, probing Geoapify IP location once."""
    if "explore_lat" not in st.session_state or "explore_lon" not in st.session_state:
        lat, lon, label = DEFAULT_FALLBACK_LAT, DEFAULT_FALLBACK_LON, DEFAULT_FALLBACK_LABEL
        try:
            from backend.services.integrations_service import geolocate_ip_geoapify

            res = run_async(geolocate_ip_geoapify(None))
            if res.get("lat") is not None and res.get("lon") is not None:
                lat = float(res["lat"])
                lon = float(res["lon"])
                label = str(res.get("label") or f"Detected Location ({lat:.4f}, {lon:.4f})")
        except Exception as exc:
            logger.debug("Geoapify IP geolocation unavailable, using fallback coords: %s", exc)
        st.session_state["explore_lat"] = lat
        st.session_state["explore_lon"] = lon
        st.session_state["explore_label"] = label
        st.session_state.setdefault("explore_surroundings", [])
    return (
        float(st.session_state["explore_lat"]),
        float(st.session_state["explore_lon"]),
        str(st.session_state.get("explore_label", DEFAULT_FALLBACK_LABEL)),
    )


def _figure_to_png_bytes(fig: Any) -> bytes:
    """Render a Matplotlib Figure cleanly via thread-safe Agg canvas without pyplot globals."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    fig.tight_layout()
    buf = io.BytesIO()
    FigureCanvasAgg(fig).print_png(buf)
    return buf.getvalue()


def render_ablation_chart_png(results: List[Dict[str, Any]]) -> bytes:
    """Render high-DPI Matplotlib grouped bar chart comparing ablation metrics."""
    import numpy as np
    from matplotlib.figure import Figure

    labels = [str(r.get("label", r.get("method_key", "Method"))) for r in results]
    ious = [float((r.get("metrics") or {}).get("mean_iou") or r.get("mean_iou") or 0.0) for r in results]
    f1s = [float((r.get("metrics") or {}).get("boundary_f1") or r.get("boundary_f1") or 0.0) for r in results]
    accs = [float((r.get("metrics") or {}).get("accuracy") or (r.get("metrics") or {}).get("parcel_f1") or 0.0) for r in results]

    fig = Figure(figsize=(9.5, max(4.2, 0.75 * len(labels) + 1.6)), dpi=220)
    ax = fig.add_subplot(111)
    y = np.arange(len(labels))
    h = 0.25
    ax.barh(y + h, ious, height=h, color="#0d9488", label="Mean IoU")
    ax.barh(y, f1s, height=h, color="#8b5cf6", label="Boundary F1")
    ax.barh(y - h, accs, height=h, color="#526430", label="Accuracy / Parcel F1")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0.0, 1.08)
    ax.set_xlabel("Score (0.0 – 1.0)")
    ax.set_title("Comparative Ablation & Segmentation Evaluation", fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", frameon=True)
    return _figure_to_png_bytes(fig)


def render_time_saved_chart_png(duration_sec: Optional[float], manual_baseline_sec: Optional[float]) -> bytes:
    """Render Manual Baseline (240s/parcel) vs Automated AI Pipeline runtime chart."""
    from matplotlib.figure import Figure

    auto_sec = float(duration_sec or 0.0)
    manual_sec = float(manual_baseline_sec or max(auto_sec * 4.0, 240.0))

    fig = Figure(figsize=(6.8, 3.2), dpi=200)
    ax = fig.add_subplot(111)
    bars = ax.barh(
        ["Manual Heads-Up\nDigitizing (240s/parcel)", "Automated AI/GIS\nPipeline"],
        [manual_sec, auto_sec],
        color=["#94a3b8", "#526430"],
        height=0.45,
    )
    for bar in bars:
        w = bar.get_width()
        ax.text(w + max(manual_sec, 1.0) * 0.02, bar.get_y() + bar.get_height() / 2, f"{w:.1f} s", va="center", fontsize=9)
    ax.set_xlim(0.0, max(manual_sec, auto_sec, 1.0) * 1.22)
    ax.set_xlabel("Duration (seconds)")
    ax.set_title("Time-Saved Benchmark vs Manual Digitizing", fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    return _figure_to_png_bytes(fig)


def render_feature_importance_chart_png(importances: Dict[str, float], top_n: int = 12) -> bytes:
    """Render top-N Random Forest feature importances as a clean bar chart PNG."""
    import numpy as np
    from matplotlib.figure import Figure

    items = sorted(importances.items(), key=lambda kv: kv[1], reverse=True)[:top_n]
    names = [k for k, _ in items]
    vals = [float(v) for _, v in items]

    fig = Figure(figsize=(7.2, max(3.6, 0.34 * len(names) + 1.2)), dpi=200)
    ax = fig.add_subplot(111)
    y = np.arange(len(names))
    ax.barh(y, vals, color="#6d4c9c", height=0.6)
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("Gini Importance Weight")
    ax.set_title("Random Forest Geometric & Spectral Feature Importance", fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    return _figure_to_png_bytes(fig)


def get_user_projects(db: Session, user_id: int, role: str) -> List[Project]:
    q = db.query(Project)
    if role != "admin":
        q = q.filter(Project.owner_id == user_id)
    return q.order_by(Project.updated_at.desc()).all()


def get_project_runs(db: Session, project_id: int) -> List[ProcessingRun]:
    return (
        db.query(ProcessingRun)
        .filter(ProcessingRun.project_id == project_id)
        .order_by(ProcessingRun.created_at.desc())
        .all()
    )
