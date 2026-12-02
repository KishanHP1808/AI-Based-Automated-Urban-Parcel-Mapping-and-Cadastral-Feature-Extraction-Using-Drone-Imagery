"""Optional external API integrations, configuration validation, and MapTiler tile proxy.

All external APIs (MapTiler, Hugging Face, Roboflow, Google Earth Engine) are strictly
optional. The core UAV AI/GIS pipeline operates 100% locally via Python libraries.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import re
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx
from fastapi import HTTPException
from sqlalchemy import text
from sqlalchemy.orm import Session

from core_pipeline.config import detect_hardware

from ..db.database import IS_POSTGRES, engine
from ..db.models import Dataset
from ..settings import is_placeholder_value, mask_secret, settings
from .firebase_service import validate_firebase_config
from .storage_service import ALLOWED_ALL_EXTS, inspect_uploaded_dataset

logger = logging.getLogger(__name__)

MAPTILER_STYLES: Dict[str, Dict[str, str]] = {
    "hybrid": {
        "label": "MT Hybrid",
        "description": "MapTiler Satellite Imagery + Street & Place Labels",
        "ext": "jpg",
        "media_type": "image/jpeg",
    },
    "satellite": {
        "label": "MT Satellite",
        "description": "MapTiler High-Resolution Satellite Imagery",
        "ext": "jpg",
        "media_type": "image/jpeg",
    },
    "streets-v2": {
        "label": "MT Streets",
        "description": "MapTiler Streets Urban Vector-Rendered Basemap",
        "ext": "png",
        "media_type": "image/png",
    },
}

_SHARED_ASYNC_CLIENT: Optional[httpx.AsyncClient] = None


def get_async_http_client() -> httpx.AsyncClient:
    """Return a shared async HTTP client for fast concurrent MapTiler tile proxying."""
    global _SHARED_ASYNC_CLIENT
    if _SHARED_ASYNC_CLIENT is None or _SHARED_ASYNC_CLIENT.is_closed:
        _SHARED_ASYNC_CLIENT = httpx.AsyncClient(
            timeout=httpx.Timeout(12.0, connect=5.0),
            follow_redirects=True,
        )
    return _SHARED_ASYNC_CLIENT


async def close_async_http_client() -> None:
    """Close shared async HTTP client on FastAPI shutdown."""
    global _SHARED_ASYNC_CLIENT
    if _SHARED_ASYNC_CLIENT is not None and not _SHARED_ASYNC_CLIENT.is_closed:
        await _SHARED_ASYNC_CLIENT.aclose()
        _SHARED_ASYNC_CLIENT = None


def _clean_secret(val: Optional[str]) -> str:
    return (val or "").strip()


def _has_valid_secret_format(val: Optional[str]) -> Tuple[bool, Optional[str]]:
    raw = _clean_secret(val)
    if not raw:
        return False, "not_set"
    if is_placeholder_value(raw):
        return False, "placeholder"
    if any(ch.isspace() for ch in raw) or len(raw) < 8:
        return False, "malformed"
    return True, None


def validate_database_config(live: bool = False) -> Dict[str, Any]:
    """Validate PostgreSQL + PostGIS credentials or SQLite development fallback."""
    if not IS_POSTGRES:
        msg = (
            "SQLite development fallback active (USE_SQLITE_DEV_FALLBACK=true). "
            "Set USE_SQLITE_DEV_FALLBACK=false and PostgreSQL+PostGIS credentials for production spatial DB."
        )
        valid = True
        if live:
            try:
                with engine.connect() as conn:
                    conn.execute(text("SELECT 1"))
            except Exception as exc:
                valid = False
                msg = f"SQLite database error: {exc}"
        return {
            "key": "database",
            "name": "PostgreSQL + PostGIS",
            "required": True,
            "configured": True,
            "valid": valid,
            "status": "sqlite_fallback" if valid else "error",
            "message": msg,
            "masked_key": None,
            "details": {
                "backend": "sqlite",
                "postgres_host": settings.POSTGRES_HOST,
                "postgres_port": settings.POSTGRES_PORT,
                "postgres_db": settings.POSTGRES_DB,
                "postgres_user": settings.POSTGRES_USER,
            },
        }

    missing_fields = [
        name
        for name, value in [
            ("POSTGRES_HOST", settings.POSTGRES_HOST),
            ("POSTGRES_USER", settings.POSTGRES_USER),
            ("POSTGRES_PASSWORD", settings.POSTGRES_PASSWORD),
            ("POSTGRES_DB", settings.POSTGRES_DB),
        ]
        if not _clean_secret(value)
    ]
    if missing_fields and not _clean_secret(settings.DATABASE_URL):
        return {
            "key": "database",
            "name": "PostgreSQL + PostGIS",
            "required": True,
            "configured": False,
            "valid": False,
            "status": "missing_credentials",
            "message": f"Missing PostgreSQL credentials: {', '.join(missing_fields)}.",
            "masked_key": None,
            "details": {"backend": "postgresql"},
        }

    status = "configured"
    valid: Optional[bool] = None
    msg = (
        f"PostgreSQL+PostGIS target {settings.POSTGRES_USER}@{settings.POSTGRES_HOST}:"
        f"{settings.POSTGRES_PORT}/{settings.POSTGRES_DB}."
    )
    postgis_version = None

    if live:
        try:
            with engine.connect() as conn:
                conn.execute(text("SELECT 1"))
                try:
                    postgis_version = conn.execute(text("SELECT PostGIS_Version()")).scalar()
                    valid = True
                    status = "active"
                    msg = f"Connected to PostgreSQL with PostGIS ({postgis_version})."
                except Exception as pg_exc:
                    valid = False
                    status = "postgis_missing"
                    msg = f"Connected to PostgreSQL, but PostGIS extension check failed: {pg_exc}"
        except Exception as exc:
            valid = False
            status = "connection_error"
            msg = (
                f"PostgreSQL connection failed ({exc}). Check POSTGRES_HOST/PORT/USER/PASSWORD/DB "
                "or enable USE_SQLITE_DEV_FALLBACK=true for local dev."
            )

    return {
        "key": "database",
        "name": "PostgreSQL + PostGIS",
        "required": True,
        "configured": True,
        "valid": valid,
        "status": status,
        "message": msg,
        "masked_key": None,
        "details": {
            "backend": "postgresql",
            "host": settings.POSTGRES_HOST,
            "port": settings.POSTGRES_PORT,
            "database": settings.POSTGRES_DB,
            "user": settings.POSTGRES_USER,
            "postgis_version": postgis_version,
        },
    }


def validate_maptiler_config(live: bool = False) -> Dict[str, Any]:
    """Validate MapTiler Cloud API key and optionally verify against TileJSON endpoint."""
    key = _clean_secret(settings.MAPTILER_API_KEY)
    ok_fmt, reason = _has_valid_secret_format(key)
    default_style = settings.MAPTILER_DEFAULT_STYLE if settings.MAPTILER_DEFAULT_STYLE in MAPTILER_STYLES else "hybrid"

    if not ok_fmt:
        msg_map = {
            "not_set": "MAPTILER_API_KEY is not set. Interactive map uses ESRI/OSM fallback or Local Coordinate Grid.",
            "placeholder": "MAPTILER_API_KEY contains an unedited placeholder value. Replace it in .env or leave blank to use fallback maps.",
            "malformed": "MAPTILER_API_KEY appears malformed (too short or contains whitespace).",
        }
        return {
            "key": "maptiler",
            "name": "MapTiler Cloud Basemaps",
            "required": False,
            "configured": False,
            "valid": False if reason in {"placeholder", "malformed"} else None,
            "status": f"invalid_{reason}" if reason in {"placeholder", "malformed"} else "optional_not_configured",
            "message": msg_map[reason or "not_set"],
            "masked_key": mask_secret(key) if reason == "malformed" else None,
            "details": {"default_style": default_style, "styles": list(MAPTILER_STYLES.keys())},
        }

    status = "configured"
    valid: Optional[bool] = None
    msg = "MapTiler API key configured server-side (never exposed in frontend code)."

    if live:
        url = f"https://api.maptiler.com/maps/{default_style}/tiles.json?key={key}"
        try:
            with httpx.Client(timeout=8.0) as client:
                resp = client.get(url)
            if resp.status_code == 200:
                valid = True
                status = "active"
                msg = f"MapTiler API key verified against '{default_style}' tiles.json."
            elif resp.status_code in {401, 403}:
                valid = False
                status = "invalid_key"
                msg = f"MapTiler API key rejected (HTTP {resp.status_code}). Verify MAPTILER_API_KEY in .env."
            else:
                valid = False
                status = "upstream_error"
                msg = f"MapTiler returned unexpected status HTTP {resp.status_code}."
        except Exception as exc:
            valid = False
            status = "unreachable"
            msg = f"Could not reach api.maptiler.com ({exc}); fallback/local map remains available."

    return {
        "key": "maptiler",
        "name": "MapTiler Cloud Basemaps",
        "required": False,
        "configured": True,
        "valid": valid,
        "status": status,
        "message": msg,
        "masked_key": mask_secret(key),
        "details": {"default_style": default_style, "styles": list(MAPTILER_STYLES.keys())},
    }


def validate_huggingface_config(live: bool = False) -> Dict[str, Any]:
    """Validate optional Hugging Face token for model weight downloads."""
    token = _clean_secret(settings.HF_TOKEN)
    ok_fmt, reason = _has_valid_secret_format(token)

    if not ok_fmt:
        if reason in {"placeholder", "malformed"}:
            return {
                "key": "huggingface",
                "name": "Hugging Face Model Hub",
                "required": False,
                "configured": False,
                "valid": False,
                "status": f"invalid_{reason}",
                "message": "HF_TOKEN appears invalid or still uses a placeholder. Leave blank for public weights or set a valid token.",
                "masked_key": mask_secret(token) if reason == "malformed" else None,
                "details": {"repo_id": settings.HF_SAM_REPO_ID, "filename": settings.HF_SAM_FILENAME},
            }
        return {
            "key": "huggingface",
            "name": "Hugging Face Model Hub",
            "required": False,
            "configured": False,
            "valid": None,
            "status": "optional_not_configured",
            "message": "Optional HF_TOKEN not set. Public SAM weights can still download unauthenticated; local classical fallback needs no token.",
            "masked_key": None,
            "details": {"repo_id": settings.HF_SAM_REPO_ID, "filename": settings.HF_SAM_FILENAME},
        }

    status = "configured"
    valid: Optional[bool] = None
    msg = "HF_TOKEN configured for authenticated Hugging Face weight downloads."
    account = None

    if live:
        try:
            with httpx.Client(timeout=8.0) as client:
                resp = client.get(
                    "https://huggingface.co/api/whoami-v2",
                    headers={"Authorization": f"Bearer {token}"},
                )
            if resp.status_code == 200:
                data = resp.json()
                account = data.get("name") or data.get("fullname")
                valid = True
                status = "active"
                msg = f"Hugging Face token verified (account: {account or 'authenticated'})."
            elif resp.status_code in {401, 403}:
                valid = False
                status = "invalid_key"
                msg = f"Hugging Face token rejected (HTTP {resp.status_code}). Check HF_TOKEN in .env."
            else:
                valid = False
                status = "upstream_error"
                msg = f"Hugging Face API returned HTTP {resp.status_code}."
        except Exception as exc:
            valid = False
            status = "unreachable"
            msg = f"Could not reach huggingface.co ({exc})."

    return {
        "key": "huggingface",
        "name": "Hugging Face Model Hub",
        "required": False,
        "configured": True,
        "valid": valid,
        "status": status,
        "message": msg,
        "masked_key": mask_secret(token),
        "details": {
            "repo_id": settings.HF_SAM_REPO_ID,
            "filename": settings.HF_SAM_FILENAME,
            "account": account,
            "hub_pkg_installed": importlib.util.find_spec("huggingface_hub") is not None,
        },
    }


def validate_roboflow_config(live: bool = False) -> Dict[str, Any]:
    """Validate optional Roboflow API key & dataset configuration."""
    key = _clean_secret(settings.ROBOFLOW_API_KEY)
    ok_fmt, reason = _has_valid_secret_format(key)

    if not ok_fmt:
        if reason in {"placeholder", "malformed"}:
            return {
                "key": "roboflow",
                "name": "Roboflow Dataset Integration",
                "required": False,
                "configured": False,
                "valid": False,
                "status": f"invalid_{reason}",
                "message": "ROBOFLOW_API_KEY looks invalid or uses a placeholder. Leave blank if using local UAV uploads only.",
                "masked_key": mask_secret(key) if reason == "malformed" else None,
                "details": {},
            }
        return {
            "key": "roboflow",
            "name": "Roboflow Dataset Integration",
            "required": False,
            "configured": False,
            "valid": None,
            "status": "optional_not_configured",
            "message": "Optional ROBOFLOW_API_KEY not set. Local GeoTIFF/Shapefile uploads and Random Forest training work independently.",
            "masked_key": None,
            "details": {
                "workspace": settings.ROBOFLOW_WORKSPACE or None,
                "project": settings.ROBOFLOW_PROJECT or None,
                "version": settings.ROBOFLOW_VERSION,
            },
        }

    status = "configured"
    valid: Optional[bool] = None
    msg = "ROBOFLOW_API_KEY configured for optional dataset imports."
    workspace_info = None

    if live:
        try:
            with httpx.Client(timeout=8.0) as client:
                resp = client.get("https://api.roboflow.com/", params={"api_key": key})
            if resp.status_code == 200:
                data = resp.json()
                workspace_info = data.get("workspace")
                valid = True
                status = "active"
                msg = f"Roboflow API key verified (workspace: {workspace_info or 'active'})."
            elif resp.status_code in {401, 403}:
                valid = False
                status = "invalid_key"
                msg = f"Roboflow API key rejected (HTTP {resp.status_code}). Check ROBOFLOW_API_KEY in .env."
            else:
                valid = False
                status = "upstream_error"
                msg = f"Roboflow API returned HTTP {resp.status_code}."
        except Exception as exc:
            valid = False
            status = "unreachable"
            msg = f"Could not reach api.roboflow.com ({exc})."

    return {
        "key": "roboflow",
        "name": "Roboflow Dataset Integration",
        "required": False,
        "configured": True,
        "valid": valid,
        "status": status,
        "message": msg,
        "masked_key": mask_secret(key),
        "details": {
            "workspace": workspace_info or settings.ROBOFLOW_WORKSPACE or None,
            "project": settings.ROBOFLOW_PROJECT or None,
            "version": settings.ROBOFLOW_VERSION,
            "sdk_installed": importlib.util.find_spec("roboflow") is not None,
        },
    }


def validate_gee_config(live: bool = False) -> Dict[str, Any]:
    """Validate optional Google Earth Engine configuration without requiring ee at runtime."""
    project_id = _clean_secret(settings.GEE_PROJECT_ID)
    service_acct = _clean_secret(settings.GEE_SERVICE_ACCOUNT)
    key_path = _clean_secret(settings.GEE_PRIVATE_KEY_PATH)
    any_set = bool(settings.GEE_ENABLED or project_id or service_acct or key_path)

    if not any_set:
        return {
            "key": "google_earth_engine",
            "name": "Google Earth Engine (Optional)",
            "required": False,
            "configured": False,
            "valid": None,
            "status": "disabled_optional",
            "message": "Google Earth Engine is optional and disabled. Local drone imagery processing runs without GEE.",
            "masked_key": None,
            "details": {"enabled": False, "ee_installed": importlib.util.find_spec("ee") is not None},
        }

    issues: List[str] = []
    if settings.GEE_ENABLED and not project_id:
        issues.append("GEE_PROJECT_ID is required when GEE_ENABLED=true")

    if key_path:
        p = Path(key_path)
        if not p.is_file():
            issues.append(f"GEE_PRIVATE_KEY_PATH not found at '{key_path}'")
        else:
            try:
                parsed = json.loads(p.read_text(encoding="utf-8"))
                if "client_email" not in parsed or "private_key" not in parsed:
                    issues.append("GEE service-account JSON must contain 'client_email' and 'private_key'")
                elif service_acct and parsed.get("client_email") != service_acct:
                    issues.append("GEE_SERVICE_ACCOUNT does not match 'client_email' in GEE_PRIVATE_KEY_PATH")
            except Exception as exc:
                issues.append(f"GEE_PRIVATE_KEY_PATH is not valid JSON ({exc})")

    ee_installed = importlib.util.find_spec("ee") is not None
    if live and settings.GEE_ENABLED and not ee_installed:
        issues.append("Optional 'earthengine-api' Python package is not installed")

    if issues:
        return {
            "key": "google_earth_engine",
            "name": "Google Earth Engine (Optional)",
            "required": False,
            "configured": True,
            "valid": False,
            "status": "misconfigured",
            "message": "; ".join(issues) + ".",
            "masked_key": None,
            "details": {"enabled": settings.GEE_ENABLED, "project_id": project_id or None, "ee_installed": ee_installed},
        }

    return {
        "key": "google_earth_engine",
        "name": "Google Earth Engine (Optional)",
        "required": False,
        "configured": True,
        "valid": True,
        "status": "active" if settings.GEE_ENABLED else "configured_disabled",
        "message": (
            f"Google Earth Engine configured for project '{project_id}'."
            if settings.GEE_ENABLED
            else "Google Earth Engine credentials present (GEE_ENABLED=false)."
        ),
        "masked_key": None,
        "details": {
            "enabled": settings.GEE_ENABLED,
            "project_id": project_id or None,
            "service_account": service_acct or None,
            "ee_installed": ee_installed,
        },
    }


def validate_local_pipeline_config() -> Dict[str, Any]:
    """Verify local Python libraries (OpenCV, PyTorch/SAM, GeoPandas, GDAL, ICP, LSA) are ready."""
    hw = detect_hardware(settings.SAM_CHECKPOINT_PATH)
    libs = hw.local_libraries or {}
    core_required = ["opencv", "geopandas", "rasterio", "gdal", "shapely", "scipy_icp", "numpy_lsa", "scikit_learn"]
    missing = [name for name in core_required if not libs.get(name, {}).get("installed")]

    if missing:
        status = "missing_core_libraries"
        valid = False
        msg = f"Missing required local AI/GIS Python libraries: {', '.join(missing)}."
    else:
        status = "ready"
        valid = True
        sam_note = (
            f"SAM ViT-B weights loaded ({hw.recommended_execution_mode})"
            if hw.sam_package_installed and hw.sam_checkpoint_exists
            else "Classical Felzenszwalb+Watershed fallback active (SAM optional)"
        )
        msg = (
            f"Local Python AI/GIS stack ready (OpenCV, GeoPandas, GDAL/Rasterio, SciPy ICP, NumPy LSA). {sam_note}."
        )

    return {
        "key": "local_pipeline",
        "name": "Local AI & GIS Pipeline",
        "required": True,
        "configured": True,
        "valid": valid,
        "status": status,
        "message": msg,
        "masked_key": None,
        "details": {
            "execution_mode": hw.recommended_execution_mode,
            "sam_package_installed": hw.sam_package_installed,
            "sam_checkpoint_exists": hw.sam_checkpoint_exists,
            "libraries": libs,
        },
    }


def get_all_integrations_status(live: bool = False) -> Dict[str, Any]:
    """Collect validation status for local engine, database, and all optional external APIs."""
    items = [
        validate_local_pipeline_config(),
        validate_database_config(live=live),
        validate_firebase_config(live=live),
        validate_maptiler_config(live=live),
        validate_huggingface_config(live=live),
        validate_roboflow_config(live=live),
        validate_gee_config(live=live),
    ]
    errors = [f"{it['name']}: {it['message']}" for it in items if it["valid"] is False]
    warnings: List[str] = []
    if is_placeholder_value(settings.SECRET_KEY):
        warnings.append("SECRET_KEY is using a placeholder/dev value; replace with a strong 32+ char key in production.")

    local_ready = bool(items[0]["valid"])
    return {
        "external_apis_optional": True,
        "local_pipeline_ready": local_ready,
        "live_checked": live,
        "integrations": items,
        "errors": errors,
        "warnings": warnings,
    }


def get_basemap_client_config() -> Dict[str, Any]:
    """Return safe basemap configuration for the Leaflet client (never returns API keys)."""
    mt = validate_maptiler_config(live=False)
    maptiler_available = bool(mt["configured"] and mt["valid"] is not False)
    default_style = mt["details"].get("default_style", "hybrid")
    return {
        "maptiler_available": maptiler_available,
        "default_style": default_style,
        "styles": [
            {"id": sid, "label": meta["label"], "description": meta["description"]}
            for sid, meta in MAPTILER_STYLES.items()
        ],
        "fallback_provider": "esri",
        "local_map_supported": True,
        "status": mt["status"],
        "message": None if maptiler_available else mt["message"],
    }


async def fetch_maptiler_tile(style: str, z: int, x: int, y: int) -> Tuple[bytes, str]:
    """Fetch a single raster tile from MapTiler Cloud using server-side MAPTILER_API_KEY."""
    if style not in MAPTILER_STYLES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported MapTiler style '{style}'. Allowed: {sorted(MAPTILER_STYLES.keys())}",
        )
    if z < 0 or z > 22 or x < 0 or y < 0:
        raise HTTPException(status_code=400, detail="Invalid tile coordinates.")

    mt = validate_maptiler_config(live=False)
    if not mt["configured"]:
        raise HTTPException(status_code=503, detail=mt["message"])

    meta = MAPTILER_STYLES[style]
    key = _clean_secret(settings.MAPTILER_API_KEY)
    url = f"https://api.maptiler.com/maps/{style}/{z}/{x}/{y}.{meta['ext']}?key={key}"

    client = get_async_http_client()
    try:
        resp = await client.get(url)
    except httpx.TimeoutException:
        raise HTTPException(status_code=504, detail="MapTiler tile request timed out; use fallback or local map.")
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=f"MapTiler network error ({exc}); use fallback or local map.")

    if resp.status_code in {401, 403}:
        raise HTTPException(
            status_code=502,
            detail=f"MapTiler rejected MAPTILER_API_KEY (HTTP {resp.status_code}). Check your key in .env.",
        )
    if resp.status_code == 204:
        return b"", meta["media_type"]
    if resp.status_code != 200:
        raise HTTPException(
            status_code=502,
            detail=f"MapTiler upstream returned HTTP {resp.status_code}.",
        )
    return resp.content, meta["media_type"]


def download_hf_model_weights(
    repo_id: Optional[str] = None,
    filename: Optional[str] = None,
    revision: str = "main",
) -> Dict[str, Any]:
    """Download model weights from Hugging Face Hub using optional HF_TOKEN authentication."""
    repo = (repo_id or settings.HF_SAM_REPO_ID).strip()
    fname = (filename or settings.HF_SAM_FILENAME).strip().lstrip("/")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo):
        raise HTTPException(status_code=400, detail="Invalid Hugging Face repo_id (expected 'owner/repo').")
    if not fname or ".." in Path(fname).parts:
        raise HTTPException(status_code=400, detail="Invalid filename for Hugging Face weight download.")

    token = _clean_secret(settings.HF_TOKEN)
    if token and is_placeholder_value(token):
        raise HTTPException(
            status_code=400,
            detail="HF_TOKEN is set to a placeholder value. Update or clear HF_TOKEN in .env.",
        )
    auth_token = token if token else None

    model_dir = Path(settings.MODEL_DIR).resolve()
    model_dir.mkdir(parents=True, exist_ok=True)
    dest_name = Path(fname).name
    dest_path = (model_dir / dest_name).resolve()
    if dest_path.parent != model_dir:
        raise HTTPException(status_code=400, detail="Invalid target path.")

    if importlib.util.find_spec("huggingface_hub") is not None:
        try:
            from huggingface_hub import hf_hub_download

            downloaded = hf_hub_download(
                repo_id=repo,
                filename=fname,
                revision=revision,
                token=auth_token,
                local_dir=str(model_dir),
            )
            p = Path(downloaded)
            return {
                "downloaded": True,
                "repo_id": repo,
                "filename": fname,
                "authenticated": bool(auth_token),
                "path": str(p),
                "size_bytes": p.stat().st_size,
            }
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Hugging Face download failed: {exc}")

    url = f"https://huggingface.co/{repo}/resolve/{revision}/{fname}"
    headers = {"Authorization": f"Bearer {auth_token}"} if auth_token else {}
    tmp_path = dest_path.with_suffix(dest_path.suffix + ".part")
    try:
        with httpx.Client(timeout=httpx.Timeout(120.0, connect=10.0), follow_redirects=True) as client:
            with client.stream("GET", url, headers=headers) as resp:
                if resp.status_code in {401, 403}:
                    raise HTTPException(
                        status_code=resp.status_code,
                        detail=(
                            f"Hugging Face denied access to '{repo}/{fname}' (HTTP {resp.status_code}). "
                            "Provide a valid HF_TOKEN in .env if this model requires authentication."
                        ),
                    )
                if resp.status_code != 200:
                    raise HTTPException(
                        status_code=502,
                        detail=f"Hugging Face returned HTTP {resp.status_code} for '{repo}/{fname}'.",
                    )
                with open(tmp_path, "wb") as out_f:
                    for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                        out_f.write(chunk)
        tmp_path.replace(dest_path)
    except HTTPException:
        tmp_path.unlink(missing_ok=True)
        raise
    except Exception as exc:
        tmp_path.unlink(missing_ok=True)
        raise HTTPException(status_code=502, detail=f"Hugging Face download failed: {exc}")

    return {
        "downloaded": True,
        "repo_id": repo,
        "filename": fname,
        "authenticated": bool(auth_token),
        "path": str(dest_path),
        "size_bytes": dest_path.stat().st_size,
    }


def _safe_extract_zip(zip_path: Path, dest_dir: Path) -> List[Path]:
    extracted: List[Path] = []
    dest_root = dest_dir.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            if member.is_dir():
                continue
            target = (dest_root / member.filename).resolve()
            if not str(target).startswith(str(dest_root) + "/") and not str(target).startswith(str(dest_root) + "\\"):
                raise HTTPException(status_code=400, detail="Unsafe path inside downloaded Roboflow archive.")
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member, "r") as src_f, open(target, "wb") as out_f:
                out_f.write(src_f.read())
            extracted.append(target)
    return extracted


def import_roboflow_dataset(
    project_id: int,
    target_crs: str,
    db: Session,
    workspace: Optional[str] = None,
    rf_project: Optional[str] = None,
    version: Optional[str] = None,
    export_format: str = "coco",
) -> Dict[str, Any]:
    """Optionally download & register a Roboflow dataset version into a project."""
    rf_status = validate_roboflow_config(live=False)
    if not rf_status["configured"]:
        raise HTTPException(
            status_code=400,
            detail="ROBOFLOW_API_KEY is missing or invalid in .env. Roboflow is optional; use local upload or configure ROBOFLOW_API_KEY.",
        )

    ws = (workspace or settings.ROBOFLOW_WORKSPACE).strip()
    proj = (rf_project or settings.ROBOFLOW_PROJECT).strip()
    ver = str(version or settings.ROBOFLOW_VERSION or "1").strip()
    if not ws or not proj:
        raise HTTPException(
            status_code=400,
            detail="Specify Roboflow workspace and project (or set ROBOFLOW_WORKSPACE and ROBOFLOW_PROJECT in .env).",
        )

    api_key = _clean_secret(settings.ROBOFLOW_API_KEY)
    meta_url = f"https://api.roboflow.com/{ws}/{proj}/{ver}/{export_format}"
    try:
        with httpx.Client(timeout=20.0, follow_redirects=True) as client:
            meta_resp = client.get(meta_url, params={"api_key": api_key})
            if meta_resp.status_code in {401, 403}:
                raise HTTPException(
                    status_code=meta_resp.status_code,
                    detail=f"Roboflow authentication failed (HTTP {meta_resp.status_code}). Check ROBOFLOW_API_KEY.",
                )
            if meta_resp.status_code != 200:
                raise HTTPException(
                    status_code=502,
                    detail=f"Roboflow dataset lookup failed (HTTP {meta_resp.status_code}) for {ws}/{proj}/{ver}.",
                )
            payload = meta_resp.json()
            export_link = (payload.get("export") or {}).get("link")
            if not export_link:
                raise HTTPException(status_code=502, detail="Roboflow response did not include an export download link.")

            dest_dir = Path(settings.UPLOAD_DIR) / f"project_{project_id}" / f"roboflow_{proj}_v{ver}"
            dest_dir.mkdir(parents=True, exist_ok=True)
            zip_path = dest_dir / f"{proj}_v{ver}_{export_format}.zip"
            with client.stream("GET", export_link) as dl_resp:
                if dl_resp.status_code != 200:
                    raise HTTPException(status_code=502, detail=f"Roboflow export download failed (HTTP {dl_resp.status_code}).")
                with open(zip_path, "wb") as out_f:
                    for chunk in dl_resp.iter_bytes(chunk_size=1024 * 512):
                        out_f.write(chunk)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Roboflow import error: {exc}")

    extracted = _safe_extract_zip(zip_path, dest_dir)
    registered_count = 0
    for file_p in extracted:
        if file_p.suffix.lower() not in ALLOWED_ALL_EXTS:
            continue
        if registered_count >= 12:
            break
        try:
            meta = inspect_uploaded_dataset(file_p, "training_tile", target_crs)
            ds = Dataset(
                project_id=project_id,
                name=f"RF-{proj}-v{ver}: {file_p.name}",
                dataset_kind="training_tile",
                dataset_tag="ROBOFLOW_IMPORT",
                file_path=str(file_p),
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
            registered_count += 1
        except Exception:
            continue
    db.commit()

    return {
        "imported": True,
        "workspace": ws,
        "project": proj,
        "version": ver,
        "export_format": export_format,
        "extracted_files": len(extracted),
        "registered_datasets": registered_count,
        "destination_dir": str(dest_dir),
    }
