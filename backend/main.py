"""FastAPI application entry point for Urban Cadastral AI."""

from __future__ import annotations

from contextlib import asynccontextmanager
import logging
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse
from sqlalchemy import text

from .api import auth, datasets, experiments_reports, integrations, jobs, map_edits, projects, training_db
from .db.database import IS_POSTGRES, SessionLocal, engine, init_db
from .services.auth_service import ensure_seed_user
from .services.integrations_service import close_async_http_client, get_all_integrations_status
from .services.pipeline_service import shutdown_pipeline_executor
from .settings import settings

logger = logging.getLogger(__name__)
logging.getLogger("pyogrio").setLevel(logging.WARNING)
logging.getLogger("fiona").setLevel(logging.WARNING)
# Prevent outbound HTTP URLs with provider query keys (?key=...) from appearing in runtime logs
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings.ensure_directories()
    init_db()
    db = SessionLocal()
    try:
        ensure_seed_user(db)
    finally:
        db.close()

    status_report = get_all_integrations_status(live=False)
    for warn in status_report.get("warnings", []):
        logger.warning("Configuration warning: %s", warn)
    for err in status_report.get("errors", []):
        logger.warning("Integration configuration issue: %s", err)

    # Warm-load custom trained drone models in live server mode for instant first inference
    if "PYTEST_CURRENT_TEST" not in os.environ:
        try:
            from core_pipeline.config import detect_hardware
            from core_pipeline.segmentation import _load_custom_detector
            from core_pipeline.classification import SegmentClassifier

            if Path(settings.DRONE_DETECTOR_PATH).is_file():
                hw = detect_hardware(settings.SAM_CHECKPOINT_PATH, settings.DRONE_DETECTOR_PATH)
                _load_custom_detector(settings.DRONE_DETECTOR_PATH, hw.device)
                logger.info("Preloaded custom drone detector on device=%s", hw.device)
            if Path(settings.RF_MODEL_PATH).is_file():
                SegmentClassifier(model_path=settings.RF_MODEL_PATH)
                logger.info("Preloaded custom Random Forest artifact %s", settings.RF_MODEL_PATH)
        except Exception as exc:
            logger.warning("Skipping custom model warmup: %s", exc)

    yield
    await close_async_http_client()
    shutdown_pipeline_executor()


app = FastAPI(
    title=settings.APP_NAME,
    version="1.0.0",
    description=(
        "AI-Based Automated Urban Parcel Mapping & Cadastral Feature Extraction API. "
        "Enforces 5 distinct boundary states and non-legal advisory guardrails."
    ),
    lifespan=lifespan,
)

# Compress large GeoJSON / API payloads cleanly
app.add_middleware(GZipMiddleware, minimum_size=1000)

_cors_origins = settings.cors_origin_list
_allow_wildcard_only = _cors_origins == ["*"]
_cors_regex = (settings.CORS_ORIGIN_REGEX or "").strip() or None
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_origin_regex=_cors_regex,
    allow_credentials=not _allow_wildcard_only,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth.router)
app.include_router(projects.router)
app.include_router(datasets.router)
app.include_router(jobs.router)
app.include_router(map_edits.router)
app.include_router(experiments_reports.router)
app.include_router(integrations.router)
app.include_router(training_db.router)


@app.get("/health")
@app.get("/api/health")
def health():
    return {"status": "ok", "app": settings.APP_NAME, "env": settings.APP_ENV}


@app.get("/health/ready")
@app.get("/api/health/ready")
def health_ready():
    with engine.connect() as conn:
        conn.execute(text("SELECT 1"))

    upload_writable = False
    try:
        settings.ensure_directories()
        probe = Path(settings.UPLOAD_DIR) / ".health_probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        upload_writable = True
    except Exception:
        upload_writable = False

    return {
        "status": "ready" if upload_writable else "degraded",
        "app": settings.APP_NAME,
        "env": settings.APP_ENV,
        "database_ok": True,
        "database_backend": "postgres_postgis" if IS_POSTGRES else "sqlite_fallback",
        "upload_dir_writable": upload_writable,
        "serverless_ephemeral": bool(settings.is_vercel and not IS_POSTGRES),
    }


def _mount_frontend_dist(application: FastAPI) -> None:
    """Serve built Vite SPA assets when bundled for single-container deployment."""
    if os.getenv("VERCEL") == "1" or os.getenv("VERCEL_ENV"):
        return
    if not settings.SERVE_FRONTEND_DIST:
        return
    configured = Path(settings.FRONTEND_DIST_DIR)
    if not (configured / "index.html").is_file() and settings.FRONTEND_DIST_DIR == "./frontend/dist":
        fallback = Path(__file__).resolve().parent.parent / "frontend" / "dist"
        if (fallback / "index.html").is_file():
            configured = fallback
    dist_dir = configured.resolve()
    index_file = dist_dir / "index.html"
    if not index_file.is_file():
        return

    @application.get("/{full_path:path}", include_in_schema=False)
    def serve_spa(full_path: str = ""):
        clean = (full_path or "").lstrip("/")
        if clean == "api" or clean.startswith("api/"):
            raise HTTPException(status_code=404, detail="API endpoint not found.")

        if clean:
            try:
                candidate = (dist_dir / clean).resolve()
            except OSError:
                raise HTTPException(status_code=404, detail="Invalid path.")
            if candidate.is_relative_to(dist_dir) and candidate.is_file():
                if clean.startswith("assets/"):
                    cache_hdr = "public, max-age=31536000, immutable"
                elif clean in {"sw.js", "manifest.json", "index.html"}:
                    cache_hdr = "no-cache"
                else:
                    cache_hdr = "public, max-age=3600"
                return FileResponse(str(candidate), headers={"Cache-Control": cache_hdr})

        return FileResponse(str(index_file), headers={"Cache-Control": "no-cache"})


_mount_frontend_dist(app)
