"""FastAPI application entry point for Urban Cadastral AI."""

from __future__ import annotations

from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .api import auth, datasets, experiments_reports, integrations, jobs, map_edits, projects
from .db.database import SessionLocal, init_db
from .services.auth_service import ensure_seed_user
from .services.integrations_service import close_async_http_client, get_all_integrations_status
from .settings import settings

logger = logging.getLogger(__name__)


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

    yield
    await close_async_http_client()


app = FastAPI(
    title=settings.APP_NAME,
    version="1.0.0",
    description=(
        "AI-Based Automated Urban Parcel Mapping & Cadastral Feature Extraction API. "
        "Enforces 5 distinct boundary states and non-legal advisory guardrails."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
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


@app.get("/health")
def health():
    return {"status": "ok", "app": settings.APP_NAME, "env": settings.APP_ENV}
