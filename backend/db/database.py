"""SQLAlchemy engine and session management with PostGIS and WAL SQLite support."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Generator

from sqlalchemy import create_engine, event, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from ..settings import settings

logger = logging.getLogger(__name__)


def is_postgres_url(url: str) -> bool:
    norm = (url or "").strip().lower()
    return norm.startswith("postgresql") or norm.startswith("postgres://")


def _configure_sqlite_pragmas(eng) -> None:
    @event.listens_for(eng, "connect")
    def _on_connect(dbapi_conn, _connection_record):
        cursor = dbapi_conn.cursor()
        cursor.execute("PRAGMA journal_mode=WAL;")
        cursor.execute("PRAGMA synchronous=NORMAL;")
        cursor.execute("PRAGMA busy_timeout=5000;")
        cursor.execute("PRAGMA foreign_keys=ON;")
        cursor.close()


def _create_engine():
    url = settings.effective_database_url
    if url.startswith("sqlite"):
        try:
            db_path = make_url(url).database
            if db_path and db_path != ":memory:":
                Path(db_path).expanduser().parent.mkdir(parents=True, exist_ok=True)
        except (OSError, ValueError) as exc:
            logger.debug("Skipping SQLite directory creation for %s: %s", url, exc)
        eng = create_engine(
            url,
            connect_args={"check_same_thread": False, "timeout": 15},
            future=True,
        )
        _configure_sqlite_pragmas(eng)
        return eng
    return create_engine(
        url,
        pool_pre_ping=True,
        pool_size=5,
        max_overflow=10,
        future=True,
    )


engine = _create_engine()
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine, future=True)
IS_POSTGRES = is_postgres_url(str(engine.url))


class Base(DeclarativeBase):
    pass


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db() -> None:
    """Create tables (and verify/enable PostGIS extension on PostgreSQL)."""
    if IS_POSTGRES:
        with engine.begin() as conn:
            has_postgis = conn.execute(
                text("SELECT 1 FROM pg_extension WHERE extname = 'postgis'")
            ).scalar()
            if not has_postgis:
                try:
                    conn.execute(text("CREATE EXTENSION IF NOT EXISTS postgis;"))
                except Exception as exc:
                    raise RuntimeError(
                        "PostgreSQL database is reachable, but the PostGIS extension could not be enabled "
                        f"({exc}). Use a PostGIS-enabled PostgreSQL database (Docker Compose, Neon, or Supabase "
                        "with PostGIS) or set USE_SQLITE_DEV_FALLBACK=true for single-node SQLite storage."
                    ) from exc
    from . import models  # noqa: F401

    Base.metadata.create_all(bind=engine)
