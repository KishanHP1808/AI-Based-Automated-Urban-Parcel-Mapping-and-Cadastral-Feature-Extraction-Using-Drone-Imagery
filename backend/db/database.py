"""SQLAlchemy engine and session management with PostGIS support."""

from __future__ import annotations

from typing import Generator

from sqlalchemy import create_engine, text
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from ..settings import settings


def is_postgres_url(url: str) -> bool:
    return url.startswith("postgresql")


def _create_engine():
    url = settings.effective_database_url
    if url.startswith("sqlite"):
        return create_engine(url, connect_args={"check_same_thread": False}, future=True)
    return create_engine(url, pool_pre_ping=True, future=True)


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
    """Create tables (and enable PostGIS extension on PostgreSQL)."""
    if IS_POSTGRES:
        with engine.begin() as conn:
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS postgis;"))
    from . import models  # noqa: F401

    Base.metadata.create_all(bind=engine)
