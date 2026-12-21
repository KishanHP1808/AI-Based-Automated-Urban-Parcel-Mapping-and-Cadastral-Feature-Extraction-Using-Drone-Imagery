"""Environment-driven application settings for FastAPI backend."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, List, Optional
from urllib.parse import quote_plus

from pydantic_settings import BaseSettings, SettingsConfigDict

_PLACEHOLDER_PREFIXES = (
    "your-",
    "change-me",
    "dev-only-replace",
    "replace-with",
    "<",
)


def normalize_database_url(url: str) -> str:
    """Normalize PaaS postgres:// or bare postgresql:// URLs to SQLAlchemy psycopg3 dialect."""
    cleaned = (url or "").strip()
    if cleaned.startswith("postgres://"):
        return "postgresql+psycopg://" + cleaned[len("postgres://") :]
    if cleaned.startswith("postgresql://"):
        return "postgresql+psycopg://" + cleaned[len("postgresql://") :]
    return cleaned


def is_placeholder_value(value: Optional[str]) -> bool:
    """Return True if a secret/config string is empty or an unedited template placeholder."""
    cleaned = (value or "").strip().lower()
    if not cleaned:
        return True
    return any(cleaned.startswith(prefix) for prefix in _PLACEHOLDER_PREFIXES)


def mask_secret(value: Optional[str]) -> Optional[str]:
    """Return an opaque masked indicator without exposing any characters of the credential."""
    cleaned = (value or "").strip()
    if not cleaned:
        return None
    return "••••••••••••"


def redact_secrets(text: Any) -> str:
    """Scrub secret tokens and URL query credentials from exception messages/logs."""
    out = "" if text is None else str(text)
    out = re.sub(r"([?&](?:key|apiKey|api_key|token)=)[^&\s'\"]+", r"\1[REDACTED]", out)
    out = re.sub(r"AIza[0-9A-Za-z\-_]{10,}", "[REDACTED]", out)
    out = re.sub(r"nvapi-[0-9A-Za-z\-_]{10,}", "[REDACTED]", out)
    out = re.sub(
        r"-----BEGIN (?:RSA )?PRIVATE KEY-----[\s\S]+?-----END (?:RSA )?PRIVATE KEY-----",
        "[REDACTED_PRIVATE_KEY]",
        out,
    )
    return out


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    APP_NAME: str = "Urban Cadastral AI"
    APP_ENV: str = "development"
    DEBUG: bool = True
    PORT: int = 8000
    SECRET_KEY: str = "dev-only-replace-with-env-secret-key-min-32-chars"
    JWT_ALGORITHM: str = "HS256"
    JWT_EXPIRE_MINUTES: int = 720
    PIPELINE_MAX_WORKERS: int = 1
    SERVE_FRONTEND_DIST: bool = True
    FRONTEND_DIST_DIR: str = "./frontend/dist"

    # PostgreSQL + PostGIS credentials (primary spatial database)
    POSTGRES_HOST: str = "localhost"
    POSTGRES_PORT: int = 5432
    POSTGRES_USER: str = "cadastral"
    POSTGRES_PASSWORD: str = "cadastral"
    POSTGRES_DB: str = "cadastral_db"
    DATABASE_URL: Optional[str] = None
    USE_SQLITE_DEV_FALLBACK: bool = False

    # Local storage & CRS
    DATA_DIR: str = "./data"
    UPLOAD_DIR: str = "./data/uploads"
    OUTPUT_DIR: str = "./data/outputs"
    MODEL_DIR: str = "./data/models"
    MAX_UPLOAD_MB: int = 500
    DEFAULT_TARGET_CRS: str = "EPSG:32643"

    # Local AI / SAM & trained custom model settings
    SAM_MODEL_TYPE: str = "vit_b"
    SAM_CHECKPOINT_PATH: str = "./data/models/sam_vit_b_01ec64.pth"
    DRONE_DETECTOR_PATH: str = "./data/models/drone_building_detector.pth"
    RF_MODEL_PATH: str = "./data/models/rf_drone_custom_v1.joblib"
    USE_FP16: bool = True
    RANDOM_SEED: int = 42

    # MapTiler interactive basemap API (server-side proxy only; never exposed in frontend)
    MAPTILER_API_KEY: str = ""
    MAPTILER_DEFAULT_STYLE: str = "hybrid"

    # Optional Hugging Face Hub authentication for model weights
    HF_TOKEN: str = ""
    HF_SAM_REPO_ID: str = "ybelkada/segment-anything"
    HF_SAM_FILENAME: str = "checkpoints/sam_vit_b_01ec64.pth"

    # Optional Roboflow integration for dataset access & training
    ROBOFLOW_API_KEY: str = ""
    ROBOFLOW_WORKSPACE: str = ""
    ROBOFLOW_PROJECT: str = ""
    ROBOFLOW_VERSION: str = "1"

    # Optional NVIDIA NIM AI integration (server-side only advisory cadastral assistant)
    NVIDIA_API_KEY: str = ""
    NVIDIA_MODEL: str = "nvidia/nemotron-3.5-bolt-e4b"
    NVIDIA_BASE_URL: str = "https://integrate.api.nvidia.com/v1"

    # Optional Google Maps / Places API (New), Maps JS SDK, & Geoapify Location APIs
    GOOGLE_MAPS_API_KEY: str = ""
    GOOGLE_MAPS_JS_API_KEY: str = ""
    GEOAPIFY_API_KEY: str = ""

    # Optional Google Earth Engine integration
    GEE_ENABLED: bool = False
    GEE_PROJECT_ID: str = ""
    GEE_SERVICE_ACCOUNT: str = ""
    GEE_PRIVATE_KEY_PATH: str = ""

    # Firebase Auth & Cloud Firestore for login and device/account history
    FIREBASE_ENABLED: bool = False
    FIREBASE_PROJECT_ID: str = ""
    FIREBASE_WEB_API_KEY: str = ""
    FIREBASE_SERVICE_ACCOUNT_PATH: str = ""
    FIREBASE_SERVICE_ACCOUNT_JSON: str = ""
    FIREBASE_DATABASE_ID: str = "(default)"
    DEVICE_SESSION_EXPIRE_DAYS: int = 30

    CORS_ORIGINS: str = "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000"
    CORS_ORIGIN_REGEX: str = ""

    @property
    def is_vercel(self) -> bool:
        return os.getenv("VERCEL") == "1" or bool(os.getenv("VERCEL_ENV"))

    def model_post_init(self, __context: Any) -> None:
        if self.is_vercel:
            # Vercel Serverless /var/task bundle is read-only; default runtime storage under /tmp
            if self.DATA_DIR == "./data":
                self.DATA_DIR = "/tmp/cadastral_data"
            if self.UPLOAD_DIR == "./data/uploads":
                self.UPLOAD_DIR = "/tmp/cadastral_data/uploads"
            if self.OUTPUT_DIR == "./data/outputs":
                self.OUTPUT_DIR = "/tmp/cadastral_data/outputs"
            if self.MODEL_DIR == "./data/models":
                self.MODEL_DIR = "/tmp/cadastral_data/models"
            if self.SAM_CHECKPOINT_PATH == "./data/models/sam_vit_b_01ec64.pth":
                self.SAM_CHECKPOINT_PATH = "/tmp/cadastral_data/models/sam_vit_b_01ec64.pth"
            if self.DRONE_DETECTOR_PATH == "./data/models/drone_building_detector.pth":
                self.DRONE_DETECTOR_PATH = "/tmp/cadastral_data/models/drone_building_detector.pth"
            if self.RF_MODEL_PATH == "./data/models/rf_drone_custom_v1.joblib":
                self.RF_MODEL_PATH = "/tmp/cadastral_data/models/rf_drone_custom_v1.joblib"
            # Vercel Services serves the Vite frontend via its own `frontend` service
            self.SERVE_FRONTEND_DIST = False

    @property
    def postgres_dsn(self) -> str:
        """Assemble PostgreSQL+psycopg DSN from POSTGRES_* credentials."""
        user = quote_plus(self.POSTGRES_USER)
        password = quote_plus(self.POSTGRES_PASSWORD)
        return (
            f"postgresql+psycopg://{user}:{password}@"
            f"{self.POSTGRES_HOST}:{self.POSTGRES_PORT}/{self.POSTGRES_DB}"
        )

    @property
    def effective_database_url(self) -> str:
        """Resolve database URL from explicit DATABASE_URL, SQLite fallback, or POSTGRES_* credentials."""
        explicit = normalize_database_url(self.DATABASE_URL or "")
        if self.USE_SQLITE_DEV_FALLBACK:
            if explicit.startswith("sqlite"):
                return explicit
            return "sqlite:///./data/dev.db"
        if explicit:
            return explicit
        if self.is_vercel and self.POSTGRES_HOST == "localhost":
            return "sqlite:////tmp/cadastral_data/dev.db"
        return self.postgres_dsn

    @property
    def cors_origin_list(self) -> List[str]:
        origins = [o.strip() for o in self.CORS_ORIGINS.split(",") if o.strip()]
        if "*" in origins:
            return ["*"]
        for env_key in ("VERCEL_URL", "VERCEL_BRANCH_URL", "VERCEL_PROJECT_PRODUCTION_URL"):
            host = (os.getenv(env_key) or "").strip()
            if host:
                url = host if host.startswith(("http://", "https://")) else f"https://{host}"
                if url not in origins:
                    origins.append(url)
        return origins

    def ensure_directories(self) -> None:
        for p in [self.DATA_DIR, self.UPLOAD_DIR, self.OUTPUT_DIR, self.MODEL_DIR]:
            Path(p).mkdir(parents=True, exist_ok=True)


settings = Settings()
