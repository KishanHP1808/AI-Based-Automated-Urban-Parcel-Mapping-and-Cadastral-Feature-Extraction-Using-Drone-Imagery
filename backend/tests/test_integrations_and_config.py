"""Tests for environment config, PostGIS DSN assembly, API key validation, MapTiler proxy, and offline independence."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from backend.services import integrations_service as isvc
from backend.settings import Settings, settings
from core_pipeline.config import detect_hardware


def _login_headers(client: TestClient) -> dict[str, str]:
    r = client.post(
        "/api/auth/login-json",
        json={"email": "analyst@mitvtu.edu.in", "password": "cadastral2026"},
    )
    assert r.status_code == 200
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


def test_env_and_env_example_present_and_clean():
    root = Path(__file__).resolve().parents[2]
    env_example = root / ".env.example"
    gitignore = root / ".gitignore"
    env_file = root / ".env"
    assert env_example.is_file()
    assert gitignore.is_file()
    assert ".env" in gitignore.read_text(encoding="utf-8").splitlines()

    example_text = env_example.read_text(encoding="utf-8")
    assert "POSTGRES_HOST=" in example_text
    assert "MAPTILER_API_KEY=your-maptiler-api-key" in example_text
    assert "HF_TOKEN=" in example_text
    assert "ROBOFLOW_API_KEY=" in example_text
    assert "GEE_ENABLED=" in example_text
    # Ensure .env.example never copies the local active MAPTILER_API_KEY from .env (when .env exists locally)
    if env_file.is_file():
        env_mt_line = next(
            (ln for ln in env_file.read_text(encoding="utf-8").splitlines() if ln.startswith("MAPTILER_API_KEY=")),
            "",
        )
        active_key = env_mt_line.split("=", 1)[1].strip() if "=" in env_mt_line else ""
        if active_key and not active_key.startswith("your-"):
            assert active_key not in example_text


def test_postgis_dsn_assembly_and_sqlite_fallback():
    pg_cfg = Settings(
        _env_file=None,
        USE_SQLITE_DEV_FALLBACK=False,
        POSTGRES_HOST="postgis.internal",
        POSTGRES_PORT=5433,
        POSTGRES_USER="gis_admin",
        POSTGRES_PASSWORD="p@ss:word/123",
        POSTGRES_DB="urban_cadastre",
        DATABASE_URL=None,
    )
    dsn = pg_cfg.effective_database_url
    assert dsn.startswith("postgresql+psycopg://gis_admin:")
    assert "p%40ss%3Aword%2F123@postgis.internal:5433/urban_cadastre" in dsn

    sqlite_cfg = Settings(
        _env_file=None,
        USE_SQLITE_DEV_FALLBACK=True,
        DATABASE_URL="postgresql+psycopg://ignored:ignored@localhost:5432/db",
    )
    assert sqlite_cfg.effective_database_url == "sqlite:///./data/dev.db"


def test_local_python_libraries_detected():
    hw = detect_hardware(settings.SAM_CHECKPOINT_PATH)
    for lib_key in ["opencv", "geopandas", "rasterio", "gdal", "shapely", "scipy_icp", "numpy_lsa", "scikit_learn"]:
        assert hw.local_libraries[lib_key]["installed"] is True

    local_status = isvc.validate_local_pipeline_config()
    assert local_status["valid"] is True
    assert local_status["status"] == "ready"


def test_validation_meaningful_errors_for_missing_placeholder_and_bad_keys(monkeypatch, tmp_path):
    # 1. MapTiler missing vs placeholder vs malformed vs live 403
    monkeypatch.setattr(settings, "MAPTILER_API_KEY", "")
    mt_missing = isvc.validate_maptiler_config(live=False)
    assert mt_missing["configured"] is False
    assert "MAPTILER_API_KEY is not set" in mt_missing["message"]

    monkeypatch.setattr(settings, "MAPTILER_API_KEY", "your-maptiler-api-key")
    mt_placeholder = isvc.validate_maptiler_config(live=False)
    assert mt_placeholder["valid"] is False
    assert "placeholder" in mt_placeholder["message"].lower()

    monkeypatch.setattr(settings, "MAPTILER_API_KEY", "bad")
    mt_short = isvc.validate_maptiler_config(live=False)
    assert mt_short["valid"] is False
    assert "malformed" in mt_short["message"].lower()

    # 2. Hugging Face placeholder & optional unconfigured
    monkeypatch.setattr(settings, "HF_TOKEN", "")
    assert isvc.validate_huggingface_config(live=False)["status"] == "optional_not_configured"
    monkeypatch.setattr(settings, "HF_TOKEN", "your-hf-token")
    assert isvc.validate_huggingface_config(live=False)["valid"] is False

    # 3. GEE enabled with missing project_id and missing key file
    monkeypatch.setattr(settings, "GEE_ENABLED", True)
    monkeypatch.setattr(settings, "GEE_PROJECT_ID", "")
    monkeypatch.setattr(settings, "GEE_PRIVATE_KEY_PATH", str(tmp_path / "missing_gee.json"))
    gee_err = isvc.validate_gee_config(live=False)
    assert gee_err["valid"] is False
    assert "GEE_PROJECT_ID is required" in gee_err["message"]
    assert "not found" in gee_err["message"]

    # Valid JSON missing required fields
    bad_json = tmp_path / "bad_gee.json"
    bad_json.write_text(json.dumps({"hello": "world"}), encoding="utf-8")
    monkeypatch.setattr(settings, "GEE_PROJECT_ID", "my-gcp-project")
    monkeypatch.setattr(settings, "GEE_PRIVATE_KEY_PATH", str(bad_json))
    gee_bad_json = isvc.validate_gee_config(live=False)
    assert gee_bad_json["valid"] is False
    assert "client_email" in gee_bad_json["message"]


def test_integrations_api_and_maptiler_proxy_without_exposing_keys(monkeypatch):
    from backend.main import app

    with TestClient(app) as client:
        headers = _login_headers(client)

        # Unauthenticated MapTiler tile proxy must be rejected
        r_unauth = client.get("/api/basemaps/maptiler/hybrid/0/0/0")
        assert r_unauth.status_code == 401

        # Missing MapTiler key -> basemap config reports fallback cleanly, no secret leaked
        monkeypatch.setattr(settings, "MAPTILER_API_KEY", "")
        r_cfg = client.get("/api/basemaps/config", headers=headers)
        assert r_cfg.status_code == 200
        assert r_cfg.json()["maptiler_available"] is False
        assert r_cfg.json()["fallback_provider"] == "esri"
        assert r_cfg.json()["local_map_supported"] is True

        r_tile_missing = client.get("/api/basemaps/maptiler/hybrid/0/0/0", headers=headers)
        assert r_tile_missing.status_code == 503
        assert "MAPTILER_API_KEY" in r_tile_missing.json()["detail"]

        # Valid key -> config says available, secret never appears in JSON, proxy serves mocked bytes
        secret_key = "test_maptiler_key_value_1234"
        monkeypatch.setattr(settings, "MAPTILER_API_KEY", secret_key)
        r_cfg_ok = client.get("/api/basemaps/config", headers=headers)
        assert r_cfg_ok.status_code == 200
        assert r_cfg_ok.json()["maptiler_available"] is True
        assert secret_key not in r_cfg_ok.text

        r_status = client.get("/api/integrations/status", headers=headers)
        assert r_status.status_code == 200
        assert secret_key not in r_status.text
        assert r_status.json()["external_apis_optional"] is True
        assert r_status.json()["local_pipeline_ready"] is True

        mock_resp_ok = MagicMock(status_code=200, content=b"\xff\xd8\xff\xe0MOCK_JPG")
        mock_resp_403 = MagicMock(status_code=403, content=b"Forbidden")
        mock_client = MagicMock()
        mock_client.get = AsyncMock(side_effect=[mock_resp_ok, mock_resp_403])

        with patch.object(isvc, "get_async_http_client", return_value=mock_client):
            r_tile_ok = client.get("/api/basemaps/maptiler/hybrid/1/0/0", headers=headers)
            assert r_tile_ok.status_code == 200
            assert r_tile_ok.headers["content-type"] == "image/jpeg"
            assert r_tile_ok.content == b"\xff\xd8\xff\xe0MOCK_JPG"

            r_tile_bad = client.get("/api/basemaps/maptiler/hybrid/1/0/0", headers=headers)
            assert r_tile_bad.status_code == 502
            assert "rejected MAPTILER_API_KEY" in r_tile_bad.json()["detail"]

        # Optional Roboflow import fails gracefully with meaningful message when unconfigured
        monkeypatch.setattr(settings, "ROBOFLOW_API_KEY", "")
        r_proj = client.post(
            "/api/projects",
            json={"name": "Offline Local Area", "study_area": "Block A", "location": "Local", "target_crs": "EPSG:32643"},
            headers=headers,
        )
        assert r_proj.status_code == 200
        pid = r_proj.json()["id"]

        r_rf = client.post(
            "/api/integrations/roboflow/import-dataset",
            json={"project_id": pid, "workspace": "ws", "rf_project": "proj", "version": "1"},
            headers=headers,
        )
        assert r_rf.status_code == 400
        assert "ROBOFLOW_API_KEY is missing or invalid" in r_rf.json()["detail"]


def test_no_api_keys_in_frontend_source():
    root = Path(__file__).resolve().parents[2]
    frontend_src = root / "frontend" / "src"
    assert not (root / "frontend" / ".env").exists()

    env_file = root / ".env"
    active_key = ""
    if env_file.is_file():
        for ln in env_file.read_text(encoding="utf-8").splitlines():
            if ln.startswith("MAPTILER_API_KEY="):
                cand = ln.split("=", 1)[1].strip()
                if cand and not cand.startswith("your-"):
                    active_key = cand
                break

    for p in frontend_src.rglob("*"):
        if p.is_file() and p.suffix in {".ts", ".tsx", ".js", ".jsx"}:
            txt = p.read_text(encoding="utf-8")
            if active_key:
                assert active_key not in txt, f"Found hardcoded API key in {p}"
            assert "api.maptiler.com" not in txt, f"Found direct MapTiler API URL in {p}"
            assert "VITE_MAPTILER_API_KEY" not in txt, f"Found frontend MapTiler env reference in {p}"
