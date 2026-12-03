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
    assert "FIREBASE_ENABLED=" in example_text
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
        assert secret_key[:4] not in r_status.text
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
            assert "identitytoolkit.googleapis.com" not in txt, f"Found direct Firebase Auth API URL in {p}"
            assert "FIREBASE_WEB_API_KEY" not in txt, f"Found Firebase key reference in {p}"


def test_device_session_auto_login_and_history_local_flow(monkeypatch):
    import uuid
    from backend.main import app

    monkeypatch.setattr(settings, "FIREBASE_ENABLED", False)
    test_email = f"device.tester.{uuid.uuid4().hex[:8]}@mitvtu.edu.in"

    with TestClient(app) as client:
        # 1. Register new analyst with device metadata & remember_device=True
        r_reg = client.post(
            "/api/auth/register",
            json={
                "email": test_email,
                "full_name": "Device History Tester",
                "password": "securepassword123",
                "device_id": "dev_browser_alpha",
                "device_name": "Chrome on Windows",
                "platform": "Windows",
                "browser": "Chrome",
                "remember_device": True,
            },
        )
        assert r_reg.status_code == 200
        reg_data = r_reg.json()
        assert reg_data["auth_backend"] == "local_db"
        assert reg_data["device_id"] == "dev_browser_alpha"
        assert reg_data["device_token"]
        headers = {"Authorization": f"Bearer {reg_data['access_token']}"}

        # 2. History lists current device and register event
        r_hist = client.get("/api/auth/history?device_id=dev_browser_alpha", headers=headers)
        assert r_hist.status_code == 200
        hist = r_hist.json()
        assert len(hist["devices"]) == 1
        assert hist["devices"][0]["is_current"] is True
        assert hist["devices"][0]["auto_login_enabled"] is True
        assert hist["history"][0]["event_type"] == "register"

        # 3. Auto-login succeeds cleanly with device_id + device_token
        r_auto = client.post(
            "/api/auth/auto-login",
            json={
                "device_id": "dev_browser_alpha",
                "device_token": reg_data["device_token"],
                "device_name": "Chrome on Windows",
                "platform": "Windows",
                "browser": "Chrome",
            },
        )
        assert r_auto.status_code == 200
        assert r_auto.json()["user"]["email"] == test_email
        assert r_auto.json()["access_token"]

        # Bad device_token must fail 401
        r_bad_auto = client.post(
            "/api/auth/auto-login",
            json={"device_id": "dev_browser_alpha", "device_token": "tampered_token"},
        )
        assert r_bad_auto.status_code == 401

        # 4. Toggle auto-login off, then back on
        r_disable = client.patch(
            "/api/auth/devices/current",
            json={"device_id": "dev_browser_alpha", "enabled": False},
            headers=headers,
        )
        assert r_disable.status_code == 200
        assert r_disable.json()["device"]["auto_login_enabled"] is False

        r_auto_disabled = client.post(
            "/api/auth/auto-login",
            json={"device_id": "dev_browser_alpha", "device_token": reg_data["device_token"]},
        )
        assert r_auto_disabled.status_code == 401

        r_enable = client.patch(
            "/api/auth/devices/current",
            json={"device_id": "dev_browser_alpha", "enabled": True},
            headers=headers,
        )
        assert r_enable.status_code == 200
        re_token = r_enable.json()["device_token"]
        assert re_token

        r_auto_restored = client.post(
            "/api/auth/auto-login",
            json={"device_id": "dev_browser_alpha", "device_token": re_token},
        )
        assert r_auto_restored.status_code == 200

        # 5. Logout revokes auto-login token while keeping audit events intact
        r_logout = client.post(
            "/api/auth/logout",
            json={"device_id": "dev_browser_alpha"},
            headers=headers,
        )
        assert r_logout.status_code == 200

        r_after_logout = client.post(
            "/api/auth/auto-login",
            json={"device_id": "dev_browser_alpha", "device_token": re_token},
        )
        assert r_after_logout.status_code == 401

        # Re-login and confirm logout + auto_login + register history are all preserved
        r_relogin = client.post(
            "/api/auth/login-json",
            json={
                "email": test_email,
                "password": "securepassword123",
                "device_id": "dev_browser_alpha",
                "remember_device": True,
            },
        )
        assert r_relogin.status_code == 200
        h2 = client.get(
            "/api/auth/history?device_id=dev_browser_alpha",
            headers={"Authorization": f"Bearer {r_relogin.json()['access_token']}"},
        )
        event_types = [ev["event_type"] for ev in h2.json()["history"]]
        assert "login" in event_types
        assert "logout" in event_types
        assert "auto_login" in event_types
        assert "register" in event_types


def test_firebase_validation_and_mocked_firebase_auth_firestore(monkeypatch, tmp_path):
    import uuid
    from backend.api import auth as auth_api
    from backend.main import app
    from backend.services import auth_service as asvc
    from backend.services import firebase_service as fbsvc

    # 1. Misconfigured FIREBASE_ENABLED=true fails clearly with 503 and integration error
    monkeypatch.setattr(settings, "FIREBASE_ENABLED", True)
    monkeypatch.setattr(settings, "FIREBASE_PROJECT_ID", "")
    monkeypatch.setattr(settings, "FIREBASE_WEB_API_KEY", "")
    monkeypatch.setattr(settings, "FIREBASE_SERVICE_ACCOUNT_PATH", "")

    cfg_bad = fbsvc.validate_firebase_config(live=False)
    assert cfg_bad["valid"] is False
    assert "FIREBASE_PROJECT_ID" in cfg_bad["message"]

    with TestClient(app) as client:
        r_fail = client.post(
            "/api/auth/login-json",
            json={"email": "fb@example.com", "password": "secret"},
        )
        assert r_fail.status_code == 503
        assert "FIREBASE_PROJECT_ID" in r_fail.json()["detail"]

        # 2. Valid Firebase config + mocked Identity Toolkit & Cloud Firestore REST
        sa_file = tmp_path / "firebase_sa.json"
        sa_file.write_text(
            json.dumps(
                {
                    "project_id": "urban-cadastral-fb",
                    "client_email": "firebase-adminsdk@urban-cadastral-fb.iam.gserviceaccount.com",
                    "private_key": "-----BEGIN PRIVATE KEY-----\nMOCK\n-----END PRIVATE KEY-----",
                }
            ),
            encoding="utf-8",
        )
        monkeypatch.setattr(settings, "FIREBASE_PROJECT_ID", "urban-cadastral-fb")
        monkeypatch.setattr(settings, "FIREBASE_WEB_API_KEY", "AIzaMockFirebaseKey123")
        monkeypatch.setattr(settings, "FIREBASE_SERVICE_ACCOUNT_PATH", str(sa_file))

        r_cfg = client.get("/api/auth/config")
        assert r_cfg.status_code == 200
        assert r_cfg.json()["firebase_enabled"] is True
        assert r_cfg.json()["firebase_ready"] is True
        assert r_cfg.json()["auth_backend"] == "firebase"
        assert "AIzaMockFirebaseKey123" not in r_cfg.text

        fb_email = f"fb.user.{uuid.uuid4().hex[:8]}@mitvtu.edu.in"
        synced_users = []
        synced_devices = []
        recorded_events = []

        monkeypatch.setattr(
            auth_api,
            "firebase_sign_up",
            lambda email, password, full_name: {
                "firebase_uid": "fb_uid_9001",
                "email": email,
                "full_name": full_name,
                "id_token": "fb_id_tok",
                "refresh_token": "fb_ref_tok",
            },
        )
        monkeypatch.setattr(
            auth_api,
            "firebase_sign_in",
            lambda email, password: {
                "firebase_uid": "fb_uid_9001",
                "email": email,
                "full_name": "Firebase Cadastral Analyst",
                "id_token": "fb_id_tok_2",
                "refresh_token": "fb_ref_tok_2",
            },
        )
        monkeypatch.setattr(asvc, "sync_user_to_firestore", lambda uid, data: synced_users.append((uid, data)))
        monkeypatch.setattr(asvc, "sync_device_to_firestore", lambda ukey, did, data: synced_devices.append((ukey, did, data)))
        monkeypatch.setattr(asvc, "record_login_event_to_firestore", lambda ev: recorded_events.append(ev))
        monkeypatch.setattr(
            asvc,
            "list_login_history_from_firestore",
            lambda email, limit=30: [{"email": email, "event_type": "register", "auth_backend": "firebase"}],
        )

        r_fb_reg = client.post(
            "/api/auth/register",
            json={
                "email": fb_email,
                "full_name": "Firebase Cadastral Analyst",
                "password": "firebasePassword123",
                "device_id": "fb_dev_1",
                "device_name": "Edge on Windows",
                "platform": "Windows",
                "browser": "Edge",
                "remember_device": True,
            },
        )
        assert r_fb_reg.status_code == 200
        fb_reg_data = r_fb_reg.json()
        assert fb_reg_data["auth_backend"] == "firebase"
        assert fb_reg_data["firestore_synced"] is True
        assert fb_reg_data["device_token"]
        assert len(synced_users) == 1 and synced_users[0][0] == "fb_uid_9001"
        assert len(synced_devices) == 1 and synced_devices[0][1] == "fb_dev_1"
        assert recorded_events[-1]["event_type"] == "register"

        # Auto-login works on returning Firebase user & appends auto_login event to Firestore
        r_fb_auto = client.post(
            "/api/auth/auto-login",
            json={"device_id": "fb_dev_1", "device_token": fb_reg_data["device_token"]},
        )
        assert r_fb_auto.status_code == 200
        assert r_fb_auto.json()["auth_backend"] == "firebase"
        assert recorded_events[-1]["event_type"] == "auto_login"

        # History endpoint reports Firestore source
        r_fb_hist = client.get(
            "/api/auth/history?device_id=fb_dev_1",
            headers={"Authorization": f"Bearer {r_fb_auto.json()['access_token']}"},
        )
        assert r_fb_hist.status_code == 200
        assert r_fb_hist.json()["auth_backend"] == "firebase"
        assert r_fb_hist.json()["history_source"] == "firestore_and_local_db"
        assert r_fb_hist.json()["firestore_events_count"] == 1


def test_report_xml_escaping_and_alembic_url_config(tmp_path):
    from core_pipeline.reports import generate_job_pdf_report, generate_parcel_pdf_report

    cfg = Settings(_env_file=None, USE_SQLITE_DEV_FALLBACK=True, DATABASE_URL=None)
    url = cfg.effective_database_url
    assert url.startswith("sqlite:///")
    assert url.replace("%", "%%")

    job_pdf = generate_job_pdf_report(
        {
            "project": {"name": "Ward 1 & 2 <North>", "location": "Mysuru & KA"},
            "dataset": {"dataset_tag": "USER & TEST", "target_crs": "EPSG:32643"},
            "evaluation": {"available": False, "status": "Unavailable & <None>", "required_file": "GT <geojson>"},
            "hitl": {},
        },
        tmp_path / "job_xml_safe.pdf",
    )
    parcel_pdf = generate_parcel_pdf_report(
        {"parcel_id": "PAR-1 & <2>", "notes": "Boundary & angle < 5 deg"},
        tmp_path / "parcel_xml_safe.pdf",
    )
    assert Path(job_pdf).is_file()
    assert Path(parcel_pdf).is_file()


def test_database_url_normalization_health_and_spa_routing(tmp_path):
    from fastapi.testclient import TestClient
    from backend.db.database import SessionLocal
    from backend.main import _mount_frontend_dist, app
    from backend.services.auth_service import ensure_seed_user
    from backend.settings import normalize_database_url

    assert normalize_database_url("postgres://u:p@host:5432/db") == "postgresql+psycopg://u:p@host:5432/db"
    assert normalize_database_url("postgresql://u:p@host:5432/db") == "postgresql+psycopg://u:p@host:5432/db"
    assert normalize_database_url("postgresql+psycopg://u:p@host/db") == "postgresql+psycopg://u:p@host/db"
    assert normalize_database_url("sqlite:///./data/dev.db") == "sqlite:///./data/dev.db"

    # Calling ensure_seed_user repeatedly stays idempotent
    db = SessionLocal()
    try:
        u1 = ensure_seed_user(db)
        u2 = ensure_seed_user(db)
        assert u1.id == u2.id
    finally:
        db.close()

    with TestClient(app) as client:
        r_health = client.get("/health")
        assert r_health.status_code == 200
        assert r_health.json()["status"] == "ok"

        r_ready = client.get("/health/ready")
        assert r_ready.status_code == 200
        assert r_ready.json()["status"] == "ready"

        # Unknown /api/* must return JSON 404 rather than SPA index.html
        r_missing_api = client.get("/api/nonexistent-endpoint-check")
        assert r_missing_api.status_code == 404

    # Verify _mount_frontend_dist handles built static dir safely
    fake_dist = tmp_path / "dist"
    (fake_dist / "assets").mkdir(parents=True)
    (fake_dist / "index.html").write_text("<html><body>OK</body></html>", encoding="utf-8")
    (fake_dist / "assets" / "app.js").write_text("console.log('ok');", encoding="utf-8")

    orig_dist = settings.FRONTEND_DIST_DIR
    orig_serve = settings.SERVE_FRONTEND_DIST
    try:
        settings.FRONTEND_DIST_DIR = str(fake_dist)
        settings.SERVE_FRONTEND_DIST = True
        from fastapi import FastAPI

        spa_app = FastAPI()
        _mount_frontend_dist(spa_app)
        with TestClient(spa_app) as spa_client:
            assert spa_client.get("/").status_code == 200
            r_js = spa_client.get("/assets/app.js")
            assert r_js.status_code == 200
            assert "immutable" in r_js.headers.get("cache-control", "")
            assert spa_client.get("/api/missing").status_code == 404
    finally:
        settings.FRONTEND_DIST_DIR = orig_dist
        settings.SERVE_FRONTEND_DIST = orig_serve
