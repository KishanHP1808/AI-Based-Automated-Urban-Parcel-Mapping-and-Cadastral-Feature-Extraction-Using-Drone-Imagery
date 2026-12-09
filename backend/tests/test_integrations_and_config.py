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
    assert "NVIDIA_API_KEY=" in example_text
    assert "GOOGLE_MAPS_API_KEY=" in example_text
    assert "GOOGLE_MAPS_JS_API_KEY=" in example_text
    assert "GEOAPIFY_API_KEY=" in example_text
    # Ensure .env.example never copies active secret keys from .env (when .env exists locally)
    if env_file.is_file():
        env_lines = env_file.read_text(encoding="utf-8").splitlines()
        for key_name in ("MAPTILER_API_KEY", "NVIDIA_API_KEY", "GOOGLE_MAPS_API_KEY", "GOOGLE_MAPS_JS_API_KEY", "GEOAPIFY_API_KEY", "HF_TOKEN", "ROBOFLOW_API_KEY"):
            line = next((ln for ln in env_lines if ln.startswith(f"{key_name}=")), "")
            active_key = line.split("=", 1)[1].strip() if "=" in line else ""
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
    active_keys = []
    if env_file.is_file():
        for ln in env_file.read_text(encoding="utf-8").splitlines():
            for sec_name in ("MAPTILER_API_KEY=", "NVIDIA_API_KEY=", "GOOGLE_MAPS_API_KEY=", "GOOGLE_MAPS_JS_API_KEY=", "GEOAPIFY_API_KEY="):
                if ln.startswith(sec_name):
                    cand = ln.split("=", 1)[1].strip()
                    if cand and not cand.startswith("your-"):
                        active_keys.append(cand)

    for p in frontend_src.rglob("*"):
        if p.is_file() and p.suffix in {".ts", ".tsx", ".js", ".jsx"}:
            txt = p.read_text(encoding="utf-8")
            for ak in active_keys:
                assert ak not in txt, f"Found hardcoded API key in {p}"
            assert "api.maptiler.com" not in txt, f"Found direct MapTiler API URL in {p}"
            assert "VITE_MAPTILER_API_KEY" not in txt, f"Found frontend MapTiler env reference in {p}"
            assert "VITE_NVIDIA_API_KEY" not in txt, f"Found frontend NVIDIA env reference in {p}"
            assert "VITE_GOOGLE_MAPS_API_KEY" not in txt, f"Found frontend Google Maps env reference in {p}"
            assert "VITE_GEOAPIFY_API_KEY" not in txt, f"Found frontend Geoapify env reference in {p}"
            assert "api.geoapify.com" not in txt, f"Found direct Geoapify API URL in {p}"
            assert "places.googleapis.com" not in txt, f"Found direct Google Places URL in {p}"
            assert "maps.googleapis.com" not in txt, f"Found direct Google Maps URL in {p}"
            assert "integrate.api.nvidia.com" not in txt, f"Found direct NVIDIA API URL in {p}"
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
                    "private_key": "MOCK_NON_SECRET_PRIVATE_KEY_PLACEHOLDER",
                }
            ),
            encoding="utf-8",
        )
        monkeypatch.setattr(settings, "FIREBASE_PROJECT_ID", "urban-cadastral-fb")
        monkeypatch.setattr(settings, "FIREBASE_WEB_API_KEY", "AIza" + "_mock_fb_unit_fixture")
        monkeypatch.setattr(settings, "FIREBASE_SERVICE_ACCOUNT_PATH", str(sa_file))

        r_cfg = client.get("/api/auth/config")
        assert r_cfg.status_code == 200
        assert r_cfg.json()["firebase_enabled"] is True
        assert r_cfg.json()["firebase_ready"] is True
        assert r_cfg.json()["auth_backend"] == "firebase"
        assert "_mock_fb_unit_fixture" not in r_cfg.text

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


def test_firebase_auth_without_sa_fallback_exchange_and_serverless_rehydration(monkeypatch, tmp_path):
    """Verify Firebase Auth without SA file, JSON SA config, exchange endpoint, and /tmp DB reset resilience."""
    from fastapi import HTTPException
    from backend.db.database import SessionLocal
    from backend.db.models import DeviceSession, User
    from backend.main import app
    from backend.services import firebase_service as fb_svc

    monkeypatch.setattr(settings, "FIREBASE_ENABLED", True)
    monkeypatch.setattr(settings, "FIREBASE_PROJECT_ID", "urban-demo-proj")
    monkeypatch.setattr(settings, "FIREBASE_WEB_API_KEY", "AIzaSyMockWebApiKeyForUnitTest99")
    monkeypatch.setattr(settings, "FIREBASE_SERVICE_ACCOUNT_PATH", "")
    monkeypatch.setattr(settings, "FIREBASE_SERVICE_ACCOUNT_JSON", "")

    cfg_auth_only = fb_svc.validate_firebase_config(live=False)
    assert cfg_auth_only["valid"] is True
    assert cfg_auth_only["status"] == "configured"
    assert cfg_auth_only["configured"] is True
    assert cfg_auth_only["details"]["enabled"] is True
    assert cfg_auth_only["details"]["firestore_configured"] is False
    assert "Firestore history optional" in cfg_auth_only["message"]
    assert fb_svc.is_firebase_auth_configured() is True
    assert fb_svc.is_firestore_ready() is False

    fake_sa_json = json.dumps(
        {
            "project_id": "urban-demo-proj",
            "client_email": "cadastral-test@urban-demo-proj.iam.gserviceaccount.com",
            "private_key": "-----BEGIN PRIVATE KEY-----\nMIIBVQIBADANBgkqhkiG9w0\n-----END PRIVATE KEY-----\n",
        }
    )
    monkeypatch.setattr(settings, "FIREBASE_SERVICE_ACCOUNT_JSON", fake_sa_json)
    cfg_full = fb_svc.validate_firebase_config(live=False)
    assert cfg_full["valid"] is True
    assert cfg_full["status"] == "configured"
    assert cfg_full["details"]["firestore_configured"] is True
    assert fb_svc.is_firestore_ready() is True
    assert "BEGIN PRIVATE KEY" not in json.dumps(cfg_full)

    monkeypatch.setattr(settings, "FIREBASE_SERVICE_ACCOUNT_JSON", "")
    monkeypatch.setattr("backend.services.firebase_service.record_login_event_to_firestore", lambda *a, **kw: False)
    monkeypatch.setattr("backend.services.auth_service.record_login_event_to_firestore", lambda *a, **kw: False)

    with TestClient(app) as client:
        # 1) With FIREBASE_ENABLED=True, if Firebase says no account / invalid enumeration, local DB user signs in
        with patch(
            "backend.api.auth.firebase_sign_in",
            side_effect=HTTPException(status_code=401, detail="No Firebase account found for this email."),
        ):
            r_local_fallback = client.post(
                "/api/auth/login-json",
                json={
                    "email": "analyst@mitvtu.edu.in",
                    "password": "cadastral2026",
                    "device_id": "fb_local_fallback_dev",
                },
            )
        assert r_local_fallback.status_code == 200
        assert r_local_fallback.json()["auth_backend"] == "local_db"

        # 2) With FIREBASE_ENABLED=False, unknown local user falls back to Firebase Web API Key Auth
        monkeypatch.setattr(settings, "FIREBASE_ENABLED", False)
        with patch(
            "backend.api.auth.firebase_sign_in",
            return_value={
                "firebase_uid": "fb-fallback-1",
                "email": "fb.fallback@example.com",
                "full_name": "FB Fallback User",
                "id_token": "mock-id-tok",
            },
        ):
            r_fb_fallback = client.post(
                "/api/auth/login-json",
                json={
                    "email": "fb.fallback@example.com",
                    "password": "StrongPassword99!",
                    "device_id": "fb_fallback_dev",
                },
            )
        assert r_fb_fallback.status_code == 200
        assert r_fb_fallback.json()["auth_backend"] == "firebase"
        fb_jwt = r_fb_fallback.json()["access_token"]
        fb_dev_tok = r_fb_fallback.json()["device_token"]

        # 3) Firebase ID token exchange endpoint provisions user and issues local JWT + device token
        with patch(
            "backend.api.auth.firebase_verify_id_token",
            return_value={
                "firebase_uid": "fb-exch-9",
                "email": "exchange.user@example.com",
                "full_name": "Exchange Analyst",
            },
        ):
            r_exch = client.post(
                "/api/auth/firebase-exchange",
                json={"id_token": "mock-client-firebase-id-token", "device_id": "fb_exch_dev"},
            )
        assert r_exch.status_code == 200
        assert r_exch.json()["auth_backend"] == "firebase"
        assert r_exch.json()["user"]["email"] == "exchange.user@example.com"

        # 4) Simulate serverless ephemeral /tmp DB reset: wipe user & device rows, retain signed tokens
        with SessionLocal() as db:
            db.query(DeviceSession).filter(DeviceSession.device_id == "fb_fallback_dev").delete()
            db.query(User).filter(User.email == "fb.fallback@example.com").delete()
            db.commit()

        r_me = client.get("/api/auth/me", headers={"Authorization": f"Bearer {fb_jwt}"})
        assert r_me.status_code == 200
        assert r_me.json()["email"] == "fb.fallback@example.com"

        # Wipe again and verify signed device_token auto-login also survives /tmp reset
        with SessionLocal() as db:
            db.query(DeviceSession).filter(DeviceSession.device_id == "fb_fallback_dev").delete()
            db.query(User).filter(User.email == "fb.fallback@example.com").delete()
            db.commit()

        r_auto = client.post(
            "/api/auth/auto-login",
            json={"device_id": "fb_fallback_dev", "device_token": fb_dev_tok},
        )
        assert r_auto.status_code == 200
        assert r_auto.json()["user"]["email"] == "fb.fallback@example.com"
        new_jwt = r_auto.json()["access_token"]
        latest_dev_tok = r_auto.json()["device_token"]

        # 5) Explicit sign-out/revoke in DB must still block auto-login with 401
        r_out = client.post(
            "/api/auth/logout",
            json={"device_id": "fb_fallback_dev"},
            headers={"Authorization": f"Bearer {new_jwt}"},
        )
        assert r_out.status_code == 200

        r_revoked = client.post(
            "/api/auth/auto-login",
            json={"device_id": "fb_fallback_dev", "device_token": latest_dev_tok},
        )
        assert r_revoked.status_code == 401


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
        for path in ("/health", "/api/health"):
            r_health = client.get(path)
            assert r_health.status_code == 200
            assert r_health.json()["status"] == "ok"

        for rpath in ("/health/ready", "/api/health/ready"):
            r_ready = client.get(rpath)
            assert r_ready.status_code == 200
            assert r_ready.json()["status"] == "ready"
            assert r_ready.json()["database_ok"] is True
            assert r_ready.json()["upload_dir_writable"] is True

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


def test_ephemeral_sqlite_project_recovery_and_dataset_upload():
    """Ensure Project 1 and active X-Project-Context uploads never 404 across ephemeral DB resets."""
    import io
    from PIL import Image
    from urllib.parse import quote
    from backend.db.database import SessionLocal
    from backend.db.models import Dataset, Project
    from backend.main import app

    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (110, 145, 95)).save(buf, format="PNG")
    png_bytes = buf.getvalue()

    with TestClient(app) as client:
        headers = _login_headers(client)

        # Simulate wiped ephemeral SQLite project table before image upload to Project 1
        with SessionLocal() as db:
            db.query(Dataset).delete()
            db.query(Project).delete()
            db.commit()

        r_up_1 = client.post(
            "/api/projects/1/datasets",
            files={"file": ("uav_patch.png", png_bytes, "image/png")},
            data={"dataset_kind": "orthophoto", "name": "uav_patch.png", "dataset_tag": "USER_DATASET"},
            headers=headers,
        )
        assert r_up_1.status_code == 200
        assert r_up_1.json()["project_id"] == 1

        # Simulate cross-container upload to custom Project 77 with X-Project-Context header
        ctx_hdr = quote(
            json.dumps(
                {
                    "id": 77,
                    "name": "Expo Ward 77 Survey",
                    "study_area": "Mysuru Ward 77",
                    "location": "Mysuru, KA",
                    "target_crs": "EPSG:32643",
                }
            )
        )
        r_up_77 = client.post(
            "/api/projects/77/datasets",
            files={"file": ("ward77_uav.png", png_bytes, "image/png")},
            data={"dataset_kind": "orthophoto", "name": "ward77_uav.png", "dataset_tag": "USER_DATASET"},
            headers={**headers, "X-Project-Context": ctx_hdr},
        )
        assert r_up_77.status_code == 200
        assert r_up_77.json()["project_id"] == 77

        # Explicit GET for nonexistent Project 888 still enforces 404
        assert client.get("/api/projects/888", headers=headers).status_code == 404

        # Upload a JPEG photo (unreferenced) -> confirm Needs GCP Georeferencing -> convert cleanly to GTiff
        jpg_buf = io.BytesIO()
        Image.new("RGB", (96, 96), (95, 130, 88)).save(jpg_buf, format="JPEG")
        r_jpg = client.post(
            "/api/projects/1/datasets",
            files={"file": ("drone_shot.jpg", jpg_buf.getvalue(), "image/jpeg")},
            data={"dataset_kind": "orthophoto", "name": "drone_shot.jpg", "dataset_tag": "USER_DATASET"},
            headers=headers,
        )
        assert r_jpg.status_code == 200
        jpg_ds = r_jpg.json()
        assert jpg_ds["georeferencing_required"] is True

        r_georef = client.post(
            f"/api/datasets/{jpg_ds['id']}/georeference",
            json={
                "target_crs": "EPSG:32643",
                "gcps": [
                    {"label": "GCP-NW", "pixel_x": 10, "pixel_y": 10, "world_x": 678001.5, "world_y": 1360118.5, "is_checkpoint": False},
                    {"label": "GCP-NE", "pixel_x": 86, "pixel_y": 10, "world_x": 678012.9, "world_y": 1360118.5, "is_checkpoint": False},
                    {"label": "GCP-SE", "pixel_x": 86, "pixel_y": 86, "world_x": 678012.9, "world_y": 1360107.1, "is_checkpoint": False},
                    {"label": "GCP-SW", "pixel_x": 10, "pixel_y": 86, "world_x": 678001.5, "world_y": 1360107.1, "is_checkpoint": False},
                    {"label": "CHK-C", "pixel_x": 48, "pixel_y": 48, "world_x": 678007.2, "world_y": 1360112.8, "is_checkpoint": True},
                ],
            },
            headers=headers,
        )
        assert r_georef.status_code == 200
        assert r_georef.json()["dataset"]["georeferencing_required"] is False
        assert r_georef.json()["dataset"]["crs"] == "EPSG:32643"
        assert r_georef.json()["dataset"]["file_format"] == "tif"
        assert r_georef.json()["georeference_result"]["gcp_rmse_m"] is not None


def test_vercel_services_config_and_runtime_settings(monkeypatch):
    import importlib
    root = Path(__file__).resolve().parents[2]
    cfg_path = root / "vercel.json"
    assert cfg_path.is_file()
    data = json.loads(cfg_path.read_text(encoding="utf-8"))

    # Disallowed top-level keys in Vercel Services mode must stay inside services.*
    for forbidden_top in ("functions", "installCommand", "buildCommand", "devCommand", "ignoreCommand", "outputDirectory", "framework"):
        assert forbidden_top not in data

    assert "app" in data["services"] and "frontend" in data["services"]
    assert data["services"]["app"]["framework"] == "fastapi"
    assert (root / data["services"]["app"]["root"] / data["services"]["app"]["entrypoint"]).is_file()
    assert data["services"]["frontend"]["root"] == "frontend"
    assert data["services"]["frontend"]["framework"] == "vite"

    # Public rewrites: specific API/health paths before catch-all /(.*)
    rewrites = data["rewrites"]
    assert rewrites[-1]["source"] == "/(.*)"
    assert rewrites[-1]["destination"]["service"] == "frontend"
    assert any(r["source"] == "/api/(.*)" and r["destination"]["service"] == "app" for r in rewrites[:-1])

    # Root entrypoint main:app matches backend.main:app
    root_main = importlib.import_module("main")
    from backend.main import app as backend_app
    assert root_main.app is backend_app

    # Vercel runtime defaults to writable /tmp paths and adds VERCEL_URL to CORS
    for k in ("DATA_DIR", "UPLOAD_DIR", "OUTPUT_DIR", "MODEL_DIR", "DATABASE_URL", "USE_SQLITE_DEV_FALLBACK"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("VERCEL", "1")
    monkeypatch.setenv("VERCEL_URL", "cadastral-preview.vercel.app")
    v_cfg = Settings(_env_file=None)
    assert v_cfg.DATA_DIR == "/tmp/cadastral_data"
    assert v_cfg.UPLOAD_DIR == "/tmp/cadastral_data/uploads"
    assert v_cfg.SERVE_FRONTEND_DIST is False
    assert v_cfg.effective_database_url == "sqlite:////tmp/cadastral_data/dev.db"
    assert "https://cadastral-preview.vercel.app" in v_cfg.cors_origin_list

    # Explicit PostgreSQL DATABASE_URL overrides default Vercel SQLite fallback
    v_pg = Settings(_env_file=None, DATABASE_URL="postgres://u:p@db.neon.tech:5432/neondb")
    assert v_pg.effective_database_url == "postgresql+psycopg://u:p@db.neon.tech:5432/neondb"

    # lazy_loader stub fallback safely handles missing .pyi files
    import lazy_loader
    import skimage.feature as sf
    from core_pipeline._compat import install_lazy_loader_stub_fallback
    install_lazy_loader_stub_fallback()
    import os

    orig_exists = os.path.exists
    monkeypatch.setattr("os.path.exists", lambda p: False if str(p).endswith(".pyi") else orig_exists(p))
    getattr_fn, _, submods = lazy_loader.attach_stub("skimage.feature", sf.__file__)
    assert "texture" in submods
    assert callable(getattr_fn)
    assert callable(getattr_fn("graycomatrix"))


def test_nvidia_nim_validation_and_analyze_endpoint(monkeypatch):
    from backend.main import app

    monkeypatch.setattr(settings, "NVIDIA_API_KEY", "")
    assert isvc.validate_nvidia_config(live=False)["status"] == "optional_not_configured"

    monkeypatch.setattr(settings, "NVIDIA_API_KEY", "wrong-prefix-123456")
    bad_fmt = isvc.validate_nvidia_config(live=False)
    assert bad_fmt["valid"] is False
    assert bad_fmt["status"] == "invalid_format"

    fake_nv_key = "nvapi-" + "unit_test_dummy"
    monkeypatch.setattr(settings, "NVIDIA_API_KEY", fake_nv_key)
    cfg = isvc.validate_nvidia_config(live=False)
    assert cfg["configured"] is True
    assert cfg["masked_key"] == "••••••••••••"
    assert fake_nv_key not in json.dumps(cfg)

    with TestClient(app) as client:
        headers = _login_headers(client)

        monkeypatch.setattr(settings, "NVIDIA_API_KEY", "")
        r_unconf = client.post("/api/integrations/nvidia/analyze", json={"prompt": "Hello"}, headers=headers)
        assert r_unconf.status_code == 503

        monkeypatch.setattr(settings, "NVIDIA_API_KEY", fake_nv_key)
        mock_ok = MagicMock(
            status_code=200,
            json=lambda: {
                "model": "meta/llama-3.1-8b-instruct",
                "choices": [{"message": {"content": "Advisory boundary checklist verified."}}],
                "usage": {"total_tokens": 24},
            },
        )
        mock_client = MagicMock()
        mock_client.post = AsyncMock(return_value=mock_ok)

        with patch.object(isvc, "get_async_http_client", return_value=mock_client):
            r_ok = client.post(
                "/api/integrations/nvidia/analyze",
                json={"prompt": "Verify occlusion guidance"},
                headers=headers,
            )
            assert r_ok.status_code == 200
            assert "Advisory boundary checklist" in r_ok.json()["reply"]
            assert fake_nv_key not in r_ok.text

        # Retry transient 503 MODEL_CAPACITY_EXHAUSTED responses and fall back cleanly
        capacity_body = json.dumps(
            {
                "error": {
                    "code": 503,
                    "message": "No capacity available for model on the server",
                    "status": "UNAVAILABLE",
                    "details": [{"reason": "MODEL_CAPACITY_EXHAUSTED"}],
                }
            }
        )
        mock_503 = MagicMock(status_code=503, text=capacity_body)
        mock_fallback_ok = MagicMock(
            status_code=200,
            json=lambda: {
                "model": "meta/llama-3.1-70b-instruct",
                "choices": [{"message": {"content": "Fallback NIM guidance succeeded."}}],
                "usage": {"total_tokens": 18},
            },
        )
        mock_retry_client = MagicMock()
        mock_retry_client.post = AsyncMock(side_effect=[mock_503, mock_503, mock_fallback_ok])

        with patch.object(isvc, "get_async_http_client", return_value=mock_retry_client), patch(
            "backend.services.integrations_service.asyncio.sleep", new=AsyncMock()
        ):
            r_fb_ok = client.post(
                "/api/integrations/nvidia/analyze",
                json={"prompt": "Recover from 503 overload"},
                headers=headers,
            )
        assert r_fb_ok.status_code == 200
        assert r_fb_ok.json()["fallback_used"] is True
        assert "Fallback NIM guidance succeeded" in r_fb_ok.json()["reply"]
        assert fake_nv_key not in r_fb_ok.text

        # Persistent exhaustion across all models returns clean 503 without leaking secrets
        mock_all_503 = MagicMock()
        mock_all_503.post = AsyncMock(return_value=mock_503)
        with patch.object(isvc, "get_async_http_client", return_value=mock_all_503), patch(
            "backend.services.integrations_service.asyncio.sleep", new=AsyncMock()
        ):
            r_fail_503 = client.post(
                "/api/integrations/nvidia/analyze",
                json={"prompt": "Still overloaded"},
                headers=headers,
            )
        assert r_fail_503.status_code == 503
        assert "No capacity available" in r_fail_503.json()["detail"]
        assert fake_nv_key not in r_fail_503.text

        # Retired/410 model falls back immediately without sleeping to active NIM fallback model
        mock_410 = MagicMock(
            status_code=410,
            text=json.dumps({"status": 410, "title": "Gone", "detail": "Model reached end of life."}),
        )
        mock_410_fallback = MagicMock(
            status_code=200,
            json=lambda: {
                "model": "nvidia/nemotron-3.5-bolt-e4b",
                "choices": [{"message": {"content": "Active Nemotron fallback advisory ready."}}],
                "usage": {"total_tokens": 16},
            },
        )
        mock_410_client = MagicMock()
        mock_410_client.post = AsyncMock(side_effect=[mock_410, mock_410_fallback])
        with patch.object(isvc, "get_async_http_client", return_value=mock_410_client):
            r_410_ok = client.post(
                "/api/integrations/nvidia/analyze",
                json={"prompt": "Switch away from retired model", "model": "meta/llama-3.1-8b-instruct"},
                headers=headers,
            )
        assert r_410_ok.status_code == 200
        assert r_410_ok.json()["fallback_used"] is True
        assert "Active Nemotron fallback" in r_410_ok.json()["reply"]
        assert fake_nv_key not in r_410_ok.text


def test_google_places_location_validation_and_endpoints(monkeypatch):
    from backend.main import app

    monkeypatch.setattr(settings, "GEOAPIFY_API_KEY", "")
    monkeypatch.setattr(settings, "GOOGLE_MAPS_API_KEY", "")
    assert isvc.validate_google_maps_config(live=False)["status"] == "optional_not_configured"

    monkeypatch.setattr(settings, "GOOGLE_MAPS_API_KEY", "not-google-key-1234")
    bad_fmt = isvc.validate_google_maps_config(live=False)
    assert bad_fmt["valid"] is False
    assert bad_fmt["status"] == "invalid_format"

    fake_gm_key = "AIza" + "_unit_test_dummy"
    monkeypatch.setattr(settings, "GOOGLE_MAPS_API_KEY", fake_gm_key)
    cfg = isvc.validate_google_maps_config(live=False)
    assert cfg["configured"] is True
    assert cfg["masked_key"] == "••••••••••••"
    assert fake_gm_key not in json.dumps(cfg)

    with TestClient(app) as client:
        headers = _login_headers(client)

        monkeypatch.setattr(settings, "GOOGLE_MAPS_API_KEY", "")
        r_unconf = client.get("/api/location/search?q=Mysuru", headers=headers)
        assert r_unconf.status_code == 200
        assert r_unconf.json()["configured"] is False

        monkeypatch.setattr(settings, "GOOGLE_MAPS_API_KEY", fake_gm_key)
        isvc._GOOGLE_NEARBY_CACHE.clear()

        mock_search_resp = MagicMock(
            status_code=200,
            json=lambda: {
                "places": [
                    {
                        "displayName": {"text": "Mysuru Palace"},
                        "formattedAddress": "Agrahara, Mysuru, Karnataka",
                        "primaryTypeDisplayName": {"text": "Historical Place"},
                        "location": {"latitude": 12.305163, "longitude": 76.655175},
                    }
                ]
            },
        )
        mock_nearby_resp = MagicMock(
            status_code=200,
            json=lambda: {
                "places": [
                    {
                        "displayName": {"text": "City Bus Station"},
                        "shortFormattedAddress": "SH 88, Agrahara, Mysuru",
                        "primaryTypeDisplayName": {"text": "Transit Station"},
                        "location": {"latitude": 12.3085, "longitude": 76.6538},
                    }
                ]
            },
        )
        mock_client = MagicMock()
        mock_client.post = AsyncMock(side_effect=[mock_search_resp, mock_nearby_resp])

        with patch.object(isvc, "get_async_http_client", return_value=mock_client):
            r_s = client.get("/api/location/search?q=Mysuru", headers=headers)
            assert r_s.status_code == 200
            assert r_s.json()["results"][0]["name"] == "Mysuru Palace"
            assert fake_gm_key not in r_s.text

            r_n = client.get("/api/location/nearby?lat=12.3051&lon=76.6553&radius_m=400", headers=headers)
            assert r_n.status_code == 200
            assert r_n.json()["count"] == 1
            assert r_n.json()["area_label"] == "Agrahara, Mysuru"
            assert fake_gm_key not in r_n.text

        # Google Maps JS SDK bootstrap config (authenticated only, never in static frontend source)
        monkeypatch.setattr(settings, "GOOGLE_MAPS_JS_API_KEY", "")
        r_js_unconf = client.get("/api/location/maps-js-config", headers=headers)
        assert r_js_unconf.status_code == 200
        assert r_js_unconf.json()["enabled"] is False
        assert r_js_unconf.json()["script_url"] is None

        r_js_unauth = client.get("/api/location/maps-js-config")
        assert r_js_unauth.status_code == 401

        fake_js_key = "AIza" + "_js_unit_test_dummy"
        monkeypatch.setattr(settings, "GOOGLE_MAPS_JS_API_KEY", fake_js_key)
        r_js_ok = client.get("/api/location/maps-js-config", headers=headers)
        assert r_js_ok.status_code == 200
        assert r_js_ok.json()["enabled"] is True
        assert r_js_ok.json()["libraries"] == ["places"]
        assert r_js_ok.json()["script_url"] == "/api/location/maps-js-sdk"
        assert fake_js_key not in r_js_ok.text

        r_sdk_unauth = client.get("/api/location/maps-js-sdk")
        assert r_sdk_unauth.status_code == 401

        mock_sdk_resp = MagicMock(status_code=200, text="window.google={maps:{}};initMap();")
        mock_sdk_client = MagicMock()
        mock_sdk_client.get = AsyncMock(return_value=mock_sdk_resp)
        with patch.object(isvc, "get_async_http_client", return_value=mock_sdk_client):
            r_sdk_ok = client.get("/api/location/maps-js-sdk", headers=headers)
            assert r_sdk_ok.status_code == 200
            assert "application/javascript" in r_sdk_ok.headers["content-type"]
            assert fake_js_key not in r_sdk_ok.text

        # Verify exception secret redaction scrubs query credentials and secret tokens
        leaked_err = f"ConnectError for https://api.geoapify.com/v1/geocode?apiKey={fake_js_key}&token={fake_gm_key}"
        redacted = isvc._redact_secrets(leaked_err)
        assert fake_js_key not in redacted
        assert fake_gm_key not in redacted
        assert "[REDACTED]" in redacted


def test_geoapify_geocoding_reverse_places_and_ip_locate(monkeypatch):
    from backend.main import app

    monkeypatch.setattr(settings, "GOOGLE_MAPS_API_KEY", "")
    monkeypatch.setattr(settings, "GEOAPIFY_API_KEY", "")
    assert isvc.validate_geoapify_config(live=False)["status"] == "optional_not_configured"

    fake_ga_key = "geoapify_unit_test_dummy_hex"
    monkeypatch.setattr(settings, "GEOAPIFY_API_KEY", fake_ga_key)
    cfg = isvc.validate_geoapify_config(live=False)
    assert cfg["configured"] is True
    assert cfg["masked_key"] == "••••••••••••"
    assert fake_ga_key not in json.dumps(cfg)

    with TestClient(app) as client:
        headers = _login_headers(client)
        isvc._GOOGLE_NEARBY_CACHE.clear()

        mock_search = MagicMock(
            status_code=200,
            json=lambda: {
                "results": [
                    {
                        "formatted": "38 Upper Montagu Street, London, W1H 1LJ, United Kingdom",
                        "name": "38 Upper Montagu Street",
                        "result_type": "building",
                        "lat": 51.52016,
                        "lon": -0.16031,
                    }
                ]
            },
        )
        mock_reverse = MagicMock(
            status_code=200,
            json=lambda: {
                "results": [
                    {
                        "formatted": "Mysore Palace, Vani Vilas, Mysuru",
                        "suburb": "Vani Vilas",
                        "city": "Mysuru",
                        "state": "Karnataka",
                        "country": "India",
                    }
                ]
            },
        )
        mock_places = MagicMock(
            status_code=200,
            json=lambda: {
                "features": [
                    {
                        "properties": {
                            "name": "Central Library",
                            "formatted": "Central Library, Mysuru",
                            "categories": ["education.library"],
                        },
                        "geometry": {"type": "Point", "coordinates": [76.655, 12.306]},
                    }
                ]
            },
        )
        mock_ip = MagicMock(
            status_code=200,
            json=lambda: {
                "city": {"name": "Mysuru"},
                "state": {"name": "Karnataka"},
                "country": {"name": "India"},
                "location": {"latitude": 12.2958, "longitude": 76.6394},
            },
        )

        async def dispatch_get(url, **kwargs):
            if "geocode/search" in url:
                return mock_search
            if "geocode/reverse" in url:
                return mock_reverse
            if "v2/places" in url:
                return mock_places
            return mock_ip

        mock_client = MagicMock()
        mock_client.get = AsyncMock(side_effect=dispatch_get)

        with patch.object(isvc, "get_async_http_client", return_value=mock_client):
            r_s = client.get("/api/location/search?q=Upper+Montagu+Street", headers=headers)
            assert r_s.status_code == 200
            assert r_s.json()["results"][0]["lat"] == pytest.approx(51.52016)
            assert fake_ga_key not in r_s.text

            r_rev = client.get("/api/location/reverse?lat=12.3051&lon=76.6553", headers=headers)
            assert r_rev.status_code == 200
            assert r_rev.json()["label"] == "Vani Vilas, Mysuru"
            assert fake_ga_key not in r_rev.text

            r_near = client.get("/api/location/nearby?lat=12.3051&lon=76.6553&radius_m=450", headers=headers)
            assert r_near.status_code == 200
            assert r_near.json()["count"] == 1
            assert r_near.json()["area_label"] == "Vani Vilas, Mysuru"
            assert fake_ga_key not in r_near.text

            r_ip = client.get("/api/location/ip-locate", headers={**headers, "X-Forwarded-For": "49.205.0.1"})
            assert r_ip.status_code == 200
            assert r_ip.json()["label"] == "Mysuru, Karnataka"
            assert fake_ga_key not in r_ip.text


def test_zip_slip_zipbomb_and_trusted_model_guards(tmp_path):
    import zipfile
    import numpy as np
    from core_pipeline.classification import FEATURE_NAMES, SegmentClassifier, train_random_forest_classifier
    from core_pipeline.preprocessing import load_and_reproject_vector, safe_extract_zip

    # 1. ZipSlip traversal entry rejected
    evil_zip = tmp_path / "evil_traversal.zip"
    with zipfile.ZipFile(evil_zip, "w") as zf:
        zf.writestr("../../outside_evil.shp", b"bad")
    with pytest.raises(ValueError, match="traversal"):
        safe_extract_zip(evil_zip, tmp_path / "out_trav")
    with pytest.raises(ValueError, match="traversal"):
        load_and_reproject_vector(evil_zip, "EPSG:32643")

    # 2. POSIX symlink ZIP entry rejected
    sym_zip = tmp_path / "evil_symlink.zip"
    with zipfile.ZipFile(sym_zip, "w") as zf:
        info = zipfile.ZipInfo("link.shp")
        info.create_system = 3
        info.external_attr = 0o120777 << 16
        zf.writestr(info, b"/etc/passwd")
    with pytest.raises(ValueError, match="symlink"):
        safe_extract_zip(sym_zip, tmp_path / "out_sym")

    # 3. Uncompressed ZipBomb size cap enforced
    bomb_zip = tmp_path / "bomb.zip"
    with zipfile.ZipFile(bomb_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("big.txt", b"A" * 4096)
    with pytest.raises(ValueError, match="uncompressed size"):
        safe_extract_zip(bomb_zip, tmp_path / "out_bomb", max_total_bytes=512)

    # 4. SegmentClassifier validates trusted .joblib extension & payload
    non_joblib = tmp_path / "model.pkl"
    non_joblib.write_bytes(b"not-a-joblib")
    with pytest.raises(ValueError, match="Untrusted or invalid"):
        SegmentClassifier(model_path=str(non_joblib))

    # Valid trained checkpoint inside tmp_path loads cleanly
    rng = np.random.default_rng(7)
    X = rng.normal(0.5, 0.1, size=(24, len(FEATURE_NAMES))).astype(np.float32)
    y = np.array(["building"] * 12 + ["road"] * 12)
    model_file = tmp_path / "valid_rf.joblib"
    train_random_forest_classifier(X, y, model_file, version_name="guard_test_rf", n_estimators=20)
    loaded = SegmentClassifier(model_path=str(model_file))
    assert loaded.model_source == "user_trained_artifact"
    assert loaded.model_version == "guard_test_rf"
