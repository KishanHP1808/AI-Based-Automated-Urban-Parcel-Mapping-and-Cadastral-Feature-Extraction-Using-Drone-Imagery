"""Firebase Authentication (Identity Toolkit) & Cloud Firestore REST integration.

Keeps all Firebase keys and service-account credentials strictly server-side in .env.
When FIREBASE_ENABLED=false, the local SQLite/PostGIS database handles authentication
and device/account login history seamlessly without external dependencies.
"""

from __future__ import annotations

import json
import logging
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx
import jwt
from fastapi import HTTPException

from ..settings import is_placeholder_value, mask_secret, redact_secrets, settings

logger = logging.getLogger(__name__)

_FS_TOKEN_CACHE: Dict[str, Any] = {"token": None, "expires_at": 0.0, "sa_path": None}

_FIREBASE_ERROR_MAP = {
    "EMAIL_EXISTS": (400, "Email is already registered in Firebase."),
    "INVALID_EMAIL": (400, "Invalid email address format."),
    "WEAK_PASSWORD": (400, "Password must be at least 6 characters for Firebase authentication."),
    "EMAIL_NOT_FOUND": (401, "No Firebase account found for this email."),
    "INVALID_PASSWORD": (401, "Incorrect email or password."),
    "INVALID_LOGIN_CREDENTIALS": (401, "Incorrect email or password."),
    "USER_DISABLED": (403, "This Firebase account has been disabled."),
    "TOO_MANY_ATTEMPTS_TRY_LATER": (429, "Too many login attempts; please wait and try again."),
    "API_KEY_INVALID": (502, "FIREBASE_WEB_API_KEY is invalid. Check your Firebase project settings in .env."),
}


def _clean(val: Optional[str]) -> str:
    return (val or "").strip()


def _safe_doc_id(raw: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_.-]", "_", raw)[:120] or "default"


def _load_service_account_dict() -> Optional[Dict[str, Any]]:
    raw_json = _clean(getattr(settings, "FIREBASE_SERVICE_ACCOUNT_JSON", ""))
    if raw_json and not is_placeholder_value(raw_json):
        return json.loads(raw_json)
    sa_path = _clean(settings.FIREBASE_SERVICE_ACCOUNT_PATH)
    if sa_path:
        p = Path(sa_path)
        if not p.is_file():
            raise FileNotFoundError(f"FIREBASE_SERVICE_ACCOUNT_PATH not found at '{sa_path}'")
        return json.loads(p.read_text(encoding="utf-8"))
    return None


def validate_firebase_config(live: bool = False) -> Dict[str, Any]:
    """Validate Firebase Auth + optional Cloud Firestore configuration and live connectivity."""
    project_id = _clean(settings.FIREBASE_PROJECT_ID)
    web_key = _clean(settings.FIREBASE_WEB_API_KEY)
    sa_path = _clean(settings.FIREBASE_SERVICE_ACCOUNT_PATH)
    sa_json = _clean(getattr(settings, "FIREBASE_SERVICE_ACCOUNT_JSON", ""))
    any_set = bool(settings.FIREBASE_ENABLED or project_id or web_key or sa_path or sa_json)

    if not any_set:
        return {
            "key": "firebase",
            "name": "Firebase Auth & Firestore DB",
            "required": False,
            "configured": False,
            "valid": None,
            "status": "optional_not_configured",
            "message": (
                "Firebase is optional and disabled. Local SQLite/PostGIS database handles logins, "
                "auto-login sessions, and device/account history; set FIREBASE_ENABLED=true and FIREBASE_* in .env to use Firebase."
            ),
            "masked_key": None,
            "details": {"enabled": False},
        }

    issues: List[str] = []
    if settings.FIREBASE_ENABLED:
        if not project_id or is_placeholder_value(project_id):
            issues.append("FIREBASE_PROJECT_ID is required when FIREBASE_ENABLED=true")
        if not web_key or is_placeholder_value(web_key):
            issues.append("FIREBASE_WEB_API_KEY is required when FIREBASE_ENABLED=true")

    sa_email = None
    has_sa = bool(sa_path or (sa_json and not is_placeholder_value(sa_json)))
    if has_sa:
        try:
            sa_data = _load_service_account_dict() or {}
            sa_email = sa_data.get("client_email")
            if not sa_email or not sa_data.get("private_key"):
                issues.append("Firebase service-account JSON must include 'client_email' and 'private_key'")
            if project_id and sa_data.get("project_id") and sa_data.get("project_id") != project_id:
                issues.append("FIREBASE_PROJECT_ID does not match 'project_id' in the service-account JSON")
        except Exception as exc:
            issues.append(f"Firebase service-account JSON could not be parsed ({redact_secrets(exc)})")

    if issues:
        return {
            "key": "firebase",
            "name": "Firebase Auth & Firestore DB",
            "required": False,
            "configured": True,
            "valid": False,
            "status": "misconfigured",
            "message": "; ".join(issues) + ".",
            "masked_key": mask_secret(web_key) if web_key and not is_placeholder_value(web_key) else None,
            "details": {"enabled": settings.FIREBASE_ENABLED, "project_id": project_id or None},
        }

    status = "configured" if settings.FIREBASE_ENABLED else "configured_disabled"
    valid: Optional[bool] = True if not live else None
    fs_note = " (Firestore synced)" if has_sa else " (Auth enabled; Firestore history optional)"
    msg = (
        f"Firebase Auth configured for project '{project_id}'{fs_note}."
        if settings.FIREBASE_ENABLED
        else "Firebase credentials present (FIREBASE_ENABLED=false; local auth primary with Firebase fallback)."
    )

    if live and settings.FIREBASE_ENABLED:
        try:
            _probe_firebase_web_key(web_key)
            if has_sa:
                token = _get_firestore_access_token()
                _probe_firestore(project_id, token)
            valid = True
            status = "active"
            msg = f"Firebase Auth verified for project '{project_id}'{fs_note}."
        except HTTPException as exc:
            valid = False
            status = "invalid_credentials"
            msg = str(exc.detail)
        except Exception as exc:
            valid = False
            status = "unreachable"
            msg = f"Firebase verification failed ({redact_secrets(str(exc))})."

    return {
        "key": "firebase",
        "name": "Firebase Auth & Firestore DB",
        "required": False,
        "configured": True,
        "valid": valid,
        "status": status,
        "message": msg,
        "masked_key": mask_secret(web_key) if web_key else None,
        "details": {
            "enabled": settings.FIREBASE_ENABLED,
            "project_id": project_id or None,
            "database_id": settings.FIREBASE_DATABASE_ID,
            "firestore_configured": has_sa,
            "service_account": sa_email,
        },
    }


def is_firebase_auth_configured() -> bool:
    """Return True whenever a valid Firebase Web API Key is present (usable primary or fallback)."""
    web_key = _clean(settings.FIREBASE_WEB_API_KEY)
    return bool(web_key and not is_placeholder_value(web_key))


def is_firestore_ready() -> bool:
    """Return True when Firebase is enabled and service-account credentials exist for Cloud Firestore."""
    if not is_firebase_ready():
        return False
    sa_path = _clean(settings.FIREBASE_SERVICE_ACCOUNT_PATH)
    sa_json = _clean(getattr(settings, "FIREBASE_SERVICE_ACCOUNT_JSON", ""))
    return bool((sa_path and Path(sa_path).is_file()) or (sa_json and not is_placeholder_value(sa_json)))


def is_firebase_ready() -> bool:
    """Return True only when FIREBASE_ENABLED=true and config passes non-network checks."""
    if not settings.FIREBASE_ENABLED:
        return False
    cfg = validate_firebase_config(live=False)
    return bool(cfg["configured"] and cfg["valid"] is not False)


def _require_firebase_ready() -> Tuple[str, str]:
    web_key = _clean(settings.FIREBASE_WEB_API_KEY)
    project_id = _clean(settings.FIREBASE_PROJECT_ID)
    if settings.FIREBASE_ENABLED:
        cfg = validate_firebase_config(live=False)
        if cfg["valid"] is False:
            raise HTTPException(status_code=503, detail=cfg["message"])
    elif not web_key or is_placeholder_value(web_key):
        raise HTTPException(status_code=503, detail="FIREBASE_WEB_API_KEY is not configured.")
    return project_id, web_key


def _probe_firebase_web_key(web_key: str) -> None:
    url = f"https://identitytoolkit.googleapis.com/v1/accounts:lookup?key={web_key}"
    with httpx.Client(timeout=8.0) as client:
        resp = client.post(url, json={"idToken": "probe_validation_token"})
    body = resp.json() if resp.content else {}
    err_msg = ((body.get("error") or {}).get("message") or "").upper()
    if "API_KEY_INVALID" in err_msg:
        raise HTTPException(status_code=502, detail="FIREBASE_WEB_API_KEY was rejected by Firebase Identity Toolkit.")
    if resp.status_code >= 500:
        raise HTTPException(status_code=502, detail=f"Firebase Identity Toolkit returned HTTP {resp.status_code}.")


def _probe_firestore(project_id: str, access_token: str) -> None:
    db_id = _clean(settings.FIREBASE_DATABASE_ID) or "(default)"
    url = f"https://firestore.googleapis.com/v1/projects/{project_id}/databases/{db_id}/documents/users?pageSize=1"
    with httpx.Client(timeout=8.0) as client:
        resp = client.get(url, headers={"Authorization": f"Bearer {access_token}"})
    if resp.status_code in {401, 403}:
        raise HTTPException(status_code=502, detail=f"Cloud Firestore denied access (HTTP {resp.status_code}). Check service-account IAM permissions.")
    if resp.status_code not in {200, 404}:
        raise HTTPException(status_code=502, detail=f"Cloud Firestore returned HTTP {resp.status_code}.")


def _get_firestore_access_token() -> str:
    sa_path = _clean(settings.FIREBASE_SERVICE_ACCOUNT_PATH)
    sa_json = _clean(getattr(settings, "FIREBASE_SERVICE_ACCOUNT_JSON", ""))
    cache_key = sa_json[:64] if sa_json else sa_path
    if not cache_key:
        raise HTTPException(status_code=503, detail="Firebase service account credentials are not configured.")

    now = time.time()
    if (
        _FS_TOKEN_CACHE["token"]
        and _FS_TOKEN_CACHE["sa_path"] == cache_key
        and now < _FS_TOKEN_CACHE["expires_at"] - 60
    ):
        return _FS_TOKEN_CACHE["token"]

    try:
        sa = _load_service_account_dict()
    except FileNotFoundError:
        raise HTTPException(status_code=503, detail="FIREBASE_SERVICE_ACCOUNT_PATH is missing or not found.")
    if not sa:
        raise HTTPException(status_code=503, detail="Firebase service account credentials are empty.")

    token_uri = sa.get("token_uri") or "https://oauth2.googleapis.com/token"
    assertion = jwt.encode(
        {
            "iss": sa["client_email"],
            "sub": sa["client_email"],
            "aud": token_uri,
            "scope": "https://www.googleapis.com/auth/datastore",
            "iat": int(now),
            "exp": int(now) + 3600,
        },
        sa["private_key"],
        algorithm="RS256",
    )
    with httpx.Client(timeout=10.0) as client:
        resp = client.post(
            token_uri,
            data={
                "grant_type": "urn:ietf:params:oauth:grant-type:jwt-bearer",
                "assertion": assertion,
            },
        )
    if resp.status_code != 200:
        raise HTTPException(status_code=502, detail=f"Failed to obtain Google OAuth2 token for Firestore (HTTP {resp.status_code}).")
    payload = resp.json()
    access_token = payload["access_token"]
    _FS_TOKEN_CACHE.update(
        {
            "token": access_token,
            "expires_at": now + int(payload.get("expires_in", 3600)),
            "sa_path": cache_key,
        }
    )
    return access_token


def _identity_request(action: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    _, web_key = _require_firebase_ready()
    url = f"https://identitytoolkit.googleapis.com/v1/accounts:{action}?key={web_key}"
    try:
        with httpx.Client(timeout=10.0) as client:
            resp = client.post(url, json=payload)
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=f"Firebase Auth network error ({redact_secrets(str(exc))}).")

    data = resp.json() if resp.content else {}
    if resp.status_code == 200:
        return data

    raw_err = str((data.get("error") or {}).get("message") or "FIREBASE_AUTH_ERROR")
    code = raw_err.split(":")[0].strip().upper()
    status_code, friendly = _FIREBASE_ERROR_MAP.get(code, (400, f"Firebase authentication error: {raw_err}"))
    raise HTTPException(status_code=status_code, detail=friendly)


def firebase_sign_up(email: str, password: str, full_name: str) -> Dict[str, Any]:
    """Create a user in Firebase Auth and return UID + tokens."""
    data = _identity_request(
        "signUp",
        {"email": email, "password": password, "returnSecureToken": True},
    )
    uid = data["localId"]
    if full_name:
        try:
            _identity_request(
                "update",
                {"idToken": data["idToken"], "displayName": full_name, "returnSecureToken": False},
            )
        except HTTPException as exc:
            logger.debug("Optional Firebase profile displayName sync skipped for uid=%s: %s", uid, exc.detail)
    return {
        "firebase_uid": uid,
        "email": data.get("email", email),
        "full_name": full_name,
        "id_token": data.get("idToken"),
        "refresh_token": data.get("refreshToken"),
    }


def firebase_sign_in(email: str, password: str) -> Dict[str, Any]:
    """Authenticate an existing Firebase Auth user with email and password."""
    data = _identity_request(
        "signInWithPassword",
        {"email": email, "password": password, "returnSecureToken": True},
    )
    return {
        "firebase_uid": data["localId"],
        "email": data.get("email", email),
        "full_name": data.get("displayName") or email.split("@")[0],
        "id_token": data.get("idToken"),
        "refresh_token": data.get("refreshToken"),
    }


def firebase_verify_id_token(id_token: str) -> Dict[str, Any]:
    """Verify a client Firebase Auth ID token via Identity Toolkit accounts:lookup."""
    cleaned_tok = (id_token or "").strip()
    if not cleaned_tok:
        raise HTTPException(status_code=400, detail="Firebase id_token is required.")
    data = _identity_request("lookup", {"idToken": cleaned_tok})
    users = data.get("users") or []
    if not users:
        raise HTTPException(status_code=401, detail="Invalid or expired Firebase ID token.")
    fb_user = users[0]
    email = (fb_user.get("email") or "").strip().lower()
    if not email:
        raise HTTPException(status_code=400, detail="Firebase account has no email address.")
    return {
        "firebase_uid": fb_user.get("localId") or "",
        "email": email,
        "full_name": fb_user.get("displayName") or email.split("@")[0],
    }


def _to_fs_value(val: Any) -> Dict[str, Any]:
    if val is None:
        return {"nullValue": None}
    if isinstance(val, bool):
        return {"booleanValue": val}
    if isinstance(val, int):
        return {"integerValue": str(val)}
    if isinstance(val, float):
        return {"doubleValue": val}
    if isinstance(val, datetime):
        dt = val if val.tzinfo else val.replace(tzinfo=timezone.utc)
        return {"timestampValue": dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")}
    if isinstance(val, dict):
        return {"mapValue": {"fields": {k: _to_fs_value(v) for k, v in val.items()}}}
    return {"stringValue": str(val)}


def _from_fs_value(val: Dict[str, Any]) -> Any:
    if "nullValue" in val:
        return None
    if "booleanValue" in val:
        return bool(val["booleanValue"])
    if "integerValue" in val:
        return int(val["integerValue"])
    if "doubleValue" in val:
        return float(val["doubleValue"])
    if "timestampValue" in val:
        return val["timestampValue"]
    if "stringValue" in val:
        return val["stringValue"]
    if "mapValue" in val:
        return {k: _from_fs_value(v) for k, v in (val["mapValue"].get("fields") or {}).items()}
    return None


def _firestore_base_url(project_id: str) -> str:
    db_id = _clean(settings.FIREBASE_DATABASE_ID) or "(default)"
    return f"https://firestore.googleapis.com/v1/projects/{project_id}/databases/{db_id}/documents"


def _firestore_upsert_document(collection: str, doc_id: str, payload: Dict[str, Any]) -> None:
    if not is_firestore_ready():
        return
    project_id = _clean(settings.FIREBASE_PROJECT_ID)
    token = _get_firestore_access_token()
    url = f"{_firestore_base_url(project_id)}/{collection}/{_safe_doc_id(doc_id)}"
    body = {"fields": {k: _to_fs_value(v) for k, v in payload.items()}}
    with httpx.Client(timeout=8.0) as client:
        resp = client.patch(url, json=body, headers={"Authorization": f"Bearer {token}"})
    if resp.status_code not in {200, 201}:
        raise HTTPException(
            status_code=502,
            detail=f"Cloud Firestore write to '{collection}' failed (HTTP {resp.status_code}).",
        )


def _firestore_create_document(collection: str, payload: Dict[str, Any]) -> None:
    if not is_firestore_ready():
        return
    project_id = _clean(settings.FIREBASE_PROJECT_ID)
    token = _get_firestore_access_token()
    url = f"{_firestore_base_url(project_id)}/{collection}"
    body = {"fields": {k: _to_fs_value(v) for k, v in payload.items()}}
    with httpx.Client(timeout=8.0) as client:
        resp = client.post(url, json=body, headers={"Authorization": f"Bearer {token}"})
    if resp.status_code not in {200, 201}:
        raise HTTPException(
            status_code=502,
            detail=f"Cloud Firestore insert into '{collection}' failed (HTTP {resp.status_code}).",
        )


def sync_user_to_firestore(uid: str, user_data: Dict[str, Any]) -> None:
    """Persist user account metadata to Cloud Firestore 'users' collection."""
    _firestore_upsert_document("users", uid, user_data)


def sync_device_to_firestore(user_key: str, device_id: str, device_data: Dict[str, Any]) -> None:
    """Persist device session state to Cloud Firestore 'device_sessions' collection."""
    _firestore_upsert_document("device_sessions", f"{user_key}_{device_id}", device_data)


def record_login_event_to_firestore(event_data: Dict[str, Any]) -> None:
    """Append login/auto-login/logout event to Cloud Firestore 'login_history' collection."""
    _firestore_create_document("login_history", event_data)


def list_login_history_from_firestore(email: str, limit: int = 30) -> Optional[List[Dict[str, Any]]]:
    """Query recent login history events for an account from Cloud Firestore."""
    if not is_firestore_ready():
        return None
    try:
        project_id = _clean(settings.FIREBASE_PROJECT_ID)
        token = _get_firestore_access_token()
        url = f"{_firestore_base_url(project_id)}:runQuery"
        query = {
            "structuredQuery": {
                "from": [{"collectionId": "login_history"}],
                "where": {
                    "fieldFilter": {
                        "field": {"fieldPath": "email"},
                        "op": "EQUAL",
                        "value": {"stringValue": email},
                    }
                },
                "orderBy": [{"field": {"fieldPath": "created_at"}, "direction": "DESCENDING"}],
                "limit": limit,
            }
        }
        with httpx.Client(timeout=8.0) as client:
            resp = client.post(url, json=query, headers={"Authorization": f"Bearer {token}"})
        if resp.status_code != 200:
            return None
        rows: List[Dict[str, Any]] = []
        for item in resp.json():
            doc = item.get("document")
            if not doc:
                continue
            fields = {k: _from_fs_value(v) for k, v in (doc.get("fields") or {}).items()}
            fields["firestore_doc"] = doc.get("name", "").split("/")[-1]
            rows.append(fields)
        return rows
    except Exception as exc:
        logger.warning("Firestore login_history query skipped: %s", exc)
        return None
