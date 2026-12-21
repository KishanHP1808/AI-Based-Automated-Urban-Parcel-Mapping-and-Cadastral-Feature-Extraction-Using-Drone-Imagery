"""Authentication, Firebase session sync, device history & system capability endpoints."""

from __future__ import annotations

import logging
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from fastapi.security import OAuth2PasswordRequestForm
from pydantic import BaseModel, EmailStr
from sqlalchemy import func
from sqlalchemy.orm import Session

from core_pipeline.config import LEGAL_DISCLAIMER, BoundaryState, detect_hardware

from ..db.database import IS_POSTGRES, get_db
from ..db.models import User
from ..services.auth_service import (
    create_access_token,
    ensure_seed_user,
    get_account_and_device_history,
    get_current_user,
    hash_password,
    perform_auto_login,
    record_device_and_history,
    revoke_device_session,
    serialize_user,
    set_device_auto_login,
    sync_or_get_local_user,
    verify_password,
)
from ..services.firebase_service import (
    firebase_sign_in,
    firebase_sign_up,
    firebase_verify_id_token,
    is_firebase_auth_configured,
    is_firebase_ready,
    validate_firebase_config,
)
from ..settings import is_placeholder_value, settings

router = APIRouter(tags=["auth-system"])
logger = logging.getLogger(__name__)


class DeviceContextMixin(BaseModel):
    device_id: Optional[str] = None
    device_name: Optional[str] = None
    platform: Optional[str] = None
    browser: Optional[str] = None
    remember_device: bool = True


class RegisterRequest(DeviceContextMixin):
    email: EmailStr
    full_name: str
    password: str


class LoginRequest(DeviceContextMixin):
    email: EmailStr
    password: str


class FirebaseExchangeRequest(DeviceContextMixin):
    id_token: str


class AutoLoginRequest(BaseModel):
    device_id: str
    device_token: str
    device_name: Optional[str] = None
    platform: Optional[str] = None
    browser: Optional[str] = None


class LogoutRequest(BaseModel):
    device_id: Optional[str] = None
    device_name: Optional[str] = None
    platform: Optional[str] = None
    browser: Optional[str] = None


class ToggleDeviceAutoLoginRequest(BaseModel):
    device_id: str
    enabled: bool
    device_name: Optional[str] = None
    platform: Optional[str] = None
    browser: Optional[str] = None


def _ensure_firebase_valid_or_503() -> None:
    cfg = validate_firebase_config(live=False)
    if cfg["valid"] is False:
        raise HTTPException(status_code=503, detail=cfg["message"])


def _complete_auth_response(
    db: Session,
    user: User,
    *,
    event_type: str,
    auth_backend: str,
    request: Request,
    device_id: Optional[str] = None,
    device_name: Optional[str] = None,
    platform: Optional[str] = None,
    browser: Optional[str] = None,
    remember_device: bool = True,
    firebase_uid: Optional[str] = None,
) -> dict:
    dev_meta = record_device_and_history(
        db,
        user,
        event_type=event_type,
        auth_backend=auth_backend,
        request=request,
        device_id=device_id,
        device_name=device_name,
        platform=platform,
        browser=browser,
        remember_device=remember_device,
        firebase_uid=firebase_uid,
        success=True,
    )
    token = create_access_token(user.id, user.email, full_name=user.full_name, role=user.role)
    return {
        "access_token": token,
        "token_type": "bearer",
        "device_id": dev_meta["device_id"],
        "device_token": dev_meta["device_token"],
        "auto_login_enabled": dev_meta["auto_login_enabled"],
        "auth_backend": auth_backend,
        "firestore_synced": dev_meta["firestore_synced"],
        "user": serialize_user(user),
    }


def _authenticate_credentials(
    db: Session,
    *,
    email: str,
    password: str,
    request: Request,
    device_id: Optional[str] = None,
    device_name: Optional[str] = None,
    platform: Optional[str] = None,
    browser: Optional[str] = None,
    remember_device: bool = True,
) -> dict:
    email_norm = email.strip().lower()
    if db.query(User.id).first() is None:
        ensure_seed_user(db)

    local_user = db.query(User).filter(func.lower(User.email) == email_norm).first()

    if settings.FIREBASE_ENABLED:
        _ensure_firebase_valid_or_503()
        try:
            fb = firebase_sign_in(email_norm, password)
            user = sync_or_get_local_user(
                db, fb["email"], fb["full_name"], password_for_local_cache=password
            )
            return _complete_auth_response(
                db,
                user,
                event_type="login",
                auth_backend="firebase",
                request=request,
                device_id=device_id,
                device_name=device_name,
                platform=platform,
                browser=browser,
                remember_device=remember_device,
                firebase_uid=fb["firebase_uid"],
            )
        except HTTPException as fb_exc:
            # Seamless fallback: unless Firebase explicitly disabled or rate-limited the account,
            # allow verified local credentials (e.g. seeded analyst or Email Enumeration Protection) smoothly.
            can_fallback = fb_exc.status_code not in {403, 429}
            if can_fallback and local_user and verify_password(password, local_user.hashed_password):
                return _complete_auth_response(
                    db,
                    local_user,
                    event_type="login",
                    auth_backend="local_db",
                    request=request,
                    device_id=device_id,
                    device_name=device_name,
                    platform=platform,
                    browser=browser,
                    remember_device=remember_device,
                )
            raise

    if local_user and verify_password(password, local_user.hashed_password):
        return _complete_auth_response(
            db,
            local_user,
            event_type="login",
            auth_backend="local_db",
            request=request,
            device_id=device_id,
            device_name=device_name,
            platform=platform,
            browser=browser,
            remember_device=remember_device,
        )

    # Automatic fallback to Firebase Identity Toolkit when local DB misses user (e.g. ephemeral /tmp)
    if is_firebase_auth_configured():
        try:
            fb = firebase_sign_in(email_norm, password)
            user = sync_or_get_local_user(
                db, fb["email"], fb["full_name"], password_for_local_cache=password
            )
            return _complete_auth_response(
                db,
                user,
                event_type="login",
                auth_backend="firebase",
                request=request,
                device_id=device_id,
                device_name=device_name,
                platform=platform,
                browser=browser,
                remember_device=remember_device,
                firebase_uid=fb["firebase_uid"],
            )
        except HTTPException as exc:
            logger.debug("Firebase login fallback to local credential verification: %s", exc.detail)

    if local_user:
        record_device_and_history(
            db,
            local_user,
            event_type="failed_login",
            auth_backend="local_db",
            request=request,
            device_id=device_id,
            device_name=device_name,
            platform=platform,
            browser=browser,
            remember_device=False,
            success=False,
        )
    raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Incorrect email or password.")


@router.get("/api/auth/config")
def auth_config():
    """Return non-secret authentication database configuration for the sign-in screen."""
    fb_cfg = validate_firebase_config(live=False)
    return {
        "firebase_enabled": bool(settings.FIREBASE_ENABLED),
        "firebase_ready": is_firebase_ready(),
        "auth_backend": "firebase" if is_firebase_ready() else "local_db",
        "device_session_expire_days": settings.DEVICE_SESSION_EXPIRE_DAYS,
        "status_message": fb_cfg["message"],
    }


@router.post("/api/auth/register")
def register(req: RegisterRequest, request: Request, db: Session = Depends(get_db)):
    email_norm = req.email.strip().lower()
    if settings.FIREBASE_ENABLED:
        _ensure_firebase_valid_or_503()
        fb = firebase_sign_up(email_norm, req.password, req.full_name)
        user = sync_or_get_local_user(
            db, fb["email"], fb["full_name"], password_for_local_cache=req.password
        )
        return _complete_auth_response(
            db,
            user,
            event_type="register",
            auth_backend="firebase",
            request=request,
            device_id=req.device_id,
            device_name=req.device_name,
            platform=req.platform,
            browser=req.browser,
            remember_device=req.remember_device,
            firebase_uid=fb["firebase_uid"],
        )

    if db.query(User).filter(func.lower(User.email) == email_norm).first():
        raise HTTPException(status_code=400, detail="Email is already registered.")
    user = User(
        email=email_norm,
        full_name=req.full_name,
        hashed_password=hash_password(req.password),
        role="analyst",
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    return _complete_auth_response(
        db,
        user,
        event_type="register",
        auth_backend="local_db",
        request=request,
        device_id=req.device_id,
        device_name=req.device_name,
        platform=req.platform,
        browser=req.browser,
        remember_device=req.remember_device,
    )


@router.post("/api/auth/firebase-exchange")
def firebase_exchange(req: FirebaseExchangeRequest, request: Request, db: Session = Depends(get_db)):
    """Exchange a valid client-side Firebase ID token for an app JWT + device session."""
    fb = firebase_verify_id_token(req.id_token)
    user = sync_or_get_local_user(db, fb["email"], fb["full_name"])
    return _complete_auth_response(
        db,
        user,
        event_type="login",
        auth_backend="firebase",
        request=request,
        device_id=req.device_id,
        device_name=req.device_name,
        platform=req.platform,
        browser=req.browser,
        remember_device=req.remember_device,
        firebase_uid=fb["firebase_uid"],
    )


@router.post("/api/auth/login")
def login(request: Request, form_data: OAuth2PasswordRequestForm = Depends(), db: Session = Depends(get_db)):
    return _authenticate_credentials(
        db,
        email=form_data.username,
        password=form_data.password,
        request=request,
        remember_device=False,
    )


@router.post("/api/auth/login-json")
def login_json(req: LoginRequest, request: Request, db: Session = Depends(get_db)):
    return _authenticate_credentials(
        db,
        email=req.email,
        password=req.password,
        request=request,
        device_id=req.device_id,
        device_name=req.device_name,
        platform=req.platform,
        browser=req.browser,
        remember_device=req.remember_device,
    )


@router.post("/api/auth/auto-login")
def auto_login(req: AutoLoginRequest, request: Request, db: Session = Depends(get_db)):
    """Restore an authenticated session automatically from a remembered browser device token."""
    return perform_auto_login(
        db,
        device_id=req.device_id,
        device_token=req.device_token,
        request=request,
        device_name=req.device_name,
        platform=req.platform,
        browser=req.browser,
    )


@router.post("/api/auth/logout")
def logout(
    req: LogoutRequest,
    request: Request,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Explicitly sign out on this device (disables auto-login while preserving audit history)."""
    return revoke_device_session(
        db,
        current_user,
        device_id=req.device_id or "",
        event_type="logout",
        request=request,
        device_name=req.device_name,
        platform=req.platform,
        browser=req.browser,
    )


@router.get("/api/auth/me")
def me(current_user: User = Depends(get_current_user)):
    return serialize_user(current_user)


@router.get("/api/auth/history")
def auth_history(
    device_id: Optional[str] = Query(default=None),
    limit: int = Query(default=30, ge=1, le=100),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Return known devices and chronological login history for the active account."""
    return get_account_and_device_history(
        db,
        current_user,
        current_device_id=device_id,
        limit=limit,
    )


@router.patch("/api/auth/devices/current")
def toggle_current_device_auto_login(
    req: ToggleDeviceAutoLoginRequest,
    request: Request,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Enable or disable automatic sign-in on the caller's current device."""
    return set_device_auto_login(
        db,
        current_user,
        device_id=req.device_id,
        enabled=req.enabled,
        request=request,
        device_name=req.device_name,
        platform=req.platform,
        browser=req.browser,
    )


@router.post("/api/auth/devices/{device_id}/revoke")
def revoke_device(
    device_id: str,
    request: Request,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Revoke automatic sign-in permissions for a previously logged-in device."""
    return revoke_device_session(
        db,
        current_user,
        device_id=device_id,
        event_type="device_revoked",
        request=request,
    )


@router.get("/api/system/hardware")
def system_hardware():
    hw = detect_hardware(settings.SAM_CHECKPOINT_PATH, settings.DRONE_DETECTOR_PATH)
    mt_key = settings.MAPTILER_API_KEY.strip()
    return {
        "hardware": hw.model_dump(),
        "boundary_states": [s.value for s in BoundaryState],
        "legal_disclaimer": LEGAL_DISCLAIMER,
        "default_target_crs": settings.DEFAULT_TARGET_CRS,
        "database_backend": "postgresql_postgis" if IS_POSTGRES else "sqlite_fallback",
        "maptiler_configured": bool(mt_key and not is_placeholder_value(mt_key)),
        "firebase_enabled": bool(settings.FIREBASE_ENABLED),
        "auth_backend": "firebase" if is_firebase_ready() else "local_db",
    }
