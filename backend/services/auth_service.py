"""JWT authentication, password hashing, device sessions, and project-level authorization."""

from __future__ import annotations

import hashlib
import json
import logging
import secrets
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional
from urllib.parse import unquote

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import OAuth2PasswordBearer
import jwt
from jwt import PyJWTError
from passlib.context import CryptContext
from sqlalchemy import func
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from ..db.database import IS_POSTGRES, get_db
from ..db.models import DeviceSession, LoginHistory, Project, User
from ..settings import settings
from .firebase_service import (
    is_firebase_ready,
    is_firestore_ready,
    list_login_history_from_firestore,
    record_login_event_to_firestore,
    sync_device_to_firestore,
    sync_user_to_firestore,
)

logger = logging.getLogger(__name__)

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/auth/login")


def hash_password(password: str) -> str:
    return pwd_context.hash(password)


def verify_password(plain_password: str, hashed_password: str) -> bool:
    return pwd_context.verify(plain_password, hashed_password)


def create_access_token(
    user_id: int,
    email: str,
    expires_delta: Optional[timedelta] = None,
    *,
    full_name: Optional[str] = None,
    role: Optional[str] = None,
) -> str:
    expire = datetime.now(timezone.utc) + (
        expires_delta or timedelta(minutes=settings.JWT_EXPIRE_MINUTES)
    )
    to_encode: Dict[str, Any] = {"sub": str(user_id), "email": email, "exp": expire}
    if full_name:
        to_encode["full_name"] = full_name
    if role:
        to_encode["role"] = role
    return jwt.encode(to_encode, settings.SECRET_KEY, algorithm=settings.JWT_ALGORITHM)


def get_user_from_token(token: Optional[str], db: Session) -> Optional[User]:
    """Decode a JWT bearer/query token and return the active User, re-hydrating verified stateless sessions."""
    if not token:
        return None
    try:
        payload = jwt.decode(token, settings.SECRET_KEY, algorithms=[settings.JWT_ALGORITHM])
        user_id_str = payload.get("sub")
        if user_id_str is None:
            return None
        user_id = int(user_id_str)
    except (PyJWTError, ValueError):
        return None

    user = db.query(User).filter(User.id == user_id).first()
    email_claim = (payload.get("email") or "").strip().lower()
    if user is None and email_claim:
        user = db.query(User).filter(func.lower(User.email) == email_claim).first()
    if user is None and email_claim:
        user = sync_or_get_local_user(
            db,
            email=email_claim,
            full_name=str(payload.get("full_name") or email_claim.split("@")[0]),
            role=str(payload.get("role") or "analyst"),
        )
    if user is None or not user.is_active:
        return None
    return user


def get_current_user(
    token: str = Depends(oauth2_scheme),
    db: Session = Depends(get_db),
) -> User:
    credentials_exc = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid or expired authentication credentials.",
        headers={"WWW-Authenticate": "Bearer"},
    )
    user = get_user_from_token(token, db)
    if user is None:
        raise credentials_exc
    return user


def _parse_project_context_header(request: Optional[Request], project_id: int) -> Optional[Dict[str, Any]]:
    """Decode optional X-Project-Context header matching `project_id` for serverless recovery."""
    if request is None:
        return None
    raw = (request.headers.get("X-Project-Context") or "").strip()
    if not raw or len(raw) > 2048:
        return None
    try:
        parsed = json.loads(unquote(raw))
    except Exception:
        return None
    if not isinstance(parsed, dict):
        return None
    try:
        hdr_id = int(parsed.get("id"))
    except (TypeError, ValueError):
        return None
    if hdr_id != project_id:
        return None
    return {
        "name": str(parsed.get("name") or f"Study Area Project {project_id}").strip()[:200] or f"Study Area Project {project_id}",
        "study_area": str(parsed.get("study_area") or "Urban Cadastral Block").strip()[:200] or "Urban Cadastral Block",
        "location": str(parsed.get("location") or "Karnataka, India").strip()[:200] or "Karnataka, India",
        "target_crs": str(parsed.get("target_crs") or "EPSG:32643").strip().upper()[:32] or "EPSG:32643",
        "description": (str(parsed.get("description")).strip()[:1000] if parsed.get("description") else None),
    }


def ensure_default_project(db: Session, owner: User) -> Optional[Project]:
    """Ensure a ready-to-use default Project 1 exists on freshly initialized storage."""
    existing = db.query(Project).first()
    if existing:
        return existing
    project = Project(
        id=1,
        owner_id=owner.id,
        name="MIT-VTU Urban Block A — Default Study Area",
        study_area="Thandavapura & Bengaluru Ward",
        location="Karnataka, India",
        target_crs="EPSG:32643",
        description="Default study area ready for immediate UAV orthophoto uploads, GCP georeferencing, and 6-stage parcel extraction.",
        config_json={},
    )
    db.add(project)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        return db.query(Project).first()
    db.refresh(project)
    return project


def verify_project_access(
    project_id: int,
    user: User,
    db: Session,
    *,
    request: Optional[Request] = None,
    auto_recover: bool = True,
) -> Project:
    """Enforce project-level authorization, recovering missing projects on ephemeral SQLite workers."""
    project = db.query(Project).filter(Project.id == project_id).first()
    if project is None and auto_recover and not IS_POSTGRES:
        ctx = _parse_project_context_header(request, project_id)
        allow_fallback_1 = project_id == 1 and db.query(Project.id).first() is None
        if ctx is not None or allow_fallback_1:
            meta = ctx or {
                "name": "MIT-VTU Urban Block A — Default Study Area",
                "study_area": "Thandavapura & Bengaluru Ward",
                "location": "Karnataka, India",
                "target_crs": "EPSG:32643",
                "description": "Auto-recovered study area on ephemeral serverless storage.",
            }
            recovered = Project(
                id=project_id,
                owner_id=user.id,
                name=meta["name"],
                study_area=meta["study_area"],
                location=meta["location"],
                target_crs=meta["target_crs"],
                description=meta["description"],
                config_json={},
            )
            db.add(recovered)
            try:
                db.commit()
                db.refresh(recovered)
                project = recovered
                logger.info("Auto-recovered missing Project %s on ephemeral SQLite for user %s.", project_id, user.email)
            except IntegrityError:
                db.rollback()
                project = db.query(Project).filter(Project.id == project_id).first()

    if project is None:
        raise HTTPException(status_code=404, detail=f"Project {project_id} not found.")
    if project.owner_id != user.id and user.role != "admin":
        raise HTTPException(status_code=403, detail="Access denied for this project.")
    return project


def ensure_seed_user(db: Session) -> User:
    """Create the default analyst account (and default Project 1 on fresh cold DBs)."""
    existing = db.query(User).first()
    if existing:
        if db.query(Project.id).first() is None:
            ensure_default_project(db, existing)
        return existing
    user = User(
        email="analyst@mitvtu.edu.in",
        full_name="VTU Cadastral AI Analyst",
        hashed_password=hash_password("cadastral2026"),
        role="admin",
    )
    db.add(user)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        existing = db.query(User).filter(User.email == "analyst@mitvtu.edu.in").first() or db.query(User).first()
        if existing:
            ensure_default_project(db, existing)
            return existing
        raise
    db.refresh(user)
    ensure_default_project(db, user)
    return user


def serialize_user(user: User) -> Dict[str, Any]:
    """Return non-sensitive account summary fields for API responses."""
    return {
        "id": user.id,
        "email": user.email,
        "full_name": user.full_name,
        "role": user.role,
    }


def hash_device_token(raw_token: str) -> str:
    """Hash a persistent device auto-login secret before database storage."""
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def issue_device_token(
    *,
    user_id: Optional[int] = None,
    email: Optional[str] = None,
    full_name: Optional[str] = None,
    role: Optional[str] = None,
    device_id: Optional[str] = None,
) -> str:
    """Generate a high-entropy random secret or signed serverless-resilient device token."""
    if user_id is not None and email and device_id:
        expire = datetime.now(timezone.utc) + timedelta(days=settings.DEVICE_SESSION_EXPIRE_DAYS)
        payload = {
            "typ": "dev",
            "sub": str(user_id),
            "email": email,
            "full_name": full_name or email.split("@")[0],
            "role": role or "analyst",
            "dev": device_id,
            "jti": secrets.token_hex(8),
            "exp": expire,
        }
        return jwt.encode(payload, settings.SECRET_KEY, algorithm=settings.JWT_ALGORITHM)
    return secrets.token_urlsafe(32)


def _as_utc(dt: Optional[datetime]) -> Optional[datetime]:
    if dt is None:
        return None
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


def _iso_utc(dt: Optional[datetime]) -> Optional[str]:
    norm = _as_utc(dt)
    return norm.isoformat() if norm is not None else None


def _extract_client_ip(request: Optional[Request]) -> str:
    if request is None:
        return "unknown"
    forwarded = (request.headers.get("x-forwarded-for") or "").split(",")[0].strip()
    if forwarded:
        return forwarded[:64]
    if request.client and request.client.host:
        return str(request.client.host)[:64]
    return "unknown"


def _infer_device_name(
    device_name: Optional[str],
    platform: Optional[str],
    browser: Optional[str],
    user_agent: str,
) -> str:
    cleaned = (device_name or "").strip()
    if cleaned:
        return cleaned[:255]

    ua = user_agent or ""
    if not platform:
        for needle, label in (
            ("Windows", "Windows"),
            ("Mac OS X", "macOS"),
            ("Android", "Android"),
            ("iPhone", "iOS"),
            ("iPad", "iPadOS"),
            ("Linux", "Linux"),
        ):
            if needle in ua:
                platform = label
                break

    if not browser:
        for needle, label in (
            ("Edg/", "Edge"),
            ("Chrome/", "Chrome"),
            ("Firefox/", "Firefox"),
            ("Safari/", "Safari"),
        ):
            if needle in ua:
                browser = label
                break

    parts = [p for p in (browser, f"on {platform}" if platform else None) if p]
    return " ".join(parts)[:255] if parts else "Web Browser"


def _serialize_device(dev: DeviceSession, current_device_id: Optional[str] = None) -> Dict[str, Any]:
    return {
        "id": dev.id,
        "device_id": dev.device_id,
        "device_name": dev.device_name,
        "platform": dev.platform,
        "browser": dev.browser,
        "ip_address": dev.ip_address,
        "auth_provider": dev.auth_provider,
        "auto_login_enabled": bool(dev.auto_login_enabled and not dev.revoked),
        "revoked": bool(dev.revoked),
        "is_current": bool(current_device_id and dev.device_id == current_device_id),
        "last_seen_at": _iso_utc(dev.last_seen_at),
        "expires_at": _iso_utc(dev.expires_at),
        "created_at": _iso_utc(dev.created_at),
    }


def _serialize_history_event(ev: LoginHistory) -> Dict[str, Any]:
    return {
        "id": ev.id,
        "email": ev.email,
        "device_id": ev.device_id,
        "device_name": ev.device_name,
        "platform": ev.platform,
        "browser": ev.browser,
        "ip_address": ev.ip_address,
        "event_type": ev.event_type,
        "auth_backend": ev.auth_backend,
        "firebase_uid": ev.firebase_uid,
        "success": bool(ev.success),
        "created_at": _iso_utc(ev.created_at),
    }


def _try_firestore(fn: Any, *args: Any, **kwargs: Any) -> bool:
    """Best-effort Cloud Firestore replication when Firebase is active; logs warning on transient error."""
    if not is_firebase_ready():
        return False
    try:
        fn(*args, **kwargs)
        return True
    except Exception as exc:
        logger.warning("Firestore sync skipped (%s): %s", getattr(fn, "__name__", "sync"), exc)
        return False


def sync_or_get_local_user(
    db: Session,
    email: str,
    full_name: str,
    password_for_local_cache: Optional[str] = None,
    role: str = "analyst",
) -> User:
    """Ensure a corresponding local User row exists and refresh cached password/name when supplied."""
    email_norm = email.strip().lower()
    user = db.query(User).filter(func.lower(User.email) == email_norm).first()
    if user:
        changed = False
        if full_name and not user.full_name:
            user.full_name = full_name[:255]
            changed = True
        if password_for_local_cache:
            user.hashed_password = hash_password(password_for_local_cache)
            changed = True
        if changed:
            db.commit()
            db.refresh(user)
        return user

    user = User(
        email=email_norm,
        full_name=(full_name or email_norm.split("@")[0])[:255],
        hashed_password=hash_password(password_for_local_cache or secrets.token_urlsafe(24)),
        role=(role or "analyst")[:50],
    )
    db.add(user)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        existing = db.query(User).filter(func.lower(User.email) == email_norm).first()
        if existing:
            return existing
        raise
    db.refresh(user)
    return user


def record_device_and_history(
    db: Session,
    user: User,
    *,
    event_type: str,
    auth_backend: str,
    request: Optional[Request] = None,
    device_id: Optional[str] = None,
    device_name: Optional[str] = None,
    platform: Optional[str] = None,
    browser: Optional[str] = None,
    remember_device: bool = True,
    firebase_uid: Optional[str] = None,
    success: bool = True,
    rotate_device_token: bool = True,
) -> Dict[str, Any]:
    """Upsert trusted device session metadata, append login history, and mirror to Cloud Firestore."""
    dev_id = (device_id or "").strip()[:128] or f"dev_{secrets.token_hex(8)}"
    user_agent = (request.headers.get("user-agent") or "")[:500] if request else ""
    ip_address = _extract_client_ip(request)
    resolved_name = _infer_device_name(device_name, platform, browser, user_agent)
    now = datetime.now(timezone.utc)
    expires_at = now + timedelta(days=settings.DEVICE_SESSION_EXPIRE_DAYS)

    raw_device_token: Optional[str] = None
    session_obj: Optional[DeviceSession] = None

    if success and event_type != "logout":
        session_obj = (
            db.query(DeviceSession)
            .filter(DeviceSession.user_id == user.id, DeviceSession.device_id == dev_id)
            .first()
        )
        if remember_device and rotate_device_token:
            raw_device_token = issue_device_token(
                user_id=user.id,
                email=user.email,
                full_name=user.full_name,
                role=user.role,
                device_id=dev_id,
            )
            token_hash = hash_device_token(raw_device_token)
        elif session_obj and not rotate_device_token and remember_device:
            token_hash = session_obj.device_token_hash
        else:
            token_hash = hash_device_token(issue_device_token())

        if session_obj is None:
            session_obj = DeviceSession(
                user_id=user.id,
                device_id=dev_id,
                device_token_hash=token_hash,
                device_name=resolved_name,
                platform=platform,
                browser=browser,
                user_agent=user_agent,
                ip_address=ip_address,
                auth_provider=auth_backend,
                firebase_uid=firebase_uid,
                auto_login_enabled=bool(remember_device),
                revoked=False,
                last_seen_at=now,
                expires_at=expires_at,
            )
            db.add(session_obj)
        else:
            session_obj.device_token_hash = token_hash
            session_obj.device_name = resolved_name
            session_obj.platform = platform or session_obj.platform
            session_obj.browser = browser or session_obj.browser
            session_obj.user_agent = user_agent or session_obj.user_agent
            session_obj.ip_address = ip_address
            session_obj.auth_provider = auth_backend
            if firebase_uid:
                session_obj.firebase_uid = firebase_uid
            session_obj.auto_login_enabled = bool(remember_device)
            session_obj.revoked = False
            session_obj.last_seen_at = now
            session_obj.expires_at = expires_at

    history_row = LoginHistory(
        user_id=user.id,
        email=user.email,
        device_id=dev_id,
        device_name=resolved_name,
        platform=platform,
        browser=browser,
        ip_address=ip_address,
        event_type=event_type,
        auth_backend=auth_backend,
        firebase_uid=firebase_uid,
        success=success,
        created_at=now,
    )
    db.add(history_row)
    db.commit()

    firestore_synced = False
    if is_firestore_ready():
        user_key = firebase_uid or f"local_{user.id}"
        user_ok = True
        dev_ok = True
        if session_obj is not None:
            user_ok = _try_firestore(
                sync_user_to_firestore,
                user_key,
                {
                    "email": user.email,
                    "full_name": user.full_name,
                    "role": user.role,
                    "firebase_uid": firebase_uid,
                    "last_login_at": now,
                    "last_device_id": dev_id,
                },
            )
            dev_ok = _try_firestore(
                sync_device_to_firestore,
                user_key,
                dev_id,
                {
                    "email": user.email,
                    "device_id": dev_id,
                    "device_name": resolved_name,
                    "platform": platform or "",
                    "browser": browser or "",
                    "ip_address": ip_address,
                    "auth_provider": auth_backend,
                    "auto_login_enabled": bool(remember_device),
                    "revoked": False,
                    "last_seen_at": now,
                    "expires_at": expires_at,
                },
            )
        ev_ok = _try_firestore(
            record_login_event_to_firestore,
            {
                "email": user.email,
                "user_key": user_key,
                "device_id": dev_id,
                "device_name": resolved_name,
                "platform": platform or "",
                "browser": browser or "",
                "ip_address": ip_address,
                "event_type": event_type,
                "auth_backend": auth_backend,
                "firebase_uid": firebase_uid or "",
                "success": success,
                "created_at": now,
            },
        )
        firestore_synced = bool(user_ok and dev_ok and ev_ok)

    return {
        "device_id": dev_id,
        "device_token": raw_device_token,
        "device_name": resolved_name,
        "auto_login_enabled": bool(remember_device),
        "expires_at": expires_at.isoformat(),
        "firestore_synced": firestore_synced,
    }


def perform_auto_login(
    db: Session,
    *,
    device_id: str,
    device_token: str,
    request: Optional[Request] = None,
    device_name: Optional[str] = None,
    platform: Optional[str] = None,
    browser: Optional[str] = None,
) -> Dict[str, Any]:
    """Authenticate a returning browser automatically via persistent device_id + device_token."""
    dev_id = (device_id or "").strip()
    raw_tok = (device_token or "").strip()
    if not dev_id or not raw_tok:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Device auto-login credentials are missing.",
        )

    session_obj = (
        db.query(DeviceSession)
        .filter(DeviceSession.device_id == dev_id)
        .first()
    )
    if session_obj is None:
        # Serverless /tmp fallback: verify signed device JWT if this container lacks the DB row
        try:
            payload = jwt.decode(raw_tok, settings.SECRET_KEY, algorithms=[settings.JWT_ALGORITHM])
            email_claim = (payload.get("email") or "").strip().lower()
            if payload.get("typ") != "dev" or payload.get("dev") != dev_id or not email_claim:
                raise ValueError("Invalid device token claims")
            user = sync_or_get_local_user(
                db,
                email=email_claim,
                full_name=str(payload.get("full_name") or email_claim.split("@")[0]),
                role=str(payload.get("role") or "analyst"),
            )
            auth_backend = "firebase" if is_firebase_ready() else "local_db"
            meta = record_device_and_history(
                db,
                user,
                event_type="auto_login",
                auth_backend=auth_backend,
                request=request,
                device_id=dev_id,
                device_name=device_name,
                platform=platform,
                browser=browser,
                remember_device=True,
                success=True,
                rotate_device_token=False,
            )
            access_token = create_access_token(
                user.id, user.email, full_name=user.full_name, role=user.role
            )
            return {
                "access_token": access_token,
                "token_type": "bearer",
                "device_id": meta["device_id"],
                "device_token": raw_tok,
                "auto_login_enabled": True,
                "auth_backend": auth_backend,
                "firestore_synced": meta["firestore_synced"],
                "user": serialize_user(user),
            }
        except (PyJWTError, ValueError):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Recognized device session was not found. Please sign in again.",
            )

    if session_obj.device_token_hash != hash_device_token(raw_tok):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Recognized device session was not found. Please sign in again.",
        )
    if session_obj.revoked:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="This device session was signed out or revoked. Please sign in again.",
        )
    if not session_obj.auto_login_enabled:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Automatic login is disabled for this device.",
        )

    now = datetime.now(timezone.utc)
    expires_at = _as_utc(session_obj.expires_at)
    if expires_at is not None and expires_at <= now:
        session_obj.revoked = True
        db.commit()
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Saved device session has expired. Please sign in again.",
        )

    user = (
        db.query(User)
        .filter(User.id == session_obj.user_id, User.is_active == True)  # noqa: E712
        .first()
    )
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User account is inactive or no longer exists.",
        )

    auth_backend = "firebase" if is_firebase_ready() else (session_obj.auth_provider or "local_db")
    meta = record_device_and_history(
        db,
        user,
        event_type="auto_login",
        auth_backend=auth_backend,
        request=request,
        device_id=dev_id,
        device_name=device_name or session_obj.device_name,
        platform=platform or session_obj.platform,
        browser=browser or session_obj.browser,
        remember_device=True,
        firebase_uid=session_obj.firebase_uid,
        success=True,
        rotate_device_token=False,
    )
    access_token = create_access_token(user.id, user.email, full_name=user.full_name, role=user.role)
    return {
        "access_token": access_token,
        "token_type": "bearer",
        "device_id": meta["device_id"],
        "device_token": raw_tok,
        "auto_login_enabled": True,
        "auth_backend": auth_backend,
        "firestore_synced": meta["firestore_synced"],
        "user": serialize_user(user),
    }


def revoke_device_session(
    db: Session,
    user: User,
    *,
    device_id: str,
    event_type: str = "logout",
    request: Optional[Request] = None,
    device_name: Optional[str] = None,
    platform: Optional[str] = None,
    browser: Optional[str] = None,
) -> Dict[str, Any]:
    """Revoke auto-login on a device while keeping historical audit records intact."""
    dev_id = (device_id or "").strip()[:128] or "unknown_device"
    session_obj = (
        db.query(DeviceSession)
        .filter(DeviceSession.user_id == user.id, DeviceSession.device_id == dev_id)
        .first()
    )
    now = datetime.now(timezone.utc)
    user_agent = (request.headers.get("user-agent") or "")[:500] if request else ""
    ip_address = _extract_client_ip(request)
    resolved_name = _infer_device_name(
        device_name or (session_obj.device_name if session_obj else None),
        platform or (session_obj.platform if session_obj else None),
        browser or (session_obj.browser if session_obj else None),
        user_agent,
    )
    firebase_uid = session_obj.firebase_uid if session_obj else None

    if session_obj is not None:
        session_obj.revoked = True
        session_obj.auto_login_enabled = False
        session_obj.device_token_hash = hash_device_token(issue_device_token())
        session_obj.last_seen_at = now

    auth_backend = "firebase" if is_firebase_ready() else "local_db"
    history_row = LoginHistory(
        user_id=user.id,
        email=user.email,
        device_id=dev_id,
        device_name=resolved_name,
        platform=platform or (session_obj.platform if session_obj else None),
        browser=browser or (session_obj.browser if session_obj else None),
        ip_address=ip_address,
        event_type=event_type,
        auth_backend=auth_backend,
        firebase_uid=firebase_uid,
        success=True,
        created_at=now,
    )
    db.add(history_row)
    db.commit()

    if is_firebase_ready():
        user_key = firebase_uid or f"local_{user.id}"
        if session_obj is not None:
            _try_firestore(
                sync_device_to_firestore,
                user_key,
                dev_id,
                {
                    "email": user.email,
                    "device_id": dev_id,
                    "device_name": resolved_name,
                    "auto_login_enabled": False,
                    "revoked": True,
                    "last_seen_at": now,
                },
            )
        _try_firestore(
            record_login_event_to_firestore,
            {
                "email": user.email,
                "user_key": user_key,
                "device_id": dev_id,
                "device_name": resolved_name,
                "ip_address": ip_address,
                "event_type": event_type,
                "auth_backend": auth_backend,
                "firebase_uid": firebase_uid or "",
                "success": True,
                "created_at": now,
            },
        )

    return {"ok": True, "device_id": dev_id, "event_type": event_type}


def set_device_auto_login(
    db: Session,
    user: User,
    *,
    device_id: str,
    enabled: bool,
    request: Optional[Request] = None,
    device_name: Optional[str] = None,
    platform: Optional[str] = None,
    browser: Optional[str] = None,
) -> Dict[str, Any]:
    """Toggle persistent auto-login for the caller's current device."""
    dev_id = (device_id or "").strip()[:128]
    if not dev_id:
        raise HTTPException(status_code=400, detail="device_id is required.")

    now = datetime.now(timezone.utc)
    expires_at = now + timedelta(days=settings.DEVICE_SESSION_EXPIRE_DAYS)
    user_agent = (request.headers.get("user-agent") or "")[:500] if request else ""
    ip_address = _extract_client_ip(request)
    auth_backend = "firebase" if is_firebase_ready() else "local_db"

    session_obj = (
        db.query(DeviceSession)
        .filter(DeviceSession.user_id == user.id, DeviceSession.device_id == dev_id)
        .first()
    )
    raw_device_token: Optional[str] = (
        issue_device_token(
            user_id=user.id,
            email=user.email,
            full_name=user.full_name,
            role=user.role,
            device_id=dev_id,
        )
        if enabled
        else None
    )
    token_hash = hash_device_token(raw_device_token or issue_device_token())
    resolved_name = _infer_device_name(
        device_name or (session_obj.device_name if session_obj else None),
        platform or (session_obj.platform if session_obj else None),
        browser or (session_obj.browser if session_obj else None),
        user_agent,
    )

    if session_obj is None:
        session_obj = DeviceSession(
            user_id=user.id,
            device_id=dev_id,
            device_token_hash=token_hash,
            device_name=resolved_name,
            platform=platform,
            browser=browser,
            user_agent=user_agent,
            ip_address=ip_address,
            auth_provider=auth_backend,
            auto_login_enabled=enabled,
            revoked=not enabled,
            last_seen_at=now,
            expires_at=expires_at,
        )
        db.add(session_obj)
    else:
        session_obj.device_token_hash = token_hash
        session_obj.auto_login_enabled = enabled
        session_obj.revoked = not enabled
        session_obj.last_seen_at = now
        session_obj.ip_address = ip_address
        if enabled:
            session_obj.expires_at = expires_at

    db.commit()
    db.refresh(session_obj)

    if is_firebase_ready():
        user_key = session_obj.firebase_uid or f"local_{user.id}"
        _try_firestore(
            sync_device_to_firestore,
            user_key,
            dev_id,
            {
                "email": user.email,
                "device_id": dev_id,
                "device_name": resolved_name,
                "auto_login_enabled": enabled,
                "revoked": not enabled,
                "last_seen_at": now,
                "expires_at": expires_at,
            },
        )

    return {
        "device": _serialize_device(session_obj, current_device_id=dev_id),
        "device_token": raw_device_token,
    }


def get_account_and_device_history(
    db: Session,
    user: User,
    *,
    current_device_id: Optional[str] = None,
    limit: int = 30,
) -> Dict[str, Any]:
    """Return known devices and chronological login events for the authenticated user."""
    devices = (
        db.query(DeviceSession)
        .filter(DeviceSession.user_id == user.id)
        .order_by(DeviceSession.last_seen_at.desc())
        .all()
    )
    events = (
        db.query(LoginHistory)
        .filter(LoginHistory.user_id == user.id)
        .order_by(LoginHistory.created_at.desc())
        .limit(limit)
        .all()
    )
    firestore_events = list_login_history_from_firestore(user.email, limit=limit) if is_firebase_ready() else None
    return {
        "account": serialize_user(user),
        "auth_backend": "firebase" if is_firebase_ready() else "local_db",
        "firebase_enabled": bool(settings.FIREBASE_ENABLED),
        "history_source": "firestore_and_local_db" if firestore_events is not None else "local_db",
        "firestore_events_count": len(firestore_events) if firestore_events is not None else 0,
        "devices": [_serialize_device(d, current_device_id=current_device_id) for d in devices],
        "history": [_serialize_history_event(ev) for ev in events],
    }
