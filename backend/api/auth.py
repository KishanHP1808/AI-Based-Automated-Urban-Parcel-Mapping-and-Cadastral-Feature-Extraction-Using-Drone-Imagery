"""Authentication & System Capability Endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordRequestForm
from pydantic import BaseModel, EmailStr
from sqlalchemy.orm import Session

from core_pipeline.config import LEGAL_DISCLAIMER, BoundaryState, detect_hardware

from ..db.database import IS_POSTGRES, get_db
from ..db.models import User
from ..services.auth_service import (
    create_access_token,
    get_current_user,
    hash_password,
    verify_password,
)
from ..settings import is_placeholder_value, settings

router = APIRouter(tags=["auth-system"])


class RegisterRequest(BaseModel):
    email: EmailStr
    full_name: str
    password: str


class LoginRequest(BaseModel):
    email: EmailStr
    password: str


@router.post("/api/auth/register")
def register(req: RegisterRequest, db: Session = Depends(get_db)):
    if db.query(User).filter(User.email == req.email).first():
        raise HTTPException(status_code=400, detail="Email is already registered.")
    user = User(
        email=req.email,
        full_name=req.full_name,
        hashed_password=hash_password(req.password),
        role="analyst",
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    token = create_access_token(user.id, user.email)
    return {
        "access_token": token,
        "token_type": "bearer",
        "user": {"id": user.id, "email": user.email, "full_name": user.full_name, "role": user.role},
    }


@router.post("/api/auth/login")
def login(form_data: OAuth2PasswordRequestForm = Depends(), db: Session = Depends(get_db)):
    user = db.query(User).filter(User.email == form_data.username).first()
    if not user or not verify_password(form_data.password, user.hashed_password):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Incorrect email or password.")
    token = create_access_token(user.id, user.email)
    return {
        "access_token": token,
        "token_type": "bearer",
        "user": {"id": user.id, "email": user.email, "full_name": user.full_name, "role": user.role},
    }


@router.post("/api/auth/login-json")
def login_json(req: LoginRequest, db: Session = Depends(get_db)):
    user = db.query(User).filter(User.email == req.email).first()
    if not user or not verify_password(req.password, user.hashed_password):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Incorrect email or password.")
    token = create_access_token(user.id, user.email)
    return {
        "access_token": token,
        "token_type": "bearer",
        "user": {"id": user.id, "email": user.email, "full_name": user.full_name, "role": user.role},
    }


@router.get("/api/auth/me")
def me(current_user: User = Depends(get_current_user)):
    return {
        "id": current_user.id,
        "email": current_user.email,
        "full_name": current_user.full_name,
        "role": current_user.role,
    }


@router.get("/api/system/hardware")
def system_hardware():
    hw = detect_hardware(settings.SAM_CHECKPOINT_PATH)
    mt_key = settings.MAPTILER_API_KEY.strip()
    return {
        "hardware": hw.model_dump(),
        "boundary_states": [s.value for s in BoundaryState],
        "legal_disclaimer": LEGAL_DISCLAIMER,
        "default_target_crs": settings.DEFAULT_TARGET_CRS,
        "database_backend": "postgresql_postgis" if IS_POSTGRES else "sqlite_fallback",
        "maptiler_configured": bool(mt_key and not is_placeholder_value(mt_key)),
    }
