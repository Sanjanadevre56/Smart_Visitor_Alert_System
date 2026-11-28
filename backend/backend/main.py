"""
FastAPI backend for Smart Visitor / Face Recognition System.

Implements the routes and payload shapes in the supplied OpenAPI document.
SQLite is the default database for local development. Use PostgreSQL for
multi-device/production deployments by changing DATABASE_URL.

Embedding contract: this backend defaults to 128-dimensional OpenCV SFace
embeddings, matching the supplied face_recognition.py / enroll_faces.py.
"""

from __future__ import annotations

import hashlib
import base64
import binascii
import json
import os
import secrets
import smtplib
import threading
import uuid
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
from pathlib import Path
from typing import Any, Generator, Optional

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Query, Response, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from jose import JWTError, jwt  # pyright: ignore[reportMissingModuleSource]
from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator
from pwdlib import PasswordHash
from sqlalchemy import (
    Boolean, DateTime, Float, ForeignKey, Integer, LargeBinary, String, Text, UniqueConstraint,
    create_engine, func, select, or_
)
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.engine.url import make_url
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, relationship, sessionmaker

load_dotenv()

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

APP_NAME = "Face Recognition System API"
API_PREFIX = "/api/v1"
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./face_recognition.db")
database_url = make_url(DATABASE_URL)
if (
    database_url.get_backend_name() == "sqlite"
    and database_url.database not in (None, "", ":memory:")
    and not database_url.database.startswith("file:")
):
    sqlite_path = Path(database_url.database)
    if not sqlite_path.is_absolute():
        database_url = database_url.set(
            database=str((Path(__file__).resolve().parent / sqlite_path).resolve())
        )
JWT_SECRET = os.getenv("JWT_SECRET", "CHANGE_THIS_TO_A_LONG_RANDOM_SECRET")
JWT_ALGORITHM = os.getenv("JWT_ALGORITHM", "HS256")
ACCESS_TOKEN_MINUTES = int(os.getenv("ACCESS_TOKEN_MINUTES", "30"))
REFRESH_TOKEN_DAYS = int(os.getenv("REFRESH_TOKEN_DAYS", "7"))
ADMIN_NAME= os.getenv("ADMIN_NAME", "System Administrator")
ADMIN_EMAIL = os.getenv("ADMIN_EMAIL", "moh@gmail.com")
ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", "moh@123")
SMTP_EMAIL = os.getenv("SMTP_EMAIL", "")
SMTP_PASSWORD = os.getenv("SMTP_PASSWORD", "")
UNKNOWN_PHOTO_MAX_BYTES = 5 * 1024 * 1024
EMBEDDING_DIMENSION = int(os.getenv("EMBEDDING_DIMENSION", "128"))
MODEL_NAME = os.getenv("MODEL_NAME", "SFace")
MODEL_VERSION = os.getenv("MODEL_VERSION", "2021dec")
RECOGNITION_THRESHOLD = float(os.getenv("RECOGNITION_THRESHOLD", "0.40"))
SYNC_INTERVAL_SECONDS = int(os.getenv("SYNC_INTERVAL_SECONDS", "60"))
CORS_ORIGINS = [x.strip() for x in os.getenv("CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000").split(",") if x.strip()]
ALLOW_ALL_CORS_ORIGINS = not CORS_ORIGINS or "*" in CORS_ORIGINS

if len(JWT_SECRET) < 32 and JWT_SECRET != "CHANGE_THIS_TO_A_LONG_RANDOM_SECRET":
    raise RuntimeError("JWT_SECRET must be at least 32 characters.")
if EMBEDDING_DIMENSION != 128:
    # This implementation intentionally defaults to the actual SFace feature
    # size from the supplied PC recognition code. Change only with a matching
    # embedding model used by enrollment and recognition on every device.
    print(f"WARNING: EMBEDDING_DIMENSION={EMBEDDING_DIMENSION}; verify model output matches.")

connect_args = {"check_same_thread": False} if database_url.get_backend_name() == "sqlite" else {}
engine = create_engine(database_url, connect_args=connect_args, pool_pre_ping=True)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)
password_hash = PasswordHash.recommended()
bearer = HTTPBearer(auto_error=False)


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def as_utc(dt: datetime) -> datetime:
    # SQLite may return naive datetimes even when timezone=True was declared.
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def iso(dt: Optional[datetime]) -> Optional[str]:
    if dt is None:
        return None
    return as_utc(dt).isoformat().replace("+00:00", "Z")


def parse_uuid(value: str) -> str:
    try:
        return str(uuid.UUID(str(value)))
    except (ValueError, TypeError, AttributeError):
        raise HTTPException(status_code=422, detail="Invalid UUID")


def hash_secret(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def create_token(subject: str, token_type: str, expires: timedelta) -> str:
    now = utcnow()
    payload = {
        "sub": subject,
        "type": token_type,
        "iat": int(now.timestamp()),
        "exp": int((now + expires).timestamp()),
        "jti": str(uuid.uuid4()),
    }
    return jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGORITHM)


# ---------------------------------------------------------------------------
# Database models
# ---------------------------------------------------------------------------

class Base(DeclarativeBase):
    pass


class Admin(Base):
    __tablename__ = "admins"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    name: Mapped[str] = mapped_column(String(150))
    email: Mapped[str] = mapped_column(String(320), unique=True, index=True)
    password_hash: Mapped[str] = mapped_column(String(255))
    role: Mapped[str] = mapped_column(String(40), default="admin")
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class User(Base):
    __tablename__ = "users"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    name: Mapped[str] = mapped_column(String(150))
    email: Mapped[Optional[str]] = mapped_column(String(320), nullable=True, index=True)
    external_id: Mapped[Optional[str]] = mapped_column(String(128), nullable=True, index=True)
    status: Mapped[str] = mapped_column(String(30), default="active")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    deleted_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)


class Device(Base):
    __tablename__ = "devices"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    device_name: Mapped[str] = mapped_column(String(150))
    api_key_hash: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    status: Mapped[str] = mapped_column(String(30), default="active")
    last_seen_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    sync_version: Mapped[int] = mapped_column(Integer, default=0)
    last_ack_version: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class FaceTemplate(Base):
    __tablename__ = "face_templates"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    user_id: Mapped[str] = mapped_column(String(36), ForeignKey("users.id"), index=True)
    embedding_json: Mapped[str] = mapped_column(Text)
    embedding_dimension: Mapped[int] = mapped_column(Integer)
    model_name: Mapped[str] = mapped_column(String(64))
    model_version: Mapped[str] = mapped_column(String(64))
    template_version: Mapped[int] = mapped_column(Integer, default=1)
    active: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class Enrollment(Base):
    __tablename__ = "enrollments"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    user_id: Mapped[str] = mapped_column(String(36), ForeignKey("users.id"), index=True)
    device_id: Mapped[str] = mapped_column(String(36), ForeignKey("devices.id"), index=True)
    face_template_id: Mapped[Optional[str]] = mapped_column(String(36), nullable=True)
    status: Mapped[str] = mapped_column(String(30), default="pending")
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    completed_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    failure_reason: Mapped[Optional[str]] = mapped_column(Text, nullable=True)


class SyncChange(Base):
    __tablename__ = "sync_changes"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    version: Mapped[int] = mapped_column(Integer, index=True)
    action: Mapped[str] = mapped_column(String(20))
    template_id: Mapped[str] = mapped_column(String(36), index=True)
    user_id: Mapped[str] = mapped_column(String(36))
    template_version: Mapped[int] = mapped_column(Integer)
    model_name: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    model_version: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    embedding_dimension: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    embedding_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class RecognitionEvent(Base):
    __tablename__ = "recognition_events"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    event_id: Mapped[str] = mapped_column(String(36), unique=True, index=True)
    device_id: Mapped[str] = mapped_column(String(36), ForeignKey("devices.id"), index=True)
    user_id: Mapped[Optional[str]] = mapped_column(String(36), ForeignKey("users.id"), nullable=True, index=True)
    recognized: Mapped[bool] = mapped_column(Boolean)
    similarity: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    status: Mapped[str] = mapped_column(String(30))
    event_time: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    received_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class UnknownEventEmail(Base):
    __tablename__ = "unknown_event_emails"
    event_id: Mapped[str] = mapped_column(
        ForeignKey("recognition_events.event_id"), primary_key=True
    )
    device_id: Mapped[str] = mapped_column(ForeignKey("devices.id"), index=True)
    photo_bytes: Mapped[bytes] = mapped_column(LargeBinary)
    status: Mapped[str] = mapped_column(String(20), default="pending", index=True)
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    next_attempt_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    last_error: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class RefreshSession(Base):
    __tablename__ = "refresh_sessions"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    admin_id: Mapped[str] = mapped_column(String(36), ForeignKey("admins.id"), index=True)
    token_hash: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    revoked: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


Base.metadata.create_all(bind=engine)


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


# ---------------------------------------------------------------------------
# Pydantic schemas (request validation)
# ---------------------------------------------------------------------------

class LoginRequest(BaseModel):
    email: EmailStr
    password: str = Field(min_length=1, max_length=1024)


class RefreshRequest(BaseModel):
    refresh_token: str = Field(min_length=32, max_length=256)


class LogoutRequest(BaseModel):
    refresh_token: str = Field(min_length=32, max_length=256)


class UserCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=150)
    email: Optional[EmailStr] = None
    external_id: Optional[str] = Field(default=None, max_length=128)


class UserUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: Optional[str] = Field(default=None, min_length=1, max_length=150)
    email: Optional[EmailStr] = None
    external_id: Optional[str] = Field(default=None, max_length=128)


class DeviceCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    device_name: str = Field(min_length=1, max_length=150)


class EnrollmentCreate(BaseModel):
    user_id: str
    device_id: str
    expires_in_minutes: int = Field(default=15, ge=1, le=60)


class EmbeddingSubmission(BaseModel):
    model_config = ConfigDict(extra="forbid")
    embedding: list[float] = Field(min_length=EMBEDDING_DIMENSION, max_length=EMBEDDING_DIMENSION)
    model_name: str = Field(min_length=1, max_length=64)
    model_version: str = Field(min_length=1, max_length=64)

    @field_validator("embedding")
    @classmethod
    def finite_embedding(cls, values: list[float]) -> list[float]:
        import math
        if not all(math.isfinite(v) for v in values):
            raise ValueError("Embedding values must be finite numbers.")
        norm = sum(v * v for v in values) ** 0.5
        if norm < 1e-12:
            raise ValueError("Embedding cannot be a zero vector.")
        return values


class RecognitionEventCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    event_id: str
    user_id: Optional[str] = None
    recognized: bool
    similarity: Optional[float] = Field(default=None, ge=0, le=1)
    event_time: datetime
    photo_base64: Optional[str] = Field(default=None, max_length=7_000_000)


class SyncAckRequest(BaseModel):
    version: int = Field(ge=0)


# ---------------------------------------------------------------------------
# Authentication dependencies
# ---------------------------------------------------------------------------

class Principal:
    def __init__(self, kind: str, obj: Any):
        self.kind = kind  # "admin" or "device"
        self.obj = obj


def authenticate(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(bearer),
    db: Session = Depends(get_db),
) -> Principal:
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(status_code=401, detail="Not authenticated", headers={"WWW-Authenticate": "Bearer"})
    token = credentials.credentials

    # Device API keys are random opaque secrets. Store only their SHA-256 digest.
    device = db.scalar(select(Device).where(Device.api_key_hash == hash_secret(token)))
    if device:
        if device.status != "active":
            raise HTTPException(status_code=403, detail="Device is inactive")
        return Principal("device", device)

    try:
        payload = jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALGORITHM])
    except JWTError:
        raise HTTPException(status_code=401, detail="Invalid or expired token", headers={"WWW-Authenticate": "Bearer"})

    if payload.get("type") != "access" or not payload.get("sub"):
        raise HTTPException(status_code=401, detail="Access token required")
    admin = db.get(Admin, payload["sub"])
    if not admin or not admin.is_active:
        raise HTTPException(status_code=401, detail="Admin account is unavailable")
    return Principal("admin", admin)


def require_admin(principal: Principal = Depends(authenticate)) -> Admin:
    if principal.kind != "admin":
        raise HTTPException(status_code=403, detail="Administrator access required")
    return principal.obj


def require_device(principal: Principal = Depends(authenticate)) -> Device:
    if principal.kind != "device":
        raise HTTPException(status_code=403, detail="Device API key required")
    return principal.obj


# ---------------------------------------------------------------------------
# Serialization helpers
# ---------------------------------------------------------------------------

def admin_out(a: Admin) -> dict:
    return {"id": a.id, "name": a.name, "email": a.email, "role": a.role,
            "is_active": a.is_active, "created_at": iso(a.created_at)}


def user_out(u: User) -> dict:
    return {"id": u.id, "name": u.name, "email": u.email, "external_id": u.external_id,
            "status": u.status, "created_at": iso(u.created_at),
            "updated_at": iso(u.updated_at), "deleted_at": iso(u.deleted_at)}


def device_out(d: Device) -> dict:
    return {"id": d.id, "device_name": d.device_name, "status": d.status,
            "last_seen_at": iso(d.last_seen_at), "sync_version": d.sync_version,
            "last_ack_version": d.last_ack_version, "created_at": iso(d.created_at),
            "updated_at": iso(d.updated_at)}


def enrollment_out(e: Enrollment) -> dict:
    return {"id": e.id, "user_id": e.user_id, "device_id": e.device_id,
            "face_template_id": e.face_template_id, "status": e.status,
            "expires_at": iso(e.expires_at), "created_at": iso(e.created_at),
            "completed_at": iso(e.completed_at), "failure_reason": e.failure_reason}


def event_out(
    e: RecognitionEvent,
    display_name: Optional[str] = None,
    include_display_name: bool = False,
) -> dict:
    result = {
        "id": e.id, "event_id": e.event_id, "device_id": e.device_id,
        "user_id": e.user_id, "recognized": e.recognized,
        "similarity": e.similarity, "status": e.status,
        "event_time": iso(e.event_time), "received_at": iso(e.received_at),
    }
    if include_display_name:
        result["display_name"] = display_name
    return result


def append_sync_change(db: Session, action: str, template: FaceTemplate) -> int:
    # Global monotonically increasing version across all templates.
    current = db.scalar(select(func.max(SyncChange.version))) or 0
    version = int(current) + 1
    change = SyncChange(
        version=version, action=action, template_id=template.id, user_id=template.user_id,
        template_version=template.template_version, model_name=template.model_name,
        model_version=template.model_version, embedding_dimension=template.embedding_dimension,
        embedding_json=template.embedding_json if action == "upsert" else None,
    )
    db.add(change)
    db.flush()
    # Keep each device's sync version aligned with the latest global version.
    for device in db.scalars(select(Device).where(Device.status == "active")).all():
        device.sync_version = version
        device.updated_at = utcnow()
    return version


def get_template_embedding(template: FaceTemplate) -> list[float]:
    return json.loads(template.embedding_json)


# ---------------------------------------------------------------------------
# FastAPI application
# ---------------------------------------------------------------------------

app = FastAPI(
    title=APP_NAME,
    description="Backend for user management, device synchronization and face-recognition records.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"] if ALLOW_ALL_CORS_ORIGINS else CORS_ORIGINS,
    allow_credentials=not ALLOW_ALL_CORS_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def home():
    return {"name": APP_NAME, "version": "1.0.0", "docs": "/docs"}


@app.get("/api/v1/health")
def health(db: Session = Depends(get_db)):
    db.execute(select(1))
    return {"status": "ok", "database": "connected"}


# --------------------------- Authentication ---------------------------

@app.post(f"{API_PREFIX}/auth/login")
def login(payload: LoginRequest, db: Session = Depends(get_db)):
    admin = db.scalar(select(Admin).where(func.lower(Admin.email) == payload.email.lower()))
    if not admin or not admin.is_active or not password_hash.verify(payload.password, admin.password_hash):
        raise HTTPException(status_code=401, detail="Incorrect email or password")

    access = create_token(admin.id, "access", timedelta(minutes=ACCESS_TOKEN_MINUTES))
    refresh = create_token(admin.id, "refresh", timedelta(days=REFRESH_TOKEN_DAYS))
    db.add(RefreshSession(
        admin_id=admin.id, token_hash=hash_secret(refresh),
        expires_at=utcnow() + timedelta(days=REFRESH_TOKEN_DAYS),
    ))
    db.commit()
    return {"access_token": access, "refresh_token": refresh, "token_type": "bearer"}


@app.post(f"{API_PREFIX}/auth/refresh")
def refresh_token(payload: RefreshRequest, db: Session = Depends(get_db)):
    try:
        claims = jwt.decode(payload.refresh_token, JWT_SECRET, algorithms=[JWT_ALGORITHM])
    except JWTError:
        raise HTTPException(status_code=401, detail="Invalid or expired refresh token")
    if claims.get("type") != "refresh":
        raise HTTPException(status_code=401, detail="Refresh token required")

    stored = db.scalar(select(RefreshSession).where(
        RefreshSession.token_hash == hash_secret(payload.refresh_token),
        RefreshSession.revoked.is_(False),
    ))
    if not stored or as_utc(stored.expires_at) <= utcnow():
        raise HTTPException(status_code=401, detail="Refresh token revoked or expired")
    admin = db.get(Admin, stored.admin_id)
    if not admin or not admin.is_active:
        raise HTTPException(status_code=401, detail="Admin account unavailable")

    # Rotate refresh token on every refresh.
    stored.revoked = True
    access = create_token(admin.id, "access", timedelta(minutes=ACCESS_TOKEN_MINUTES))
    new_refresh = create_token(admin.id, "refresh", timedelta(days=REFRESH_TOKEN_DAYS))
    db.add(RefreshSession(
        admin_id=admin.id, token_hash=hash_secret(new_refresh),
        expires_at=utcnow() + timedelta(days=REFRESH_TOKEN_DAYS),
    ))
    db.commit()
    return {"access_token": access, "refresh_token": new_refresh, "token_type": "bearer"}


@app.post(f"{API_PREFIX}/auth/logout", status_code=204)
def logout(payload: LogoutRequest, db: Session = Depends(get_db)):
    stored = db.scalar(select(RefreshSession).where(
        RefreshSession.token_hash == hash_secret(payload.refresh_token)
    ))
    if stored:
        stored.revoked = True
        db.commit()
    return Response(status_code=204)


@app.get(f"{API_PREFIX}/auth/me")
def get_me(admin: Admin = Depends(require_admin)):
    return admin_out(admin)


# --------------------------- Users ---------------------------

@app.post(f"{API_PREFIX}/users", status_code=201)
def create_user(payload: UserCreate, db: Session = Depends(get_db), _: Admin = Depends(require_admin)):
    if payload.email and db.scalar(select(User).where(User.email == str(payload.email), User.deleted_at.is_(None))):
        raise HTTPException(status_code=409, detail="A user with this email already exists")
    if payload.external_id and db.scalar(select(User).where(User.external_id == payload.external_id, User.deleted_at.is_(None))):
        raise HTTPException(status_code=409, detail="A user with this external_id already exists")
    user = User(name=payload.name.strip(), email=str(payload.email) if payload.email else None,
                external_id=payload.external_id)
    db.add(user)
    db.commit()
    db.refresh(user)
    return user_out(user)


@app.get(f"{API_PREFIX}/users")
def list_users(
    limit: int = Query(50, ge=1, le=100), offset: int = Query(0, ge=0),
    include_deleted: bool = False, db: Session = Depends(get_db),
    _: Admin = Depends(require_admin),
):
    stmt = select(User)
    count_stmt = select(func.count()).select_from(User)
    if not include_deleted:
        stmt = stmt.where(User.deleted_at.is_(None))
        count_stmt = count_stmt.where(User.deleted_at.is_(None))
    items = db.scalars(stmt.order_by(User.created_at.desc()).offset(offset).limit(limit)).all()
    total = db.scalar(count_stmt) or 0
    return {"items": [user_out(u) for u in items], "total": total, "limit": limit, "offset": offset}


@app.get(f"{API_PREFIX}/users/{{user_id}}")
def get_user(user_id: str, db: Session = Depends(get_db), _: Admin = Depends(require_admin)):
    user = db.get(User, parse_uuid(user_id))
    if not user or user.deleted_at:
        raise HTTPException(status_code=404, detail="User not found")
    return user_out(user)


@app.patch(f"{API_PREFIX}/users/{{user_id}}")
def update_user(user_id: str, payload: UserUpdate, db: Session = Depends(get_db), _: Admin = Depends(require_admin)):
    user = db.get(User, parse_uuid(user_id))
    if not user or user.deleted_at:
        raise HTTPException(status_code=404, detail="User not found")
    changes = payload.model_dump(exclude_unset=True)
    if "email" in changes and changes["email"]:
        changes["email"] = str(changes["email"])
        duplicate = db.scalar(select(User).where(
            User.email == changes["email"], User.id != user.id, User.deleted_at.is_(None)
        ))
        if duplicate:
            raise HTTPException(status_code=409, detail="Email already in use")
    if "name" in changes and changes["name"] is not None:
        changes["name"] = changes["name"].strip()
    for key, value in changes.items():
        setattr(user, key, value)
    user.updated_at = utcnow()
    db.commit()
    db.refresh(user)
    return user_out(user)


@app.delete(f"{API_PREFIX}/users/{{user_id}}", status_code=204)
def delete_user(user_id: str, db: Session = Depends(get_db), _: Admin = Depends(require_admin)):
    user = db.get(User, parse_uuid(user_id))
    if not user or user.deleted_at:
        raise HTTPException(status_code=404, detail="User not found")
    user.deleted_at = utcnow()
    user.status = "deleted"
    user.updated_at = utcnow()
    # Deactivate templates and publish deletion changes for all devices.
    templates = db.scalars(select(FaceTemplate).where(
        FaceTemplate.user_id == user.id, FaceTemplate.active.is_(True)
    )).all()
    for template in templates:
        template.active = False
        template.template_version += 1
        append_sync_change(db, "delete", template)
    db.commit()
    return Response(status_code=204)


# --------------------------- Enrollments ---------------------------

@app.post(f"{API_PREFIX}/enrollments", status_code=201)
def create_enrollment(payload: EnrollmentCreate, db: Session = Depends(get_db), _: Admin = Depends(require_admin)):
    user = db.get(User, parse_uuid(payload.user_id))
    device = db.get(Device, parse_uuid(payload.device_id))
    if not user or user.deleted_at:
        raise HTTPException(status_code=404, detail="User not found")
    if not device or device.status != "active":
        raise HTTPException(status_code=404, detail="Active device not found")
    enrollment = Enrollment(
        user_id=user.id, device_id=device.id,
        expires_at=utcnow() + timedelta(minutes=payload.expires_in_minutes),
    )
    db.add(enrollment)
    db.commit()
    db.refresh(enrollment)
    return enrollment_out(enrollment)


@app.get(f"{API_PREFIX}/enrollments/{{enrollment_id}}")
def get_enrollment(enrollment_id: str, db: Session = Depends(get_db), _: Admin = Depends(require_admin)):
    enrollment = db.get(Enrollment, parse_uuid(enrollment_id))
    if not enrollment:
        raise HTTPException(status_code=404, detail="Enrollment not found")
    return enrollment_out(enrollment)


@app.post(f"{API_PREFIX}/enrollments/{{enrollment_id}}/complete")
def complete_enrollment(
    enrollment_id: str, payload: EmbeddingSubmission,
    principal: Principal = Depends(authenticate), db: Session = Depends(get_db),
):
    enrollment = db.get(Enrollment, parse_uuid(enrollment_id))
    if not enrollment:
        raise HTTPException(status_code=404, detail="Enrollment not found")
    if principal.kind == "device" and principal.obj.id != enrollment.device_id:
        raise HTTPException(status_code=403, detail="Enrollment belongs to another device")
    if enrollment.status != "pending":
        raise HTTPException(status_code=409, detail=f"Enrollment is {enrollment.status}")
    if as_utc(enrollment.expires_at) <= utcnow():
        enrollment.status = "expired"
        db.commit()
        raise HTTPException(status_code=410, detail="Enrollment has expired")
    if len(payload.embedding) != EMBEDDING_DIMENSION:
        raise HTTPException(status_code=422, detail=f"Expected {EMBEDDING_DIMENSION}-dimensional embedding")
    if payload.model_name != MODEL_NAME or payload.model_version != MODEL_VERSION:
        raise HTTPException(status_code=422, detail="Embedding model does not match backend configuration")

    template = FaceTemplate(
        user_id=enrollment.user_id, embedding_json=json.dumps(payload.embedding),
        embedding_dimension=len(payload.embedding), model_name=payload.model_name,
        model_version=payload.model_version, template_version=1, active=True,
    )
    db.add(template)
    db.flush()
    enrollment.face_template_id = template.id
    enrollment.status = "completed"
    enrollment.completed_at = utcnow()
    append_sync_change(db, "upsert", template)
    db.commit()
    db.refresh(template)
    return {"status": "completed", "template_id": template.id, "template_version": template.template_version}


# --------------------------- Devices ---------------------------

@app.post(f"{API_PREFIX}/devices/register", status_code=201)
def register_device(payload: DeviceCreate, db: Session = Depends(get_db), _: Admin = Depends(require_admin)):
    raw_key = "dev_" + secrets.token_urlsafe(36)
    device = Device(device_name=payload.device_name.strip(), api_key_hash=hash_secret(raw_key))
    db.add(device)
    db.commit()
    db.refresh(device)
    return {"device": device_out(device), "api_key": raw_key}


@app.get(f"{API_PREFIX}/devices")
def list_devices(
    limit: int = Query(50, ge=1, le=100), offset: int = Query(0, ge=0),
    db: Session = Depends(get_db), _: Admin = Depends(require_admin),
):
    items = db.scalars(select(Device).order_by(Device.created_at.desc()).offset(offset).limit(limit)).all()
    return [device_out(d) for d in items]


@app.post(f"{API_PREFIX}/devices/heartbeat")
def heartbeat(device: Device = Depends(require_device), db: Session = Depends(get_db)):
    device.last_seen_at = utcnow()
    device.updated_at = utcnow()
    db.commit()
    return {"status": "ok", "last_seen_at": iso(device.last_seen_at)}


@app.get(f"{API_PREFIX}/devices/enrollments/pending")
def pending_enrollments(device: Device = Depends(require_device), db: Session = Depends(get_db)):
    items = db.scalars(select(Enrollment).where(
        Enrollment.device_id == device.id, Enrollment.status == "pending",
        Enrollment.expires_at > utcnow()
    ).order_by(Enrollment.created_at.asc())).all()
    return [{"id": e.id, "user_id": e.user_id, "expires_at": iso(e.expires_at)} for e in items]


@app.get(f"{API_PREFIX}/devices/config")
def device_config(
    device: Device = Depends(require_device)
):
    return {
        "recognition_threshold": RECOGNITION_THRESHOLD,
        "sync_interval_seconds": SYNC_INTERVAL_SECONDS,
        "embedding_dimension": EMBEDDING_DIMENSION,
        "model_name": MODEL_NAME,
        "model_version": MODEL_VERSION,
    }


@app.get(f"{API_PREFIX}/devices/sync")
def get_device_sync(
    full: bool = False,
    device: Device = Depends(require_device),
    db: Session = Depends(get_db),
):
    server_version = int(db.scalar(select(func.max(SyncChange.version))) or 0)

    if full:
        templates = db.scalars(select(FaceTemplate).where(FaceTemplate.active.is_(True))).all()
        user_names = {}
        if templates:
            user_names = dict(db.execute(
                select(User.id, User.name).where(
                    User.id.in_({template.user_id for template in templates})
                )
            ).all())
        changes = []
        for t in templates:
            if t.embedding_dimension != EMBEDDING_DIMENSION or t.model_name != MODEL_NAME or t.model_version != MODEL_VERSION:
                continue
            changes.append({
                "action": "upsert", "template_id": t.id, "user_id": t.user_id,
                "display_name": user_names.get(t.user_id),
                "template_version": t.template_version, "model_name": t.model_name,
                "model_version": t.model_version, "embedding_dimension": t.embedding_dimension,
                "embedding": get_template_embedding(t),
            })
        # Full snapshot is returned in one response. Do not silently truncate.
        return {
            "full_sync": True, "server_version": server_version,
            "through_version": server_version, "more_available": False,
            "changes": changes,
        }

    changes_db = db.scalars(select(SyncChange).where(
        SyncChange.version > device.last_ack_version,
        SyncChange.version <= server_version
    ).order_by(SyncChange.version.asc())).all()

    user_ids = {change.user_id for change in changes_db}
    user_names = {}
    if user_ids:
        user_names = dict(db.execute(
            select(User.id, User.name).where(User.id.in_(user_ids))
        ).all())

    changes = []
    for c in changes_db:
        row = {
            "action": c.action, "template_id": c.template_id,
            "user_id": c.user_id, "display_name": user_names.get(c.user_id),
            "template_version": c.template_version,
            "model_name": c.model_name, "model_version": c.model_version,
            "embedding_dimension": c.embedding_dimension,
            "embedding": json.loads(c.embedding_json) if c.embedding_json else None,
        }
        changes.append(row)

    return {
        "full_sync": False, "server_version": server_version,
        "through_version": server_version, "more_available": False,
        "changes": changes,
    }


@app.post(f"{API_PREFIX}/devices/sync/ack")
def acknowledge_sync(
    payload: SyncAckRequest, device: Device = Depends(require_device),
    db: Session = Depends(get_db),
):
    server_version = int(db.scalar(select(func.max(SyncChange.version))) or 0)
    if payload.version > server_version:
        raise HTTPException(status_code=409, detail="Cannot acknowledge a future sync version")
    if payload.version < device.last_ack_version:
        raise HTTPException(status_code=409, detail="Sync acknowledgement cannot move backwards")
    device.last_ack_version = payload.version
    device.updated_at = utcnow()
    db.commit()
    return {"acknowledged_version": device.last_ack_version}


@app.get(f"{API_PREFIX}/devices/{{device_id}}")
def get_device(device_id: str, db: Session = Depends(get_db), _: Admin = Depends(require_admin)):
    device = db.get(Device, parse_uuid(device_id))
    if not device:
        raise HTTPException(status_code=404, detail="Device not found")
    return device_out(device)


# --------------------------- Recognition events ---------------------------

def queue_unknown_event_email(
    db: Session,
    event: RecognitionEvent,
    device: Device,
    photo_base64: Optional[str],
) -> None:
    if event.recognized or not photo_base64:
        return
    if db.get(UnknownEventEmail, event.event_id):
        return
    try:
        photo_bytes = base64.b64decode(photo_base64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise HTTPException(status_code=422, detail="Invalid face photograph encoding") from exc
    if not photo_bytes.startswith(b"\xff\xd8\xff") or not photo_bytes.endswith(b"\xff\xd9"):
        raise HTTPException(status_code=422, detail="Face photograph must be a JPEG")
    if len(photo_bytes) > UNKNOWN_PHOTO_MAX_BYTES:
        raise HTTPException(status_code=413, detail="Face photograph exceeds the 5 MB limit")

    db.add(UnknownEventEmail(
        event_id=event.event_id,
        device_id=device.id,
        photo_bytes=photo_bytes,
    ))


_unknown_email_delivery_lock = threading.Lock()
_unknown_email_stop = threading.Event()
_unknown_email_thread: Optional[threading.Thread] = None


def deliver_unknown_event_email(event_id: str) -> bool:
    with _unknown_email_delivery_lock:
        db = SessionLocal()
        try:
            notification = db.get(UnknownEventEmail, event_id)
            if not notification or notification.status == "sent":
                return True

            event = db.scalar(
                select(RecognitionEvent).where(RecognitionEvent.event_id == event_id)
            )
            device = db.get(Device, notification.device_id)
            if not event or not device:
                notification.attempts += 1
                retry_seconds = min(300, 2 ** min(notification.attempts, 8))
                notification.next_attempt_at = utcnow() + timedelta(seconds=retry_seconds)
                notification.last_error = "Associated recognition event or device is missing."
                db.commit()
                print(f"[EMAIL] Event or device missing for notification {event_id}")
                return False

            try:
                if not SMTP_EMAIL or not SMTP_PASSWORD or not ADMIN_EMAIL:
                    raise RuntimeError(
                        "SMTP_EMAIL, SMTP_PASSWORD, and ADMIN_EMAIL must be configured."
                    )

                message = EmailMessage()
                message["Subject"] = "Unknown Person Detected - Security Alert"
                message["From"] = SMTP_EMAIL
                message["To"] = ADMIN_EMAIL
                message.set_content(
                    "Unknown person detected.\n"
                    f"Device ID: {device.id}\n"
                    f"Detection date and time: {iso(event.event_time)}\n"
                    f"Event ID: {event.event_id}\n"
                )
                message.add_attachment(
                    notification.photo_bytes,
                    maintype="image",
                    subtype="jpeg",
                    filename=f"unknown-person-{event.event_id}.jpg",
                )
                with smtplib.SMTP("smtp.gmail.com", 587, timeout=15) as smtp:
                    smtp.starttls()
                    smtp.login(SMTP_EMAIL, SMTP_PASSWORD)
                    smtp.send_message(message)
            except (OSError, smtplib.SMTPException, RuntimeError, ValueError) as exc:
                notification.attempts += 1
                retry_seconds = min(300, 2 ** min(notification.attempts, 8))
                notification.next_attempt_at = utcnow() + timedelta(seconds=retry_seconds)
                notification.last_error = str(exc)[:500]
                db.commit()
                print(f"[EMAIL] Delivery failed for event {event_id}; retry queued: {exc}")
                return False

            notification.status = "sent"
            notification.last_error = None
            db.commit()
            print(f"[EMAIL] Unknown-person alert sent for event {event_id}")
            return True
        finally:
            db.close()


def unknown_email_worker(stop_event: threading.Event) -> None:
    while not stop_event.is_set():
        db = SessionLocal()
        try:
            notification = db.scalar(
                select(UnknownEventEmail.event_id)
                .where(
                    UnknownEventEmail.status == "pending",
                    UnknownEventEmail.next_attempt_at <= utcnow(),
                )
                .order_by(UnknownEventEmail.created_at)
                .limit(1)
            )
        except SQLAlchemyError as exc:
            print(f"[EMAIL] Could not read notification queue: {exc}")
            stop_event.wait(2)
            continue
        finally:
            db.close()

        if notification:
            deliver_unknown_event_email(notification)
        else:
            stop_event.wait(0.5)


def start_unknown_email_worker() -> None:
    global _unknown_email_thread
    if _unknown_email_thread and _unknown_email_thread.is_alive():
        return
    _unknown_email_stop.clear()
    _unknown_email_thread = threading.Thread(
        target=unknown_email_worker,
        args=(_unknown_email_stop,),
        name="unknown-email-worker",
        daemon=True,
    )
    _unknown_email_thread.start()


@app.on_event("shutdown")
def stop_unknown_email_worker() -> None:
    _unknown_email_stop.set()
    if _unknown_email_thread and _unknown_email_thread.is_alive():
        _unknown_email_thread.join(timeout=3)


@app.post(f"{API_PREFIX}/recognition/events")
def submit_recognition_event(
    payload: RecognitionEventCreate,
    device: Device = Depends(require_device),
    db: Session = Depends(get_db),
):
    event_id = parse_uuid(payload.event_id)
    existing = db.scalar(select(RecognitionEvent).where(RecognitionEvent.event_id == event_id))
    if existing:
        # Idempotent retry; reject attempts to reuse an event ID from another device.
        if existing.device_id != device.id:
            raise HTTPException(status_code=409, detail="event_id already belongs to another device")
        queue_unknown_event_email(db, existing, device, payload.photo_base64)
        db.commit()
        return event_out(existing)

    user_id = parse_uuid(payload.user_id) if payload.user_id else None
    # user_id is nullable in the published RecognitionEventCreate schema.
    # This also supports locally enrolled names that have no backend UUID yet.
    if not payload.recognized and user_id is not None:
        raise HTTPException(status_code=422, detail="Unknown recognition event must have user_id=null")
    if user_id:
        user = db.get(User, user_id)
        if not user or user.deleted_at:
            raise HTTPException(status_code=422, detail="user_id does not refer to an active user")

    event = RecognitionEvent(
        event_id=event_id, device_id=device.id, user_id=user_id,
        recognized=payload.recognized, similarity=payload.similarity,
        status="recognized" if payload.recognized else "unknown",
        event_time=payload.event_time,
    )
    device.last_seen_at = utcnow()
    db.add(event)
    queue_unknown_event_email(db, event, device, payload.photo_base64)
    db.commit()
    db.refresh(event)
    return event_out(event)


@app.get(f"{API_PREFIX}/recognition/logs")
def list_recognition_events(
    device_id: Optional[str] = None, user_id: Optional[str] = None,
    recognized: Optional[bool] = None,
    limit: int = Query(50, ge=1, le=100), offset: int = Query(0, ge=0),
    db: Session = Depends(get_db), _: Admin = Depends(require_admin),
):
    stmt = select(RecognitionEvent, User.name).outerjoin(
        User, RecognitionEvent.user_id == User.id
    )
    count_stmt = select(func.count()).select_from(RecognitionEvent)
    if device_id:
        condition = RecognitionEvent.device_id == parse_uuid(device_id)
        stmt, count_stmt = stmt.where(condition), count_stmt.where(condition)
    if user_id:
        condition = RecognitionEvent.user_id == parse_uuid(user_id)
        stmt, count_stmt = stmt.where(condition), count_stmt.where(condition)
    if recognized is not None:
        condition = RecognitionEvent.recognized.is_(recognized)
        stmt, count_stmt = stmt.where(condition), count_stmt.where(condition)
    rows = db.execute(
        stmt.order_by(RecognitionEvent.event_time.desc()).offset(offset).limit(limit)
    ).all()
    total = db.scalar(count_stmt) or 0
    return {
        "items": [
            event_out(event, display_name, include_display_name=True)
            for event, display_name in rows
        ],
        "total": total,
        "limit": limit,
        "offset": offset,
    }


@app.get(f"{API_PREFIX}/recognition/logs/{{event_row_id}}")
def get_recognition_event(event_row_id: str, db: Session = Depends(get_db), _: Admin = Depends(require_admin)):
    row = db.execute(
        select(RecognitionEvent, User.name)
        .outerjoin(User, RecognitionEvent.user_id == User.id)
        .where(RecognitionEvent.id == parse_uuid(event_row_id))
    ).first()
    if not row:
        raise HTTPException(status_code=404, detail="Recognition event not found")
    event, display_name = row
    return event_out(event, display_name, include_display_name=True)


# --------------------------- Dashboard ---------------------------

@app.get(f"{API_PREFIX}/dashboard/stats")
def dashboard_stats(db: Session = Depends(get_db), _: Admin = Depends(require_admin)):
    today = utcnow().date()
    start = datetime.combine(today, datetime.min.time(), tzinfo=timezone.utc)
    end = start + timedelta(days=1)
    total_users = db.scalar(select(func.count()).select_from(User).where(User.deleted_at.is_(None))) or 0
    active_devices = db.scalar(select(func.count()).select_from(Device).where(Device.status == "active")) or 0
    stale_cutoff = utcnow() - timedelta(minutes=2)
    stale_devices = db.scalar(select(func.count()).select_from(Device).where(
        Device.status == "active", or_(Device.last_seen_at.is_(None), Device.last_seen_at < stale_cutoff)
    )) or 0
    events_today = db.scalar(select(func.count()).select_from(RecognitionEvent).where(
        RecognitionEvent.event_time >= start, RecognitionEvent.event_time < end
    )) or 0
    recognized_today = db.scalar(select(func.count()).select_from(RecognitionEvent).where(
        RecognitionEvent.recognized.is_(True), RecognitionEvent.event_time >= start, RecognitionEvent.event_time < end
    )) or 0
    unknown_today = db.scalar(select(func.count()).select_from(RecognitionEvent).where(
        RecognitionEvent.recognized.is_(False), RecognitionEvent.event_time >= start, RecognitionEvent.event_time < end
    )) or 0
    return {
        "total_users": total_users, "active_devices": active_devices,
        "stale_devices": stale_devices, "events_today": events_today,
        "recognized_today": recognized_today, "unknown_today": unknown_today,
    }


@app.get(f"{API_PREFIX}/dashboard/recent-events")
def recent_events(
    limit: int = Query(20, ge=1, le=100),
    db: Session = Depends(get_db), _: Admin = Depends(require_admin),
):
    events = db.scalars(select(RecognitionEvent).order_by(
        RecognitionEvent.event_time.desc()
    ).limit(limit)).all()
    return [event_out(e) for e in events]


# ---------------------------------------------------------------------------
# Initial administrator bootstrap
# ---------------------------------------------------------------------------

@app.on_event("startup")
def create_initial_admin():
    start_unknown_email_worker()
    email = os.getenv("ADMIN_EMAIL")
    password = os.getenv("ADMIN_PASSWORD")
    name = os.getenv("ADMIN_NAME", "System Administrator")
    if not email or not password:
        print("No ADMIN_EMAIL/ADMIN_PASSWORD configured. Create an admin before using protected APIs.")
        return
    with SessionLocal() as db:
        existing = db.scalar(select(Admin).where(func.lower(Admin.email) == email.lower()))
        if existing:
            return
        db.add(Admin(name=name, email=email.lower(), password_hash=password_hash.hash(password), role="admin"))
        db.commit()
        print(f"Initial administrator created: {email}")
