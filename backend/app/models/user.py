from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
from sqlalchemy import Boolean, DateTime, ForeignKey, Integer, LargeBinary, String
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.session import Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    employee_code: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    full_name: Mapped[str] = mapped_column(String(120), nullable=False)
    email: Mapped[str | None] = mapped_column(String(180), unique=True, nullable=True)
    department: Mapped[str] = mapped_column(String(100), nullable=False, default="General")
    role: Mapped[str] = mapped_column(String(32), nullable=False, default="employee")
    photo_path: Mapped[str | None] = mapped_column(String(255), nullable=True)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)

    # UU PDP / Biometric consent tracking
    consent_given: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    consent_timestamp: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow, onupdate=_utcnow
    )

    face_embedding: Mapped[FaceEmbedding | None] = relationship(
        "FaceEmbedding",
        back_populates="user",
        uselist=False,
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    attendance_records: Mapped[list["AttendanceRecord"]] = relationship(
        "AttendanceRecord",
        back_populates="user",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class FaceEmbedding(Base):
    __tablename__ = "face_embeddings"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    user_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("users.id", ondelete="CASCADE"),
        unique=True,
        nullable=False,
        index=True,
    )
    embedding_bytes: Mapped[bytes] = mapped_column(LargeBinary, nullable=False)
    embedding_dim: Mapped[int] = mapped_column(Integer, nullable=False, default=512)
    sample_count: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    model_version: Mapped[str] = mapped_column(String(64), nullable=False, default="buffalo_l/w600k_r50")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow, onupdate=_utcnow
    )

    user: Mapped[User] = relationship("User", back_populates="face_embedding")

    def to_numpy(self) -> np.ndarray:
        return np.frombuffer(self.embedding_bytes, dtype=np.float32).copy()

    @classmethod
    def from_numpy(cls, user_id: int, vec: np.ndarray, sample_count: int = 1, model_version: str = "buffalo_l/w600k_r50") -> FaceEmbedding:
        arr = np.asarray(vec, dtype=np.float32).reshape(-1)
        return cls(
            user_id=user_id,
            embedding_bytes=arr.tobytes(),
            embedding_dim=int(arr.shape[0]),
            sample_count=sample_count,
            model_version=model_version,
        )
