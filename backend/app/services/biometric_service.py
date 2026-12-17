from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.face_recognition.matcher import FaceMatcher, GalleryEntry
from app.models.attendance import AuditLog
from app.models.user import FaceEmbedding, User


def sync_matcher_from_db(db: Session, matcher: FaceMatcher) -> int:
    """Load all active users' face embeddings from PostgreSQL into the in-memory matcher."""
    rows = db.execute(
        select(User.id, User.full_name, FaceEmbedding)
        .join(FaceEmbedding, FaceEmbedding.user_id == User.id)
        .where(User.is_active.is_(True))
    ).all()

    entries = [
        GalleryEntry(
            user_id=user_id,
            identity_name=full_name,
            embedding=emb.to_numpy(),
        )
        for user_id, full_name, emb in rows
    ]
    matcher.set_gallery(entries)
    return len(entries)


def save_user_biometric(
    db: Session,
    user_id: int,
    embedding: np.ndarray,
    sample_count: int = 1,
    consent_given: bool = True,
    actor: str = "admin",
    matcher: FaceMatcher | None = None,
) -> FaceEmbedding:
    """Store or update a user's face embedding with explicit consent validation (UU PDP)."""
    if not consent_given:
        raise PermissionError("Explicit biometric consent is required before storing facial embeddings.")

    user = db.get(User, user_id)
    if user is None:
        raise ValueError(f"User {user_id} not found.")

    user.consent_given = True
    user.consent_timestamp = datetime.now(timezone.utc)

    existing = db.scalar(select(FaceEmbedding).where(FaceEmbedding.user_id == user_id))
    arr = np.asarray(embedding, dtype=np.float32).reshape(-1)
    if existing is None:
        record = FaceEmbedding.from_numpy(user_id=user_id, vec=arr, sample_count=sample_count)
        db.add(record)
    else:
        existing.embedding_bytes = arr.tobytes()
        existing.embedding_dim = int(arr.shape[0])
        existing.sample_count = sample_count
        record = existing

    db.add(
        AuditLog(
            actor=actor,
            action="biometric_enrolled",
            target_type="user",
            target_id=str(user_id),
            details={"sample_count": sample_count, "consent_given": True},
        )
    )
    db.commit()
    db.refresh(record)

    if matcher is not None and user.is_active:
        matcher.add_entry(GalleryEntry(user_id=user.id, identity_name=user.full_name, embedding=arr))
    return record


def delete_user_biometric(
    db: Session,
    user_id: int,
    actor: str = "admin",
    matcher: FaceMatcher | None = None,
) -> bool:
    """Delete a user's facial biometric data (UU PDP right to erasure) and audit log it."""
    existing = db.scalar(select(FaceEmbedding).where(FaceEmbedding.user_id == user_id))
    if existing is None:
        return False

    db.delete(existing)
    user = db.get(User, user_id)
    if user is not None:
        user.consent_given = False
        user.consent_timestamp = None

    db.add(
        AuditLog(
            actor=actor,
            action="biometric_deleted",
            target_type="user",
            target_id=str(user_id),
            details={"reason": "biometric_erasure_request"},
        )
    )
    db.commit()

    if matcher is not None:
        matcher.remove_user(user_id)
    return True
