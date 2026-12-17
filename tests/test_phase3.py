from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest
from sqlalchemy import delete, select

BACKEND_DIR = Path(__file__).resolve().parents[1] / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.attendance.engine import AttendanceAction, AttendanceEngine
from app.database.session import SessionLocal, init_db
from app.face_recognition.embedder import l2_normalize
from app.face_recognition.matcher import FaceMatcher, MatchResult, MatchStatus
from app.models.attendance import AttendanceRecord, AuditLog
from app.models.user import User
from app.services.biometric_service import (
    delete_user_biometric,
    save_user_biometric,
    sync_matcher_from_db,
)


@pytest.fixture
def db_session():
    init_db()
    db = SessionLocal()
    # Clean up any leftover test users from prior runs
    db.execute(delete(User).where(User.employee_code.like("TEST_P3_%")))
    db.execute(delete(AuditLog).where(AuditLog.actor == "test_runner"))
    db.commit()
    try:
        yield db
    finally:
        db.execute(delete(User).where(User.employee_code.like("TEST_P3_%")))
        db.execute(delete(AuditLog).where(AuditLog.actor == "test_runner"))
        db.commit()
        db.close()


def _unit_vec(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return l2_normalize(rng.standard_normal(512).astype(np.float32))


def test_biometric_consent_sync_and_erasure(db_session):
    user = User(
        employee_code="TEST_P3_001",
        full_name="Budi Santoso",
        email="budi.p3@example.com",
        department="Engineering",
        role="employee",
    )
    db_session.add(user)
    db_session.commit()
    db_session.refresh(user)

    vec = _unit_vec(11)
    matcher = FaceMatcher(similarity_threshold=0.45)

    # Consent required (UU PDP)
    with pytest.raises(PermissionError):
        save_user_biometric(db_session, user.id, vec, consent_given=False, actor="test_runner")

    # Save with consent and sync into matcher
    emb_row = save_user_biometric(
        db_session, user.id, vec, sample_count=3, consent_given=True, actor="test_runner"
    )
    assert emb_row.embedding_dim == 512
    assert emb_row.sample_count == 3

    loaded_count = sync_matcher_from_db(db_session, matcher)
    assert loaded_count >= 1
    match = matcher.match(vec)
    assert match.status == MatchStatus.RECOGNIZED
    assert match.user_id == user.id

    # Biometric erasure removes embedding & matcher entry
    deleted = delete_user_biometric(db_session, user.id, actor="test_runner", matcher=matcher)
    assert deleted is True
    assert matcher.match(vec).status in (MatchStatus.UNKNOWN, MatchStatus.UNCERTAIN)


def test_attendance_engine_checkin_duplicate_checkout_and_audit(db_session):
    user_on_time = User(
        employee_code="TEST_P3_002",
        full_name="Siti Rahma",
        department="Operations",
        role="employee",
    )
    user_late = User(
        employee_code="TEST_P3_003",
        full_name="Andi Wijaya",
        department="Finance",
        role="employee",
    )
    db_session.add_all([user_on_time, user_late])
    db_session.commit()
    db_session.refresh(user_on_time)
    db_session.refresh(user_late)

    engine = AttendanceEngine(
        work_start_time="09:00",
        late_grace_minutes=15,
        duplicate_window_seconds=300,
    )

    # 1. Uncertain match must never mark attendance
    uncertain = MatchResult(
        status=MatchStatus.UNCERTAIN,
        user_id=user_on_time.id,
        identity_name=user_on_time.full_name,
        similarity=0.42,
        threshold=0.45,
    )
    rej = engine.record_recognition_event(db_session, uncertain)
    assert rej.action == AttendanceAction.REJECTED_UNCERTAIN

    # 2. Failed liveness must be rejected when require_liveness=True
    valid_match = MatchResult(
        status=MatchStatus.RECOGNIZED,
        user_id=user_on_time.id,
        identity_name=user_on_time.full_name,
        similarity=0.81,
        threshold=0.45,
    )
    rej_live = engine.record_recognition_event(
        db_session, valid_match, liveness_verified=False, require_liveness=True
    )
    assert rej_live.action == AttendanceAction.REJECTED_LIVENESS

    # 3. On-time check-in at 08:50 UTC
    t_in = datetime(2026, 12, 17, 8, 50, 0, tzinfo=timezone.utc)
    res_in = engine.record_recognition_event(db_session, valid_match, liveness_verified=True, now=t_in)
    assert res_in.action == AttendanceAction.CHECKED_IN
    assert res_in.status == "present"

    # 4. Duplicate within 300s cooldown is ignored (08:52 UTC)
    t_dup = datetime(2026, 12, 17, 8, 52, 0, tzinfo=timezone.utc)
    res_dup = engine.record_recognition_event(db_session, valid_match, liveness_verified=True, now=t_dup)
    assert res_dup.action == AttendanceAction.DUPLICATE_IGNORED

    # 5. Check-out after cooldown (17:05 UTC)
    t_out = datetime(2026, 12, 17, 17, 5, 0, tzinfo=timezone.utc)
    res_out = engine.record_recognition_event(db_session, valid_match, liveness_verified=True, now=t_out)
    assert res_out.action == AttendanceAction.CHECKED_OUT
    assert res_out.check_out_time == t_out

    # 6. Subsequent scan same day returns ALREADY_COMPLETED
    t_again = datetime(2026, 12, 17, 17, 15, 0, tzinfo=timezone.utc)
    res_done = engine.record_recognition_event(db_session, valid_match, liveness_verified=True, now=t_again)
    assert res_done.action == AttendanceAction.ALREADY_COMPLETED

    # 7. Late arrival check-in (09:25 UTC > 09:00 + 15m)
    late_match = MatchResult(
        status=MatchStatus.RECOGNIZED,
        user_id=user_late.id,
        identity_name=user_late.full_name,
        similarity=0.79,
        threshold=0.45,
    )
    t_late = datetime(2026, 12, 17, 9, 25, 0, tzinfo=timezone.utc)
    res_late = engine.record_recognition_event(db_session, late_match, liveness_verified=True, now=t_late)
    assert res_late.action == AttendanceAction.CHECKED_IN
    assert res_late.status == "late"

    # 8. Manual correction writes audit log
    corrected = engine.manual_correction(
        db_session,
        record_id=res_late.record_id,
        actor="test_runner",
        status="present",
        notes="Approved late exemption",
    )
    assert corrected.status == "present"
    assert corrected.source == "manual"
    audit = db_session.scalar(
        select(AuditLog).where(
            AuditLog.actor == "test_runner",
            AuditLog.action == "manual_attendance_correction",
            AuditLog.target_id == str(res_late.record_id),
        )
    )
    assert audit is not None
    assert audit.details["before"]["status"] == "late"
    assert audit.details["after"]["status"] == "present"
