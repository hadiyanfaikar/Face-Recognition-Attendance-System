from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, time, timedelta, timezone
from enum import Enum

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.face_recognition.matcher import MatchResult, MatchStatus
from app.models.attendance import AttendanceRecord, AuditLog
from app.models.user import User


class AttendanceAction(str, Enum):
    CHECKED_IN = "checked_in"
    CHECKED_OUT = "checked_out"
    DUPLICATE_IGNORED = "duplicate_ignored"
    ALREADY_COMPLETED = "already_completed"
    REJECTED_UNCERTAIN = "rejected_uncertain"
    REJECTED_LIVENESS = "rejected_liveness"
    USER_INACTIVE = "user_inactive"


@dataclass
class AttendanceEventResult:
    action: AttendanceAction
    message: str
    record_id: int | None = None
    user_id: int | None = None
    full_name: str | None = None
    status: str | None = None
    check_in_time: datetime | None = None
    check_out_time: datetime | None = None
    similarity_score: float | None = None


def _parse_hhmm(hhmm: str) -> time:
    parts = hhmm.strip().split(":")
    return time(hour=int(parts[0]), minute=int(parts[1]))


class AttendanceEngine:
    """Core attendance state machine: check-in, check-out, late detection, and duplicate prevention."""

    def __init__(
        self,
        work_start_time: str = "09:00",
        late_grace_minutes: int = 15,
        duplicate_window_seconds: int = 300,
    ) -> None:
        self.work_start_time = _parse_hhmm(work_start_time)
        self.late_grace_minutes = late_grace_minutes
        self.duplicate_window_seconds = duplicate_window_seconds

    def _compute_arrival_status(self, event_dt: datetime) -> str:
        cutoff_dt = datetime.combine(event_dt.date(), self.work_start_time, tzinfo=event_dt.tzinfo) + timedelta(
            minutes=self.late_grace_minutes
        )
        return "late" if event_dt > cutoff_dt else "present"

    def record_recognition_event(
        self,
        db: Session,
        match: MatchResult,
        liveness_verified: bool = True,
        require_liveness: bool = False,
        now: datetime | None = None,
    ) -> AttendanceEventResult:
        """Process a face match and safely record check-in/check-out without duplicates."""
        if match.status != MatchStatus.RECOGNIZED or match.user_id is None:
            return AttendanceEventResult(
                action=AttendanceAction.REJECTED_UNCERTAIN,
                message=f"Attendance not marked: match status is '{match.status.value}'.",
                similarity_score=match.similarity,
            )

        if require_liveness and not liveness_verified:
            return AttendanceEventResult(
                action=AttendanceAction.REJECTED_LIVENESS,
                message="Attendance rejected: liveness verification failed.",
                user_id=int(match.user_id),
                similarity_score=match.similarity,
            )

        user = db.get(User, int(match.user_id))
        if user is None or not user.is_active:
            return AttendanceEventResult(
                action=AttendanceAction.USER_INACTIVE,
                message="User not found or inactive.",
                user_id=int(match.user_id),
            )

        event_dt = now or datetime.now(timezone.utc)
        if event_dt.tzinfo is None:
            event_dt = event_dt.replace(tzinfo=timezone.utc)
        att_date = event_dt.date()

        existing = db.scalar(
            select(AttendanceRecord).where(
                AttendanceRecord.user_id == user.id,
                AttendanceRecord.attendance_date == att_date,
            )
        )

        if existing is None:
            status = self._compute_arrival_status(event_dt)
            record = AttendanceRecord(
                user_id=user.id,
                attendance_date=att_date,
                check_in_time=event_dt,
                status=status,
                similarity_score=round(float(match.similarity), 4),
                liveness_verified=liveness_verified,
                source="camera",
            )
            db.add(record)
            db.commit()
            db.refresh(record)
            return AttendanceEventResult(
                action=AttendanceAction.CHECKED_IN,
                message=f"Checked in ({status}) for {user.full_name}.",
                record_id=record.id,
                user_id=user.id,
                full_name=user.full_name,
                status=record.status,
                check_in_time=record.check_in_time,
                check_out_time=record.check_out_time,
                similarity_score=record.similarity_score,
            )

        # Duplicate attendance prevention within cooldown window
        if existing.check_in_time is not None and existing.check_out_time is None:
            elapsed = (event_dt - existing.check_in_time).total_seconds()
            if elapsed < self.duplicate_window_seconds:
                return AttendanceEventResult(
                    action=AttendanceAction.DUPLICATE_IGNORED,
                    message=(
                        f"Duplicate recognition ignored within {self.duplicate_window_seconds}s cooldown "
                        f"({int(elapsed)}s elapsed)."
                    ),
                    record_id=existing.id,
                    user_id=user.id,
                    full_name=user.full_name,
                    status=existing.status,
                    check_in_time=existing.check_in_time,
                    check_out_time=existing.check_out_time,
                    similarity_score=match.similarity,
                )

            existing.check_out_time = event_dt
            existing.similarity_score = round(float(match.similarity), 4)
            db.commit()
            db.refresh(existing)
            return AttendanceEventResult(
                action=AttendanceAction.CHECKED_OUT,
                message=f"Checked out for {user.full_name}.",
                record_id=existing.id,
                user_id=user.id,
                full_name=user.full_name,
                status=existing.status,
                check_in_time=existing.check_in_time,
                check_out_time=existing.check_out_time,
                similarity_score=existing.similarity_score,
            )

        return AttendanceEventResult(
            action=AttendanceAction.ALREADY_COMPLETED,
            message=f"Attendance already completed today for {user.full_name}.",
            record_id=existing.id,
            user_id=user.id,
            full_name=user.full_name,
            status=existing.status,
            check_in_time=existing.check_in_time,
            check_out_time=existing.check_out_time,
            similarity_score=existing.similarity_score,
        )

    @staticmethod
    def manual_correction(
        db: Session,
        record_id: int,
        actor: str,
        status: str | None = None,
        check_in_time: datetime | None = None,
        check_out_time: datetime | None = None,
        notes: str | None = None,
    ) -> AttendanceRecord:
        """Manually update an attendance record and write an immutable audit log entry."""
        record = db.get(AttendanceRecord, record_id)
        if record is None:
            raise ValueError(f"Attendance record {record_id} not found.")

        before = {
            "status": record.status,
            "check_in_time": record.check_in_time.isoformat() if record.check_in_time else None,
            "check_out_time": record.check_out_time.isoformat() if record.check_out_time else None,
            "notes": record.notes,
        }

        if status is not None:
            record.status = status
        if check_in_time is not None:
            record.check_in_time = check_in_time
        if check_out_time is not None:
            record.check_out_time = check_out_time
        if notes is not None:
            record.notes = notes
        record.source = "manual"

        after = {
            "status": record.status,
            "check_in_time": record.check_in_time.isoformat() if record.check_in_time else None,
            "check_out_time": record.check_out_time.isoformat() if record.check_out_time else None,
            "notes": record.notes,
        }

        db.add(
            AuditLog(
                actor=actor,
                action="manual_attendance_correction",
                target_type="attendance_record",
                target_id=str(record.id),
                details={"before": before, "after": after},
            )
        )
        db.commit()
        db.refresh(record)
        return record
