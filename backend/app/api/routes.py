from __future__ import annotations

import time
from datetime import date, datetime, timedelta, timezone
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import StreamingResponse
from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session, joinedload

from app.core.config import get_settings
from app.database.session import get_db
from app.face_recognition.camera import CameraUnavailableError
from app.models.attendance import AttendanceRecord, AuditLog
from app.models.user import FaceEmbedding, User
from app.schemas.api import (
    AttendanceRecordOut,
    AuditLogOut,
    EnrollResponse,
    EnrollSamplesRequest,
    ManualCorrectionRequest,
    RecognitionStartRequest,
    SettingsUpdateRequest,
    UserCreate,
    UserOut,
    UserUpdate,
)
from app.services.biometric_service import delete_user_biometric, save_user_biometric
from app.services.runtime_service import get_runtime_manager

router = APIRouter(prefix="/api")


def _serialize_user(user: User) -> UserOut:
    emb = user.face_embedding
    return UserOut(
        id=user.id,
        employee_code=user.employee_code,
        full_name=user.full_name,
        email=user.email,
        department=user.department,
        role=user.role,
        photo_path=user.photo_path,
        is_active=user.is_active,
        consent_given=user.consent_given,
        consent_timestamp=user.consent_timestamp,
        face_enrolled=emb is not None,
        sample_count=emb.sample_count if emb is not None else 0,
        created_at=user.created_at,
    )


@router.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/system/status")
def system_status() -> dict[str, Any]:
    rt = get_runtime_manager()
    gpu = rt.get_gpu_status()
    return {
        "gpu": gpu.to_dict(),
        "recognition": rt.get_recognition_status(),
        "cameras": rt.list_cameras(),
    }


@router.get("/dashboard/summary")
def dashboard_summary(db: Session = Depends(get_db)) -> dict[str, Any]:
    today = datetime.now(timezone.utc).date()
    total_users = db.scalar(select(func.count(User.id)).where(User.is_active.is_(True))) or 0
    enrolled_users = (
        db.scalar(
            select(func.count(FaceEmbedding.id))
            .join(User, User.id == FaceEmbedding.user_id)
            .where(User.is_active.is_(True))
        )
        or 0
    )

    today_records = db.scalars(
        select(AttendanceRecord)
        .options(joinedload(AttendanceRecord.user))
        .where(AttendanceRecord.attendance_date == today)
        .order_by(AttendanceRecord.check_in_time.desc())
    ).all()

    present_count = sum(1 for r in today_records if r.status in ("present", "checked_out"))
    late_count = sum(1 for r in today_records if r.status == "late")
    attended_total = present_count + late_count
    absent_count = max(0, total_users - attended_total)
    attendance_pct = round((attended_total / total_users) * 100.0, 1) if total_users > 0 else 0.0

    # Weekly chart (last 7 days)
    week_start = today - timedelta(days=6)
    weekly_rows = db.scalars(
        select(AttendanceRecord).where(AttendanceRecord.attendance_date >= week_start)
    ).all()
    by_day: dict[date, dict[str, int]] = {
        week_start + timedelta(days=i): {"present": 0, "late": 0} for i in range(7)
    }
    for rec in weekly_rows:
        bucket = by_day.get(rec.attendance_date)
        if bucket is not None:
            if rec.status == "late":
                bucket["late"] += 1
            elif rec.status in ("present", "checked_out"):
                bucket["present"] += 1

    weekly_chart = [
        {
            "date": d.isoformat(),
            "label": d.strftime("%a"),
            "present": vals["present"],
            "late": vals["late"],
            "absent": max(0, total_users - (vals["present"] + vals["late"])),
        }
        for d, vals in sorted(by_day.items())
    ]

    recent_recognized = [
        {
            "id": r.id,
            "user_id": r.user_id,
            "employee_code": r.user.employee_code if r.user else "",
            "full_name": r.user.full_name if r.user else "Unknown",
            "department": r.user.department if r.user else "",
            "status": r.status,
            "check_in_time": r.check_in_time.isoformat() if r.check_in_time else None,
            "check_out_time": r.check_out_time.isoformat() if r.check_out_time else None,
            "similarity_score": r.similarity_score,
        }
        for r in today_records[:8]
    ]

    return {
        "total_users": total_users,
        "enrolled_users": enrolled_users,
        "present_today": present_count,
        "late_today": late_count,
        "absent_today": absent_count,
        "attendance_percentage": attendance_pct,
        "weekly_chart": weekly_chart,
        "distribution": [
            {"name": "Present", "value": present_count, "color": "#34d399"},
            {"name": "Late", "value": late_count, "color": "#fbbf24"},
            {"name": "Absent", "value": absent_count, "color": "#f87171"},
        ],
        "recent_recognized": recent_recognized,
    }


@router.post("/recognition/start")
def start_recognition(payload: RecognitionStartRequest | None = None) -> dict[str, Any]:
    rt = get_runtime_manager()
    src = payload.camera_source if payload else None
    return rt.start_recognition(camera_source=src)


@router.post("/recognition/stop")
def stop_recognition() -> dict[str, Any]:
    rt = get_runtime_manager()
    return rt.stop_recognition()


@router.get("/recognition/status")
def recognition_status() -> dict[str, Any]:
    return get_runtime_manager().get_recognition_status()


@router.get("/recognition/snapshot")
def capture_snapshot(camera_source: str | None = None) -> dict[str, str]:
    rt = get_runtime_manager()
    try:
        image_b64 = rt.capture_snapshot_base64(camera_source=camera_source)
        return {"image_base64": image_b64}
    except CameraUnavailableError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc


@router.get("/recognition/stream")
def mjpeg_stream():
    rt = get_runtime_manager()

    def _generator():
        while True:
            frame = rt.get_latest_frame_jpeg()
            if frame is not None:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
                )
            time.sleep(0.033)

    return StreamingResponse(_generator(), media_type="multipart/x-mixed-replace; boundary=frame")


@router.get("/users", response_model=list[UserOut])
def list_users(
    search: str | None = Query(default=None),
    department: str | None = Query(default=None),
    db: Session = Depends(get_db),
) -> list[UserOut]:
    stmt = select(User).options(joinedload(User.face_embedding)).order_by(User.created_at.desc())
    if search:
        like = f"%{search.strip()}%"
        stmt = stmt.where(
            or_(
                User.full_name.ilike(like),
                User.employee_code.ilike(like),
                User.email.ilike(like),
            )
        )
    if department and department != "all":
        stmt = stmt.where(User.department == department)
    users = db.scalars(stmt).all()
    return [_serialize_user(u) for u in users]


@router.post("/users", response_model=UserOut, status_code=status.HTTP_201_CREATED)
def create_user(payload: UserCreate, db: Session = Depends(get_db)) -> UserOut:
    existing = db.scalar(select(User).where(User.employee_code == payload.employee_code.strip()))
    if existing is not None:
        raise HTTPException(status_code=409, detail=f"Employee code '{payload.employee_code}' already exists.")

    if payload.email:
        existing_email = db.scalar(select(User).where(User.email == payload.email.strip()))
        if existing_email is not None:
            raise HTTPException(status_code=409, detail=f"Email '{payload.email}' already exists.")

    user = User(
        employee_code=payload.employee_code.strip(),
        full_name=payload.full_name.strip(),
        email=payload.email.strip() if payload.email else None,
        department=payload.department.strip(),
        role=payload.role.strip(),
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    return _serialize_user(user)


@router.patch("/users/{user_id}", response_model=UserOut)
def update_user(user_id: int, payload: UserUpdate, db: Session = Depends(get_db)) -> UserOut:
    user = db.scalar(select(User).options(joinedload(User.face_embedding)).where(User.id == user_id))
    if user is None:
        raise HTTPException(status_code=404, detail="User not found.")

    if payload.full_name is not None:
        user.full_name = payload.full_name.strip()
    if payload.email is not None:
        user.email = payload.email.strip() or None
    if payload.department is not None:
        user.department = payload.department.strip()
    if payload.role is not None:
        user.role = payload.role.strip()
    if payload.is_active is not None:
        user.is_active = payload.is_active

    db.commit()
    db.refresh(user)
    get_runtime_manager().sync_gallery()
    return _serialize_user(user)


@router.delete("/users/{user_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_user(user_id: int, db: Session = Depends(get_db)) -> None:
    user = db.get(User, user_id)
    if user is None:
        raise HTTPException(status_code=404, detail="User not found.")
    db.delete(user)
    db.add(
        AuditLog(
            actor="admin",
            action="user_deleted",
            target_type="user",
            target_id=str(user_id),
            details={"employee_code": user.employee_code, "full_name": user.full_name},
        )
    )
    db.commit()
    get_runtime_manager().matcher.remove_user(user_id)


@router.post("/users/{user_id}/enroll", response_model=EnrollResponse)
def enroll_user_face(
    user_id: int,
    payload: EnrollSamplesRequest,
    db: Session = Depends(get_db),
) -> EnrollResponse:
    if not payload.consent_given:
        raise HTTPException(
            status_code=400,
            detail="Explicit biometric consent (UU PDP) must be accepted before facial enrollment.",
        )

    user = db.get(User, user_id)
    if user is None:
        raise HTTPException(status_code=404, detail="User not found.")

    rt = get_runtime_manager()
    try:
        res = rt.enroll_from_base64(payload.frames_base64, exclude_user_id=user_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if not res.success or res.embedding is None:
        return EnrollResponse(
            success=False,
            message=res.message,
            valid_samples=res.valid_samples,
            total_samples=res.total_samples,
            duplicate_user_id=res.duplicate_user_id,
            duplicate_identity_name=res.duplicate_identity_name,
            duplicate_similarity=res.duplicate_similarity,
            sample_issues=res.sample_issues,
        )

    save_user_biometric(
        db=db,
        user_id=user_id,
        embedding=res.embedding,
        sample_count=res.valid_samples,
        consent_given=True,
        actor="admin",
        matcher=rt.matcher,
    )
    return EnrollResponse(
        success=True,
        message=res.message,
        valid_samples=res.valid_samples,
        total_samples=res.total_samples,
        sample_issues=res.sample_issues,
    )


@router.delete("/users/{user_id}/biometric")
def erase_user_biometric(user_id: int, db: Session = Depends(get_db)) -> dict[str, Any]:
    rt = get_runtime_manager()
    deleted = delete_user_biometric(db=db, user_id=user_id, actor="admin", matcher=rt.matcher)
    if not deleted:
        raise HTTPException(status_code=404, detail="No biometric data found for this user.")
    return {"deleted": True, "user_id": user_id}


@router.get("/attendance", response_model=list[AttendanceRecordOut])
def list_attendance(
    attendance_date: date | None = Query(default=None),
    status_filter: str | None = Query(default=None, alias="status"),
    search: str | None = Query(default=None),
    db: Session = Depends(get_db),
) -> list[AttendanceRecordOut]:
    stmt = (
        select(AttendanceRecord)
        .join(User, User.id == AttendanceRecord.user_id)
        .options(joinedload(AttendanceRecord.user))
        .order_by(AttendanceRecord.attendance_date.desc(), AttendanceRecord.check_in_time.desc())
    )
    if attendance_date is not None:
        stmt = stmt.where(AttendanceRecord.attendance_date == attendance_date)
    if status_filter and status_filter != "all":
        stmt = stmt.where(AttendanceRecord.status == status_filter)
    if search:
        like = f"%{search.strip()}%"
        stmt = stmt.where(or_(User.full_name.ilike(like), User.employee_code.ilike(like)))

    rows = db.scalars(stmt).all()
    return [
        AttendanceRecordOut(
            id=r.id,
            user_id=r.user_id,
            employee_code=r.user.employee_code,
            full_name=r.user.full_name,
            department=r.user.department,
            attendance_date=r.attendance_date,
            check_in_time=r.check_in_time,
            check_out_time=r.check_out_time,
            status=r.status,
            similarity_score=r.similarity_score,
            liveness_verified=r.liveness_verified,
            source=r.source,
            notes=r.notes,
        )
        for r in rows
    ]


@router.patch("/attendance/{record_id}/correct", response_model=AttendanceRecordOut)
def correct_attendance(
    record_id: int,
    payload: ManualCorrectionRequest,
    db: Session = Depends(get_db),
) -> AttendanceRecordOut:
    rt = get_runtime_manager()
    try:
        updated = rt.attendance_engine.manual_correction(
            db=db,
            record_id=record_id,
            actor="admin",
            status=payload.status,
            check_in_time=payload.check_in_time,
            check_out_time=payload.check_out_time,
            notes=payload.notes,
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    user = db.get(User, updated.user_id)
    return AttendanceRecordOut(
        id=updated.id,
        user_id=updated.user_id,
        employee_code=user.employee_code if user else "",
        full_name=user.full_name if user else "",
        department=user.department if user else "",
        attendance_date=updated.attendance_date,
        check_in_time=updated.check_in_time,
        check_out_time=updated.check_out_time,
        status=updated.status,
        similarity_score=updated.similarity_score,
        liveness_verified=updated.liveness_verified,
        source=updated.source,
        notes=updated.notes,
    )


@router.get("/attendance/audit-logs", response_model=list[AuditLogOut])
def list_audit_logs(limit: int = Query(default=50, ge=1, le=200), db: Session = Depends(get_db)) -> list[AuditLogOut]:
    logs = db.scalars(select(AuditLog).order_by(AuditLog.created_at.desc()).limit(limit)).all()
    return [
        AuditLogOut(
            id=l.id,
            actor=l.actor,
            action=l.action,
            target_type=l.target_type,
            target_id=l.target_id,
            details=l.details,
            created_at=l.created_at,
        )
        for l in logs
    ]


@router.get("/settings")
def get_runtime_settings() -> dict[str, Any]:
    rt = get_runtime_manager()
    s = get_settings()
    return {
        "camera_source": str(rt._camera_source),
        "camera_width": s.CAMERA_WIDTH,
        "camera_height": s.CAMERA_HEIGHT,
        "camera_fps": s.CAMERA_FPS,
        "use_gpu": s.USE_GPU,
        "gpu_device_id": s.GPU_DEVICE_ID,
        "recognition_similarity_threshold": rt.matcher.similarity_threshold,
        "duplicate_attendance_window_seconds": rt.attendance_engine.duplicate_window_seconds,
        "work_start_time": rt.attendance_engine.work_start_time.strftime("%H:%M"),
        "late_grace_minutes": rt.attendance_engine.late_grace_minutes,
    }


@router.patch("/settings")
def update_runtime_settings(payload: SettingsUpdateRequest) -> dict[str, Any]:
    rt = get_runtime_manager()
    s = get_settings()

    if payload.camera_source is not None:
        rt._camera_source = int(payload.camera_source) if payload.camera_source.isdigit() else payload.camera_source
    if payload.camera_width is not None:
        s.CAMERA_WIDTH = payload.camera_width
    if payload.camera_height is not None:
        s.CAMERA_HEIGHT = payload.camera_height
    if payload.recognition_similarity_threshold is not None:
        rt.matcher.similarity_threshold = payload.recognition_similarity_threshold
    if payload.duplicate_attendance_window_seconds is not None:
        rt.attendance_engine.duplicate_window_seconds = payload.duplicate_attendance_window_seconds
    if payload.work_start_time is not None:
        from app.attendance.engine import _parse_hhmm
        rt.attendance_engine.work_start_time = _parse_hhmm(payload.work_start_time)
    if payload.late_grace_minutes is not None:
        rt.attendance_engine.late_grace_minutes = payload.late_grace_minutes

    return get_runtime_settings()
