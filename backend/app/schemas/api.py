from __future__ import annotations

from datetime import date, datetime
from typing import Any

from pydantic import BaseModel, Field


class UserCreate(BaseModel):
    employee_code: str = Field(..., min_length=2, max_length=64)
    full_name: str = Field(..., min_length=2, max_length=120)
    email: str | None = Field(default=None, max_length=180)
    department: str = Field(default="General", max_length=100)
    role: str = Field(default="employee", max_length=32)


class UserUpdate(BaseModel):
    full_name: str | None = Field(default=None, min_length=2, max_length=120)
    email: str | None = Field(default=None, max_length=180)
    department: str | None = Field(default=None, max_length=100)
    role: str | None = Field(default=None, max_length=32)
    is_active: bool | None = None


class UserOut(BaseModel):
    id: int
    employee_code: str
    full_name: str
    email: str | None
    department: str
    role: str
    photo_path: str | None
    is_active: bool
    consent_given: bool
    consent_timestamp: datetime | None
    face_enrolled: bool
    sample_count: int = 0
    created_at: datetime

    model_config = {"from_attributes": True}


class EnrollSamplesRequest(BaseModel):
    frames_base64: list[str] = Field(..., min_length=1, max_length=10)
    consent_given: bool = False


class EnrollResponse(BaseModel):
    success: bool
    message: str
    valid_samples: int
    total_samples: int
    duplicate_user_id: int | str | None = None
    duplicate_identity_name: str | None = None
    duplicate_similarity: float | None = None
    sample_issues: list[str] = []


class AttendanceRecordOut(BaseModel):
    id: int
    user_id: int
    employee_code: str
    full_name: str
    department: str
    attendance_date: date
    check_in_time: datetime | None
    check_out_time: datetime | None
    status: str
    similarity_score: float | None
    liveness_verified: bool
    source: str
    notes: str | None


class ManualCorrectionRequest(BaseModel):
    status: str | None = Field(default=None, pattern="^(present|late|absent|checked_out)$")
    check_in_time: datetime | None = None
    check_out_time: datetime | None = None
    notes: str | None = Field(default=None, max_length=500)


class AuditLogOut(BaseModel):
    id: int
    actor: str
    action: str
    target_type: str
    target_id: str
    details: dict[str, Any] | None
    created_at: datetime


class RecognitionStartRequest(BaseModel):
    camera_source: str | None = None


class SettingsUpdateRequest(BaseModel):
    camera_source: str | None = None
    camera_width: int | None = Field(default=None, ge=320, le=3840)
    camera_height: int | None = Field(default=None, ge=240, le=2160)
    recognition_similarity_threshold: float | None = Field(default=None, ge=0.2, le=0.95)
    duplicate_attendance_window_seconds: int | None = Field(default=None, ge=10, le=86400)
    work_start_time: str | None = Field(default=None, pattern=r"^\d{2}:\d{2}$")
    late_grace_minutes: int | None = Field(default=None, ge=0, le=180)
