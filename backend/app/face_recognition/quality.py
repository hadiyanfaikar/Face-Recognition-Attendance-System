from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from app.face_recognition.detector import DetectedFace


@dataclass
class QualityResult:
    """Face quality assessment for enrollment and reliable recognition."""

    is_valid: bool
    reasons: list[str]
    blur_score: float
    brightness: float
    face_width: int
    face_height: int
    detection_score: float


def validate_face_quality(
    frame_bgr: np.ndarray,
    face: DetectedFace,
    min_size: int = 80,
    min_det_score: float = 0.65,
    min_blur: float = 35.0,
    min_brightness: float = 40.0,
    max_brightness: float = 225.0,
) -> QualityResult:
    """Validate face size, detection confidence, landmarks, sharpness, and lighting."""
    reasons: list[str] = []
    x1, y1, x2, y2 = face.bbox
    w = face.width
    h = face.height

    if w < min_size or h < min_size:
        reasons.append(f"Face too small ({w}x{h}px, minimum {min_size}x{min_size}px).")

    if face.detection_score < min_det_score:
        reasons.append(f"Low detection confidence ({face.detection_score:.2f} < {min_det_score:.2f}).")

    if face.landmarks is None or face.landmarks.shape != (5, 2):
        reasons.append("Missing 5-point facial landmarks for alignment.")

    crop = frame_bgr[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]
    if crop.size == 0:
        return QualityResult(
            is_valid=False,
            reasons=reasons + ["Empty face crop."],
            blur_score=0.0,
            brightness=0.0,
            face_width=w,
            face_height=h,
            detection_score=face.detection_score,
        )

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(np.mean(gray))

    if blur_score < min_blur:
        reasons.append(f"Face image is too blurry (sharpness {blur_score:.1f} < {min_blur:.1f}).")

    if brightness < min_brightness:
        reasons.append(f"Face lighting is too dark ({brightness:.1f} < {min_brightness:.1f}).")
    elif brightness > max_brightness:
        reasons.append(f"Face lighting is overexposed ({brightness:.1f} > {max_brightness:.1f}).")

    return QualityResult(
        is_valid=len(reasons) == 0,
        reasons=reasons,
        blur_score=round(blur_score, 2),
        brightness=round(brightness, 2),
        face_width=w,
        face_height=h,
        detection_score=round(face.detection_score, 4),
    )
