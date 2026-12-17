from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from app.core.gpu import GPUStatus
from app.face_recognition.detector import DetectedFace, FaceDetector
from app.face_recognition.embedder import FaceEmbedder, l2_normalize
from app.face_recognition.matcher import FaceMatcher, MatchResult, MatchStatus, cosine_similarity
from app.face_recognition.quality import QualityResult, validate_face_quality


@dataclass
class RecognizedFace:
    """Per-face output combining detection, embedding, and cosine-similarity match."""

    detection: DetectedFace
    match: MatchResult
    embedding: np.ndarray | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "bbox": list(self.detection.bbox),
            "detection_score": round(float(self.detection.detection_score), 4),
            "match": self.match.to_dict(),
        }


@dataclass
class FrameRecognitionResult:
    faces: list[RecognizedFace]
    detection_ms: float
    embedding_ms: float
    total_ms: float


@dataclass
class EnrollmentResult:
    success: bool
    message: str
    embedding: np.ndarray | None = None
    valid_samples: int = 0
    total_samples: int = 0
    duplicate_user_id: int | str | None = None
    duplicate_identity_name: str | None = None
    duplicate_similarity: float | None = None
    sample_issues: list[str] = field(default_factory=list)


class FaceRecognitionPipeline:
    """Unified RetinaFace + ArcFace + Quality + Cosine Matcher pipeline."""

    def __init__(
        self,
        detector: FaceDetector,
        embedder: FaceEmbedder,
        matcher: FaceMatcher | None = None,
    ) -> None:
        self.detector = detector
        self.embedder = embedder
        self.matcher = matcher or FaceMatcher()

    def load(self) -> tuple[GPUStatus, GPUStatus]:
        det_status = self.detector.load()
        emb_status = self.embedder.load()
        return det_status, emb_status

    def process_frame(self, frame_bgr: np.ndarray, include_embeddings: bool = False) -> FrameRecognitionResult:
        """Detect faces, align, extract ArcFace embeddings, and match against gallery."""
        t0 = time.perf_counter()
        detections = self.detector.detect(frame_bgr)
        det_ms = self.detector.last_inference_ms

        emb_ms_total = 0.0
        recognized_faces: list[RecognizedFace] = []
        for det in detections:
            if det.landmarks is None:
                match = MatchResult(
                    status=MatchStatus.UNKNOWN,
                    user_id=None,
                    identity_name=None,
                    similarity=0.0,
                    threshold=self.matcher.similarity_threshold,
                )
                recognized_faces.append(RecognizedFace(detection=det, match=match, embedding=None))
                continue

            emb = self.embedder.extract_embedding(frame_bgr, det.landmarks)
            emb_ms_total += self.embedder.last_inference_ms
            match = self.matcher.match(emb)
            recognized_faces.append(
                RecognizedFace(
                    detection=det,
                    match=match,
                    embedding=emb if include_embeddings else None,
                )
            )

        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return FrameRecognitionResult(
            faces=recognized_faces,
            detection_ms=det_ms,
            embedding_ms=round(emb_ms_total, 2),
            total_ms=total_ms,
        )

    def enroll_samples(
        self,
        frames_bgr: list[np.ndarray],
        min_samples: int = 3,
        duplicate_threshold: float = 0.60,
        intra_sample_min_sim: float = 0.50,
        exclude_user_id: int | str | None = None,
    ) -> EnrollmentResult:
        """Validate multiple face samples, average embeddings, and check for duplicate identities."""
        valid_embeddings: list[np.ndarray] = []
        issues: list[str] = []

        for idx, frame in enumerate(frames_bgr):
            detections = self.detector.detect(frame)
            if len(detections) == 0:
                issues.append(f"Sample {idx + 1}: No face detected.")
                continue
            if len(detections) > 1:
                issues.append(f"Sample {idx + 1}: Multiple faces detected ({len(detections)}); expected 1.")
                continue

            det = detections[0]
            quality: QualityResult = validate_face_quality(frame, det)
            if not quality.is_valid:
                issues.append(f"Sample {idx + 1}: " + "; ".join(quality.reasons))
                continue

            emb = self.embedder.extract_embedding(frame, det.landmarks)  # type: ignore[arg-type]
            valid_embeddings.append(emb)

        if len(valid_embeddings) < min_samples:
            return EnrollmentResult(
                success=False,
                message=f"Insufficient valid samples ({len(valid_embeddings)}/{min_samples} required).",
                valid_samples=len(valid_embeddings),
                total_samples=len(frames_bgr),
                sample_issues=issues,
            )

        # Average and L2-normalize embeddings, then verify all samples belong to the same face.
        template = l2_normalize(np.mean(np.vstack(valid_embeddings), axis=0))
        for idx, emb in enumerate(valid_embeddings):
            sim = cosine_similarity(emb, template)
            if sim < intra_sample_min_sim:
                return EnrollmentResult(
                    success=False,
                    message=f"Inconsistent face samples detected (sample similarity {sim:.2f} < {intra_sample_min_sim:.2f}).",
                    valid_samples=len(valid_embeddings),
                    total_samples=len(frames_bgr),
                    sample_issues=issues,
                )

        # Duplicate identity check against existing gallery
        if self.matcher.size > 0:
            dup_match = self.matcher.match(template)
            if (
                dup_match.user_id is not None
                and dup_match.user_id != exclude_user_id
                and dup_match.similarity >= duplicate_threshold
            ):
                return EnrollmentResult(
                    success=False,
                    message=(
                        f"Duplicate identity detected: matches '{dup_match.identity_name}' "
                        f"(similarity {dup_match.similarity:.2f} >= {duplicate_threshold:.2f})."
                    ),
                    valid_samples=len(valid_embeddings),
                    total_samples=len(frames_bgr),
                    duplicate_user_id=dup_match.user_id,
                    duplicate_identity_name=dup_match.identity_name,
                    duplicate_similarity=dup_match.similarity,
                    sample_issues=issues,
                )

        return EnrollmentResult(
            success=True,
            message=f"Enrolled successfully from {len(valid_embeddings)} valid samples.",
            embedding=template,
            valid_samples=len(valid_embeddings),
            total_samples=len(frames_bgr),
            sample_issues=issues,
        )
