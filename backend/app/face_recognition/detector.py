from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.core.gpu import GPUStatus, get_onnx_providers, preload_cuda_dlls

logger = logging.getLogger(__name__)


@dataclass
class DetectedFace:
    """Single detected face with bounding box, landmarks, and detection confidence."""

    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2)
    detection_score: float  # RetinaFace detection confidence (NOT recognition similarity)
    landmarks: np.ndarray | None  # (5, 2) facial keypoints

    @property
    def width(self) -> int:
        return max(0, self.bbox[2] - self.bbox[0])

    @property
    def height(self) -> int:
        return max(0, self.bbox[3] - self.bbox[1])

    def to_dict(self) -> dict[str, Any]:
        return {
            "bbox": list(self.bbox),
            "detection_score": round(float(self.detection_score), 4),
            "landmarks": self.landmarks.tolist() if self.landmarks is not None else None,
        }


class FaceDetector:
    """RetinaFace face detector powered by InsightFace & ONNX Runtime (GPU-accelerated)."""

    def __init__(
        self,
        model_name: str = "buffalo_l",
        models_dir: str | Path = "../models",
        score_threshold: float = 0.5,
        input_size: int = 640,
        use_gpu: bool = True,
        device_id: int = 0,
        mem_limit_mb: int = 2048,
    ) -> None:
        self.model_name = model_name
        self.models_dir = Path(models_dir).resolve()
        self.score_threshold = score_threshold
        self.input_size = input_size
        self.use_gpu = use_gpu
        self.device_id = device_id
        self.mem_limit_mb = mem_limit_mb

        self._app: Any = None
        self.gpu_status: GPUStatus | None = None
        self.last_inference_ms: float = 0.0

    def load(self) -> GPUStatus:
        """Initialize RetinaFace model once and verify active execution provider."""
        if self._app is not None and self.gpu_status is not None:
            return self.gpu_status

        preload_cuda_dlls()
        from insightface.app import FaceAnalysis

        providers, status = get_onnx_providers(
            use_gpu=self.use_gpu,
            device_id=self.device_id,
            mem_limit_mb=self.mem_limit_mb,
        )
        self.gpu_status = status

        self.models_dir.mkdir(parents=True, exist_ok=True)
        # Load only the detection module in Phase 1 to avoid unnecessary model loads.
        app = FaceAnalysis(
            name=self.model_name,
            root=str(self.models_dir),
            allowed_modules=["detection"],
            providers=providers,
        )
        ctx_id = self.device_id if status.cuda_verified else -1
        app.prepare(
            ctx_id=ctx_id,
            det_thresh=self.score_threshold,
            det_size=(self.input_size, self.input_size),
        )
        self._app = app
        logger.info(
            "RetinaFace detector loaded (model=%s, provider=%s, det_size=%dx%d)",
            self.model_name,
            status.active_provider,
            self.input_size,
            self.input_size,
        )
        return status

    def detect(self, frame_bgr: np.ndarray) -> list[DetectedFace]:
        """Detect faces in a BGR image and return bounding boxes, scores, and 5-pt landmarks."""
        if frame_bgr is None or frame_bgr.size == 0:
            return []

        if self._app is None:
            self.load()

        t0 = time.perf_counter()
        raw_faces = self._app.get(frame_bgr)
        self.last_inference_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        h, w = frame_bgr.shape[:2]
        results: list[DetectedFace] = []
        for face in raw_faces:
            x1, y1, x2, y2 = [int(v) for v in face.bbox]
            x1 = max(0, min(x1, w - 1))
            y1 = max(0, min(y1, h - 1))
            x2 = max(0, min(x2, w - 1))
            y2 = max(0, min(y2, h - 1))
            landmarks = np.asarray(face.kps, dtype=np.float32) if face.kps is not None else None
            results.append(
                DetectedFace(
                    bbox=(x1, y1, x2, y2),
                    detection_score=float(face.det_score),
                    landmarks=landmarks,
                )
            )
        return results

    @staticmethod
    def draw_detections(
        frame_bgr: np.ndarray,
        faces: list[DetectedFace],
        fps: float | None = None,
        inference_ms: float | None = None,
        provider: str | None = None,
    ) -> np.ndarray:
        """Render clean bounding boxes, landmarks, and telemetry onto a frame copy."""
        canvas = frame_bgr.copy()
        for face in faces:
            x1, y1, x2, y2 = face.bbox
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (56, 189, 248), 2)
            label = f"Face {face.detection_score:.2f}"
            cv2.putText(
                canvas,
                label,
                (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (56, 189, 248),
                2,
                cv2.LINE_AA,
            )
            if face.landmarks is not None:
                for lx, ly in face.landmarks:
                    cv2.circle(canvas, (int(lx), int(ly)), 2, (34, 197, 94), -1)

        hud_parts = []
        if provider:
            hud_parts.append(provider.replace("ExecutionProvider", ""))
        if fps is not None:
            hud_parts.append(f"FPS: {fps:.1f}")
        if inference_ms is not None:
            hud_parts.append(f"Det: {inference_ms:.1f} ms")
        if hud_parts:
            cv2.putText(
                canvas,
                " | ".join(hud_parts),
                (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (248, 250, 252),
                2,
                cv2.LINE_AA,
            )
        return canvas
