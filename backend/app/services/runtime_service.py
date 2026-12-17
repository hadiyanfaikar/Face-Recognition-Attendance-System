from __future__ import annotations

import base64
import logging
import threading
import time
from collections import deque
from datetime import datetime, timezone
from typing import Any

import cv2
import numpy as np

from app.attendance.engine import AttendanceAction, AttendanceEngine
from app.core.config import Settings, get_settings
from app.core.gpu import GPUStatus, verify_gpu
from app.database.session import SessionLocal
from app.face_recognition.camera import CameraStream, CameraUnavailableError, list_available_cameras
from app.face_recognition.detector import FaceDetector
from app.face_recognition.embedder import FaceEmbedder
from app.face_recognition.matcher import FaceMatcher, MatchStatus
from app.face_recognition.pipeline import EnrollmentResult, FaceRecognitionPipeline
from app.services.biometric_service import sync_matcher_from_db

logger = logging.getLogger(__name__)


def decode_base64_image(data_url_or_b64: str) -> np.ndarray:
    """Decode base64 or data:image/*;base64 string into BGR numpy image."""
    payload = data_url_or_b64.split(",", 1)[1] if "," in data_url_or_b64 else data_url_or_b64
    raw = base64.b64decode(payload)
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Invalid image payload; unable to decode.")
    return img


class RuntimeManager:
    """Thread-safe singleton managing AI models, live camera recognition loop, and telemetry."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.matcher = FaceMatcher(similarity_threshold=self.settings.RECOGNITION_SIMILARITY_THRESHOLD)
        self.detector = FaceDetector(
            model_name=self.settings.DETECTION_MODEL_NAME,
            models_dir=self.settings.models_path,
            score_threshold=self.settings.DETECTION_SCORE_THRESHOLD,
            input_size=self.settings.DETECTION_INPUT_SIZE,
            use_gpu=self.settings.USE_GPU,
            device_id=self.settings.GPU_DEVICE_ID,
            mem_limit_mb=self.settings.ONNX_CUDA_MEM_LIMIT_MB,
        )
        self.embedder = FaceEmbedder(
            model_name=self.settings.DETECTION_MODEL_NAME,
            models_dir=self.settings.models_path,
            use_gpu=self.settings.USE_GPU,
            device_id=self.settings.GPU_DEVICE_ID,
            mem_limit_mb=self.settings.ONNX_CUDA_MEM_LIMIT_MB,
        )
        self.pipeline = FaceRecognitionPipeline(
            detector=self.detector,
            embedder=self.embedder,
            matcher=self.matcher,
        )
        self.attendance_engine = AttendanceEngine(
            work_start_time=self.settings.WORK_START_TIME,
            late_grace_minutes=self.settings.LATE_GRACE_MINUTES,
            duplicate_window_seconds=self.settings.DUPLICATE_ATTENDANCE_WINDOW_SECONDS,
        )

        self._lock = threading.Lock()
        self._models_loaded = False
        self._gpu_status: GPUStatus | None = None

        self._running = False
        self._thread: threading.Thread | None = None
        self._camera_source: int | str = self.settings.parsed_camera_source
        self._camera_status: str = "idle"
        self._camera_error: str | None = None
        self._latest_jpeg: bytes | None = None
        self._latest_raw_frame: np.ndarray | None = None
        self._fps: float = 0.0
        self._inference_ms: float = 0.0
        self._active_faces: list[dict[str, Any]] = []
        self._recent_events: deque[dict[str, Any]] = deque(maxlen=20)

    def ensure_models_loaded(self) -> GPUStatus:
        with self._lock:
            if not self._models_loaded:
                det_status, _ = self.pipeline.load()
                self._gpu_status = det_status
                self._models_loaded = True
                with SessionLocal() as db:
                    count = sync_matcher_from_db(db, self.matcher)
                    logger.info("Loaded %d registered face embeddings into matcher.", count)
            assert self._gpu_status is not None
            return self._gpu_status

    def sync_gallery(self) -> int:
        with SessionLocal() as db:
            return sync_matcher_from_db(db, self.matcher)

    def get_gpu_status(self) -> GPUStatus:
        if self._gpu_status is not None:
            # Refresh live utilization/VRAM via verify_gpu lightweight query or keep cached verification
            fresh = verify_gpu(
                use_gpu=self.settings.USE_GPU,
                device_id=self.settings.GPU_DEVICE_ID,
                mem_limit_mb=self.settings.ONNX_CUDA_MEM_LIMIT_MB,
            )
            self._gpu_status = fresh
            return fresh
        return verify_gpu(
            use_gpu=self.settings.USE_GPU,
            device_id=self.settings.GPU_DEVICE_ID,
            mem_limit_mb=self.settings.ONNX_CUDA_MEM_LIMIT_MB,
        )

    def start_recognition(self, camera_source: str | None = None) -> dict[str, Any]:
        self.ensure_models_loaded()
        with self._lock:
            if camera_source is not None:
                self._camera_source = int(camera_source) if camera_source.isdigit() else camera_source
            if self._running:
                return self.get_recognition_status()
            self._running = True
            self._camera_status = "starting"
            self._camera_error = None
            self._thread = threading.Thread(target=self._recognition_loop, daemon=True)
            self._thread.start()
        return self.get_recognition_status()

    def stop_recognition(self) -> dict[str, Any]:
        with self._lock:
            self._running = False
            thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=3.0)
        with self._lock:
            self._camera_status = "stopped"
            self._active_faces = []
            self._fps = 0.0
        return self.get_recognition_status()

    def _draw_overlay(self, frame: np.ndarray, faces: list[dict[str, Any]], fps: float, inf_ms: float) -> np.ndarray:
        canvas = frame.copy()
        for f in faces:
            x1, y1, x2, y2 = f["bbox"]
            status = f["status"]
            if status == MatchStatus.RECOGNIZED.value:
                color = (52, 211, 153)  # Emerald
                label = f"{f['identity_name']} ({f['similarity']:.2f})"
            elif status == MatchStatus.UNCERTAIN.value:
                color = (251, 191, 36)  # Amber
                label = f"Uncertain ({f['similarity']:.2f})"
            else:
                color = (248, 113, 113)  # Rose
                label = f"Unknown ({f['similarity']:.2f})"

            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            cv2.rectangle(canvas, (x1, max(0, y1 - th - 10)), (x1 + tw + 10, y1), color, -1)
            cv2.putText(
                canvas,
                label,
                (x1 + 5, max(th + 2, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (15, 23, 42),
                2,
                cv2.LINE_AA,
            )

        hud = f"FPS {fps:.1f} | Inf {inf_ms:.1f}ms | {self._gpu_status.active_provider if self._gpu_status else 'CPU'}"
        cv2.putText(canvas, hud, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (248, 250, 252), 2, cv2.LINE_AA)
        return canvas

    def _recognition_loop(self) -> None:
        cam = CameraStream(
            source=self._camera_source,
            width=self.settings.CAMERA_WIDTH,
            height=self.settings.CAMERA_HEIGHT,
            target_fps=self.settings.CAMERA_FPS,
        )
        try:
            cam.open()
            with self._lock:
                self._camera_status = "connected"
                self._camera_error = None

            while True:
                with self._lock:
                    if not self._running:
                        break

                frame = cam.read()
                res = self.pipeline.process_frame(frame)
                faces_payload: list[dict[str, Any]] = []

                with SessionLocal() as db:
                    for rf in res.faces:
                        item = {
                            "bbox": list(rf.detection.bbox),
                            "detection_score": round(float(rf.detection.detection_score), 4),
                            "status": rf.match.status.value,
                            "user_id": rf.match.user_id,
                            "identity_name": rf.match.identity_name,
                            "similarity": round(float(rf.match.similarity), 4),
                        }
                        faces_payload.append(item)

                        if rf.match.status == MatchStatus.RECOGNIZED:
                            att = self.attendance_engine.record_recognition_event(
                                db=db,
                                match=rf.match,
                                liveness_verified=True,
                                require_liveness=False,
                            )
                            if att.action in (AttendanceAction.CHECKED_IN, AttendanceAction.CHECKED_OUT):
                                self._recent_events.appendleft(
                                    {
                                        "timestamp": datetime.now(timezone.utc).isoformat(),
                                        "user_id": att.user_id,
                                        "full_name": att.full_name,
                                        "action": att.action.value,
                                        "status": att.status,
                                        "similarity": att.similarity_score,
                                    }
                                )

                annotated = self._draw_overlay(frame, faces_payload, cam.measured_fps, res.total_ms)
                ok, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 82])
                with self._lock:
                    self._latest_raw_frame = frame
                    if ok:
                        self._latest_jpeg = buf.tobytes()
                    self._fps = cam.measured_fps
                    self._inference_ms = res.total_ms
                    self._active_faces = faces_payload

                time.sleep(0.005)
        except CameraUnavailableError as exc:
            logger.error("Camera unavailable: %s", exc)
            with self._lock:
                self._camera_status = "unavailable"
                self._camera_error = str(exc)
                self._running = False
        except Exception as exc:
            logger.exception("Recognition loop error: %s", exc)
            with self._lock:
                self._camera_status = "error"
                self._camera_error = str(exc)
                self._running = False
        finally:
            cam.release()

    def get_latest_frame_jpeg(self) -> bytes | None:
        with self._lock:
            return self._latest_jpeg

    def capture_snapshot_base64(self, camera_source: str | None = None) -> str:
        """Return a fresh JPEG base64 snapshot from the active stream or a one-shot capture."""
        with self._lock:
            if self._running and self._latest_raw_frame is not None:
                frame = self._latest_raw_frame.copy()
                ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
                if not ok:
                    raise RuntimeError("Failed to encode snapshot.")
                return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")

        src: int | str = self._camera_source
        if camera_source is not None:
            src = int(camera_source) if camera_source.isdigit() else camera_source
        with CameraStream(
            source=src,
            width=self.settings.CAMERA_WIDTH,
            height=self.settings.CAMERA_HEIGHT,
            target_fps=self.settings.CAMERA_FPS,
        ) as cam:
            frame = cam.read()
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            raise RuntimeError("Failed to encode snapshot.")
        return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")

    def enroll_from_base64(self, frames_b64: list[str], exclude_user_id: int | None = None) -> EnrollmentResult:
        self.ensure_models_loaded()
        frames = [decode_base64_image(item) for item in frames_b64]
        return self.pipeline.enroll_samples(
            frames_bgr=frames,
            min_samples=min(3, len(frames)),
            duplicate_threshold=0.60,
            exclude_user_id=exclude_user_id,
        )

    def get_recognition_status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "running": self._running,
                "camera_source": str(self._camera_source),
                "camera_status": self._camera_status,
                "camera_error": self._camera_error,
                "fps": self._fps,
                "inference_ms": self._inference_ms,
                "active_faces": list(self._active_faces),
                "recent_events": list(self._recent_events),
                "gallery_size": self.matcher.size,
            }

    @staticmethod
    def list_cameras() -> list[dict[str, Any]]:
        return list_available_cameras()


_runtime_manager: RuntimeManager | None = None


def get_runtime_manager() -> RuntimeManager:
    global _runtime_manager
    if _runtime_manager is None:
        _runtime_manager = RuntimeManager()
    return _runtime_manager
