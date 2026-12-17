from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class CameraUnavailableError(RuntimeError):
    """Raised when the configured camera source cannot be opened or read."""


@dataclass
class CameraInfo:
    index_or_source: int | str
    width: int
    height: int
    fps: float
    backend: str
    is_open: bool


def list_available_cameras(max_index: int = 4) -> list[dict[str, Any]]:
    """Probe local camera indices and return available capture devices."""
    devices: list[dict[str, Any]] = []
    for idx in range(max_index):
        cap = cv2.VideoCapture(idx)
        if cap.isOpened():
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            devices.append(
                {
                    "id": idx,
                    "name": f"Camera {idx}",
                    "width": width,
                    "height": height,
                    "fps": fps,
                }
            )
            cap.release()
    return devices


class CameraStream:
    """Managed OpenCV VideoCapture wrapper with resolution config and FPS tracking."""

    def __init__(
        self,
        source: int | str = 0,
        width: int = 1280,
        height: int = 720,
        target_fps: int = 30,
    ) -> None:
        self.source = source
        self.width = width
        self.height = height
        self.target_fps = target_fps
        self._cap: cv2.VideoCapture | None = None
        self._last_frame_ts: float | None = None
        self._measured_fps: float = 0.0

    @property
    def is_open(self) -> bool:
        return self._cap is not None and self._cap.isOpened()

    @property
    def measured_fps(self) -> float:
        return round(self._measured_fps, 2)

    def open(self) -> CameraInfo:
        """Open the camera stream and apply requested resolution and FPS."""
        if self.is_open:
            return self.info()

        cap = cv2.VideoCapture(self.source)
        if not cap.isOpened():
            cap.release()
            raise CameraUnavailableError(f"Unable to open camera source: {self.source!r}")

        # Prefer MJPG for higher USB webcam throughput at 720p/1080p when supported.
        if isinstance(self.source, int):
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            cap.set(cv2.CAP_PROP_FPS, self.target_fps)

        self._cap = cap
        self._last_frame_ts = None
        self._measured_fps = 0.0
        info = self.info()
        logger.info(
            "Camera opened: source=%r %dx%d @ %.1f FPS (%s)",
            info.index_or_source,
            info.width,
            info.height,
            info.fps,
            info.backend,
        )
        return info

    def info(self) -> CameraInfo:
        if not self.is_open or self._cap is None:
            return CameraInfo(
                index_or_source=self.source,
                width=0,
                height=0,
                fps=0.0,
                backend="none",
                is_open=False,
            )
        return CameraInfo(
            index_or_source=self.source,
            width=int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            height=int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            fps=float(self._cap.get(cv2.CAP_PROP_FPS) or 0.0),
            backend=self._cap.getBackendName(),
            is_open=True,
        )

    def read(self) -> np.ndarray:
        """Read a single BGR frame from the camera and update FPS estimate."""
        if not self.is_open or self._cap is None:
            raise CameraUnavailableError("Camera stream is not open.")

        ok, frame = self._cap.read()
        if not ok or frame is None:
            raise CameraUnavailableError(f"Failed to read frame from camera source: {self.source!r}")

        now = time.perf_counter()
        if self._last_frame_ts is not None:
            dt = now - self._last_frame_ts
            if dt > 0:
                inst_fps = 1.0 / dt
                self._measured_fps = (
                    inst_fps if self._measured_fps == 0.0 else (0.85 * self._measured_fps + 0.15 * inst_fps)
                )
        self._last_frame_ts = now
        return frame

    def release(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
            self._last_frame_ts = None

    def __enter__(self) -> CameraStream:
        self.open()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.release()
