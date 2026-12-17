from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1] / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import get_settings
from app.core.gpu import get_onnx_providers, verify_gpu
from app.face_recognition.camera import CameraStream, CameraUnavailableError
from app.face_recognition.detector import FaceDetector


def test_settings_load():
    settings = get_settings()
    assert settings.APP_NAME
    assert settings.DETECTION_INPUT_SIZE > 0
    assert settings.models_path.exists()


def test_gpu_verification_and_cpu_fallback():
    # 1. Explicit CPU fallback mode must always succeed cleanly
    cpu_status = verify_gpu(use_gpu=False)
    assert cpu_status.cuda_verified is False
    assert cpu_status.active_provider == "CPUExecutionProvider"
    assert cpu_status.fallback_reason is not None

    # 2. GPU mode: must verify actual CUDA execution when GPU is present
    settings = get_settings()
    providers, gpu_status = get_onnx_providers(
        use_gpu=settings.USE_GPU,
        device_id=settings.GPU_DEVICE_ID,
        mem_limit_mb=settings.ONNX_CUDA_MEM_LIMIT_MB,
    )
    assert len(providers) >= 1
    if gpu_status.gpu_detected and gpu_status.cuda_provider_available:
        assert gpu_status.cuda_verified is True
        assert gpu_status.active_provider == "CUDAExecutionProvider"
        assert gpu_status.inference_test_ms is not None and gpu_status.inference_test_ms >= 0.0


def test_camera_unavailable_raises():
    cam = CameraStream(source=99)
    with pytest.raises(CameraUnavailableError):
        cam.open()


def test_camera_read_without_open_raises():
    cam = CameraStream(source=0)
    with pytest.raises(CameraUnavailableError):
        cam.read()


def test_retinaface_detector_loads_and_runs():
    settings = get_settings()
    detector = FaceDetector(
        model_name=settings.DETECTION_MODEL_NAME,
        models_dir=settings.models_path,
        score_threshold=settings.DETECTION_SCORE_THRESHOLD,
        input_size=settings.DETECTION_INPUT_SIZE,
        use_gpu=settings.USE_GPU,
        device_id=settings.GPU_DEVICE_ID,
        mem_limit_mb=settings.ONNX_CUDA_MEM_LIMIT_MB,
    )
    status = detector.load()
    assert status.active_provider in ("CUDAExecutionProvider", "CPUExecutionProvider")

    # Empty frame returns []
    assert detector.detect(np.empty((0, 0, 3), dtype=np.uint8)) == []

    # Blank frame runs inference cleanly and records latency
    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    faces = detector.detect(blank)
    assert isinstance(faces, list)
    assert detector.last_inference_ms > 0.0

    # Drawing helper preserves shape
    annotated = detector.draw_detections(
        blank,
        faces,
        fps=30.0,
        inference_ms=detector.last_inference_ms,
        provider=status.active_provider,
    )
    assert annotated.shape == blank.shape
