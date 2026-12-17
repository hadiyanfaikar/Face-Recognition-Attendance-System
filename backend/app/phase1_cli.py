"""Phase 1 CLI verification tool: GPU check, camera probe, and RetinaFace detection."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Allow running directly via `python -m app.phase1_cli` from backend/
BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import get_settings
from app.core.gpu import verify_gpu
from app.face_recognition.camera import CameraStream, CameraUnavailableError, list_available_cameras
from app.face_recognition.detector import FaceDetector


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 1: GPU, Camera & RetinaFace Verification")
    parser.add_argument("--probe-cameras", action="store_true", help="List available local cameras")
    parser.add_argument("--webcam-frames", type=int, default=0, help="Capture N frames and run RetinaFace")
    args = parser.parse_args()

    settings = get_settings()
    gpu_status = verify_gpu(
        use_gpu=settings.USE_GPU,
        device_id=settings.GPU_DEVICE_ID,
        mem_limit_mb=settings.ONNX_CUDA_MEM_LIMIT_MB,
    )
    print("=== GPU Verification ===")
    print(json.dumps(gpu_status.to_dict(), indent=2))

    if args.probe_cameras:
        print("\n=== Available Cameras ===")
        print(json.dumps(list_available_cameras(), indent=2))

    if args.webcam_frames > 0:
        detector = FaceDetector(
            model_name=settings.DETECTION_MODEL_NAME,
            models_dir=settings.models_path,
            score_threshold=settings.DETECTION_SCORE_THRESHOLD,
            input_size=settings.DETECTION_INPUT_SIZE,
            use_gpu=settings.USE_GPU,
            device_id=settings.GPU_DEVICE_ID,
            mem_limit_mb=settings.ONNX_CUDA_MEM_LIMIT_MB,
        )
        detector.load()

        try:
            with CameraStream(
                source=settings.parsed_camera_source,
                width=settings.CAMERA_WIDTH,
                height=settings.CAMERA_HEIGHT,
                target_fps=settings.CAMERA_FPS,
            ) as cam:
                for idx in range(args.webcam_frames):
                    frame = cam.read()
                    faces = detector.detect(frame)
                    print(
                        f"Frame {idx + 1}/{args.webcam_frames}: "
                        f"faces={len(faces)}, det_ms={detector.last_inference_ms}, fps={cam.measured_fps}"
                    )
        except CameraUnavailableError as exc:
            print(f"Camera error: {exc}", file=sys.stderr)
            return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
