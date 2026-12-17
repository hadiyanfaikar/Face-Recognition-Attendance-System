from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import numpy as np

from app.core.gpu import GPUStatus, get_onnx_providers, preload_cuda_dlls

logger = logging.getLogger(__name__)


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    """Return L2-normalized float32 vector (unit norm)."""
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12:
        raise ValueError("Cannot L2-normalize a zero-norm embedding vector.")
    return arr / norm


class FaceEmbedder:
    """ArcFace 512-d face embedding extractor with 5-point similarity alignment."""

    def __init__(
        self,
        model_name: str = "buffalo_l",
        models_dir: str | Path = "../models",
        use_gpu: bool = True,
        device_id: int = 0,
        mem_limit_mb: int = 2048,
    ) -> None:
        self.model_name = model_name
        self.models_dir = Path(models_dir).resolve()
        self.use_gpu = use_gpu
        self.device_id = device_id
        self.mem_limit_mb = mem_limit_mb

        self._rec_model: Any = None
        self.gpu_status: GPUStatus | None = None
        self.last_inference_ms: float = 0.0

    def load(self) -> GPUStatus:
        """Load ArcFace recognition ONNX model once with verified GPU/CPU providers."""
        if self._rec_model is not None and self.gpu_status is not None:
            return self.gpu_status

        preload_cuda_dlls()
        from insightface import model_zoo
        from insightface.utils.storage import ensure_available

        providers, status = get_onnx_providers(
            use_gpu=self.use_gpu,
            device_id=self.device_id,
            mem_limit_mb=self.mem_limit_mb,
        )
        self.gpu_status = status

        self.models_dir.mkdir(parents=True, exist_ok=True)
        model_dir = Path(ensure_available("models", self.model_name, root=str(self.models_dir)))

        rec_model = None
        for onnx_file in sorted(model_dir.glob("*.onnx")):
            candidate = model_zoo.get_model(str(onnx_file), providers=providers)
            if candidate is not None and getattr(candidate, "taskname", None) == "recognition":
                rec_model = candidate
                break

        if rec_model is None:
            raise RuntimeError(f"Recognition model not found in InsightFace pack '{self.model_name}' at {model_dir}.")

        ctx_id = self.device_id if status.cuda_verified else -1
        rec_model.prepare(ctx_id=ctx_id)

        self._rec_model = rec_model
        logger.info(
            "ArcFace embedder loaded (model=%s, provider=%s)",
            self.model_name,
            status.active_provider,
        )
        return status

    @staticmethod
    def align_face(frame_bgr: np.ndarray, landmarks: np.ndarray, image_size: int = 112) -> np.ndarray:
        """Align face to 112x112 canonical pose using 5-point RetinaFace landmarks."""
        from insightface.utils import face_align

        if landmarks is None or landmarks.shape != (5, 2):
            raise ValueError(f"Expected (5, 2) landmarks for alignment, got {None if landmarks is None else landmarks.shape}")
        return face_align.norm_crop(frame_bgr, landmark=landmarks, image_size=image_size)

    def extract_embedding(
        self,
        frame_bgr: np.ndarray,
        landmarks: np.ndarray,
        return_aligned: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """Align face from frame_bgr + 5-pt landmarks and return L2-normalized 512-d ArcFace embedding."""
        if self._rec_model is None:
            self.load()

        aligned = self.align_face(frame_bgr, landmarks, image_size=112)

        t0 = time.perf_counter()
        raw_feat = self._rec_model.get_feat(aligned)
        self.last_inference_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        embedding = l2_normalize(raw_feat)
        if return_aligned:
            return embedding, aligned
        return embedding
