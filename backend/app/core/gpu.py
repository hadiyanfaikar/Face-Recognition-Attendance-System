from __future__ import annotations

import logging
import subprocess
import time
from dataclasses import dataclass, asdict
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class GPUStatus:
    """Verified GPU and ONNX Runtime execution status."""

    gpu_detected: bool
    device_name: str | None
    driver_version: str | None
    vram_total_mb: int | None
    vram_used_mb: int | None
    gpu_utilization_pct: int | None
    providers_available: list[str]
    cuda_provider_available: bool
    cuda_verified: bool
    active_provider: str
    inference_test_ms: float | None
    fallback_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def preload_cuda_dlls() -> None:
    """Preload pip-installed NVIDIA CUDA/cuDNN shared libraries for ONNX Runtime."""
    try:
        import onnxruntime as ort

        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls(cuda=True, cudnn=True)
    except Exception as exc:
        logger.debug("onnxruntime.preload_dlls skipped or failed: %s", exc)


def _query_nvidia_smi(device_id: int = 0) -> dict[str, Any]:
    """Query basic GPU telemetry via nvidia-smi without assuming CUDA runtime works."""
    cmd = [
        "nvidia-smi",
        f"--id={device_id}",
        "--query-gpu=name,driver_version,memory.total,memory.used,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=3, check=True)
        line = result.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in line.split(",")]
        return {
            "gpu_detected": True,
            "device_name": parts[0],
            "driver_version": parts[1],
            "vram_total_mb": int(parts[2]),
            "vram_used_mb": int(parts[3]),
            "gpu_utilization_pct": int(parts[4]),
        }
    except Exception:
        return {
            "gpu_detected": False,
            "device_name": None,
            "driver_version": None,
            "vram_total_mb": None,
            "vram_used_mb": None,
            "gpu_utilization_pct": None,
        }


def _build_minimal_onnx_bytes() -> bytes:
    """Create a tiny 1-node ONNX Add graph in memory for actual execution verification."""
    import onnx
    from onnx import TensorProto, helper

    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])
    node = helper.make_node("Add", inputs=["x", "x"], outputs=["y"])
    graph = helper.make_graph([node], "cuda_verify", [x], [y])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    return model.SerializeToString()


def verify_gpu(use_gpu: bool = True, device_id: int = 0, mem_limit_mb: int = 2048) -> GPUStatus:
    """Verify NVIDIA GPU presence, ONNX Runtime CUDA provider, and actual CUDA inference."""
    preload_cuda_dlls()
    import onnxruntime as ort

    smi = _query_nvidia_smi(device_id)
    providers = ort.get_available_providers()
    cuda_available = "CUDAExecutionProvider" in providers

    if not use_gpu:
        return GPUStatus(
            **smi,
            providers_available=providers,
            cuda_provider_available=cuda_available,
            cuda_verified=False,
            active_provider="CPUExecutionProvider",
            inference_test_ms=None,
            fallback_reason="GPU disabled by configuration (USE_GPU=false).",
        )

    if not cuda_available:
        return GPUStatus(
            **smi,
            providers_available=providers,
            cuda_provider_available=False,
            cuda_verified=False,
            active_provider="CPUExecutionProvider",
            inference_test_ms=None,
            fallback_reason="CUDAExecutionProvider not available in onnxruntime.",
        )

    # Attempt an actual ONNX inference on CUDAExecutionProvider to verify runtime works.
    try:
        model_bytes = _build_minimal_onnx_bytes()
        cuda_options = {
            "device_id": device_id,
            "arena_extend_strategy": "kNextPowerOfTwo",
            "gpu_mem_limit": mem_limit_mb * 1024 * 1024,
            "cudnn_conv_algo_search": "EXHAUSTIVE",
            "do_copy_in_default_stream": True,
        }
        sess_opts = ort.SessionOptions()
        sess_opts.log_severity_level = 3

        session = ort.InferenceSession(
            model_bytes,
            sess_options=sess_opts,
            providers=[("CUDAExecutionProvider", cuda_options), "CPUExecutionProvider"],
        )
        active_providers = session.get_providers()
        if "CUDAExecutionProvider" not in active_providers:
            return GPUStatus(
                **smi,
                providers_available=providers,
                cuda_provider_available=cuda_available,
                cuda_verified=False,
                active_provider=active_providers[0] if active_providers else "CPUExecutionProvider",
                inference_test_ms=None,
                fallback_reason="ONNX session fell back to CPUExecutionProvider during initialization.",
            )

        sample = np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32)
        t0 = time.perf_counter()
        out = session.run(None, {"x": sample})[0]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        if not np.allclose(out, sample * 2.0):
            raise RuntimeError("CUDA verification inference output mismatch.")

        return GPUStatus(
            **smi,
            providers_available=providers,
            cuda_provider_available=True,
            cuda_verified=True,
            active_provider="CUDAExecutionProvider",
            inference_test_ms=round(elapsed_ms, 3),
            fallback_reason=None,
        )
    except Exception as exc:
        logger.warning("CUDA verification failed, falling back to CPU: %s", exc)
        return GPUStatus(
            **smi,
            providers_available=providers,
            cuda_provider_available=cuda_available,
            cuda_verified=False,
            active_provider="CPUExecutionProvider",
            inference_test_ms=None,
            fallback_reason=f"CUDA execution check failed: {exc}",
        )


def get_onnx_providers(
    use_gpu: bool = True,
    device_id: int = 0,
    mem_limit_mb: int = 2048,
) -> tuple[list[Any], GPUStatus]:
    """Return verified ONNX Runtime execution providers (CUDA + CPU fallback) and status."""
    status = verify_gpu(use_gpu=use_gpu, device_id=device_id, mem_limit_mb=mem_limit_mb)
    if status.cuda_verified:
        providers: list[Any] = [
            (
                "CUDAExecutionProvider",
                {
                    "device_id": device_id,
                    "arena_extend_strategy": "kNextPowerOfTwo",
                    "gpu_mem_limit": mem_limit_mb * 1024 * 1024,
                    "cudnn_conv_algo_search": "EXHAUSTIVE",
                    "do_copy_in_default_stream": True,
                },
            ),
            "CPUExecutionProvider",
        ]
    else:
        providers = ["CPUExecutionProvider"]
    return providers, status
