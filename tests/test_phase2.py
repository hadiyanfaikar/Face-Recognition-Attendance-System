from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1] / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import get_settings
from app.face_recognition.detector import DetectedFace, FaceDetector
from app.face_recognition.embedder import FaceEmbedder, l2_normalize
from app.face_recognition.matcher import FaceMatcher, GalleryEntry, MatchStatus, cosine_similarity
from app.face_recognition.pipeline import FaceRecognitionPipeline
from app.face_recognition.quality import validate_face_quality


def _make_unit_vec(seed: int, dim: int = 512) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return l2_normalize(rng.standard_normal(dim).astype(np.float32))


def test_arcface_embedder_loads_aligns_and_normalizes():
    settings = get_settings()
    embedder = FaceEmbedder(
        model_name=settings.DETECTION_MODEL_NAME,
        models_dir=settings.models_path,
        use_gpu=settings.USE_GPU,
        device_id=settings.GPU_DEVICE_ID,
        mem_limit_mb=settings.ONNX_CUDA_MEM_LIMIT_MB,
    )
    status = embedder.load()
    assert status.active_provider in ("CUDAExecutionProvider", "CPUExecutionProvider")

    # Synthetic 480x640 image with canonical 5-point landmarks
    frame = np.full((480, 640, 3), 128, dtype=np.uint8)
    landmarks = np.array(
        [
            [260.0, 200.0],
            [340.0, 200.0],
            [300.0, 250.0],
            [270.0, 300.0],
            [330.0, 300.0],
        ],
        dtype=np.float32,
    )
    emb, aligned = embedder.extract_embedding(frame, landmarks, return_aligned=True)
    assert aligned.shape == (112, 112, 3)
    assert emb.shape == (512,)
    assert emb.dtype == np.float32
    assert np.isclose(np.linalg.norm(emb), 1.0, atol=1e-4)
    assert embedder.last_inference_ms > 0.0


def test_face_quality_validation():
    rng = np.random.default_rng(7)
    # Sharp, mid-brightness textured frame
    sharp_frame = rng.integers(70, 190, size=(480, 640, 3), dtype=np.uint8)
    good_face = DetectedFace(
        bbox=(180, 100, 360, 300),
        detection_score=0.95,
        landmarks=np.zeros((5, 2), dtype=np.float32),
    )
    ok = validate_face_quality(sharp_frame, good_face)
    assert ok.is_valid is True
    assert ok.reasons == []

    # Too small & low detection confidence
    small_face = DetectedFace(bbox=(10, 10, 50, 50), detection_score=0.40, landmarks=None)
    bad = validate_face_quality(sharp_frame, small_face)
    assert bad.is_valid is False
    assert len(bad.reasons) >= 3

    # Dark & uniform (blurry) frame
    dark_frame = np.full((480, 640, 3), 10, dtype=np.uint8)
    dark_res = validate_face_quality(dark_frame, good_face)
    assert dark_res.is_valid is False
    assert any("blurry" in r for r in dark_res.reasons)
    assert any("dark" in r for r in dark_res.reasons)


def test_cosine_matcher_recognized_uncertain_unknown():
    matcher = FaceMatcher(similarity_threshold=0.45, uncertain_margin=0.05, min_ambiguity_gap=0.03)
    v1 = _make_unit_vec(1)
    v2 = _make_unit_vec(2)
    v3 = _make_unit_vec(3)

    # Empty gallery -> UNKNOWN
    empty_res = matcher.match(v1)
    assert empty_res.status == MatchStatus.UNKNOWN

    matcher.set_gallery(
        [
            GalleryEntry(user_id=1, identity_name="Alice", embedding=v1),
            GalleryEntry(user_id=2, identity_name="Bob", embedding=v2),
        ]
    )

    # High similarity to Alice -> RECOGNIZED
    q_alice = l2_normalize(v1 + 0.1 * v3)
    res_alice = matcher.match(q_alice)
    assert res_alice.status == MatchStatus.RECOGNIZED
    assert res_alice.user_id == 1
    assert res_alice.identity_name == "Alice"
    assert res_alice.similarity >= 0.45

    # Unrelated vector -> UNKNOWN
    res_unknown = matcher.match(v3)
    assert res_unknown.status == MatchStatus.UNKNOWN
    assert res_unknown.user_id is None

    # Constructed uncertain band: 0.42 similarity with Alice (threshold 0.45, margin 0.05)
    ortho = l2_normalize(v3 - np.dot(v3, v1) * v1)
    q_uncertain = l2_normalize(0.42 * v1 + np.sqrt(1.0 - 0.42**2) * ortho)
    res_uncertain = matcher.match(q_uncertain)
    assert res_uncertain.status == MatchStatus.UNCERTAIN
    assert np.isclose(res_uncertain.similarity, 0.42, atol=0.02)

    # Ambiguous near-tie between Alice and Bob -> UNCERTAIN
    q_tie = l2_normalize(v1 + v2)
    res_tie = matcher.match(q_tie)
    assert res_tie.status == MatchStatus.UNCERTAIN


def test_pipeline_process_frame_and_duplicate_enrollment(monkeypatch):
    settings = get_settings()
    detector = FaceDetector(
        model_name=settings.DETECTION_MODEL_NAME,
        models_dir=settings.models_path,
        use_gpu=settings.USE_GPU,
        device_id=settings.GPU_DEVICE_ID,
        mem_limit_mb=settings.ONNX_CUDA_MEM_LIMIT_MB,
    )
    embedder = FaceEmbedder(
        model_name=settings.DETECTION_MODEL_NAME,
        models_dir=settings.models_path,
        use_gpu=settings.USE_GPU,
        device_id=settings.GPU_DEVICE_ID,
        mem_limit_mb=settings.ONNX_CUDA_MEM_LIMIT_MB,
    )
    matcher = FaceMatcher(similarity_threshold=0.45)
    pipeline = FaceRecognitionPipeline(detector=detector, embedder=embedder, matcher=matcher)
    pipeline.load()

    # Blank frame runs end-to-end without error
    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    frame_res = pipeline.process_frame(blank)
    assert frame_res.faces == []
    assert frame_res.total_ms > 0.0

    # Test enrollment + duplicate detection with deterministic face detection stub
    rng = np.random.default_rng(42)
    sample_frames = [rng.integers(70, 190, size=(480, 640, 3), dtype=np.uint8) for _ in range(3)]
    landmarks = np.array(
        [
            [260.0, 200.0],
            [340.0, 200.0],
            [300.0, 250.0],
            [270.0, 300.0],
            [330.0, 300.0],
        ],
        dtype=np.float32,
    )
    stub_det = DetectedFace(bbox=(180, 100, 360, 300), detection_score=0.96, landmarks=landmarks)
    monkeypatch.setattr(detector, "detect", lambda _f: [stub_det])

    enroll_ok = pipeline.enroll_samples(sample_frames, min_samples=3, duplicate_threshold=0.60)
    assert enroll_ok.success is True
    assert enroll_ok.embedding is not None
    assert np.isclose(np.linalg.norm(enroll_ok.embedding), 1.0, atol=1e-4)

    # Register into matcher and verify duplicate identity detection blocks re-enrollment
    matcher.add_entry(GalleryEntry(user_id=101, identity_name="Test User", embedding=enroll_ok.embedding))
    enroll_dup = pipeline.enroll_samples(sample_frames, min_samples=3, duplicate_threshold=0.60)
    assert enroll_dup.success is False
    assert enroll_dup.duplicate_user_id == 101
    assert "Duplicate identity" in enroll_dup.message
