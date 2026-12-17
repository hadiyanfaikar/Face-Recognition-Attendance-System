from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Iterable

import numpy as np

from app.face_recognition.embedder import l2_normalize


class MatchStatus(str, Enum):
    RECOGNIZED = "recognized"
    UNCERTAIN = "uncertain"
    UNKNOWN = "unknown"


@dataclass
class GalleryEntry:
    user_id: int | str
    identity_name: str
    embedding: np.ndarray  # L2-normalized (512,)


@dataclass
class MatchResult:
    """Cosine similarity matching output (distinct from RetinaFace detection_score)."""

    status: MatchStatus
    user_id: int | str | None
    identity_name: str | None
    similarity: float
    threshold: float
    margin_to_second_best: float | None = None

    def to_dict(self) -> dict:
        return {
            "status": self.status.value,
            "user_id": self.user_id,
            "identity_name": self.identity_name,
            "similarity": round(float(self.similarity), 4),
            "threshold": round(float(self.threshold), 4),
            "margin_to_second_best": (
                round(float(self.margin_to_second_best), 4)
                if self.margin_to_second_best is not None
                else None
            ),
        }


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Compute cosine similarity between two embedding vectors in [-1.0, 1.0]."""
    a = l2_normalize(vec_a)
    b = l2_normalize(vec_b)
    return float(np.clip(np.dot(a, b), -1.0, 1.0))


class FaceMatcher:
    """In-memory vectorized cosine-similarity matcher for registered face embeddings."""

    def __init__(
        self,
        similarity_threshold: float = 0.45,
        uncertain_margin: float = 0.05,
        min_ambiguity_gap: float = 0.03,
    ) -> None:
        self.similarity_threshold = similarity_threshold
        self.uncertain_margin = uncertain_margin
        self.min_ambiguity_gap = min_ambiguity_gap
        self._entries: list[GalleryEntry] = []
        self._matrix: np.ndarray | None = None  # (N, D)

    @property
    def size(self) -> int:
        return len(self._entries)

    def _rebuild_matrix(self) -> None:
        if not self._entries:
            self._matrix = None
            return
        self._matrix = np.vstack([e.embedding for e in self._entries]).astype(np.float32)

    def set_gallery(self, entries: Iterable[GalleryEntry]) -> None:
        self._entries = [
            GalleryEntry(
                user_id=e.user_id,
                identity_name=e.identity_name,
                embedding=l2_normalize(e.embedding),
            )
            for e in entries
        ]
        self._rebuild_matrix()

    def add_entry(self, entry: GalleryEntry) -> None:
        normalized = GalleryEntry(
            user_id=entry.user_id,
            identity_name=entry.identity_name,
            embedding=l2_normalize(entry.embedding),
        )
        # Replace if user_id already exists
        self._entries = [e for e in self._entries if e.user_id != normalized.user_id]
        self._entries.append(normalized)
        self._rebuild_matrix()

    def remove_user(self, user_id: int | str) -> bool:
        before = len(self._entries)
        self._entries = [e for e in self._entries if e.user_id != user_id]
        changed = len(self._entries) != before
        if changed:
            self._rebuild_matrix()
        return changed

    def match(self, query_embedding: np.ndarray) -> MatchResult:
        """Compare query embedding against gallery using cosine similarity."""
        if self._matrix is None or not self._entries:
            return MatchResult(
                status=MatchStatus.UNKNOWN,
                user_id=None,
                identity_name=None,
                similarity=0.0,
                threshold=self.similarity_threshold,
                margin_to_second_best=None,
            )

        q = l2_normalize(query_embedding)
        sims = np.clip(self._matrix @ q, -1.0, 1.0)
        order = np.argsort(sims)[::-1]
        best_idx = int(order[0])
        best_sim = float(sims[best_idx])
        best_entry = self._entries[best_idx]

        margin: float | None = None
        if len(order) > 1:
            second_sim = float(sims[int(order[1])])
            margin = best_sim - second_sim

        if best_sim >= self.similarity_threshold:
            # Guard against ambiguous near-ties between two distinct registered identities.
            if margin is not None and margin < self.min_ambiguity_gap:
                return MatchResult(
                    status=MatchStatus.UNCERTAIN,
                    user_id=best_entry.user_id,
                    identity_name=best_entry.identity_name,
                    similarity=best_sim,
                    threshold=self.similarity_threshold,
                    margin_to_second_best=margin,
                )
            return MatchResult(
                status=MatchStatus.RECOGNIZED,
                user_id=best_entry.user_id,
                identity_name=best_entry.identity_name,
                similarity=best_sim,
                threshold=self.similarity_threshold,
                margin_to_second_best=margin,
            )

        if best_sim >= (self.similarity_threshold - self.uncertain_margin):
            return MatchResult(
                status=MatchStatus.UNCERTAIN,
                user_id=best_entry.user_id,
                identity_name=best_entry.identity_name,
                similarity=best_sim,
                threshold=self.similarity_threshold,
                margin_to_second_best=margin,
            )

        return MatchResult(
            status=MatchStatus.UNKNOWN,
            user_id=None,
            identity_name=None,
            similarity=best_sim,
            threshold=self.similarity_threshold,
            margin_to_second_best=margin,
        )
