"""Core face similarity, embedding audit, and per-track quorum voting."""

from __future__ import annotations

import collections
from dataclasses import dataclass
from typing import Optional, Protocol

import numpy as np

from survilai.config import (
    DISPLAY_MIN_CONFIDENCE,
    RECOGNITION_COSINE_THRESHOLD,
    VOTING_MIN_VOTES,
    VOTING_WINDOW_FRAMES,
)


@dataclass(frozen=True)
class RecognitionResult:
    """Single-frame or voted recognition verdict."""

    identity: str
    score: float
    confirmed: bool


@dataclass(frozen=True)
class VoteSample:
    """One per-frame observation pushed into a track's VotingBuffer."""

    identity: str
    person_id: Optional[int]
    score: float


@dataclass(frozen=True)
class VoteVerdict:
    """Aggregated quorum state for a tracked face."""

    person_id: Optional[int]
    identity: str
    vote_count: int
    mean_score: float
    confirmed: bool
    is_unknown_confirmed: bool


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two 1-D or flatten-compatible vectors."""
    vec_a = np.asarray(a, dtype=np.float32).reshape(-1)
    vec_b = np.asarray(b, dtype=np.float32).reshape(-1)
    denom = float(np.linalg.norm(vec_a) * np.linalg.norm(vec_b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(vec_a, vec_b) / denom)


class VotingBuffer:
    """Per-track sliding-window quorum voter for known and unknown faces.

    - Known identity confirms once the same non-None `person_id` achieves
      `min_votes` within the sliding `window` and holds the strict plurality.
    - Unknown identity (`person_id is None`) confirms only after
      `unknown_min_votes` consecutive unknown observations so fleeting false
      positives or brief partial frames never emit spurious `unknown_person`
      events.
    """

    def __init__(
        self,
        window: int = VOTING_WINDOW_FRAMES,
        min_votes: int = VOTING_MIN_VOTES,
        unknown_min_votes: int | None = None,
    ) -> None:
        self.window = max(1, int(window))
        self.min_votes = max(1, int(min_votes))
        self.unknown_min_votes = (
            max(1, int(unknown_min_votes))
            if unknown_min_votes is not None
            else max(self.min_votes + 1, min(self.window, 5))
        )
        self._votes: collections.deque[VoteSample] = collections.deque(maxlen=self.window)
        self._consecutive_unknown = 0

    def push(
        self,
        identity: str,
        person_id: Optional[int] = None,
        score: float = 0.0,
    ) -> None:
        """Record one frame observation for this track."""
        normalized_name = identity or "Unknown"
        is_unknown = person_id is None and normalized_name.lower() == "unknown"
        if is_unknown:
            self._consecutive_unknown += 1
            sample = VoteSample("Unknown", None, float(score))
        else:
            self._consecutive_unknown = 0
            key_pid = person_id if person_id is not None else hash(normalized_name)
            sample = VoteSample(normalized_name, key_pid, float(score))
        self._votes.append(sample)

    def status(self) -> VoteVerdict:
        """Return the current voted identity and confirmation status."""
        if not self._votes:
            return VoteVerdict(None, "Unknown", 0, 0.0, False, False)

        # Group by (person_id, identity) so unknown competes fairly.
        buckets: dict[tuple[Optional[int], str], list[float]] = collections.defaultdict(list)
        for sample in self._votes:
            buckets[(sample.person_id, sample.identity)].append(sample.score)

        (top_pid, top_name), top_scores = max(
            buckets.items(),
            key=lambda item: (len(item[1]), float(np.mean(item[1]))),
        )
        top_count = len(top_scores)
        mean_score = float(np.mean(top_scores))

        if top_pid is not None:
            confirmed = top_count >= self.min_votes
            return VoteVerdict(
                person_id=top_pid,
                identity=top_name,
                vote_count=top_count,
                mean_score=mean_score,
                confirmed=confirmed,
                is_unknown_confirmed=False,
            )

        unknown_confirmed = (
            self._consecutive_unknown >= self.unknown_min_votes
            and top_count >= self.min_votes
        )
        return VoteVerdict(
            person_id=None,
            identity="Unknown",
            vote_count=top_count,
            mean_score=mean_score,
            confirmed=unknown_confirmed,
            is_unknown_confirmed=unknown_confirmed,
        )

    def verdict(self) -> tuple[str, int, bool]:
        """Backward-compatible tuple view: (winning_identity, vote_count, confirmed)."""
        v = self.status()
        return v.identity, v.vote_count, v.confirmed

    def reset(self) -> None:
        self._votes.clear()
        self._consecutive_unknown = 0


def audit_embeddings(embeddings: list[np.ndarray], max_similarity: float = 0.98) -> dict:
    """Check diversity and duplicate pairs across stored embeddings for one identity."""
    n = len(embeddings)
    if n == 0:
        return {"count": 0, "duplicates": 0, "recommendation": "No embeddings found"}

    duplicates = 0
    duplicate_pairs: list[tuple[int, int]] = []
    for i in range(n):
        for j in range(i + 1, n):
            sim = cosine_similarity(embeddings[i], embeddings[j])
            if sim >= max_similarity:
                duplicates += 1
                duplicate_pairs.append((i, j))

    diversity_score = 1.0 - (duplicates / max(1, n * (n - 1) / 2))
    rec = "OK"
    if diversity_score < 0.5:
        rec = (
            "CRITICAL: Stored embeddings are nearly identical. "
            "Re-enroll across different angles and lighting."
        )
    elif diversity_score < 0.75:
        rec = "WARNING: Add more diverse angles and lighting samples."

    return {
        "count": n,
        "duplicates": duplicates,
        "duplicate_pairs": duplicate_pairs,
        "diversity_score": round(diversity_score, 3),
        "recommendation": rec,
    }


class EmbeddingMatcher:
    """In-memory cosine matcher used by legacy CLI/tests."""

    def __init__(self, database: dict[str, list[np.ndarray]]) -> None:
        self.database = database

    def identify(
        self,
        query_embedding: np.ndarray,
        min_confidence: float = DISPLAY_MIN_CONFIDENCE,
    ) -> RecognitionResult:
        if not self.database:
            return RecognitionResult("unknown", 0.0, False)

        best_name = "unknown"
        best_sim = 0.0
        for person_name, embeddings in self.database.items():
            for stored_emb in embeddings:
                sim = cosine_similarity(query_embedding, stored_emb)
                if sim > best_sim:
                    best_sim = sim
                    best_name = person_name

        if best_sim < RECOGNITION_COSINE_THRESHOLD:
            return RecognitionResult("unknown", best_sim, False)

        return RecognitionResult(best_name, best_sim, best_sim >= min_confidence)

    def identify_with_voting(
        self,
        query_embedding: np.ndarray,
        voting_buffer: VotingBuffer,
    ) -> RecognitionResult:
        frame_result = self.identify(query_embedding)
        pid = None if frame_result.identity == "unknown" else hash(frame_result.identity)
        voting_buffer.push(frame_result.identity, person_id=pid, score=frame_result.score)
        verdict = voting_buffer.status()
        return RecognitionResult(
            identity=verdict.identity if verdict.confirmed else "unknown",
            score=verdict.mean_score if verdict.confirmed else frame_result.score,
            confirmed=verdict.confirmed,
        )


class Recognizer(Protocol):
    """Legacy Phase 1 recognizer protocol."""

    def identify(self, face_image) -> RecognitionResult: ...


class RecognitionNotConfigured:
    """Phase 1 placeholder recognizer."""

    def identify(self, _face_image) -> RecognitionResult:
        return RecognitionResult(identity="unknown", score=0.0, confirmed=False)
