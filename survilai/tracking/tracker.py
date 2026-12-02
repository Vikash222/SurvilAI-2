"""Per-camera multi-person spatial tracking with per-track quorum voting."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import hypot
from typing import Iterable, Optional

from survilai.config import (
    TRACKER_MAX_DISTANCE,
    TRACKER_MAX_MISSED,
    TRACKER_MIN_IOU,
    VOTING_MIN_VOTES,
    VOTING_WINDOW_FRAMES,
)
from survilai.core.recognition import VotingBuffer


def _bbox_iou(box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _bbox_centroid(bbox: tuple[int, int, int, int]) -> tuple[int, int]:
    x1, y1, x2, y2 = bbox
    return ((x1 + x2) // 2, (y1 + y2) // 2)


@dataclass(frozen=True)
class DetectionObservation:
    """Single-frame detection passed to CentroidTracker."""

    bbox: tuple[int, int, int, int]
    person_id: Optional[int]
    label: str
    score: float


@dataclass
class Track:
    """Tracked face across consecutive frames with isolated VotingBuffer."""

    track_id: int
    camera_id: str
    bbox: tuple[int, int, int, int]
    person_id: Optional[int] = None
    label: str = "Unknown"
    score: float = 0.0
    confirmed: bool = False
    is_unknown_confirmed: bool = False
    missed: int = 0
    history: list[tuple[int, int]] = field(default_factory=list)
    voting_buffer: VotingBuffer = field(default_factory=VotingBuffer)
    last_event_at: dict[tuple[str, Optional[int]], float] = field(default_factory=dict)

    @property
    def centroid(self) -> tuple[int, int]:
        return _bbox_centroid(self.bbox)

    def push_observation(
        self,
        bbox: tuple[int, int, int, int],
        person_id: Optional[int],
        label: str,
        score: float,
    ) -> None:
        """Update track geometry and advance this track's VotingBuffer."""
        self.bbox = bbox
        self.missed = 0
        self.history.append(self.centroid)
        if len(self.history) > 50:
            self.history = self.history[-50:]

        self.voting_buffer.push(label, person_id=person_id, score=score)
        verdict = self.voting_buffer.status()
        self.person_id = verdict.person_id
        self.label = verdict.identity
        self.score = verdict.mean_score if verdict.confirmed else score
        self.confirmed = verdict.confirmed
        self.is_unknown_confirmed = verdict.is_unknown_confirmed

    def display_label(self) -> str:
        """Render overlay text reflecting confirmation status."""
        if self.confirmed and self.person_id is not None:
            return f"T{self.track_id} {self.label} {self.score:.2f}"
        if self.is_unknown_confirmed:
            return f"T{self.track_id} Unknown"
        return f"T{self.track_id} Verifying..."


class CentroidTracker:
    """Associate detections to tracks via IoU + centroid distance and run per-track voting."""

    def __init__(
        self,
        camera_id: str = "",
        max_distance: float = TRACKER_MAX_DISTANCE,
        max_missed: int = TRACKER_MAX_MISSED,
        min_iou: float = TRACKER_MIN_IOU,
        voting_window: int = VOTING_WINDOW_FRAMES,
        voting_min_votes: int = VOTING_MIN_VOTES,
        unknown_min_votes: int | None = None,
    ) -> None:
        self.camera_id = str(camera_id)
        self.max_distance = float(max_distance)
        self.max_missed = int(max_missed)
        self.min_iou = float(min_iou)
        self.voting_window = int(voting_window)
        self.voting_min_votes = int(voting_min_votes)
        self.unknown_min_votes = unknown_min_votes
        self._next_id = 1
        self.tracks: dict[int, Track] = {}

    def _normalize_item(self, item) -> DetectionObservation:
        if isinstance(item, DetectionObservation):
            return item
        bbox, field1, field2, field3 = item
        # Legacy tuple: (bbox, label, score, confirmed) vs (bbox, person_id, label, score)
        if isinstance(field1, str):
            pid = None if field1.lower() == "unknown" else hash(field1)
            return DetectionObservation(bbox=bbox, person_id=pid, label=field1, score=float(field2))
        return DetectionObservation(bbox=bbox, person_id=field1, label=str(field2), score=float(field3))

    def update(self, detections: Iterable[DetectionObservation | tuple]) -> list[Track]:
        """Match detections globally to existing tracks, update votes, and prune expired tracks."""
        obs = [self._normalize_item(item) for item in detections]

        # Build sorted candidate pairs (lower cost = stronger match).
        candidates: list[tuple[float, int, int]] = []
        for track_id, track in self.tracks.items():
            tx, ty = track.centroid
            for det_idx, det in enumerate(obs):
                dx, dy = _bbox_centroid(det.bbox)
                dist = hypot(dx - tx, dy - ty)
                iou = _bbox_iou(track.bbox, det.bbox)
                if dist <= self.max_distance or iou >= self.min_iou:
                    cost = (dist / max(self.max_distance, 1.0)) - (1.5 * iou)
                    candidates.append((cost, track_id, det_idx))

        candidates.sort(key=lambda pair: pair[0])
        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()

        for _cost, track_id, det_idx in candidates:
            if track_id in matched_tracks or det_idx in matched_dets:
                continue
            det = obs[det_idx]
            self.tracks[track_id].push_observation(det.bbox, det.person_id, det.label, det.score)
            matched_tracks.add(track_id)
            matched_dets.add(det_idx)

        for track_id, track in self.tracks.items():
            if track_id not in matched_tracks:
                track.missed += 1

        for det_idx, det in enumerate(obs):
            if det_idx in matched_dets:
                continue
            track = Track(
                track_id=self._next_id,
                camera_id=self.camera_id,
                bbox=det.bbox,
                voting_buffer=VotingBuffer(
                    window=self.voting_window,
                    min_votes=self.voting_min_votes,
                    unknown_min_votes=self.unknown_min_votes,
                ),
            )
            track.push_observation(det.bbox, det.person_id, det.label, det.score)
            self.tracks[self._next_id] = track
            self._next_id += 1

        self.tracks = {
            tid: track for tid, track in self.tracks.items() if track.missed <= self.max_missed
        }
        return [self.tracks[tid] for tid in sorted(self.tracks)]

    def active_confirmed_tracks(self) -> list[Track]:
        """Return currently active tracks whose identity has reached voting quorum."""
        return [t for t in self.tracks.values() if t.confirmed]


class CrossCameraTracker:
    """Coordinate per-camera CentroidTrackers and correlate embeddings across cameras."""

    def __init__(self, camera_ids: list[str]) -> None:
        self.trackers: dict[str, CentroidTracker] = {
            cam_id: CentroidTracker(camera_id=cam_id) for cam_id in camera_ids
        }
        self._global_map: dict[tuple[str, int], int] = {}
        self._next_global_id = 1
        self._global_embeddings: dict[int, list] = {}

    def update(self, camera_id: str, detections: Iterable[DetectionObservation | tuple]) -> list[Track]:
        if camera_id not in self.trackers:
            self.trackers[camera_id] = CentroidTracker(camera_id=camera_id)
        return self.trackers[camera_id].update(detections)

    def assign_global_id(
        self,
        camera_id: str,
        local_track_id: int,
        embedding=None,
        similarity_fn=None,
        threshold: float = 0.45,
    ) -> int:
        key = (camera_id, local_track_id)
        if key in self._global_map:
            return self._global_map[key]

        if embedding is not None and similarity_fn is not None:
            for gid, stored_embs in self._global_embeddings.items():
                for stored in stored_embs:
                    if similarity_fn(embedding, stored) >= threshold:
                        self._global_map[key] = gid
                        self._global_embeddings[gid].append(embedding)
                        return gid

        gid = self._next_global_id
        self._next_global_id += 1
        self._global_map[key] = gid
        if embedding is not None:
            self._global_embeddings[gid] = [embedding]
        return gid

    def get_global_id(self, camera_id: str, local_track_id: int) -> int | None:
        return self._global_map.get((camera_id, local_track_id))

    def all_confirmed_tracks(self) -> dict[str, list[Track]]:
        return {
            cam_id: tracker.active_confirmed_tracks()
            for cam_id, tracker in self.trackers.items()
        }
