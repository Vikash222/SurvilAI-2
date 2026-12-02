"""Background per-camera ingestion, InsightFace inference, per-track voting, and MJPEG broadcast."""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from pathlib import Path
from typing import Callable, Iterator, Optional

import cv2
import numpy as np

from survildb.database import SurvilDB
from survilai.config import (
    DEFAULT_EVENT_COOLDOWN,
    DEFAULT_INFER_FPS,
    VOTING_MIN_VOTES,
    VOTING_WINDOW_FRAMES,
)
from survilai.live_recognition import LiveRecognizer
from survilai.tracking.tracker import CentroidTracker, DetectionObservation, Track

logger = logging.getLogger(__name__)


def _default_capture_factory(source: str):
    target = int(source) if str(source).isdigit() else source
    return cv2.VideoCapture(target)


class CameraWorker:
    """Dedicated background worker thread for a single enabled camera."""

    def __init__(
        self,
        db: SurvilDB,
        recognizer: LiveRecognizer,
        camera_id: int,
        source: str,
        capture_factory: Callable[[str], object] | None = None,
    ) -> None:
        self.db = db
        self.recognizer = recognizer
        self.camera_id = int(camera_id)
        self.source = str(source)
        self._capture_factory = capture_factory or _default_capture_factory

        self.infer_fps = max(0.5, float(os.getenv("SURVILAI_INFER_FPS", str(DEFAULT_INFER_FPS))))
        self.event_cooldown = float(
            os.getenv("SURVILAI_EVENT_COOLDOWN", str(DEFAULT_EVENT_COOLDOWN))
        )
        self.jpeg_quality = max(1, min(100, int(os.getenv("SURVILAI_JPEG_QUALITY", "80"))))

        self.motion_enabled = os.getenv("SURVILAI_MOTION_ENABLED", "1") == "1"
        self.motion_threshold = float(os.getenv("SURVILAI_MOTION_THRESHOLD", "25"))
        self.motion_min_area = int(os.getenv("SURVILAI_MOTION_MIN_AREA", "1500"))
        self.motion_resize_width = int(os.getenv("SURVILAI_MOTION_WIDTH", "640"))
        self.motion_check_interval = float(os.getenv("SURVILAI_MOTION_INTERVAL", "0.2"))

        self.snapshot_enabled = os.getenv("SURVILAI_SNAPSHOT_ENABLED", "0") == "1"
        self.snapshot_dir = Path(os.getenv("SURVILAI_SNAPSHOT_DIR", "snapshots"))
        self.snapshot_quality = max(1, min(100, int(os.getenv("SURVILAI_JPEG_QUALITY", "90"))))

        voting_window = int(os.getenv("SURVILAI_VOTING_WINDOW", str(VOTING_WINDOW_FRAMES)))
        voting_min_votes = int(os.getenv("SURVILAI_VOTING_MIN_VOTES", str(VOTING_MIN_VOTES)))
        unknown_min_votes = int(
            os.getenv("SURVILAI_UNKNOWN_MIN_VOTES", str(max(voting_min_votes + 1, min(voting_window, 5))))
        )

        self._tracker = CentroidTracker(
            camera_id=f"camera_{self.camera_id}",
            voting_window=voting_window,
            voting_min_votes=voting_min_votes,
            unknown_min_votes=unknown_min_votes,
        )
        self._last_known_events: dict[int, float] = {}
        self._last_tracks: list[Track] = []

        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._frame_cond = threading.Condition()
        self._latest_jpeg: bytes | None = None
        self._frame_seq = 0
        self._subscribers = 0

        self._status_lock = threading.Lock()
        self._connected = False
        self._last_error: str | None = None
        self._fps = 0.0
        self._last_frame_at: float | None = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop,
            name=f"survil-cam-{self.camera_id}",
            daemon=True,
        )
        self._thread.start()

    def stop(self, timeout: float = 3.0) -> None:
        self._stop_event.set()
        with self._frame_cond:
            self._frame_cond.notify_all()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout)
        self._set_connected(False)

    def status(self) -> dict[str, object]:
        with self._status_lock:
            return {
                "camera_id": self.camera_id,
                "running": self._thread is not None and self._thread.is_alive() and not self._stop_event.is_set(),
                "connected": self._connected,
                "fps": round(self._fps, 1),
                "active_tracks": len(self._last_tracks),
                "last_error": self._last_error,
                "last_frame_at": self._last_frame_at,
            }

    def subscribe_frames(self) -> Iterator[bytes]:
        """Yield MJPEG chunks from this worker's annotated frame buffer."""
        with self._frame_cond:
            self._subscribers += 1
        last_seq = -1
        try:
            while not self._stop_event.is_set():
                with self._frame_cond:
                    if self._frame_seq == last_seq:
                        self._frame_cond.wait(timeout=1.0)
                    if self._stop_event.is_set():
                        break
                    jpeg = self._latest_jpeg
                    seq = self._frame_seq
                if jpeg is None or seq == last_seq:
                    continue
                last_seq = seq
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n"
                    + jpeg
                    + b"\r\n"
                )
        finally:
            with self._frame_cond:
                self._subscribers = max(0, self._subscribers - 1)

    def _set_connected(self, connected: bool, error: str | None = None) -> None:
        with self._status_lock:
            self._connected = connected
            self._last_error = error

    def _publish_frame(self, frame_bgr: np.ndarray) -> None:
        with self._frame_cond:
            if self._subscribers <= 0:
                return
        ok, encoded = cv2.imencode(
            ".jpg",
            frame_bgr,
            [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality],
        )
        if not ok:
            return
        payload = encoded.tobytes()
        with self._frame_cond:
            self._latest_jpeg = payload
            self._frame_seq += 1
            self._frame_cond.notify_all()

    def _run_loop(self) -> None:
        backoff = 0.5
        while not self._stop_event.is_set():
            cap = None
            try:
                cap = self._capture_factory(self.source)
                if not cap.isOpened():
                    raise RuntimeError(f"Unable to open camera source: {self.source}")

                self._set_connected(True, None)
                backoff = 0.5
                self._stream_capture(cap)
            except Exception as exc:
                self._set_connected(False, str(exc))
                logger.warning("Camera %s worker error: %s", self.camera_id, exc)
            finally:
                if cap is not None:
                    try:
                        cap.release()
                    except Exception:
                        pass

            if not self._stop_event.is_set():
                self._stop_event.wait(backoff)
                backoff = min(backoff * 2.0, 5.0)

    def _stream_capture(self, cap) -> None:
        previous_gray = None
        last_motion_check = 0.0
        motion_detected = not self.motion_enabled
        last_infer_at = 0.0
        infer_interval = 1.0 / self.infer_fps
        fps_start = time.monotonic()
        fps_frames = 0

        while not self._stop_event.is_set():
            ok, frame = cap.read()
            if not ok or frame is None:
                self._set_connected(False, "Camera stream interrupted")
                break

            now = time.monotonic()
            fps_frames += 1
            elapsed_fps = now - fps_start
            if elapsed_fps >= 2.0:
                with self._status_lock:
                    self._fps = fps_frames / elapsed_fps
                    self._last_frame_at = time.time()
                fps_start = now
                fps_frames = 0
            else:
                with self._status_lock:
                    self._last_frame_at = time.time()

            if self.motion_enabled and (now - last_motion_check >= self.motion_check_interval):
                motion_detected, previous_gray = self._check_motion(frame, previous_gray)
                last_motion_check = now

            should_infer = (now - last_infer_at) >= infer_interval and (
                not self.motion_enabled or motion_detected or bool(self._tracker.tracks)
            )
            if should_infer:
                self._process_frame(frame, now)
                last_infer_at = now

            with self._frame_cond:
                has_subscribers = self._subscribers > 0
            if has_subscribers:
                annotated = self._annotate_frame(frame, self._last_tracks)
                self._publish_frame(annotated)

    def _check_motion(
        self,
        frame: np.ndarray,
        previous_gray: Optional[np.ndarray],
    ) -> tuple[bool, np.ndarray]:
        fh, fw = frame.shape[:2]
        target_w = min(self.motion_resize_width, fw)
        new_h = max(1, int(fh * target_w / max(1, fw)))
        small = cv2.resize(frame, (target_w, new_h))
        gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (21, 21), 0)
        if previous_gray is None or previous_gray.shape != gray.shape:
            return False, gray

        diff = cv2.absdiff(previous_gray, gray)
        _, thresh = cv2.threshold(diff, self.motion_threshold, 255, cv2.THRESH_BINARY)
        thresh = cv2.dilate(thresh, None, iterations=2)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detected = any(cv2.contourArea(c) >= self.motion_min_area for c in contours)
        return detected, gray

    def _process_frame(self, frame: np.ndarray, now: float) -> None:
        results = self.recognizer.recognize_frame(frame, camera_id=f"camera_{self.camera_id}")
        observations = [
            DetectionObservation(
                bbox=det.bbox,
                person_id=match.person_id,
                label=match.name,
                score=match.score,
            )
            for det, match in results
        ]
        tracks = self._tracker.update(observations)
        self._last_tracks = tracks

        for track in tracks:
            if track.missed > 0 or not track.confirmed:
                continue
            self._maybe_emit_event(frame, track, now)

    def _maybe_emit_event(self, frame: np.ndarray, track: Track, now: float) -> None:
        if track.person_id is not None:
            event_type = "known_person"
            last_global = self._last_known_events.get(track.person_id, -1e9)
            if now - last_global < self.event_cooldown:
                return
            self._last_known_events[track.person_id] = now
        elif track.is_unknown_confirmed:
            event_type = "unknown_person"
            last_track = track.last_event_at.get(("unknown_person", None), -1e9)
            if now - last_track < self.event_cooldown:
                return
            track.last_event_at[("unknown_person", None)] = now
        else:
            return

        annotated = self._annotate_frame(frame, [track])
        snapshot_path = self._save_snapshot(annotated, event_type, track.person_id)
        verdict = track.voting_buffer.status()
        metadata = json.dumps(
            {
                "bbox": list(track.bbox),
                "votes": verdict.vote_count,
                "window": track.voting_buffer.window,
            }
        )
        self.db.add_event(
            event_type=event_type,
            camera_id=self.camera_id,
            person_id=track.person_id,
            confidence=float(track.score),
            track_id=f"cam{self.camera_id}-t{track.track_id}",
            snapshot_path=snapshot_path,
            metadata_json=metadata,
        )

    def _annotate_frame(self, frame: np.ndarray, tracks: list[Track]) -> np.ndarray:
        canvas = frame.copy()
        for track in tracks:
            if track.missed > 2:
                continue
            x1, y1, x2, y2 = track.bbox
            if track.confirmed and track.person_id is not None:
                color = (121, 184, 61)  # BGR green
            elif track.is_unknown_confirmed:
                color = (71, 90, 224)   # BGR rust-red
            else:
                color = (40, 154, 229)  # BGR amber

            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
            label = track.display_label()
            if label:
                cv2.putText(
                    canvas,
                    label,
                    (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    color,
                    2,
                )
        return canvas

    def _save_snapshot(
        self,
        frame: np.ndarray,
        event_type: str,
        person_id: Optional[int],
    ) -> str | None:
        if not self.snapshot_enabled:
            return None
        try:
            self.snapshot_dir.mkdir(parents=True, exist_ok=True)
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            ms = int((time.time() % 1) * 1000)
            person_part = str(person_id) if person_id is not None else "unknown"
            filename = f"camera_{self.camera_id}_{timestamp}_{ms:03d}_{event_type}_{person_part}.jpg"
            ok = cv2.imwrite(
                str(self.snapshot_dir / filename),
                frame,
                [int(cv2.IMWRITE_JPEG_QUALITY), self.snapshot_quality],
            )
            return filename if ok else None
        except Exception:
            return None


class CameraManager:
    """Lifecycle manager coordinating background CameraWorker threads."""

    def __init__(
        self,
        db: SurvilDB,
        recognizer: LiveRecognizer,
        capture_factory: Callable[[str], object] | None = None,
    ) -> None:
        self.db = db
        self.recognizer = recognizer
        self.capture_factory = capture_factory
        self._lock = threading.RLock()
        self._workers: dict[int, CameraWorker] = {}

    def sync_with_db(self) -> None:
        """Start workers for enabled cameras and stop workers for removed/disabled cameras."""
        with self.db.connect() as conn:
            rows = conn.execute("SELECT id, source, enabled FROM cameras ORDER BY id").fetchall()

        desired = {int(r["id"]): str(r["source"]) for r in rows if int(r["enabled"]) == 1}

        with self._lock:
            for cam_id in list(self._workers):
                worker = self._workers[cam_id]
                if cam_id not in desired or worker.source != desired[cam_id]:
                    worker.stop()
                    del self._workers[cam_id]

            for cam_id, source in desired.items():
                if cam_id not in self._workers:
                    worker = CameraWorker(
                        db=self.db,
                        recognizer=self.recognizer,
                        camera_id=cam_id,
                        source=source,
                        capture_factory=self.capture_factory,
                    )
                    worker.start()
                    self._workers[cam_id] = worker

    def ensure_camera(self, camera_id: int) -> CameraWorker | None:
        """Return running worker for camera_id, syncing with DB if needed."""
        self.sync_with_db()
        with self._lock:
            return self._workers.get(int(camera_id))

    def stop_camera(self, camera_id: int) -> None:
        with self._lock:
            worker = self._workers.pop(int(camera_id), None)
        if worker is not None:
            worker.stop()

    def stop_all(self) -> None:
        with self._lock:
            workers = list(self._workers.values())
            self._workers.clear()
        for worker in workers:
            worker.stop()

    def stream_frames(self, camera_id: int) -> Iterator[bytes]:
        worker = self.ensure_camera(camera_id)
        if worker is None:
            raise ValueError("camera not found or disabled")
        return worker.subscribe_frames()

    def status_map(self) -> dict[int, dict[str, object]]:
        with self._lock:
            return {cam_id: worker.status() for cam_id, worker in self._workers.items()}
