"""Background per-camera ingestion, InsightFace inference, per-track voting, and MJPEG broadcast."""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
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


def mask_rtsp_credentials(text: str) -> str:
    """Redact user:password credentials inside rtsp:// URLs for safe display/logs."""
    return re.sub(r"(rtsp://[^:\s/]+:)[^@\s]+(@)", r"\1***\2", text)


def _mask_rtsp_credentials(text: str) -> str:
    return mask_rtsp_credentials(text)


def _find_binary(name: str) -> str | None:
    found = shutil.which(name)
    if found:
        return found
    for candidate in (f"/opt/homebrew/bin/{name}", f"/usr/local/bin/{name}"):
        if Path(candidate).is_file():
            return candidate
    return None


def _read_exact_into(stream, buf: bytearray) -> int:
    """Fill buf from binary stream, returning total bytes read."""
    view = memoryview(buf)
    offset = 0
    total = len(buf)
    has_readinto = hasattr(stream, "readinto")
    while offset < total:
        if has_readinto:
            n = stream.readinto(view[offset:])
            if not n:
                return offset
            offset += n
        else:
            chunk = stream.read(total - offset)
            if not chunk:
                return offset
            view[offset : offset + len(chunk)] = chunk
            offset += len(chunk)
    return offset


class FFmpegRTSPCapture:
    """Low-latency RTSP frame reader using ffmpeg TCP + nobuffer + latest-frame pipe drainer."""

    def __init__(self, source: str, timeout_us: int = 5_000_000) -> None:
        self.source = str(source).strip()
        self.timeout_us = int(timeout_us)
        self.last_error: str | None = None
        self.width = 0
        self.height = 0
        self._frame_bytes = 0
        self._proc: subprocess.Popen | None = None
        self._opened = False
        self._cond = threading.Condition()
        self._latest_frame: np.ndarray | None = None
        self._frame_seq = 0
        self._read_seq = 0
        self._reader_thread: threading.Thread | None = None
        self._open()

    def _open(self) -> None:
        ffmpeg_bin = _find_binary("ffmpeg")
        ffprobe_bin = _find_binary("ffprobe")
        if not ffmpeg_bin or not ffprobe_bin:
            self.last_error = "ffmpeg/ffprobe binary not found"
            return

        probe_cmd = [
            ffprobe_bin,
            "-v",
            "error",
            "-rtsp_transport",
            "tcp",
            "-timeout",
            str(self.timeout_us),
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height",
            "-of",
            "csv=p=0:s=x",
            self.source,
        ]
        try:
            probe = subprocess.run(
                probe_cmd,
                capture_output=True,
                text=True,
                timeout=max(3.0, self.timeout_us / 1_000_000 + 2.0),
            )
        except Exception as exc:
            self.last_error = _mask_rtsp_credentials(str(exc))
            return

        if probe.returncode != 0:
            err = (probe.stderr or probe.stdout or "").strip().splitlines()
            msg = err[-1] if err else "Unable to probe RTSP stream"
            self.last_error = _mask_rtsp_credentials(msg)
            return

        dims = ""
        for line in (probe.stdout or "").strip().splitlines():
            if "x" in line:
                dims = line.strip()
                break
        try:
            w_str, h_str = dims.split("x", 1)
            self.width, self.height = int(w_str), int(h_str)
        except Exception:
            self.last_error = f"Unexpected ffprobe dimensions: {dims!r}"
            return

        if self.width <= 0 or self.height <= 0:
            self.last_error = f"Invalid stream resolution: {self.width}x{self.height}"
            return

        self._frame_bytes = self.width * self.height * 3
        rtsp_fps = float(os.getenv("SURVILAI_RTSP_FPS", "15"))
        rtsp_max_width = int(os.getenv("SURVILAI_RTSP_MAX_WIDTH", "1280"))
        rtsp_threads = max(1, int(os.getenv("SURVILAI_RTSP_THREADS", "2")))
        vf_filters: list[str] = []
        if rtsp_fps > 0:
            vf_filters.append(f"fps={rtsp_fps:g}")
        if rtsp_max_width > 0 and self.width > rtsp_max_width:
            scaled_h = max(2, int(round(self.height * (rtsp_max_width / float(self.width)) / 2) * 2))
            self.width = rtsp_max_width
            self.height = scaled_h
            self._frame_bytes = self.width * self.height * 3
            vf_filters.append(f"scale={self.width}:{self.height}:flags=fast_bilinear")

        ffmpeg_cmd = [
            ffmpeg_bin,
            "-hide_banner",
            "-loglevel",
            "error",
            "-threads",
            str(rtsp_threads),
            "-rtsp_transport",
            "tcp",
            "-timeout",
            str(self.timeout_us),
            "-fflags",
            "+nobuffer+discardcorrupt",
            "-probesize",
            "1000000",
            "-analyzeduration",
            "1000000",
            "-i",
            self.source,
            "-an",
            "-sn",
            "-dn",
        ]
        if vf_filters:
            ffmpeg_cmd.extend(["-vf", ",".join(vf_filters)])
        ffmpeg_cmd.extend([
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-",
        ])
        self._proc = subprocess.Popen(
            ffmpeg_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        )
        self._opened = True
        self._reader_thread = threading.Thread(
            target=self._reader_loop,
            name="survil-rtsp-drain",
            daemon=True,
        )
        self._reader_thread.start()

    def _reader_loop(self) -> None:
        buf = bytearray(self._frame_bytes)
        try:
            while self._opened:
                proc = self._proc
                if proc is None or proc.stdout is None:
                    break
                got = _read_exact_into(proc.stdout, buf)
                if got != self._frame_bytes:
                    if proc.stderr is not None and self._opened:
                        try:
                            err = proc.stderr.read().decode(errors="replace").strip()
                            if err:
                                self.last_error = _mask_rtsp_credentials(err.splitlines()[-1])
                        except Exception:
                            pass
                    break
                frame = np.frombuffer(buf, dtype=np.uint8).reshape((self.height, self.width, 3)).copy()
                with self._cond:
                    if not self._opened:
                        break
                    self._latest_frame = frame
                    self._frame_seq += 1
                    self._cond.notify_all()
        except (OSError, ValueError):
            pass
        finally:
            with self._cond:
                self._opened = False
                self._cond.notify_all()

    def isOpened(self) -> bool:
        return self._opened and self._proc is not None and self._proc.poll() is None

    def read(self):
        if not self._opened:
            return False, None
        wait_timeout = max(2.0, self.timeout_us / 1_000_000 + 2.0)
        with self._cond:
            if self._frame_seq == self._read_seq and self._opened:
                self._cond.wait(timeout=wait_timeout)
            if not self._opened or self._frame_seq == self._read_seq or self._latest_frame is None:
                if self._opened:
                    self.last_error = self.last_error or "RTSP frame read timeout"
                    self._opened = False
                return False, None
            self._read_seq = self._frame_seq
            frame = self._latest_frame
            self._latest_frame = None
            return True, frame

    def release(self) -> None:
        with self._cond:
            self._opened = False
            self._latest_frame = None
            self._cond.notify_all()
        proc = self._proc
        self._proc = None
        if proc is not None:
            try:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=2.0)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=1.0)
            except Exception:
                pass
            for pipe in (proc.stdout, proc.stderr):
                if pipe is not None:
                    try:
                        pipe.close()
                    except Exception:
                        pass
        reader = self._reader_thread
        self._reader_thread = None
        if reader is not None and reader.is_alive() and threading.current_thread() is not reader:
            reader.join(timeout=1.0)


def _default_capture_factory(source: str):
    raw = str(source).strip()
    if raw.lower().startswith("rtsp://"):
        backend = os.getenv("SURVILAI_RTSP_BACKEND", "auto").lower()
        if backend in {"auto", "ffmpeg"} and _find_binary("ffmpeg") and _find_binary("ffprobe"):
            return FFmpegRTSPCapture(raw)
        os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp|fflags;nobuffer")
        cap = cv2.VideoCapture(raw, cv2.CAP_FFMPEG)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap
    target = int(raw) if raw.isdigit() else raw
    cap = cv2.VideoCapture(target)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


class CameraWorker:
    """Dedicated background worker with decoupled capture and inference threads."""

    def __init__(
        self,
        db: SurvilDB,
        recognizer: LiveRecognizer,
        camera_id: int,
        source: str,
        capture_factory: Callable[[str], object] | None = None,
        infer_fps: float | None = None,
    ) -> None:
        self.db = db
        self.recognizer = recognizer
        self.camera_id = int(camera_id)
        self.source = str(source)
        self._capture_factory = capture_factory or _default_capture_factory

        resolved_infer = (
            infer_fps
            if infer_fps is not None
            else float(os.getenv("SURVILAI_INFER_FPS", str(DEFAULT_INFER_FPS)))
        )
        self.infer_fps = max(0.5, resolved_infer)
        self.stream_fps = max(1.0, float(os.getenv("SURVILAI_STREAM_FPS", "15.0")))
        self.stream_max_width = max(320, int(os.getenv("SURVILAI_STREAM_MAX_WIDTH", "1280")))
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
        self._tracks_lock = threading.Lock()
        self._last_tracks: list[Track] = []

        self._stop_event = threading.Event()
        self._capture_thread: threading.Thread | None = None
        self._infer_thread: threading.Thread | None = None

        self._raw_cond = threading.Condition()
        self._latest_raw_frame: np.ndarray | None = None
        self._raw_seq = 0

        self._frame_cond = threading.Condition()
        self._latest_jpeg: bytes | None = None
        self._latest_jpeg_at: float | None = None
        self._frame_seq = 0
        self._subscribers = 0

        self._status_lock = threading.Lock()
        self._cap_lock = threading.Lock()
        self._active_cap = None
        self._connected = False
        self._connected_at: float | None = None
        self._last_error: str | None = None
        self._fps = 0.0
        self._last_frame_at: float | None = None
        self._last_mono_frame_at: float | None = None

    def start(self) -> None:
        if self._capture_thread is not None and self._capture_thread.is_alive():
            return
        self._stop_event.clear()
        self._capture_thread = threading.Thread(
            target=self._run_loop,
            name=f"survil-cap-{self.camera_id}",
            daemon=True,
        )
        self._infer_thread = threading.Thread(
            target=self._infer_loop,
            name=f"survil-inf-{self.camera_id}",
            daemon=True,
        )
        self._capture_thread.start()
        self._infer_thread.start()

    def stop(self, timeout: float = 3.0) -> None:
        self._stop_event.set()
        self._release_active_capture()
        with self._raw_cond:
            self._raw_cond.notify_all()
        with self._frame_cond:
            self._frame_cond.notify_all()
        if self._capture_thread is not None and self._capture_thread.is_alive():
            self._capture_thread.join(timeout=timeout)
        if self._infer_thread is not None and self._infer_thread.is_alive():
            self._infer_thread.join(timeout=timeout)
        self._set_connected(False)

    def _release_active_capture(self) -> None:
        with self._cap_lock:
            cap = self._active_cap
            self._active_cap = None
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass

    def is_stale(self, stale_seconds: float, now: float | None = None) -> bool:
        """Return True if this worker has produced no frames for longer than stale_seconds."""
        if stale_seconds <= 0:
            return False
        current = time.monotonic() if now is None else now
        with self._status_lock:
            if not self._connected:
                return False
            ref = self._last_mono_frame_at if self._last_mono_frame_at is not None else self._connected_at
            if ref is None:
                return False
            return (current - ref) > stale_seconds

    def force_reconnect(self, reason: str = "Stream stalled — reconnecting") -> None:
        """Abort the active capture handle so the capture loop reconnects cleanly."""
        self._set_connected(False, reason)
        self._release_active_capture()

    def status(self) -> dict[str, object]:
        with self._tracks_lock:
            track_count = len(self._last_tracks)
        with self._status_lock:
            running = (
                self._capture_thread is not None
                and self._capture_thread.is_alive()
                and not self._stop_event.is_set()
            )
            return {
                "camera_id": self.camera_id,
                "running": running,
                "connected": self._connected,
                "fps": round(self._fps, 1),
                "active_tracks": track_count,
                "last_error": self._last_error,
                "last_frame_at": self._last_frame_at,
            }

    def subscribe_frames(self) -> Iterator[bytes]:
        """Yield MJPEG chunks from this worker's annotated frame buffer."""
        with self._frame_cond:
            self._subscribers += 1
            stale = (
                self._latest_jpeg is None
                or self._latest_jpeg_at is None
                or (time.monotonic() - self._latest_jpeg_at) > 1.0
            )
            if stale:
                self._latest_jpeg = None
                self._latest_jpeg_at = None
                last_seq = self._frame_seq
            else:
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
                if self._subscribers == 0:
                    self._latest_jpeg = None
                    self._latest_jpeg_at = None

    def _set_connected(self, connected: bool, error: str | None = None) -> None:
        with self._status_lock:
            self._connected = connected
            self._last_error = error
            if connected:
                self._connected_at = time.monotonic()
            else:
                self._connected_at = None

    def _publish_frame(self, frame_bgr: np.ndarray) -> None:
        h, w = frame_bgr.shape[:2]
        if w > self.stream_max_width:
            scale = self.stream_max_width / float(w)
            stream_img = cv2.resize(
                frame_bgr,
                (self.stream_max_width, max(1, int(h * scale))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            stream_img = frame_bgr

        ok, encoded = cv2.imencode(
            ".jpg",
            stream_img,
            [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality],
        )
        if not ok:
            return
        payload = encoded.tobytes()
        with self._frame_cond:
            self._latest_jpeg = payload
            self._latest_jpeg_at = time.monotonic()
            self._frame_seq += 1
            self._frame_cond.notify_all()

    def _run_loop(self) -> None:
        backoff = 0.5
        while not self._stop_event.is_set():
            cap = None
            try:
                cap = self._capture_factory(self.source)
                with self._cap_lock:
                    self._active_cap = cap
                if not cap.isOpened():
                    err_detail = getattr(cap, "last_error", None)
                    raise RuntimeError(
                        err_detail or f"Unable to open camera source: {_mask_rtsp_credentials(self.source)}"
                    )

                self._set_connected(True, None)
                backoff = 0.5
                self._stream_capture(cap)
            except Exception as exc:
                self._set_connected(False, str(exc))
                logger.warning("Camera %s worker error: %s", self.camera_id, exc)
            finally:
                with self._cap_lock:
                    if self._active_cap is cap:
                        self._active_cap = None
                if cap is not None:
                    try:
                        cap.release()
                    except Exception:
                        pass

            if not self._stop_event.is_set():
                self._stop_event.wait(backoff)
                backoff = min(backoff * 2.0, 5.0)

    def _stream_capture(self, cap) -> None:
        stream_interval = 1.0 / self.stream_fps
        last_stream_at = 0.0
        fps_start = time.monotonic()
        fps_frames = 0

        while not self._stop_event.is_set():
            ok, frame = cap.read()
            if not ok or frame is None:
                err_detail = getattr(cap, "last_error", None)
                self._set_connected(False, err_detail or "Camera stream interrupted")
                break

            now = time.monotonic()
            fps_frames += 1
            elapsed_fps = now - fps_start
            if elapsed_fps >= 2.0:
                with self._status_lock:
                    self._fps = fps_frames / elapsed_fps
                    self._last_frame_at = time.time()
                    self._last_mono_frame_at = now
                fps_start = now
                fps_frames = 0
            else:
                with self._status_lock:
                    self._last_frame_at = time.time()
                    self._last_mono_frame_at = now

            with self._raw_cond:
                self._latest_raw_frame = frame
                self._raw_seq += 1
                self._raw_cond.notify_all()

            with self._frame_cond:
                need_initial = self._latest_jpeg is None
                has_subscribers = self._subscribers > 0

            if (need_initial or has_subscribers) and (now - last_stream_at >= stream_interval or need_initial):
                with self._tracks_lock:
                    tracks = list(self._last_tracks)
                annotated = self._annotate_frame(frame, tracks)
                self._publish_frame(annotated)
                last_stream_at = now

    def _infer_loop(self) -> None:
        previous_gray = None
        last_motion_check = 0.0
        motion_detected = not self.motion_enabled
        last_seen_seq = -1
        last_infer_at = 0.0

        while not self._stop_event.is_set():
            infer_interval = 1.0 / max(0.5, self.infer_fps)
            wait_left = infer_interval - (time.monotonic() - last_infer_at)
            if wait_left > 0:
                self._stop_event.wait(wait_left)
                continue

            with self._raw_cond:
                if self._raw_seq == last_seen_seq or self._latest_raw_frame is None:
                    self._raw_cond.wait(timeout=0.25)
                if self._stop_event.is_set():
                    break
                if self._raw_seq == last_seen_seq or self._latest_raw_frame is None:
                    continue
                frame = self._latest_raw_frame.copy()
                last_seen_seq = self._raw_seq

            now = time.monotonic()
            last_infer_at = now

            if self.motion_enabled and (now - last_motion_check >= self.motion_check_interval):
                motion_detected, previous_gray = self._check_motion(frame, previous_gray)
                last_motion_check = now

            with self._tracks_lock:
                has_active_tracks = bool(self._tracker.tracks)

            if not self.motion_enabled or motion_detected or has_active_tracks:
                self._process_frame(frame, now)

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
        with self._tracks_lock:
            self._last_tracks = list(tracks)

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
        if not tracks:
            return frame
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
    """Lifecycle manager coordinating background CameraWorker threads, watchdog, and retention."""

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

        self.watchdog_timeout = float(os.getenv("SURVILAI_WATCHDOG_TIMEOUT", "20.0"))
        self.retention_days = int(os.getenv("SURVILAI_EVENT_RETENTION_DAYS", "30"))
        self.max_events = int(os.getenv("SURVILAI_MAX_EVENTS", "50000"))
        self.retention_interval = max(60.0, float(os.getenv("SURVILAI_RETENTION_INTERVAL", "3600.0")))
        self.snapshot_dir = Path(os.getenv("SURVILAI_SNAPSHOT_DIR", "snapshots"))

        self._maint_stop = threading.Event()
        self._maint_thread: threading.Thread | None = None
        self._last_prune_at = 0.0

    def start_maintenance(self) -> None:
        """Start background watchdog + retention pruning thread if not already running."""
        with self._lock:
            if self._maint_thread is not None and self._maint_thread.is_alive():
                return
            self._maint_stop.clear()
            self._maint_thread = threading.Thread(
                target=self._maintenance_loop,
                name="survil-watchdog",
                daemon=True,
            )
            self._maint_thread.start()

    def _maintenance_loop(self) -> None:
        while not self._maint_stop.is_set():
            self.run_maintenance_tick()
            self._maint_stop.wait(5.0)

    def run_maintenance_tick(self, now: float | None = None) -> None:
        """Check worker staleness and periodically prune expired database/snapshot records."""
        current = time.monotonic() if now is None else now
        with self._lock:
            workers = list(self._workers.items())

        for cam_id, worker in workers:
            if worker.is_stale(self.watchdog_timeout, now=current):
                logger.warning("Camera %s exceeded %.1fs without frames; forcing reconnect", cam_id, self.watchdog_timeout)
                worker.force_reconnect(f"Stream stalled > {int(self.watchdog_timeout)}s — reconnecting")

        if self.retention_days > 0 and (self._last_prune_at == 0.0 or (current - self._last_prune_at) >= self.retention_interval):
            try:
                res = self.db.prune_old_events(
                    retention_days=self.retention_days,
                    snapshot_dir=self.snapshot_dir,
                    max_events=self.max_events,
                )
                self._last_prune_at = current
                if any(res.values()):
                    logger.info("Retention pruned: %s", res)
            except Exception as exc:
                logger.warning("Retention cleanup failed: %s", exc)

    def _target_infer_fps(self, camera_count: int) -> float:
        explicit = os.getenv("SURVILAI_INFER_FPS", "").strip()
        if explicit:
            return max(0.5, float(explicit))
        if camera_count <= 2:
            return float(DEFAULT_INFER_FPS)
        return max(1.5, min(float(DEFAULT_INFER_FPS), 12.0 / max(1, camera_count)))

    def sync_with_db(self) -> None:
        """Start workers for enabled cameras and stop workers for removed/disabled cameras."""
        with self.db.connect() as conn:
            rows = conn.execute("SELECT id, source, enabled FROM cameras ORDER BY id").fetchall()

        desired = {int(r["id"]): str(r["source"]) for r in rows if int(r["enabled"]) == 1}
        target_infer = self._target_infer_fps(len(desired))
        to_stop: list[CameraWorker] = []

        with self._lock:
            for cam_id in list(self._workers):
                worker = self._workers[cam_id]
                if cam_id not in desired or worker.source != desired[cam_id]:
                    to_stop.append(self._workers.pop(cam_id))

            for cam_id, source in desired.items():
                if cam_id not in self._workers:
                    worker = CameraWorker(
                        db=self.db,
                        recognizer=self.recognizer,
                        camera_id=cam_id,
                        source=source,
                        capture_factory=self.capture_factory,
                        infer_fps=target_infer,
                    )
                    worker.start()
                    self._workers[cam_id] = worker
                else:
                    self._workers[cam_id].infer_fps = target_infer

            if self._workers:
                self.start_maintenance()

        for worker in to_stop:
            worker.stop()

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
        self._maint_stop.set()
        with self._lock:
            workers = list(self._workers.values())
            self._workers.clear()
            maint = self._maint_thread
            self._maint_thread = None
        for worker in workers:
            worker.stop()
        if maint is not None and maint.is_alive():
            maint.join(timeout=2.0)

    def stream_frames(self, camera_id: int) -> Iterator[bytes]:
        worker = self.ensure_camera(camera_id)
        if worker is None:
            raise ValueError("camera not found or disabled")
        return worker.subscribe_frames()

    def status_map(self) -> dict[int, dict[str, object]]:
        with self._lock:
            return {cam_id: worker.status() for cam_id, worker in self._workers.items()}
