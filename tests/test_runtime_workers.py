from datetime import datetime, timedelta, timezone
import io
import os
import subprocess
import threading
import time
from types import SimpleNamespace

import cv2
import numpy as np

from dashboard.app import create_app
from survildb.database import SurvilDB
from survilai.live_recognition import DetectedFace, EMBEDDING_DIMENSION, LiveRecognizer, Match, l2_normalize
from survilai.runtime import workers as workers_mod
from survilai.runtime.workers import CameraManager, FFmpegRTSPCapture, _mask_rtsp_credentials


def test_mask_rtsp_credentials_hides_password():
    masked = _mask_rtsp_credentials("Unable to open rtsp://admin:secret123@10.0.0.5/Streaming/Channels/101")
    assert "secret123" not in masked
    assert "rtsp://admin:***@10.0.0.5/Streaming/Channels/101" in masked


class _FakeCapture:
    def __init__(self, frames: list[np.ndarray]) -> None:
        self._frames = frames
        self._index = 0
        self._opened = True

    def isOpened(self) -> bool:
        return self._opened

    def read(self):
        if not self._opened or not self._frames:
            return False, None
        frame = self._frames[self._index % len(self._frames)].copy()
        self._index += 1
        time.sleep(0.02)
        return True, frame

    def release(self) -> None:
        self._opened = False


class _StubEngine:
    model_name = "buffalo_l"
    active_providers = ["CPUExecutionProvider"]

    def __init__(self, embedding: np.ndarray) -> None:
        self.embedding = embedding

    def embed_primary_face(self, image_bgr: np.ndarray):
        return DetectedFace(
            bbox=(10, 10, 100, 100),
            det_score=0.95,
            landmarks={
                "left_eye": (35, 40),
                "right_eye": (75, 40),
                "nose": (55, 60),
                "mouth_l": (40, 80),
                "mouth_r": (70, 80),
            },
            embedding=self.embedding,
            quality=0.85,
        )


def test_background_worker_logs_known_and_unknown_with_cooldown(tmp_path, monkeypatch):
    monkeypatch.setenv("SURVILAI_SNAPSHOT_ENABLED", "0")
    monkeypatch.setenv("SURVILAI_SNAPSHOT_DIR", str(tmp_path / "snapshots"))
    monkeypatch.setenv("SURVILAI_MOTION_ENABLED", "0")
    monkeypatch.setenv("SURVILAI_INFER_FPS", "40")
    monkeypatch.setenv("SURVILAI_EVENT_COOLDOWN", "60")
    monkeypatch.setenv("SURVILAI_VOTING_WINDOW", "6")
    monkeypatch.setenv("SURVILAI_VOTING_MIN_VOTES", "3")
    monkeypatch.setenv("SURVILAI_UNKNOWN_MIN_VOTES", "4")

    db = SurvilDB(tmp_path / "survilai.db")
    cam_id = db.add_camera("Gate 01", "0")
    alice_id = db.add_person("Alice", "23CSE001")

    vec = l2_normalize(np.ones(EMBEDDING_DIMENSION, dtype=np.float32))
    recognizer = LiveRecognizer(db, engine=_StubEngine(vec))

    # Sequence: 5 frames showing Alice + Unknown -> both reach quorum, cooldown suppresses repeats
    class _StubRecognizer:
        def recognize_frame(self, frame_bgr, camera_id=""):
            return [
                (
                    DetectedFace((20, 20, 90, 90), 0.92, None, vec, 0.8),
                    Match(alice_id, "Alice", 0.72, 0.8, "arcface_cosine"),
                ),
                (
                    DetectedFace((200, 20, 270, 90), 0.91, None, vec, 0.8),
                    Match(None, "Unknown", 0.21, 0.8, "score_rejected"),
                ),
            ]

    blank = np.zeros((240, 360, 3), dtype=np.uint8)
    manager = CameraManager(
        db,
        _StubRecognizer(),  # type: ignore[arg-type]
        capture_factory=lambda _src: _FakeCapture([blank]),
    )

    try:
        manager.sync_with_db()
        deadline = time.monotonic() + 3.0
        events = []
        while time.monotonic() < deadline:
            events = db.recent_events(20)
            types = {row["event_type"] for row in events}
            if {"known_person", "unknown_person"} <= types:
                break
            time.sleep(0.05)

        event_types = [row["event_type"] for row in events]
        assert event_types.count("known_person") == 1
        assert event_types.count("unknown_person") == 1

        # Verify MJPEG subscriber receives valid boundary frames without opening a second capture
        stream = manager.stream_frames(cam_id)
        chunk = next(stream)
        assert b"--frame" in chunk and b"Content-Type: image/jpeg" in chunk
        stream.close()
    finally:
        manager.stop_all()


def test_dashboard_enrollment_uses_512d_and_stops_worker_on_delete(tmp_path, monkeypatch):
    monkeypatch.setenv("SURVILAI_ENROLLMENT_DIR", str(tmp_path / "photos"))
    monkeypatch.setenv("SURVILAI_SNAPSHOT_DIR", str(tmp_path / "snapshots"))
    db_path = tmp_path / "survilai.db"
    db = SurvilDB(db_path)

    vec = l2_normalize(np.arange(1, EMBEDDING_DIMENSION + 1, dtype=np.float32))
    recognizer = LiveRecognizer(db, engine=_StubEngine(vec))

    blank = np.zeros((160, 160, 3), dtype=np.uint8)
    ok, encoded = cv2.imencode(".jpg", blank)
    assert ok

    app = create_app(
        db_path=db_path,
        recognizer=recognizer,
        start_workers=True,
        capture_factory=lambda _src: _FakeCapture([blank]),
    )
    manager: CameraManager = app.extensions["camera_manager"]

    try:
        client = app.test_client()

        cam_res = client.post("/api/cameras", json={"name": "Lobby", "source": "0"})
        assert cam_res.status_code == 201
        cam_id = cam_res.get_json()["id"]
        assert cam_id in manager.status_map()

        person_res = client.post("/api/people", json={"name": "Vikash", "roll_number": "23CSE01"})
        assert person_res.status_code == 201
        person_id = person_res.get_json()["id"]

        upload_res = client.post(
            f"/api/people/{person_id}/images",
            data={"images": (io.BytesIO(encoded.tobytes()), "face.jpg")},
            content_type="multipart/form-data",
        )
        assert upload_res.status_code == 201
        assert len(recognizer.gallery) == 1
        assert recognizer.gallery[0].mean_vec.size == EMBEDDING_DIMENSION

        del_res = client.delete(f"/api/cameras/{cam_id}")
        assert del_res.status_code == 200
        assert cam_id not in manager.status_map()
    finally:
        manager.stop_all()


def test_watchdog_reconnects_stalled_stream_and_prunes_retention(tmp_path, monkeypatch):
    monkeypatch.setenv("SURVILAI_WATCHDOG_TIMEOUT", "1.0")
    monkeypatch.setenv("SURVILAI_EVENT_RETENTION_DAYS", "30")
    monkeypatch.setenv("SURVILAI_SNAPSHOT_DIR", str(tmp_path / "snaps"))

    db = SurvilDB(tmp_path / "survilai.db")
    cam_id = db.add_camera("Gate", "0")
    old_event_id = db.add_event("unknown_person", cam_id, None, 0.2, "old-track")
    old_ts = (datetime.now(timezone.utc) - timedelta(days=45)).isoformat()
    with db.connect() as conn:
        conn.execute("UPDATE events SET occurred_at = ? WHERE id = ?", (old_ts, old_event_id))

    vec = l2_normalize(np.arange(1, EMBEDDING_DIMENSION + 1, dtype=np.float32))
    recognizer = LiveRecognizer(db, engine=_StubEngine(vec))
    blank = np.zeros((160, 160, 3), dtype=np.uint8)
    caps: list[object] = []

    class _StallingCapture:
        def __init__(self) -> None:
            self._opened = True
            self._served_first = False
            self._released = threading.Event()

        def isOpened(self) -> bool:
            return self._opened

        def read(self):
            if not self._opened:
                return False, None
            if not self._served_first:
                self._served_first = True
                return True, blank.copy()
            self._released.wait(timeout=5.0)
            return False, None

        def release(self) -> None:
            self._opened = False
            self._released.set()

    def make_cap(_source: str):
        cap = _StallingCapture()
        caps.append(cap)
        return cap

    manager = CameraManager(db, recognizer, capture_factory=make_cap)
    try:
        manager.sync_with_db()
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            if manager.status_map().get(cam_id, {}).get("connected"):
                break
            time.sleep(0.05)
        assert manager.status_map()[cam_id]["connected"] is True

        # Advance monotonic check beyond watchdog timeout so maintenance flags staleness
        manager.run_maintenance_tick(now=time.monotonic() + 5.0)
        assert not caps[0].isOpened()
        assert db.recent_events(10) == []

        reopen_deadline = time.monotonic() + 4.0
        while time.monotonic() < reopen_deadline and len(caps) < 2:
            time.sleep(0.05)
        assert len(caps) >= 2
    finally:
        manager.stop_all()


def test_ffmpeg_rtsp_capture_drains_pipe_to_latest_frame(monkeypatch):
    r_fd, w_fd = os.pipe()
    r_file = os.fdopen(r_fd, "rb", buffering=0)
    w_file = os.fdopen(w_fd, "wb", buffering=0)
    captured_cmd: list[str] = []

    monkeypatch.setattr(workers_mod, "_find_binary", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *_a, **_kw: SimpleNamespace(returncode=0, stdout="4x4\n", stderr=""),
    )

    class _FakeProc:
        def __init__(self, cmd):
            captured_cmd.extend(cmd)
            self.stdout = r_file
            self.stderr = io.BytesIO()
            self._alive = True

        def poll(self):
            return None if self._alive else 0

        def terminate(self):
            self._alive = False
            try:
                w_file.close()
            except Exception:
                pass

        def kill(self):
            self.terminate()

        def wait(self, timeout=None):
            return 0

    monkeypatch.setattr(subprocess, "Popen", lambda cmd, **_kw: _FakeProc(cmd))

    cap = FFmpegRTSPCapture("rtsp://user:pass@10.0.0.2/Streaming/Channels/101")
    try:
        assert "+nobuffer+discardcorrupt" in captured_cmd
        assert "-threads" in captured_cmd
        for val in range(10):
            w_file.write(np.full((4, 4, 3), val, dtype=np.uint8).tobytes())
        w_file.flush()

        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and cap._frame_seq < 10:
            time.sleep(0.01)
        assert cap._frame_seq == 10

        ok, frame = cap.read()
        assert ok is True
        assert int(frame[0, 0, 0]) == 9
    finally:
        cap.release()


def test_subscribe_frames_drops_stale_cached_jpeg(tmp_path):
    from survilai.runtime.workers import CameraWorker

    db = SurvilDB(tmp_path / "survilai.db")
    cam_id = db.add_camera("Gate", "0")
    vec = l2_normalize(np.arange(1, EMBEDDING_DIMENSION + 1, dtype=np.float32))
    recognizer = LiveRecognizer(db, engine=_StubEngine(vec))

    idx = [0]

    class _FreshCap:
        def isOpened(self):
            return True

        def read(self):
            val = 200 if idx[0] > 0 else 10
            idx[0] += 1
            time.sleep(0.03)
            return True, np.full((64, 64, 3), val, dtype=np.uint8)

        def release(self):
            pass

    worker = CameraWorker(db, recognizer, cam_id, "0", capture_factory=lambda _s: _FreshCap())
    worker._latest_jpeg = b"STALE_JPEG_BYTES"
    worker._latest_jpeg_at = time.monotonic() - 120.0
    worker._frame_seq = 1
    worker.start()
    try:
        stream = worker.subscribe_frames()
        chunk = next(stream)
        stream.close()
        assert b"STALE_JPEG_BYTES" not in chunk
    finally:
        worker.stop()


def test_infer_loop_respects_infer_fps_and_scales_for_many_cameras(tmp_path, monkeypatch):
    monkeypatch.delenv("SURVILAI_INFER_FPS", raising=False)
    db = SurvilDB(tmp_path / "survilai.db")
    for i in range(4):
        db.add_camera(f"Cam-{i+1}", "0")

    calls = [0]

    class _CountingRecognizer:
        def recognize_frame(self, frame_bgr, camera_id=""):
            calls[0] += 1
            return []

    class _MovingCap:
        def __init__(self):
            self._open = True
            self._i = 0

        def isOpened(self):
            return self._open

        def read(self):
            if not self._open:
                return False, None
            img = np.zeros((160, 160, 3), dtype=np.uint8)
            x = (self._i * 20) % 100
            cv2.rectangle(img, (x, 20), (x + 40, 60), (255, 255, 255), -1)
            self._i += 1
            time.sleep(0.025)
            return True, img

        def release(self):
            self._open = False

    monkeypatch.setenv("SURVILAI_MOTION_ENABLED", "0")
    manager = CameraManager(
        db,
        _CountingRecognizer(),  # type: ignore[arg-type]
        capture_factory=lambda _s: _MovingCap(),
    )
    try:
        manager.sync_with_db()
        statuses = manager.status_map()
        assert len(statuses) == 4
        assert manager._workers[1].infer_fps == 3.0
        time.sleep(1.1)
        # 4 workers * 3.0 fps * 1.1s ~= 13 calls (far below 4 * 40fps = 160)
        assert calls[0] <= 24
    finally:
        manager.stop_all()
