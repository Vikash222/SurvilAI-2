import io
import time

import cv2
import numpy as np

from dashboard.app import create_app
from survildb.database import SurvilDB
from survilai.live_recognition import DetectedFace, EMBEDDING_DIMENSION, LiveRecognizer, Match, l2_normalize
from survilai.runtime.workers import CameraManager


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
