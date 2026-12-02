"""Read-only MJPEG stream adapter delegating to background CameraManager workers."""

from __future__ import annotations

from typing import Iterator

from survildb.database import SurvilDB
from survilai.live_recognition import LiveRecognizer
from survilai.runtime.workers import CameraManager


class CameraStream:
    """Backward-compatible wrapper streaming annotated frames from a background CameraWorker."""

    def __init__(
        self,
        db: SurvilDB,
        camera_id: int,
        manager: CameraManager | None = None,
    ) -> None:
        self.db = db
        self.camera_id = int(camera_id)
        self._owns_manager = manager is None
        self.manager = manager or CameraManager(db, LiveRecognizer(db))

    def frames(self) -> Iterator[bytes]:
        try:
            yield from self.manager.stream_frames(self.camera_id)
        finally:
            if self._owns_manager:
                self.manager.stop_all()
