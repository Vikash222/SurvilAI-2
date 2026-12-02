"""InsightFace (buffalo_l) detection, 5-point alignment, and SQLite gallery matching."""

from __future__ import annotations

import logging
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from survildb.database import SurvilDB
from survilai.config import (
    CAMERA_EXCLUSION_ZONES,
    DETECTION_CONFIDENCE_MIN,
    FACE_ASPECT_RATIO_MAX,
    FACE_ASPECT_RATIO_MIN,
    FACE_MIN_SIZE_PX,
    FACE_QUALITY_THRESHOLD,
    RECOGNITION_COSINE_THRESHOLD,
    RECOGNITION_MARGIN_THRESHOLD,
)

logger = logging.getLogger(__name__)

EMBEDDING_DIMENSION = 512


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    """Return an L2-normalized float32 vector."""
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12:
        return arr
    return arr / norm


def resolve_ort_providers(preferred: Sequence[str] | None = None) -> list[str]:
    """Select ONNX Runtime execution providers, preferring CoreML with CPU fallback."""
    env_override = os.getenv("SURVILAI_ORT_PROVIDERS", "").strip()
    if env_override:
        desired = [item.strip() for item in env_override.split(",") if item.strip()]
    elif preferred is not None:
        desired = list(preferred)
    else:
        desired = ["CoreMLExecutionProvider", "CPUExecutionProvider"]

    try:
        import onnxruntime as ort

        available = set(ort.get_available_providers())
        resolved = [p for p in desired if p in available]
    except Exception:
        resolved = []

    if "CPUExecutionProvider" not in resolved:
        resolved.append("CPUExecutionProvider")
    return resolved


@dataclass(frozen=True)
class DetectedFace:
    """Validated face detection paired with its aligned 512-D embedding."""

    bbox: tuple[int, int, int, int]
    det_score: float
    landmarks: dict[str, tuple[int, int]] | None
    embedding: np.ndarray
    quality: float


@dataclass(frozen=True)
class Match:
    """Result of matching a face embedding against the enrolled gallery."""

    person_id: Optional[int]
    name: str
    score: float
    quality: float
    method: str = "arcface_cosine"


@dataclass
class GalleryEntry:
    """Enrolled identity and its normalized 512-D face embeddings."""

    person_id: int
    name: str
    mean_vec: np.ndarray
    all_vecs: List[np.ndarray]


class FaceQualityEstimator:
    """Lightweight sharpness, exposure, and contrast filter on face crops."""

    def __call__(self, face_bgr_or_gray: np.ndarray) -> float:
        if face_bgr_or_gray is None or face_bgr_or_gray.size == 0:
            return 0.0
        gray = (
            cv2.cvtColor(face_bgr_or_gray, cv2.COLOR_BGR2GRAY)
            if face_bgr_or_gray.ndim == 3
            else face_bgr_or_gray
        )
        lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        sharpness = float(np.clip(lap_var / 350.0, 0.0, 1.0))

        mean_px = float(gray.mean()) / 255.0
        exposure = max(0.0, 1.0 - abs(mean_px - 0.5) * 2.0)

        contrast = float(np.clip(float(gray.std()) / 56.0, 0.0, 1.0))
        quality = 0.50 * sharpness + 0.25 * exposure + 0.25 * contrast
        return float(np.clip(quality, 0.0, 1.0))


class InsightFaceEngine:
    """Thread-safe lazy singleton wrapper around InsightFace (buffalo_l)."""

    def __init__(
        self,
        model_name: str | None = None,
        det_size: tuple[int, int] | None = None,
        det_confidence: float | None = None,
        min_face_size: int | None = None,
        providers: Sequence[str] | None = None,
    ) -> None:
        self.model_name = model_name or os.getenv("SURVILAI_INSIGHTFACE_MODEL", "buffalo_l")
        env_det_size = int(os.getenv("SURVILAI_DET_SIZE", "640"))
        self.det_size = det_size or (env_det_size, env_det_size)
        self.det_confidence = (
            det_confidence
            if det_confidence is not None
            else float(os.getenv("SURVILAI_DET_CONFIDENCE", str(DETECTION_CONFIDENCE_MIN)))
        )
        self.min_face_size = (
            min_face_size
            if min_face_size is not None
            else int(os.getenv("SURVILAI_FACE_MIN_SIZE", str(FACE_MIN_SIZE_PX)))
        )
        self.requested_providers = list(providers) if providers is not None else None
        self.active_providers: list[str] = []

        self._lock = threading.Lock()
        self._app = None
        self._quality = FaceQualityEstimator()

    def _ensure_loaded(self) -> None:
        if self._app is not None:
            return
        with self._lock:
            if self._app is not None:
                return
            from insightface.app import FaceAnalysis

            providers = resolve_ort_providers(self.requested_providers)
            try:
                app = self._build_face_analysis(FaceAnalysis, providers)
                self.active_providers = providers
            except Exception as exc:
                if providers != ["CPUExecutionProvider"]:
                    logger.warning(
                        "Failed to initialize InsightFace with %s (%s); falling back to CPUExecutionProvider",
                        providers,
                        exc,
                    )
                    cpu_only = ["CPUExecutionProvider"]
                    app = self._build_face_analysis(FaceAnalysis, cpu_only)
                    self.active_providers = cpu_only
                else:
                    raise
            self._app = app
            logger.info(
                "Loaded InsightFace model=%s providers=%s det_size=%s",
                self.model_name,
                self.active_providers,
                self.det_size,
            )

    def _build_face_analysis(self, face_analysis_cls, providers: list[str]):
        app = face_analysis_cls(
            name=self.model_name,
            allowed_modules=["detection", "recognition"],
            providers=providers,
        )
        app.prepare(ctx_id=0, det_size=self.det_size, det_thresh=self.det_confidence)
        return app

    @property
    def is_loaded(self) -> bool:
        return self._app is not None

    def warmup(self) -> None:
        """Load the InsightFace models eagerly."""
        self._ensure_loaded()

    def detect_and_embed(
        self,
        frame_bgr: np.ndarray,
        camera_id: str = "",
    ) -> list[DetectedFace]:
        """Detect faces, enforce geometry/landmark/zone filters, and return 512-D embeddings."""
        if frame_bgr is None or frame_bgr.size == 0:
            return []

        self._ensure_loaded()
        with self._lock:
            raw_faces = self._app.get(frame_bgr)

        fh, fw = frame_bgr.shape[:2]
        zones = CAMERA_EXCLUSION_ZONES.get(camera_id, [])
        results: list[DetectedFace] = []

        for face in raw_faces:
            score = float(getattr(face, "det_score", 0.0))
            if score < self.det_confidence:
                continue

            bbox = np.asarray(face.bbox, dtype=np.int32)
            x1 = max(0, int(bbox[0]))
            y1 = max(0, int(bbox[1]))
            x2 = min(fw, int(bbox[2]))
            y2 = min(fh, int(bbox[3]))
            w, h = x2 - x1, y2 - y1
            if w < self.min_face_size or h < self.min_face_size:
                continue

            aspect_ratio = w / float(h)
            if not (FACE_ASPECT_RATIO_MIN <= aspect_ratio <= FACE_ASPECT_RATIO_MAX):
                continue

            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            if any(zone.contains(cx, cy) for zone in zones):
                continue

            kps = getattr(face, "kps", None)
            if kps is None or len(kps) < 5:
                continue
            kps_int = np.asarray(kps, dtype=np.int32)
            landmarks = {
                "left_eye": (int(kps_int[0][0]), int(kps_int[0][1])),
                "right_eye": (int(kps_int[1][0]), int(kps_int[1][1])),
                "nose": (int(kps_int[2][0]), int(kps_int[2][1])),
                "mouth_l": (int(kps_int[3][0]), int(kps_int[3][1])),
                "mouth_r": (int(kps_int[4][0]), int(kps_int[4][1])),
            }

            emb = getattr(face, "normed_embedding", None)
            if emb is None:
                raw_emb = getattr(face, "embedding", None)
                if raw_emb is None:
                    continue
                emb = raw_emb
            embedding = l2_normalize(emb)
            if embedding.size != EMBEDDING_DIMENSION:
                continue

            crop = frame_bgr[y1:y2, x1:x2]
            quality = self._quality(crop)

            results.append(
                DetectedFace(
                    bbox=(x1, y1, x2, y2),
                    det_score=score,
                    landmarks=landmarks,
                    embedding=embedding,
                    quality=quality,
                )
            )

        return results

    def embed_primary_face(self, image_bgr: np.ndarray) -> Optional[DetectedFace]:
        """Return the largest valid face in an enrollment image, or None if none detected."""
        faces = self.detect_and_embed(image_bgr)
        if not faces:
            return None
        return max(
            faces,
            key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]),
        )


class LiveRecognizer:
    """Thread-safe SQLite gallery matcher backed by InsightFace (buffalo_l)."""

    def __init__(
        self,
        db: SurvilDB,
        checkpoint: str | Path = "",
        threshold: float | None = None,
        quality_threshold: float | None = None,
        margin_threshold: float | None = None,
        engine: InsightFaceEngine | None = None,
    ) -> None:
        self.db = db
        self.checkpoint = str(checkpoint)
        self.embedding_dim = EMBEDDING_DIMENSION
        self.threshold = (
            float(threshold)
            if threshold is not None
            else float(os.getenv("SURVILAI_MATCH_THRESHOLD", str(RECOGNITION_COSINE_THRESHOLD)))
        )
        self.quality_threshold = (
            float(quality_threshold)
            if quality_threshold is not None
            else float(os.getenv("SURVILAI_QUALITY_THRESHOLD", str(FACE_QUALITY_THRESHOLD)))
        )
        self.margin_threshold = (
            float(margin_threshold)
            if margin_threshold is not None
            else float(os.getenv("SURVILAI_MARGIN_THRESHOLD", str(RECOGNITION_MARGIN_THRESHOLD)))
        )
        self.engine = engine or InsightFaceEngine()
        self._gallery_lock = threading.RLock()
        self.gallery: list[GalleryEntry] = []
        self.legacy_embedding_count = 0

        self.reload_gallery()

    def reload_gallery(self) -> None:
        """Reload active 512-D embeddings from SQLite without disrupting active readers."""
        with self.db.connect() as conn:
            rows = conn.execute(
                """
                SELECT p.id, p.name, e.embedding, e.dimension
                FROM people p
                JOIN face_embeddings e ON e.person_id = p.id
                WHERE p.active = 1
                ORDER BY p.id, e.id
                """
            ).fetchall()

        person_vecs: dict[int, tuple[str, list[np.ndarray]]] = {}
        legacy_count = 0

        for row in rows:
            dim = int(row["dimension"])
            if dim != self.embedding_dim:
                legacy_count += 1
                continue
            vec = np.frombuffer(row["embedding"], dtype=np.float32).copy()
            if vec.size != self.embedding_dim:
                legacy_count += 1
                continue
            vec = l2_normalize(vec)
            pid = int(row["id"])
            if pid not in person_vecs:
                person_vecs[pid] = (str(row["name"]), [])
            person_vecs[pid][1].append(vec)

        new_gallery: list[GalleryEntry] = []
        for pid, (name, vecs) in person_vecs.items():
            mean_vec = l2_normalize(np.mean(vecs, axis=0))
            new_gallery.append(
                GalleryEntry(
                    person_id=pid,
                    name=name,
                    mean_vec=mean_vec,
                    all_vecs=vecs,
                )
            )

        with self._gallery_lock:
            self.gallery = new_gallery
            self.legacy_embedding_count = legacy_count

        if legacy_count:
            logger.warning(
                "Skipped %d legacy non-%dD face embeddings in SQLite; re-enroll or run re-indexing",
                legacy_count,
                self.embedding_dim,
            )
        logger.info(
            "Gallery loaded: %d identities, %d embeddings (dim=%d)",
            len(new_gallery),
            sum(len(e.all_vecs) for e in new_gallery),
            self.embedding_dim,
        )

    def embed_image(self, image_bgr: np.ndarray) -> Optional[DetectedFace]:
        """Detect, align, and embed the primary face in an uploaded or CLI photo."""
        return self.engine.embed_primary_face(image_bgr)

    def match_embedding(self, embedding: np.ndarray, quality: float = 1.0) -> Match:
        """Match a normalized 512-D embedding against the thread-safe gallery."""
        if quality < self.quality_threshold:
            return Match(None, "Unknown", 0.0, quality, "quality_rejected")

        query = l2_normalize(embedding)
        if query.size != self.embedding_dim:
            return Match(None, "Unknown", 0.0, quality, "dimension_mismatch")

        with self._gallery_lock:
            gallery = list(self.gallery)

        if not gallery:
            return Match(None, "Unknown", 0.0, quality, "no_gallery")

        scores: list[tuple[GalleryEntry, float]] = []
        for entry in gallery:
            centroid_sim = float(np.dot(query, entry.mean_vec))
            best_exemplar = max(float(np.dot(query, vec)) for vec in entry.all_vecs)
            blended = 0.5 * centroid_sim + 0.5 * best_exemplar
            scores.append((entry, float(np.clip(blended, -1.0, 1.0))))

        scores.sort(key=lambda item: item[1], reverse=True)
        best_entry, best_score = scores[0]
        second_score = scores[1][1] if len(scores) > 1 else -1.0
        margin = best_score - second_score

        if len(gallery) > 1 and margin < self.margin_threshold:
            return Match(None, "Unknown", best_score, quality, "margin_rejected")

        if best_score < self.threshold:
            return Match(None, "Unknown", best_score, quality, "score_rejected")

        return Match(
            best_entry.person_id,
            best_entry.name,
            best_score,
            quality,
            "arcface_cosine",
        )

    def recognize_frame(
        self,
        frame_bgr: np.ndarray,
        camera_id: str = "",
    ) -> list[tuple[DetectedFace, Match]]:
        """Detect all valid faces in a frame and match each against the gallery."""
        detections = self.engine.detect_and_embed(frame_bgr, camera_id=camera_id)
        return [(det, self.match_embedding(det.embedding, det.quality)) for det in detections]

    def reembed_stored_images(self, enrollment_dir: str | Path) -> dict[str, int]:
        """Upgrade people who only have legacy embeddings by re-embedding stored face_images."""
        root = Path(enrollment_dir)
        upgraded = 0
        skipped = 0

        with self.db.connect() as conn:
            people_rows = conn.execute("SELECT id FROM people WHERE active = 1").fetchall()

        for prow in people_rows:
            person_id = int(prow["id"])
            with self.db.connect() as conn:
                has_512 = conn.execute(
                    "SELECT 1 FROM face_embeddings WHERE person_id = ? AND dimension = ? LIMIT 1",
                    (person_id, self.embedding_dim),
                ).fetchone()
                if has_512 is not None:
                    continue
                images = conn.execute(
                    "SELECT id, embedding_id, image_path FROM face_images WHERE person_id = ? ORDER BY id",
                    (person_id,),
                ).fetchall()

            for img_row in images:
                img_path = root / str(img_row["image_path"])
                if not img_path.is_file():
                    skipped += 1
                    continue
                image = cv2.imread(str(img_path))
                if image is None:
                    skipped += 1
                    continue
                detected = self.embed_image(image)
                if detected is None:
                    skipped += 1
                    continue
                with self.db.connect() as conn:
                    conn.execute(
                        "UPDATE face_embeddings SET embedding = ?, dimension = ? WHERE id = ?",
                        (detected.embedding.tobytes(), int(detected.embedding.size), int(img_row["embedding_id"])),
                    )
                upgraded += 1

        if upgraded:
            self.reload_gallery()
        return {"upgraded": upgraded, "skipped": skipped}
