"""Central configuration defaults for SurvilAI detection, recognition, and tracking."""

from __future__ import annotations

from dataclasses import dataclass

# ---------------------------------------------------------------------------
# Detection thresholds
# ---------------------------------------------------------------------------

DETECTION_CONFIDENCE_MIN: float = 0.60
FACE_MIN_SIZE_PX: int = 44
FACE_ASPECT_RATIO_MIN: float = 0.5
FACE_ASPECT_RATIO_MAX: float = 2.0
FACE_UPSCALE_TARGET_PX: int = 200
BLUR_LAPLACIAN_THRESHOLD: float = 40.0

# ---------------------------------------------------------------------------
# Recognition / matching thresholds (calibrated for buffalo_l 512-D ArcFace)
# ---------------------------------------------------------------------------

RECOGNITION_COSINE_THRESHOLD: float = 0.45
RECOGNITION_MARGIN_THRESHOLD: float = 0.06
FACE_QUALITY_THRESHOLD: float = 0.20

VOTING_WINDOW_FRAMES: int = 7
VOTING_MIN_VOTES: int = 4
DISPLAY_MIN_CONFIDENCE: float = 0.45

# ---------------------------------------------------------------------------
# Tracker & runtime settings
# ---------------------------------------------------------------------------

TRACKER_MAX_DISTANCE: float = 95.0
TRACKER_MAX_MISSED: int = 10
TRACKER_MIN_IOU: float = 0.15
DEFAULT_INFER_FPS: float = 5.0
DEFAULT_EVENT_COOLDOWN: float = 30.0

# ---------------------------------------------------------------------------
# Camera-wise exclusion zones
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ExclusionZone:
    """Axis-aligned pixel rectangle that suppresses false detections."""

    x1: int
    y1: int
    x2: int
    y2: int
    reason: str = ""

    def contains(self, cx: int, cy: int) -> bool:
        """Return True when centroid (cx, cy) lies inside this exclusion zone."""
        return self.x1 <= cx <= self.x2 and self.y1 <= cy <= self.y2


CAMERA_EXCLUSION_ZONES: dict[str, list[ExclusionZone]] = {}

# ---------------------------------------------------------------------------
# Enrollment settings
# ---------------------------------------------------------------------------

ENROLL_MIN_EMBEDDINGS: int = 5
ENROLL_MAX_COSINE_SIMILARITY: float = 0.96
ENROLL_REQUIRED_ANGLES: list[str] = [
    "front",
    "slight_left",
    "slight_right",
    "top_angle",
    "low_light",
]


@dataclass
class EngineConfig:
    """Legacy Phase 1 CLI runtime config kept for run_phase1.py compatibility."""

    source: str = "0"
    display: bool = True
