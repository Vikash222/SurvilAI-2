import numpy as np

from survildb.database import SurvilDB
from survilai.core.recognition import VotingBuffer
from survilai.live_recognition import EMBEDDING_DIMENSION, LiveRecognizer, l2_normalize
from survilai.tracking.tracker import CentroidTracker, DetectionObservation


def _unit_vec(seed: int, dim: int = EMBEDDING_DIMENSION) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return l2_normalize(rng.standard_normal(dim).astype(np.float32))


def test_embedding_persistence(tmp_path):
    db = SurvilDB(tmp_path / "survilai.db")
    person_id = db.add_person("Test Person")
    vector = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    embedding_id = db.add_embedding(person_id, vector.tobytes(), 3)
    assert embedding_id > 0
    with db.connect() as conn:
        row = conn.execute(
            "SELECT person_id, dimension, embedding FROM face_embeddings WHERE id=?",
            (embedding_id,),
        ).fetchone()
    assert row["person_id"] == person_id
    assert row["dimension"] == 3
    assert np.frombuffer(row["embedding"], dtype=np.float32).tolist() == [1.0, 0.0, 0.0]


def test_gallery_matches_512d_and_skips_legacy_128d(tmp_path):
    db = SurvilDB(tmp_path / "survilai.db")
    alice_id = db.add_person("Alice")
    bob_id = db.add_person("Bob")
    legacy_id = db.add_person("Legacy")

    alice_vec = _unit_vec(10)
    bob_vec = _unit_vec(20)
    legacy_vec = _unit_vec(30, dim=128)

    db.add_embedding(alice_id, alice_vec.tobytes(), EMBEDDING_DIMENSION)
    db.add_embedding(bob_id, bob_vec.tobytes(), EMBEDDING_DIMENSION)
    db.add_embedding(legacy_id, legacy_vec.tobytes(), 128)

    recognizer = LiveRecognizer(db, threshold=0.45, quality_threshold=0.2, margin_threshold=0.06)
    assert recognizer.legacy_embedding_count == 1
    assert len(recognizer.gallery) == 2

    match_alice = recognizer.match_embedding(alice_vec, quality=0.8)
    assert match_alice.person_id == alice_id
    assert match_alice.name == "Alice"
    assert match_alice.score > 0.99

    unknown_vec = _unit_vec(99)
    match_unknown = recognizer.match_embedding(unknown_vec, quality=0.8)
    assert match_unknown.person_id is None
    assert match_unknown.name == "Unknown"

    low_quality = recognizer.match_embedding(alice_vec, quality=0.05)
    assert low_quality.person_id is None
    assert low_quality.method == "quality_rejected"


def test_voting_buffer_quorum_and_consecutive_unknown():
    buf = VotingBuffer(window=7, min_votes=4, unknown_min_votes=5)

    # Known requires min_votes (4); 3 votes should not confirm
    for _ in range(3):
        buf.push("Alice", person_id=1, score=0.7)
    assert buf.status().confirmed is False

    buf.push("Alice", person_id=1, score=0.75)
    verdict = buf.status()
    assert verdict.confirmed is True
    assert verdict.person_id == 1
    assert verdict.identity == "Alice"

    # Stray single known vote must not break consecutive unknown requirement or win over unknown
    buf.reset()
    for _ in range(4):
        buf.push("Unknown", person_id=None, score=0.2)
    assert buf.status().is_unknown_confirmed is False

    buf.push("Alice", person_id=1, score=0.5)
    assert buf.status().confirmed is False  # Reset consecutive unknown streak

    for _ in range(5):
        buf.push("Unknown", person_id=None, score=0.2)
    verdict = buf.status()
    assert verdict.confirmed is True
    assert verdict.is_unknown_confirmed is True
    assert verdict.person_id is None


def test_centroid_tracker_isolates_per_track_voting():
    tracker = CentroidTracker(camera_id="camera_1", voting_window=6, voting_min_votes=3, unknown_min_votes=4)

    for _ in range(3):
        tracks = tracker.update(
            [
                DetectionObservation((10, 10, 80, 80), person_id=1, label="Alice", score=0.75),
                DetectionObservation((300, 10, 380, 90), person_id=None, label="Unknown", score=0.18),
            ]
        )

    assert len(tracks) == 2
    t1, t2 = tracks[0], tracks[1]
    assert t1.confirmed is True and t1.person_id == 1
    assert t2.confirmed is False  # Unknown requires 4 consecutive votes

    tracks = tracker.update(
        [
            DetectionObservation((12, 12, 82, 82), person_id=1, label="Alice", score=0.78),
            DetectionObservation((302, 12, 382, 92), person_id=None, label="Unknown", score=0.19),
        ]
    )
    assert tracks[1].is_unknown_confirmed is True
    assert tracks[1].confirmed is True
