"""SurvilAI person enrollment CLI backed by SurvilDB and InsightFace (buffalo_l)."""

from __future__ import annotations

import argparse
import os
import uuid
from pathlib import Path

import cv2
import numpy as np

from survildb.database import SurvilDB
from survilai.config import (
    ENROLL_MAX_COSINE_SIMILARITY,
    ENROLL_MIN_EMBEDDINGS,
    ENROLL_REQUIRED_ANGLES,
)
from survilai.core.recognition import audit_embeddings, cosine_similarity
from survilai.live_recognition import EMBEDDING_DIMENSION, LiveRecognizer

ANGLE_INSTRUCTIONS = {
    "front": "Look directly toward the camera in a natural standing pose.",
    "slight_left": "Turn slightly left (15-20 degrees) while keeping your face visible.",
    "slight_right": "Turn slightly right (15-20 degrees) while keeping your face visible.",
    "top_angle": "Stand where the ceiling camera views you and tilt your chin slightly down.",
    "low_light": "Capture under realistic indoor/dim lighting conditions.",
}


def _get_or_create_person(db: SurvilDB, name: str, roll_number: str | None) -> int:
    with db.connect() as conn:
        row = conn.execute("SELECT id FROM people WHERE name = ?", (name,)).fetchone()
    if row is not None:
        return int(row["id"])
    return db.add_person(name, roll_number)


def _load_person_embeddings(db: SurvilDB, person_id: int) -> list[np.ndarray]:
    with db.connect() as conn:
        rows = conn.execute(
            "SELECT embedding, dimension FROM face_embeddings WHERE person_id = ? ORDER BY id",
            (person_id,),
        ).fetchall()
    vectors: list[np.ndarray] = []
    for row in rows:
        if int(row["dimension"]) != EMBEDDING_DIMENSION:
            continue
        vec = np.frombuffer(row["embedding"], dtype=np.float32).copy()
        if vec.size == EMBEDDING_DIMENSION:
            vectors.append(vec)
    return vectors


def _is_duplicate(new_emb: np.ndarray, existing: list[np.ndarray]) -> bool:
    return any(cosine_similarity(new_emb, stored) >= ENROLL_MAX_COSINE_SIMILARITY for stored in existing)


def _save_enrolled_face(
    db: SurvilDB,
    person_id: int,
    enrollment_dir: Path,
    image: np.ndarray,
    embedding: np.ndarray,
) -> int:
    person_dir = enrollment_dir / str(person_id)
    person_dir.mkdir(parents=True, exist_ok=True)
    filename = f"{uuid.uuid4().hex}.jpg"
    target_path = person_dir / filename
    cv2.imwrite(str(target_path), image, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    embedding_id = db.add_embedding(person_id, embedding.tobytes(), int(embedding.size))
    db.add_face_image(person_id, embedding_id, str(target_path.relative_to(enrollment_dir)))
    return embedding_id


def cmd_audit(db: SurvilDB, name: str) -> None:
    with db.connect() as conn:
        row = conn.execute("SELECT id FROM people WHERE name = ?", (name,)).fetchone()
    if row is None:
        print(f"[Audit] '{name}' was not found in {db.path}.")
        return
    embeddings = _load_person_embeddings(db, int(row["id"]))
    report = audit_embeddings(embeddings, max_similarity=ENROLL_MAX_COSINE_SIMILARITY)
    print(f"\n=== Audit Report: {name} ===")
    print(f"  512-D embeddings : {report['count']}")
    print(f"  Duplicate pairs  : {report['duplicates']}")
    if "diversity_score" in report:
        print(f"  Diversity score  : {report['diversity_score']} (1.0 = diverse)")
    print(f"  Recommendation   : {report['recommendation']}")


def cmd_enroll_images(
    db: SurvilDB,
    recognizer: LiveRecognizer,
    enrollment_dir: Path,
    name: str,
    roll_number: str | None,
    image_paths: list[str],
) -> None:
    person_id = _get_or_create_person(db, name, roll_number)
    existing = _load_person_embeddings(db, person_id)
    added = 0

    for raw_path in image_paths:
        img = cv2.imread(raw_path)
        if img is None:
            print(f"[Enroll] Could not read image: {raw_path}")
            continue
        detected = recognizer.embed_image(img)
        if detected is None:
            print(f"[Enroll] No valid face with 5-point landmarks found: {raw_path}")
            continue
        if _is_duplicate(detected.embedding, existing):
            print(f"[Enroll] Skipped near-duplicate angle: {raw_path}")
            continue
        _save_enrolled_face(db, person_id, enrollment_dir, img, detected.embedding)
        existing.append(detected.embedding)
        added += 1
        print(f"[Enroll] Enrolled {raw_path} (quality={detected.quality:.3f})")

    recognizer.reload_gallery()
    print(f"[Enroll] Done for '{name}': added {added}, total 512-D embeddings={len(existing)}.")


def cmd_enroll_camera(
    db: SurvilDB,
    recognizer: LiveRecognizer,
    enrollment_dir: Path,
    name: str,
    roll_number: str | None,
    camera_id: str,
    source: int | str,
) -> None:
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[Enroll] Unable to open camera source: {source}")
        return

    person_id = _get_or_create_person(db, name, roll_number)
    existing = _load_person_embeddings(db, person_id)
    added = 0

    print(f"\n=== Guided Enrollment: {name} ===")
    print("Press SPACE to capture when a box appears, or Q to finish.\n")

    try:
        for angle in ENROLL_REQUIRED_ANGLES:
            print(f"--- Angle: {angle} ---\n  {ANGLE_INSTRUCTIONS.get(angle, '')}")
            captured = 0
            while captured < 1:
                ok, frame = cap.read()
                if not ok:
                    break

                detected_faces = recognizer.engine.detect_and_embed(frame, camera_id=camera_id)
                display = frame.copy()
                for face in detected_faces:
                    x1, y1, x2, y2 = face.bbox
                    cv2.rectangle(display, (x1, y1), (x2, y2), (121, 184, 61), 2)

                cv2.putText(
                    display,
                    f"Angle: {angle} | Total: {len(existing)}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (121, 184, 61),
                    2,
                )
                cv2.imshow("SurvilAI Enrollment", display)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    return
                if key == ord(" ") and detected_faces:
                    primary = max(
                        detected_faces,
                        key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]),
                    )
                    if _is_duplicate(primary.embedding, existing):
                        print("  Near-duplicate sample — shift angle slightly and try again.")
                        continue
                    _save_enrolled_face(db, person_id, enrollment_dir, frame, primary.embedding)
                    existing.append(primary.embedding)
                    captured += 1
                    added += 1
                    print(f"  Captured {angle} (quality={primary.quality:.3f})")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        recognizer.reload_gallery()

    report = audit_embeddings(existing, ENROLL_MAX_COSINE_SIMILARITY)
    print(f"\n=== Final Audit: {name} ===")
    print(f"  Added: {added} | Total: {report['count']} | {report['recommendation']}")
    if report["count"] < ENROLL_MIN_EMBEDDINGS:
        print(f"  Recommended minimum: {ENROLL_MIN_EMBEDDINGS} diverse samples.")


def main() -> None:
    parser = argparse.ArgumentParser(description="SurvilAI Person Enrollment (InsightFace buffalo_l)")
    parser.add_argument("images", nargs="*", help="Optional image files to enroll instead of live camera")
    parser.add_argument("--name", required=True, help="Person name")
    parser.add_argument("--roll", default=None, help="Optional roll number / external reference")
    parser.add_argument("--db", default="data/survilai.db", help="SQLite database path")
    parser.add_argument("--camera", default="camera_1", help="Camera exclusion-zone ID")
    parser.add_argument("--source", default="0", help="Webcam index or video/RTSP source")
    parser.add_argument("--audit", action="store_true", help="Audit stored 512-D embeddings for person")
    parser.add_argument("--reembed", action="store_true", help="Upgrade stored legacy embeddings from disk")
    args = parser.parse_args()

    db = SurvilDB(args.db)
    enrollment_dir = Path(os.getenv("SURVILAI_ENROLLMENT_DIR", "my_photos"))
    recognizer = LiveRecognizer(db)

    if args.audit:
        cmd_audit(db, args.name)
    elif args.reembed:
        result = recognizer.reembed_stored_images(enrollment_dir)
        print(f"[Reembed] {result}")
    elif args.images:
        cmd_enroll_images(db, recognizer, enrollment_dir, args.name, args.roll, args.images)
    else:
        source = int(args.source) if str(args.source).isdigit() else args.source
        cmd_enroll_camera(db, recognizer, enrollment_dir, args.name, args.roll, args.camera, source)


if __name__ == "__main__":
    main()
