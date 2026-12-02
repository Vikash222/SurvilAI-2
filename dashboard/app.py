"""Local SurvilAI Flask dashboard and API wired to InsightFace + background camera workers."""

from __future__ import annotations

import atexit
import hmac
import os
import threading
import uuid
from pathlib import Path

os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")

import cv2
import numpy as np
from dotenv import load_dotenv
from flask import Flask, Response, jsonify, render_template, request, send_from_directory

load_dotenv()

from survildb.database import SurvilDB
from survilai.live_recognition import LiveRecognizer, resolve_ort_providers
from survilai.runtime.workers import CameraManager, mask_rtsp_credentials
from .camera_stream import CameraStream


def _should_autostart() -> bool:
    if os.getenv("PYTEST_CURRENT_TEST"):
        return False
    return os.getenv("SURVILAI_AUTOSTART", "1") == "1"


def create_app(
    db_path: str | Path = "data/survilai.db",
    recognizer: LiveRecognizer | None = None,
    start_workers: bool | None = None,
    capture_factory=None,
) -> Flask:
    """Create the Flask dashboard app with shared recognizer and camera worker manager."""
    if start_workers is None:
        start_workers = _should_autostart()
    app = Flask(
        __name__,
        template_folder="templates",
        static_folder="static",
    )
    app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024

    db = SurvilDB(db_path)
    shared_recognizer = recognizer or LiveRecognizer(db)
    camera_manager = CameraManager(db, shared_recognizer, capture_factory=capture_factory)

    enrollment_dir = Path(os.getenv("SURVILAI_ENROLLMENT_DIR", "my_photos"))
    enrollment_dir.mkdir(parents=True, exist_ok=True)
    snapshot_dir = Path(os.getenv("SURVILAI_SNAPSHOT_DIR", "snapshots")).resolve()

    app.extensions["db"] = db
    app.extensions["recognizer"] = shared_recognizer
    app.extensions["camera_manager"] = camera_manager

    auth_password = os.getenv("SURVILAI_DASHBOARD_PASSWORD", "")
    auth_user = os.getenv("SURVILAI_DASHBOARD_USER", "admin")
    if auth_password:
        @app.before_request
        def require_basic_auth():
            auth = request.authorization
            if (
                auth is None
                or not auth.username
                or not auth.password
                or not hmac.compare_digest(auth.username, auth_user)
                or not hmac.compare_digest(auth.password, auth_password)
            ):
                return Response(
                    "Authentication required",
                    401,
                    {"WWW-Authenticate": 'Basic realm="SurvilAI"'},
                )

    if start_workers:
        camera_manager.sync_with_db()
        atexit.register(camera_manager.stop_all)
        if shared_recognizer.legacy_embedding_count > 0:
            threading.Thread(
                target=shared_recognizer.reembed_stored_images,
                args=(enrollment_dir,),
                name="survil-reembed",
                daemon=True,
            ).start()

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/api/health")
    def health():
        statuses = camera_manager.status_map()
        active_workers = sum(1 for item in statuses.values() if item.get("running"))
        return jsonify(
            {
                "status": "ok",
                "database": "local",
                "video": "mjpeg",
                "backend": f"insightface:{shared_recognizer.engine.model_name}",
                "providers": shared_recognizer.engine.active_providers or resolve_ort_providers(),
                "active_workers": active_workers,
                "legacy_embeddings": shared_recognizer.legacy_embedding_count,
                "auth_enabled": bool(auth_password),
            }
        )

    @app.get("/api/events")
    def events():
        return jsonify([dict(row) for row in db.recent_events(100)])

    @app.get("/snapshots/<path:filename>")
    def snapshot(filename: str):
        requested = (snapshot_dir / filename).resolve()
        if snapshot_dir not in requested.parents:
            return jsonify({"error": "invalid snapshot path"}), 400
        if not requested.is_file():
            return jsonify({"error": "snapshot not found"}), 404
        return send_from_directory(snapshot_dir, requested.relative_to(snapshot_dir))

    @app.get("/api/cameras")
    def cameras():
        with db.connect() as conn:
            rows = conn.execute(
                "SELECT id, name, source, enabled, created_at FROM cameras ORDER BY id"
            ).fetchall()
        statuses = camera_manager.status_map()
        payload = []
        for row in rows:
            item = dict(row)
            item["source"] = mask_rtsp_credentials(str(item["source"]))
            item["worker"] = statuses.get(int(row["id"]))
            payload.append(item)
        return jsonify(payload)

    @app.post("/api/cameras")
    def add_camera():
        payload = request.get_json(silent=True) or {}
        name = str(payload.get("name", "")).strip()
        source = str(payload.get("source", "")).strip()
        if not name or not source:
            return jsonify({"error": "name and source are required"}), 400

        camera_id = db.add_camera(name, source)
        if start_workers:
            camera_manager.sync_with_db()
        return jsonify({"id": camera_id}), 201

    @app.delete("/api/cameras/<int:camera_id>")
    def delete_camera(camera_id: int):
        camera_manager.stop_camera(camera_id)
        with db.connect() as conn:
            cur = conn.execute("DELETE FROM cameras WHERE id = ?", (camera_id,))
        if cur.rowcount == 0:
            return jsonify({"error": "camera not found"}), 404
        return jsonify({"deleted": camera_id})

    @app.get("/api/people")
    def people():
        return jsonify([dict(row) for row in db.get_people()])

    @app.get("/api/people/<int:person_id>")
    def get_person(person_id: int):
        person = db.get_person(person_id)
        if person is None:
            return jsonify({"error": "person not found"}), 404
        return jsonify(dict(person))

    @app.post("/api/people")
    def add_person():
        payload = request.get_json(silent=True) or {}
        name = str(payload.get("name", "")).strip()
        roll_number = str(payload.get("roll_number", "")).strip()
        if not name:
            return jsonify({"error": "name is required"}), 400

        try:
            person_id = db.add_person(name, roll_number or None)
        except Exception as exc:
            return jsonify({"error": "person could not be created", "detail": str(exc)}), 409

        return jsonify({"id": person_id, "name": name, "roll_number": roll_number}), 201

    @app.delete("/api/people/<int:person_id>")
    def delete_person(person_id: int):
        deleted = db.delete_person(person_id)
        if not deleted:
            return jsonify({"error": "person not found"}), 404
        shared_recognizer.reload_gallery()
        return jsonify({"deleted": person_id})

    @app.get("/api/people/<int:person_id>/images")
    def person_images(person_id: int):
        person = db.get_person(person_id)
        if person is None:
            return jsonify({"error": "person not found"}), 404
        return jsonify([dict(row) for row in db.get_face_images(person_id)])

    @app.get("/person-images/<path:filename>")
    def person_image(filename: str):
        image_root = enrollment_dir.resolve()
        requested = (image_root / filename).resolve()
        if image_root not in requested.parents:
            return jsonify({"error": "invalid image path"}), 400
        if not requested.is_file():
            return jsonify({"error": "image not found"}), 404
        return send_from_directory(image_root, requested.relative_to(image_root))

    @app.post("/api/people/<int:person_id>/images")
    def add_person_images(person_id: int):
        person = db.get_person(person_id)
        if person is None:
            return jsonify({"error": "person not found"}), 404

        files = request.files.getlist("images")
        if not files:
            single = request.files.get("image")
            if single is not None:
                files = [single]
        if not files:
            return jsonify({"error": "no images uploaded"}), 400

        person_dir = enrollment_dir / str(person_id)
        person_dir.mkdir(parents=True, exist_ok=True)

        added = []
        skipped = []

        for uploaded in files:
            if not uploaded or not uploaded.filename:
                continue
            original_name = uploaded.filename

            try:
                raw = uploaded.read()
                if not raw:
                    skipped.append({"filename": original_name, "reason": "empty file"})
                    continue
                image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
            except Exception as exc:
                skipped.append({"filename": original_name, "reason": f"image read failed: {exc}"})
                continue

            if image is None:
                skipped.append({"filename": original_name, "reason": "invalid image"})
                continue

            try:
                detected = shared_recognizer.embed_image(image)
            except Exception as exc:
                skipped.append({"filename": original_name, "reason": f"embedding failed: {exc}"})
                continue

            if detected is None:
                skipped.append({"filename": original_name, "reason": "no valid face with landmarks detected"})
                continue

            if detected.quality < shared_recognizer.quality_threshold:
                skipped.append(
                    {
                        "filename": original_name,
                        "reason": f"low image quality ({detected.quality:.3f})",
                    }
                )
                continue

            extension = Path(original_name).suffix.lower()
            if extension not in {".jpg", ".jpeg", ".png", ".webp"}:
                extension = ".jpg"

            filename = f"{uuid.uuid4().hex}{extension}"
            image_path = person_dir / filename

            if not cv2.imwrite(str(image_path), image, [int(cv2.IMWRITE_JPEG_QUALITY), 92]):
                skipped.append({"filename": original_name, "reason": "failed to save image"})
                continue

            try:
                embedding_id = db.add_embedding(
                    person_id,
                    detected.embedding.tobytes(),
                    int(detected.embedding.size),
                )
                relative_image_path = str(image_path.relative_to(enrollment_dir))
                image_id = db.add_face_image(person_id, embedding_id, relative_image_path)
            except Exception as exc:
                try:
                    image_path.unlink(missing_ok=True)
                except Exception:
                    pass
                skipped.append({"filename": original_name, "reason": f"database error: {exc}"})
                continue

            added.append(
                {
                    "id": image_id,
                    "embedding_id": embedding_id,
                    "filename": original_name,
                    "image_path": relative_image_path,
                    "quality": round(float(detected.quality), 3),
                }
            )

        if added:
            shared_recognizer.reload_gallery()

        return (
            jsonify(
                {
                    "person_id": person_id,
                    "added": added,
                    "added_count": len(added),
                    "skipped": skipped,
                    "skipped_count": len(skipped),
                }
            ),
            201 if added else 400,
        )

    @app.delete("/api/people/images/<int:image_id>")
    def delete_person_image(image_id: int):
        image = db.get_face_image(image_id)
        if image is None:
            return jsonify({"error": "image not found"}), 404

        image_path = (enrollment_dir / image["image_path"]).resolve()
        image_root = enrollment_dir.resolve()
        if image_root not in image_path.parents:
            return jsonify({"error": "invalid image path"}), 400

        if not db.delete_face_image(image_id):
            return jsonify({"error": "image could not be deleted"}), 404

        try:
            image_path.unlink(missing_ok=True)
        except Exception:
            pass

        shared_recognizer.reload_gallery()
        return jsonify({"deleted": image_id})

    @app.post("/api/people/reembed")
    def reembed_people():
        result = shared_recognizer.reembed_stored_images(enrollment_dir)
        return jsonify(result)

    @app.get("/video_feed/<int:camera_id>")
    def video_feed(camera_id: int):
        worker = camera_manager.ensure_camera(camera_id)
        if worker is None:
            return jsonify({"error": "camera not found or disabled"}), 404
        return Response(
            CameraStream(db, camera_id, manager=camera_manager).frames(),
            mimetype="multipart/x-mixed-replace; boundary=frame",
        )

    return app


app = create_app(start_workers=_should_autostart())


if __name__ == "__main__":
    host = os.getenv("SURVILAI_HOST", "0.0.0.0")
    port = int(os.getenv("SURVILAI_PORT", "5001"))
    app.run(host=host, port=port, debug=False, use_reloader=False, threaded=True)
