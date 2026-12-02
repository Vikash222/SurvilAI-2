from datetime import datetime, timedelta, timezone

from survildb.database import SurvilDB


def test_database_persists_camera_person_and_event(tmp_path):
    db = SurvilDB(tmp_path / "survilai.db")
    camera_id = db.add_camera("Gate", "0")
    person_id = db.add_person("Vikash")
    event_id = db.add_event("known_person", camera_id, person_id, 0.91, "track-1")

    rows = db.recent_events()
    assert event_id > 0
    assert rows[0]["camera_id"] == camera_id
    assert rows[0]["person_id"] == person_id
    assert rows[0]["event_type"] == "known_person"


def test_audit_log(tmp_path):
    db = SurvilDB(tmp_path / "survilai.db")
    audit_id = db.audit("person.created", actor="admin", target_type="person", target_id="1")
    assert audit_id > 0


def test_database_uses_wal_mode(tmp_path):
    db = SurvilDB(tmp_path / "survilai.db")
    with db.connect() as conn:
        mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
    assert str(mode).lower() == "wal"


def test_prune_old_events_removes_expired_excess_and_snapshots(tmp_path):
    db = SurvilDB(tmp_path / "survilai.db")
    cam_id = db.add_camera("Gate", "0")
    snap_dir = tmp_path / "snapshots"
    snap_dir.mkdir()
    for name in ("old.jpg", "overflow.jpg", "keep.jpg"):
        (snap_dir / name).write_bytes(b"jpeg")

    expired_id = db.add_event("unknown_person", cam_id, None, 0.2, "t1", snapshot_path="snapshots/old.jpg")
    overflow_id = db.add_event("unknown_person", cam_id, None, 0.2, "t2", snapshot_path="snapshots/overflow.jpg")
    db.add_event("unknown_person", cam_id, None, 0.2, "t3", snapshot_path="snapshots/keep.jpg")
    db.add_event("unknown_person", cam_id, None, 0.2, "t4")

    old_audit = db.audit("old.action")
    db.audit("recent.action")
    old_ts = (datetime.now(timezone.utc) - timedelta(days=40)).isoformat()
    overflow_ts = (datetime.now(timezone.utc) - timedelta(seconds=10)).isoformat()
    with db.connect() as conn:
        conn.execute("UPDATE events SET occurred_at = ? WHERE id = ?", (old_ts, expired_id))
        conn.execute("UPDATE events SET occurred_at = ? WHERE id = ?", (overflow_ts, overflow_id))
        conn.execute("UPDATE audit_logs SET created_at = ? WHERE id = ?", (old_ts, old_audit))

    res = db.prune_old_events(retention_days=30, snapshot_dir=snap_dir, max_events=2)
    assert res == {"events_deleted": 2, "audit_deleted": 1, "snapshots_deleted": 2}
    assert len(db.recent_events(10)) == 2
    assert not (snap_dir / "old.jpg").exists()
    assert not (snap_dir / "overflow.jpg").exists()
    assert (snap_dir / "keep.jpg").exists()
