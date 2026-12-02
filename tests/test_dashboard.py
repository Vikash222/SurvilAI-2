import base64

from dashboard.app import create_app
from survildb.database import SurvilDB


def test_dashboard_endpoints(tmp_path):
    app = create_app(tmp_path / "survilai.db")
    client = app.test_client()

    assert client.get("/").status_code == 200
    assert client.get("/api/health").get_json()["database"] == "local"
    assert client.get("/api/cameras").get_json() == []
    assert client.get("/api/people").get_json() == []
    assert client.get("/api/events").get_json() == []


def test_cameras_api_masks_rtsp_passwords(tmp_path):
    db_path = tmp_path / "survilai.db"
    SurvilDB(db_path).add_camera("Gate", "rtsp://admin:SuperSecret*123@10.0.0.5/Streaming/Channels/101")

    client = create_app(db_path, start_workers=False).test_client()
    payload = client.get("/api/cameras").get_json()
    assert len(payload) == 1
    assert "SuperSecret*123" not in payload[0]["source"]
    assert payload[0]["source"] == "rtsp://admin:***@10.0.0.5/Streaming/Channels/101"


def test_dashboard_optional_basic_auth(tmp_path, monkeypatch):
    monkeypatch.setenv("SURVILAI_DASHBOARD_USER", "operator")
    monkeypatch.setenv("SURVILAI_DASHBOARD_PASSWORD", "top-secret")

    client = create_app(tmp_path / "survilai.db", start_workers=False).test_client()

    unauth = client.get("/api/health")
    assert unauth.status_code == 401
    assert "Basic" in unauth.headers.get("WWW-Authenticate", "")

    bad_token = base64.b64encode(b"operator:wrong").decode("ascii")
    assert client.get("/api/health", headers={"Authorization": f"Basic {bad_token}"}).status_code == 401

    good_token = base64.b64encode(b"operator:top-secret").decode("ascii")
    ok = client.get("/api/health", headers={"Authorization": f"Basic {good_token}"})
    assert ok.status_code == 200
    assert ok.get_json()["auth_enabled"] is True
