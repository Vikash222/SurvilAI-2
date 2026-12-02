import os

os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")

from dashboard.app import app


if __name__ == "__main__":
    host = os.getenv("SURVILAI_HOST", "127.0.0.1")
    port = int(os.getenv("SURVILAI_PORT", "5001"))
    app.run(host=host, port=port, debug=False, use_reloader=False, threaded=True)
