# SurvilAI-2

Privacy-first, offline-capable local AI CCTV security and face-recognition platform.

All video ingestion, face detection, embedding generation, tracking, and event storage run locally on your machine—no cloud face-recognition APIs, hosted databases, or external inference services are called at runtime.

---

## Architecture Overview

```text
Webcam / Video / RTSP
        │
        ▼
  CameraWorker (1 thread per enabled camera, auto-reconnect, motion + FPS pacing)
        │
        ├──▶ Annotated JPEG Ring ──▶ /video_feed/<id> (read-only MJPEG stream)
        │
        ▼
  InsightFaceEngine (buffalo_l: SCRFD det_10g + 5-pt alignment + 512-D w600k_r50)
        │              [Auto provider: CoreMLExecutionProvider → CPUExecutionProvider]
        ▼
  LiveRecognizer / FaceGallery (thread-safe 512-D SQLite gallery + top-2 margin gate)
        │
        ▼
  CentroidTracker (IoU + centroid distance) → per-Track VotingBuffer quorum
        │
        ▼
  SurvilDB (data/survilai.db) ──▶ Dashboard UI, Event Log & Snapshots
```

### Key Features

- **InsightFace (`buffalo_l`) Local Pipeline:** Uses `det_10g` (SCRFD + 5-point landmarks) and 5-point aligned `w600k_r50` ArcFace 512-D embeddings via ONNX Runtime (`CoreMLExecutionProvider` on macOS with automatic `CPUExecutionProvider` fallback).
- **Background Camera Workers:** `CameraManager` and `CameraWorker` (`survilai/runtime/workers.py`) continuously monitor enabled cameras independently of browser tabs, with RTSP reconnect backoff and read-only MJPEG stream fan-out.
- **Per-Track Quorum Voting & Cooldown:** `CentroidTracker` (`survilai/tracking/tracker.py`) isolates a dedicated `VotingBuffer` per face track, confirming both `known_person` (plurality quorum) and `unknown_person` (strict consecutive-frame confirmation) with configurable cooldown intervals.
- **Operations Console & Live Visuals:** Neutral light/dark web console (`dashboard/`) featuring live camera rosters, per-camera worker FPS/track charts, gallery coverage readiness, an activity timeline, confidence distribution visuals, native `<dialog>` workflows, and enrolled image inspection.
- **Local SQLite Persistence:** `SurvilDB` (`survildb/database.py`) stores cameras, people, 512-D embeddings, face image references, events, and audit logs locally in `data/survilai.db`.

---

## Quick Start (New Laptop Setup)

Follow these steps to install and open **SurvilAI-2** on a fresh macOS, Windows, or Linux machine.

### Step 1: Install Prerequisites

1. **Git** and **Python 3.11** (recommended for `insightface` and `onnxruntime` wheel compatibility).
2. **FFmpeg** (required for reliable, low-latency H.264/HEVC `rtsp://` IP camera decoding):
   - **macOS:** `brew install ffmpeg`
   - **Windows (PowerShell):** `winget install Gyan.FFmpeg` *(open a new terminal afterward so `ffmpeg` is on `PATH`)*
   - **Ubuntu / Debian:** `sudo apt update && sudo apt install -y ffmpeg`

### Step 2: Clone the Repository

```bash
git clone https://github.com/Vikash222/SurvilAI-2.git
cd SurvilAI-2
```

### Step 3: Create Virtual Environment & Install Dependencies

**macOS / Linux:**
```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements-phase10.txt
```

**Windows (PowerShell):**
```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-phase10.txt
```

> **Note (Windows):** If `insightface` fails to build from source, install Microsoft C++ Build Tools and retry `pip install -r requirements-phase10.txt`.

### Step 4: Create `.env` Configuration (Optional)

Create a `.env` file in the project root (`SurvilAI-2/.env`):

```env
SURVILAI_PORT=5001
SURVILAI_SNAPSHOT_ENABLED=0
SURVILAI_SNAPSHOT_DIR=snapshots
# Optional HTTP Basic Auth (recommended if exposing beyond localhost)
# SURVILAI_DASHBOARD_USER=admin
# SURVILAI_DASHBOARD_PASSWORD=change-me
```

Set `SURVILAI_SNAPSHOT_ENABLED=1` if you want annotated `.jpg` snapshots saved under `snapshots/` on every detection event.

### Step 5: Start the Dashboard

```bash
python run_dashboard.py
```

Or bind to all network interfaces (`0.0.0.0:5001`) so other devices on your LAN can open it:

```bash
python -m dashboard.app
```

> **First run:** Ensure internet access is enabled once so InsightFace can download the `buffalo_l` model pack into `~/.insightface/models/buffalo_l`. Afterward, the platform runs offline.

### Step 6: Open in Browser & Configure

Open **http://127.0.0.1:5001** in your browser:
1. Click **+ Add Camera** and enter a camera name and source (`0` for your local webcam, a video file path, or an `rtsp://user:password@ip/Streaming/Channels/101` URL).
2. Click **+ Add Person** to create an identity, then click **Upload** to enroll 5–8 clear photos across angles and lighting conditions.
3. Click **Manage** on any person to inspect or remove individual enrolled face images.

### Step 7: Moving Data From Another Laptop (Optional)

To reuse existing cameras and enrolled faces on a new laptop without re-enrolling, stop the app and copy these items into the new `SurvilAI-2/` folder:
- `data/survilai.db`
- `my_photos/`
- `.env` (optional)

---

## CLI Tools

### Person Enrollment (`enroll_survil_person.py`)

Enroll from saved photos into `data/survilai.db`:

```bash
python enroll_survil_person.py --name "Vikash" --roll 23CSE001 path/to/photo1.jpg path/to/photo2.jpg
```

Interactive webcam angle-guided enrollment (`SPACE` to capture, `Q` to quit):

```bash
python enroll_survil_person.py --name "Vikash" --source 0
```

Audit embedding diversity or upgrade legacy stored photos to 512-D embeddings:

```bash
python enroll_survil_person.py --name "Vikash" --audit
python enroll_survil_person.py --name "Vikash" --reembed
```

### Database Inspection (`survildb.cli`)

```bash
python -m survildb.cli --db data/survilai.db camera Gate 0
python -m survildb.cli --db data/survilai.db person Vikash
python -m survildb.cli --db data/survilai.db events
```

---

## Configuration (Environment Variables / `.env`)

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `SURVILAI_ORT_PROVIDERS` | `CoreMLExecutionProvider,CPUExecutionProvider` | Comma-separated ONNX Runtime providers |
| `SURVILAI_INSIGHTFACE_MODEL` | `buffalo_l` | InsightFace model pack name |
| `SURVILAI_DET_SIZE` | `640` | SCRFD detection input size |
| `SURVILAI_DET_CONFIDENCE` | `0.60` | Minimum face detection confidence |
| `SURVILAI_FACE_MIN_SIZE` | `44` | Minimum face width/height in pixels |
| `SURVILAI_MATCH_THRESHOLD` | `0.45` | Cosine similarity threshold for 512-D ArcFace matches |
| `SURVILAI_MARGIN_THRESHOLD` | `0.06` | Required score gap between top-1 and top-2 identities |
| `SURVILAI_QUALITY_THRESHOLD` | `0.20` | Minimum face crop quality score |
| `SURVILAI_INFER_FPS` | `5.0` | Maximum AI inference rate per camera worker |
| `SURVILAI_VOTING_WINDOW` | `7` | Sliding vote window length per track |
| `SURVILAI_VOTING_MIN_VOTES` | `4` | Votes needed to confirm a known identity |
| `SURVILAI_UNKNOWN_MIN_VOTES` | `5` | Consecutive unknown votes needed to emit `unknown_person` |
| `SURVILAI_EVENT_COOLDOWN` | `30.0` | Seconds between repeated events per identity/track |
| `SURVILAI_MOTION_ENABLED` | `1` | Skip idle-scene inference when no motion or active tracks exist |
| `SURVILAI_SNAPSHOT_ENABLED` | `0` | Set to `1` to save annotated JPEG snapshots on events |
| `SURVILAI_SNAPSHOT_DIR` | `snapshots` | Directory for saved event snapshots |
| `SURVILAI_ENROLLMENT_DIR` | `my_photos` | Directory for uploaded enrollment images |
| `SURVILAI_WATCHDOG_TIMEOUT` | `20.0` | Seconds without frames before restarting a stalled worker |
| `SURVILAI_EVENT_RETENTION_DAYS` | `30` | Automatically prune events and snapshots older than N days (`0` disables) |
| `SURVILAI_MAX_EVENTS` | `50000` | Maximum retained `events` rows before oldest records are pruned |
| `SURVILAI_RTSP_FPS` | `15` | Target ffmpeg decode FPS cap for RTSP cameras (`0` keeps full camera FPS) |
| `SURVILAI_RTSP_MAX_WIDTH` | `1280` | Max decoded frame width for RTSP cameras to keep latency low (`0` keeps native resolution) |
| `SURVILAI_RTSP_THREADS` | `2` | Decoder threads per RTSP `ffmpeg` process (keeps multi-camera CPU stable) |
| `SURVILAI_DASHBOARD_USER` | `admin` | HTTP Basic Auth username when dashboard auth is enabled |
| `SURVILAI_DASHBOARD_PASSWORD` | _(unset)_ | Set a password to protect all dashboard pages and APIs with HTTP Basic Auth |
| `SURVILAI_HOST` | `127.0.0.1` | Bind host for `run_dashboard.py` (`0.0.0.0` exposes on LAN) |
| `SURVILAI_PORT` | `5001` | Dashboard HTTP port (`5001` avoids macOS AirPlay Receiver on `5000`) |

---

## 24x7 Production & Hardening

- **SQLite WAL & Retention:** `SurvilDB` opens SQLite with `WAL` journaling and a 30s `busy_timeout`. `CameraManager` runs a background maintenance loop that automatically restarts stalled RTSP streams (`SURVILAI_WATCHDOG_TIMEOUT`) and prunes expired events, audit rows, and snapshots (`SURVILAI_EVENT_RETENTION_DAYS`, `SURVILAI_MAX_EVENTS`).
- **RTSP Security & Auth:** `/api/cameras` masks embedded `rtsp://user:pass@host/...` passwords automatically. Set `SURVILAI_DASHBOARD_PASSWORD` in `.env` before exposing the dashboard beyond localhost.
- **macOS `launchd` Auto-Start:** Generate a user `LaunchAgent` plist (auto-starts at login and restarts on crash, logging under `logs/`):

```bash
python scripts/generate_launchd_plist.py --python "$(which python3)"
# Or write directly to ~/Library/LaunchAgents/com.survilai.dashboard.plist:
python scripts/generate_launchd_plist.py --python "$(which python3)" --install
```

---

## Optional: Legacy Custom Model Training (`SurvilFaceNet`)

The live dashboard uses `InsightFace (buffalo_l)` by default and does not require training. If you want to experiment with training the small standalone PyTorch baseline (`models/survil-face-v1.pt`):

```bash
pip install -r requirements-phase3.txt
python train_survil_model.py --data data/faces --epochs 20
python evaluate_survil_model.py --data data/faces --checkpoint models/survil-face-v1.pt
```

Dataset layout expects `data/faces/<person_name>/<image>.jpg` with at least 2 identities.

---

## Running Tests

```bash
pytest
```

Or check individual test suites under `tests/`:
- `tests/test_dashboard.py` — Dashboard HTML/API endpoints
- `tests/test_phase8_dashboard.py` — Camera and person management APIs
- `tests/test_survildb.py` — SQLite persistence and audit logs
- `tests/test_similarity.py` — Cosine similarity utility
- `tests/test_live_recognition.py` — 512-D gallery matching, legacy row skipping, `VotingBuffer`, and `CentroidTracker`
- `tests/test_runtime_workers.py` — Background `CameraWorker` event logging, cooldowns, MJPEG streaming, and enrollment reload

---

## Commercialization Note

Before any commercial release, all model weights, datasets, dependencies, and licenses must be reviewed for commercial use and redistribution. Access controls, authentication, TLS, stream protection, retention policies, and privacy compliance must be configured before exposing the dashboard beyond localhost.
