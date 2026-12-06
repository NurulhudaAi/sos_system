# CCTV AI Emergency & Anomaly Detection System (SOS System)

Real-time detection of emergencies and abnormal behaviour from CCTV cameras (RTSP / video streams). Integrates with **MongoDB Atlas** and ships with automatic alerting and evidence snapshots.

---

## Table of Contents
1. [Overview](#1-overview)
2. [Core Detectors](#2-core-detectors)
3. [System Architecture](#3-system-architecture)
4. [Project Structure](#4-project-structure)
5. [Getting Started](#5-getting-started)
6. [Running with Docker](#6-running-with-docker)
7. [Running Locally (Native Python)](#7-running-locally-native-python)
8. [Testing](#8-testing)
9. [Configuration](#9-configuration)
10. [Known Issues & Bottlenecks](#10-known-issues--bottlenecks)
11. [Contributing](#11-contributing)
12. [License](#12-license)

---

## 1. Overview

The system monitors areas 24/7 through CCTV. It turns RTSP or file-based video streams into human pose, hand landmark, and object data, then evaluates critical events such as **a person falling and not getting up**, **a silent hand signal for help**, **raising both hands for help**, and **objects left behind or stolen**.

### Highlights
- **Multi-source processing:** runs one supervised worker process per camera, or loads active cameras from MongoDB Atlas automatically (RTSP URLs are decrypted with AES-256-GCM).
- **Spatial zone filtering:** per-detector polygon / freehand detection zones, validated on load and hot-reloaded with zero downtime.
- **Split architecture:** deep-learning inference (Model Server) is separated from stream handling and event logic (Pipeline Worker) for stability and horizontal scaling.
- **Self-healing:** crashed or stalled camera workers are restarted with exponential backoff; a heartbeat file backs the Docker health check.

---

## 2. Core Detectors

| Detector | Purpose | Mechanism |
|---|---|---|
| **1. Fall Detector** | Detects a person falling to the floor and staying down | Bbox aspect ratio, spine angle, vertical velocity spike, ground confirmation time, combined with the fine-tuned **FallGuard Pose** model |
| **2. Hand SOS Detector** | The 3-step international *Signal for Help* | MediaPipe Hand Landmarker tracks: (1) open palm → (2) thumb tucked in → (3) four fingers folded over the thumb, with wrist cropping and an elevation gate |
| **3. Hands Over Head (Pose SOS)** | Both hands held above the head | YOLO pose keypoints check that both wrists stay above the head/shoulders for `hands_over_head.confirm_seconds` (works on wide-angle, long-range cameras where fingers are not visible) |
| **4. Object Guardian** | Left-behind objects and theft | Binds an owner via wrist keypoints / bbox containment. Alerts when the owner stays away too long, or when the object disappears while someone else is nearby |

### Incident Snapshot Examples

Staged incident snapshots captured from live 4MP RTSP CCTV streams (faces blurred for privacy; uninvolved bystanders are left unboxed):

| Fall Detection (Lift Lobby) | Fall Detection (Stairwell Landing) |
| :---: | :---: |
| ![Fall detection snapshot in lift lobby](docs/assets/snapshot_fall_lobby.jpg) | ![Long-range fall detection snapshot on stairwell landing](docs/assets/snapshot_fall_stairwell.jpg) |
| Supine fall confirmed after the ground-time window (`FALL [tid=2] 5deg down=10.0s`). | Long-range stairwell collapse isolated from corridor pedestrians (`FALL [tid=0] 22deg down=10.0s`). |

| Silent Hand SOS (Signal for Help) | Hands Over Head (Pose SOS) |
| :---: | :---: |
| ![Silent Hand SOS detection snapshot](docs/assets/snapshot_hand_sos.jpg) | ![Hands Over Head Pose SOS detection snapshot](docs/assets/snapshot_pose_sos.jpg) |
| 3-step *Signal for Help* tracked via wrist crop while seated bystanders are ignored (`HAND SOS [tid=0]`). | Wide-angle overhead V-gesture held for 3.3 s on a high-mounted camera (`GESTURE SOS [tid=7]`). |

---

## 3. System Architecture

```
       [ RTSP CCTV Stream / Video Files / MongoDB cctv_cameras ]
                                  │
                                  ▼
               ┌─────────────────────────────────────┐
               │      Pipeline Worker (main.py)      │
               │  - Supervisor (one worker / camera) │
               │  - HungarianTracker (IoU+Centroid)  │
               │  - ZoneManager (polygon filtering)  │
               └──────────────────┬──────────────────┘
                                  │ Frame (HTTP POST /detect_all)
                                  ▼
               ┌─────────────────────────────────────┐
               │    Model Server (model_server.py)   │
               │  - YOLOv8 Pose (keypoints)          │
               │  - YOLOv8 Object (COCO 80 classes)  │
               │  - MediaPipe (hand landmarks)       │
               │  - FallGuard (laying vs standing)   │
               └──────────────────┬──────────────────┘
                                  │ Detections & keypoints
                                  ▼
               ┌─────────────────────────────────────┐
               │          Event Logic Engine         │
               │  - FallDetector                     │
               │  - HandSOSDetector / PoseSOS        │
               │  - ObjectGuardian                   │
               │  - CooldownEngine (de-duplication)  │
               └──────────────────┬──────────────────┘
                                  │
                  ┌───────────────┴───────────────┐
                  ▼                               ▼
       [ MongoDB Atlas ]                [ Webhook / Snapshot Server ]
       - Incidents collection           - Real-time alert notification
       - Snapshot image URLs            - Signed snapshot URLs
```

### Model Server API

| Method | Path | Auth | Purpose |
|---|---|---|---|
| `GET` | `/health` | – | Liveness / loaded models |
| `POST` | `/detect`, `/detect_all` | `X-API-Key` | Run inference on an uploaded frame |
| `GET` | `/snapshot/{filename}` | HMAC `?sig=` (when `PROTECT_SNAPSHOTS=true`) | Serve an alert snapshot |
| `GET` | `/api/incidents/latest` | `X-API-Key` | Latest incidents for dashboards |
| `GET` | `/api/camera/{cam_id}/frame` | `X-API-Key` | Grab a live frame (zone editor) |
| `GET` / `POST` | `/api/camera/{cam_id}/zones` | `X-API-Key` | Read / save camera zones |

---

## 4. Project Structure

```
sos_system/
├── main.py                      # Pipeline entry point: reads RTSP/video and runs detection
├── supervisor.py                # Keeps one worker process per camera alive (backoff restarts, heartbeat)
├── model_server.py              # FastAPI inference server and REST API
├── pipeline.py                  # CooldownEngine, ZoneManager, alert dispatcher
├── database.py                  # MongoDB Atlas access (cameras, incidents, zones)
├── db_outbox.py                 # Durable local queue for DB writes (survives MongoDB outages and restarts)
├── tracker.py                   # Hungarian multi-object tracker
├── stream_reader.py             # Latest-frame RTSP reader (drops stale frames, reconnects)
├── security.py                  # API auth, SSRF guards, snapshot URL signing, secret validation
├── help_request_dispatcher.py   # Background webhook notifications (Discord, Slack, REST)
├── utils.py                     # Pre-processing, drawing, snapshots (Thai/Latin text rendering)
├── vlc_stream.py                # VLC transcoder: RTSP → local MJPEG HTTP stream
├── test_live_camera.py          # Local webcam demo page for manual SOS testing
│
├── detectors/
│   ├── fall_detector.py
│   ├── hand_sos_detector.py
│   ├── hands_over_head_detector.py
│   └── object_guardian.py
│
├── config/
│   ├── env_manager.py           # Loads and validates environment variables
│   └── thresholds.yaml          # Sensitivity / timing / model settings for every detector
│
├── models/                      # Model weights (*.pt are git-ignored; see Getting Started)
├── docs/                        # Guides and README snapshot assets (docs/assets/)
├── scripts/                     # Operational scripts (dataset recording, training, DB sync)
├── eval/                        # Evaluation harnesses, labels, and benchmark reports
├── tests/                       # Unit tests (no models, DB, or network required)
├── archive/                     # Retired tools kept for reference (zone editor, previews, old debug scripts)
│
├── Dockerfile
├── docker-compose.yml           # Services: model-server + pipeline
├── .env.example                 # Environment variable template
├── CHANGES.md                   # Change log
├── CONTRIBUTING.md              # Branch, commit, and language conventions
└── LICENSE                      # MIT License
```

---

## 5. Getting Started

### Prerequisites
- Docker Desktop, **or** Python 3.10 / 3.11
- A `.env` file (ask the project owner for `MONGODB_URI`, `RTSP_SECRET`, and `AI_SERVICE_KEY`)
- Model weights in `models/`

### Step 1 — Clone
```bash
git clone <REPOSITORY_URL>
cd sos_system
```

### Step 2 — Create `.env`
The real `.env` is never committed. Create yours from the template:
```bash
cp .env.example .env
```
Then fill in at least:
1. **`MONGODB_URI`** — MongoDB Atlas connection string.
2. **`RTSP_SECRET`** — 64-character hex key used to decrypt camera URLs. Generate one with `python3 -c "import secrets; print(secrets.token_hex(32))"`.
3. **`AI_SERVICE_KEY`** — shared secret for the Model Server API (required when `APP_ENV=production`).
4. **`HELP_WEBHOOK_URL`** — optional, for Discord/Slack alert testing.

Share secrets only through a secure channel (e.g. a password manager), never through Git or chat history.

### Step 3 — Model weights
- **`yolov8n.pt`**, **`yolov8m-pose.pt`**, and **`hand_landmarker.task`** are downloaded automatically on first run (internet required).
- **`FallGuard_YOLOv8Pose.pt`** (fine-tuned, optional): request it from the team and place it at `models/FallGuard_YOLOv8Pose.pt`. Without it, the standard pose model is used automatically.

---

## 6. Running with Docker

`docker-compose.yml` defines two services:
- `model-server` — FastAPI inference server on port `8000`
- `pipeline` — camera processing that writes incidents to the database

```bash
docker compose up -d --build
```

The containers run as an unprivileged user (UID/GID `1000` by default). On a Linux host, the bind-mounted folders must be writable by that user:
```bash
mkdir -p logs alerts && sudo chown -R 1000:1000 logs alerts models
```
Or build with your own IDs: `docker compose build --build-arg APP_UID=$(id -u) --build-arg APP_GID=$(id -g)`. The model server API is published on all interfaces by default; set `MODEL_SERVER_BIND=127.0.0.1` in `.env` when only this host or a reverse proxy needs it.
```bash
docker compose logs -f
```
```bash
docker compose down
```

To test with a video file instead of a live camera, put it in `videos/` and run:
```bash
docker compose run --rm pipeline python3 main.py --source /app/videos/sample.mp4 --loop
```

> **GPU notes**
> - **Linux / Windows (WSL2) with an NVIDIA GPU:** uncomment the `deploy` block in `docker-compose.yml` and set `TORCH_INDEX_URL=https://download.pytorch.org/whl/cu121`.
> - **macOS (Apple Silicon):** Docker cannot pass the Apple GPU (MPS) through to containers, so inference runs on CPU. Use the native setup below for MPS acceleration.

---

## 7. Running Locally (Native Python)

```bash
python3 -m venv venv && source venv/bin/activate && pip install -r requirements.txt
```

Terminal 1 — Model Server:
```bash
python3 model_server.py
```

Terminal 2 — Pipeline (cameras from MongoDB Atlas):
```bash
python3 main.py --from-db
```

Or with a local video file:
```bash
python3 main.py --source /path/to/video.mp4 --loop
```

Verify the Model Server is up:
```bash
curl http://localhost:8000/health
```

---

## 8. Testing

Unit tests need no models, database, or network:
```bash
python3 -m unittest discover -s tests -v
```

Accuracy evaluation tools live in `eval/` (see the docstring at the top of each script for usage).

---

## 9. Configuration

| Where | What |
|---|---|
| `.env` | Secrets, endpoints, environment (`APP_ENV`), retention, upload limits — see `.env.example` for every variable |
| `config/thresholds.yaml` | Detector sensitivity and timing (`fall`, `hand_sos`, `hands_over_head`, `object_guardian`, `general`, …) |
| MongoDB `cctv_cameras` | Active cameras, encrypted RTSP URLs, and detection zones |

Production checklist:
- `APP_ENV=production` (enforces `AI_SERVICE_KEY` and strict TLS)
- `PROTECT_SNAPSHOTS=true`
- `CORS_ORIGINS` restricted to your dashboard origin(s)

---

## 10. Known Issues & Bottlenecks

1. **Rotate legacy camera / NVR credentials** — historical RTSP credentials have been purged from Git history (`git-filter-repo`), but if any camera or NVR still uses an old password from early testing, rotate it on the device and force-push the cleaned history to the remote (`git push --force --all && git push --force --tags`).
2. **Model weight distribution** — `models/*.pt` is git-ignored, so fresh clones lack the fine-tuned weights. A download script or shared storage (Cloud Storage / Hugging Face) is recommended.
3. **Track ID switches during falls** — the bbox changes shape quickly during a fall and RTSP frame drops can break IoU matching. The Hungarian tracker with centroid fallback mitigates this; watch cameras with unstable networks.
4. **Compute load with many cameras** — YOLO pose + YOLO object + MediaPipe on every frame is expensive. Raise `general.frame_skip` in `config/thresholds.yaml` or use `yolov8n-pose.pt`.
5. **Hand SOS range** — MediaPipe needs clear hand detail; high-mounted or distant cameras miss fingers. Use the Hands Over Head (Pose SOS) gesture instead.
6. **`record_only_dangerous: true`** — only critical events are recorded. Set it to `false` temporarily during lab testing so test events are visible.

---

## 11. Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for branch naming, commit message format, and the English-only rule for code, comments, docs, and Git history.

---

## 12. License

Released under the [MIT License](LICENSE).
