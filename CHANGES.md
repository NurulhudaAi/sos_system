# Production Security & Bug Audit Fixes (#1–#18) — 2026-11-26

| # | Severity | File(s) | Fix Summary |
|---|---|---|---|
| **1** | Critical | `main.py`, `utils.py` | Removed invalid `status_code=` kwarg on `save_annotated_snapshot` calls for Hand SOS & Pose SOS (preventing instant `TypeError` worker crash on every SOS gesture); hardened `save_annotated_snapshot` to accept optional `status_code` & `**_ignored_kwargs`. |
| **2** | Critical | `main.py` | Initialized `hs = 0` per person before conditional Hand SOS suppression (preventing `UnboundLocalError` / cross-person state leak in Pose SOS) and persisted `hand_states[tid] = hs` across frames so 3-step Hand SOS advances properly. |
| **3** | Critical | `requirements.txt`, `Dockerfile` | Added `python-multipart` (required by FastAPI `UploadFile` or container crashes on startup), `scipy`, `Pillow`, headless `vlc-bin` / Noto fonts, and `logs/heartbeat` directory. |
| **4** | Critical | `main.py`, `tracker.py` | Called `tracker.update([])` on zero-person frames, ran track-drop cleanup unconditionally every frame (so fallen subjects who leave frame transition to `lost_fall_alerts` → `Unknown`), and fixed off-by-one `lost` initialization on new tracks in `HungarianTracker`. |
| **5** | Critical | `model_server.py` | Added `decrypt_rtsp_url(rtsp_url_encrypted, rtsp_iv)` support in `GET /api/camera/{cam_id}/frame` so encrypted production cameras work with the Zone Editor. |
| **6** | Critical (Sec) | `main.py`, `database.py`, `utils.py`, `help_request_dispatcher.py`, `detectors/object_guardian.py` | Stopped storing/logging plaintext RTSP `user:password@` credentials in `source_id`, `Incidents`, `object_events`, `source_events`, snapshot `.json` metadata, `alerts.log`, CLI output, and webhooks. |
| **7** | Critical (Sec) | `security.py`, `model_server.py`, `config/env_manager.py` | Enforced fail-closed `AI_SERVICE_KEY` in `APP_ENV=production`; blocked cloud metadata (`169.254.169.254`, `metadata.google.internal`), loopback, and untrusted `?source=` SSRF overrides in `/api/camera/{id}/frame`. |
| **8** | High (Sec) | `detectors/hand_sos_detector.py` | Removed `ssl.CERT_NONE` / `check_hostname = False`, anchored model path to `ROOT`, and made model download atomic via temp file + size check. |
| **9** | High (Sec) | `model_server.py`, `security.py`, `database.py` | Added `MAX_UPLOAD_BYTES` (10 MB default, HTTP 413) upload cap on `/detect` & `/detect_all`, sanitized `/api/incidents/latest` HTTP 500 errors, added 48-bit random suffix to snapshot filenames, and added HMAC `?sig=` snapshot verification (`PROTECT_SNAPSHOTS=true`). |
| **10** | High (Sec) | `vlc_stream.py` | Bound VLC HTTP MJPEG stream to `127.0.0.1` instead of `0.0.0.0`, added `--` / leading-`-` option injection guard, and redirected VLC `stderr` to a log file instead of an unread OS pipe (preventing 64 KB buffer deadlock). |
| **11** | High | `database.py` | Restricted `resolve_incident(resolved_by="auto_recovery")` and `mark_incident_unknown()` to `state in ["Open", "InReview"]` so AI never overwrites operator `InProgress` / `Resolved` / `Closed` states. |
| **12** | High | `config/env_manager.py`, `database.py`, `.env.example` | Validated `RTSP_SECRET` is a 64-char hex key (32 bytes for AES-256-GCM) at startup and documented generation command clearly. |
| **13** | High | `main.py`, `pipeline.py` | Fixed per-detector exclusion zone filtering so an exclusion zone targeting `["fall"]` no longer blocks `hand_sos` or `pose_sos`. |
| **14** | High | `database.py`, `main.py` | Eliminated 4x Base64 snapshot duplication per MongoDB Incident (~75% smaller docs), auto-detected MongoDB TLS from URI/`MONGODB_TLS` instead of hardcoding `tls=True`, and moved `_create_indexes()` from module import to lazy first-write execution. |
| **15** | Medium | `utils.py` | Fixed `Visualizer.banner()` passing raw `dict` objects instead of color tuple and label string to OpenCV. |
| **16** | Medium | `main.py` | Cleaned up `s_states`, `track_prev_center`, `_fall_last_event_ts`, and `hand_state1_time` when tracks expire, eliminating unbounded dict memory growth on 24/7 streams. |
| **17** | Medium | `utils.py`, `pipeline.py`, `main.py` | Added `cleanup_old_snapshots()` (`SNAPSHOT_RETENTION_DAYS`, default 14d) run at startup & hourly, plus 10 MB log rotation on `logs/alerts.log`. |
| **18** | Medium | `main.py`, `help_request_dispatcher.py` | Removed unused full-frame `rgb` conversion and redundant 1080p full-frame CLAHE (eliminating double-CLAHE noise on wrist crops), and switched HTTP calls to persistent `requests.Session()` keep-alive pools. |
| **Tests** | QA | `tests/test_audit_fixes_1_to_18.py` | Added 18 unit tests (34 total across `tests/`) verifying all fixes above. |

---

# Production hardening — 2026-11-26

| Area | File(s) | Change |
|---|---|---|
| **Docker networking (blocker)** | `model_server.py`, `docker-compose.yml` | Server was bound to `127.0.0.1` → pipeline container could never reach it while the healthcheck still passed. Now binds `MODEL_SERVER_HOST` (default `0.0.0.0`) / `MODEL_SERVER_PORT`. |
| **Worker supervisor** | `supervisor.py` (new), `main.py` | Dead camera workers are restarted with exponential backoff (5 s → 300 s, reset after 10 min healthy). Hung workers (heartbeat stale > 180 s) are killed and restarted. Finite video files run once. SIGTERM → graceful shutdown. |
| **Heartbeat / monitoring** | `main.py`, `database.py`, `docker-compose.yml` | `logs/heartbeat/<cam>.json` every 10 s; `cctv_cameras.ai_status` / `ai_heartbeat_at` / `ai_info` every 60 s or on change (`online`/`degraded`/`offline`) — does NOT touch the backend-owned `status` field. Pipeline container now has a healthcheck. Model-server failures are logged loudly ("DETECTION IS OFFLINE") instead of silently returning no people. |
| **API security** | `security.py` (new), `model_server.py`, `main.py` | When `AI_SERVICE_KEY` is set, `/detect`, `/detect_all`, `/snapshots/hand`, `/api/*` require `X-API-Key`. Pipeline sends it automatically. CORS via `CORS_ORIGINS` (credentials only with explicit origins). `/api/camera/{id}/frame` blocks local files / non-stream schemes in production and no longer echoes RTSP URLs (credentials) in errors. Snapshot paths are `resolve()`d. |
| **Non-blocking webhooks** | `help_request_dispatcher.py` | Sent on a background thread pool (was up to ~17 s blocking the camera loop). Backoff 1 s/2 s; payload adds `image_url`; queue flushed on worker exit; webhook URL masked in DB log. |
| **Zone hot-reload** | `pipeline.py`, `main.py` | `ZoneManager.refresh_from_db()` polled every 10 s — zone edits now reach camera workers in other processes/containers. |
| **Tests** | `tests/test_production_hardening.py` | 16 unit tests: `python3 -m unittest discover -s tests -v` |

> ⚠️ Breaking: any frontend / zone editor calling the model server must send `X-API-Key: <AI_SERVICE_KEY>`. `/snapshot/{filename}` and `/health` stay public (used in `<img>` tags / healthchecks).

---

# Fixes applied — copy these files back into your repo

| File → repo path | What changed |
|---|---|
| `main.py` → `main.py` | 1) Import `database` module. 2) `HelpRequestDispatcher(..., db=db_module)` — was missing `db=`, so `help_requests` collection was never written. 3) `ZoneManager(str(ROOT/"config/zones.yaml"), "default")` — was a bare relative path that silently disabled zone filtering when run from any other cwd. 4) Added `fall_d.cleanup_track(tid)` inside the existing track-drop cleanup loop — was missing entirely, so a reused track_id could inherit stale fall state (suppress a real fall or fake one). |
| `pipeline.py` → `pipeline.py` | Fixed `self.db.insert_sos_event(...)` → `self.db.insert_incident(...)` (the old method name doesn't exist in `database.py` and would have raised if `db=` were ever wired in). Also documented **why** `AlertDispatcher` should keep `db=None` in `main.py` — it already calls `insert_incident()` itself after `dispatch()`, so wiring `db=` here too would double-write every event. |
| `detectors/object_guardian.py` → `detectors/object_guardian.py` | Replaced the coordinate-based tracking key (`f"{class}_{int(x)}_{int(y)}"`, which reset on every pixel of jitter) with IoU matching against existing tracked objects — same technique as `SimpleTracker`. This is why `left_behind_seconds`/`theft_seconds` almost never fired before. Also added `track_id` to the alert dict (previously always null in `object_events`). |
| `config/zones.yaml` | No change needed — just confirm it's referenced via the corrected `main.py` path. |

## Resolved
- **PoseSOSDetector (`HandsOverHeadDetector`)**: Integrated into `main.py`, `pipeline.py`, and `utils.py`. Automatically triggers high-severity SOS incidents when a person holds both hands over head while standing for $\ge 5$ seconds.
- **MongoDB Snapshot Linking**: Added automatic resolution of `snapshot_url` & `snapshotUrl` in `insert_incident` (`database.py`) and verified against live MongoDB Atlas cluster.
- **Dynamic Camera Boundaries & Per-Detector Filtering**:
  - `ZoneManager` in `pipeline.py` supports freehand/polygon zones with OpenCV `cv2.pointPolygonTest` using normalized $[0.0, 1.0]$ coordinates.
  - Per-detector filtering (`detectors: ["fall", "hand_sos", "pose_sos", "object_guardian"]`) ensures each detector only monitors designated zones.
  - In-memory `ZONE_MANAGERS` registry enables hot-reloading zone definitions with 0s downtime without restarting inference.
  - `database.py`: Added `update_camera_zones(cam_id, zones)` and `get_camera_zones(cam_id)` persisting to `cctv_cameras.zones` in MongoDB Atlas.
  - `model_server.py`: Added `GET /api/camera/{cam_id}/frame` (snapshot capture for frontend drawing), `POST /api/camera/{cam_id}/zones` (zone persistence & hot-reload), and `GET /api/camera/{cam_id}/zones`.
  - Built interactive visual zone editor tool: `scripts/zone_editor.html`.

## Still open (not code, needs you to act)
- **Rotate the MongoDB Atlas password and purge `.env` from git history** with `git filter-repo` or BFG — this is the highest-priority item overall and isn't a code fix.
- **`record_only_dangerous: false`** in `thresholds.yaml` — currently overrides the code default (`True`), so even LOG-level falls get recorded/dispatched. Fine for testing, but worth revisiting before production to cut noise.
