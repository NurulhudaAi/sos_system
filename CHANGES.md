# Repository Cleanup & Git History Scrub — 2026-12-06

| Area | File(s) | Change |
|---|---|---|
| Security | Git history, `archive/eval/stress_test_day6.py`, `eval/accuracy_audit_20261126/accuracy_report.json` | Purged historical RTSP camera credentials and campus IPs across all commits and blobs with `git-filter-repo`, and removed local `/Users/...` home paths from archived/audit files. |
| Repo | `.gitignore`, `logs/.gitkeep`, `alerts/.gitkeep`, `README.md` | Merged all branches onto `main`, tracked `.gitkeep` placeholders for `logs/` and `alerts/`, and cleaned untracked runtime/test artifacts. 151 unit tests passing. |

---

# Hand SOS: Phone Held at Chest — 2026-12-05

| Severity | File(s) | Change |
|---|---|---|
| **Medium** | `detectors/hand_sos_detector.py`, `config/thresholds.yaml` | A person looking at a phone held at chest height passed the elevation gate (wrist above the elbow, inside the chest band) and their grip ran through the 3 steps, raising Hand SOS (eval_videos rtsp5 ~140 s). A hand is now only checked when its forearm points up: `(elbow_y - wrist_y) / forearm_length >= hand_sos.forearm_min_rise_ratio` (0.3). The gate is skipped when the elbow is not seen or the forearm is shorter than `forearm_min_len_px`. |
| Tests | `tests/test_hand_sos_phone_gate.py` | Phone at chest rejected; raised hand, unseen elbow and gate-off still accepted. 151 tests total. |

Threshold sweep (0 / 0.3 / 0.5 / 0.7): 0.3 and 0.5 remove the rtsp5 false alarm with no other change on eval_videos or the CCTV benchmark (Hand SOS 7 TP / 3 FP / 1 FN unchanged); 0.7 delays a real Signal for Help in D1-Carpark out of its window, so 0.3 keeps the most margin. New baseline: hand_sos 1 TP / 1 FN / 0 FP.

---

# FallGuard Training Data Tooling — 2026-12-01

| Area | File(s) | Change |
|---|---|---|
| Data | `scripts/fallguard_data.py` | `export` samples frames from training footage and pre-labels every person (COCO Keypoints for CVAT / Label Studio). Pre-labels merge the normal pose pass, FallGuard's posture and pose passes on the frame rotated 90/270 degrees; people found only on a rotated frame are flagged `check_first` and default to `laying`. `build` converts the corrected labels into a YOLO-pose dataset split by video. Both refuse evaluation-set videos (`eval/labels/**` and the CCTV benchmark). |
| Docs | `docs/annotation_guide.md` | What footage to collect, how to correct labels, build, train and verify with the regression suite. |
| Repo | `.gitignore` | `dataset/` is ignored (frames of people). |
| Tests | `tests/test_fallguard_data.py` | 8 tests: rotation mapping against `cv2.rotate`, merging, COCO to YOLO-pose, split by video, leakage guard. |

Why: the person lying head-first towards the camera in rtsp9 (~54-64 s) is not detected by the pose model or FallGuard at any resolution (640-1280, conf 0.10), so `prepare_and_train_fallguard.py prepare`, which auto-labels with the pose model, can never add them to the training set. On rtsp9 the rotated passes pre-label that person correctly at 56, 58 and 60 s; the other 12 rotation-only boxes were wrong (window, plant, groups), so rotation is used for pre-labelling, not live detection.

Note: `DEFAULT_FALL_WINDOWS` in `prepare_and_train_fallguard.py` lists three CCTV benchmark videos as training data. If the current FallGuard weights were trained on them, the old benchmark measured on training data.

---

# Evaluation & Regression Suite — 2026-11-30

| Area | File(s) | Change |
|---|---|---|
| Eval | `eval/eval_scoring.py`, `eval/eval_folder.py` | Score alerts against timestamped labels (time window + optional person `region`, `ignore` spans, `duplicate_of` clips) and compare with a saved baseline; the runner exits 1 on any lost true positive, new false alarm, or extra duplicate. |
| Data | `eval/labels/eval_videos/*.json`, `eval/baselines/eval_videos.json` | DRAFT labels for the 19 eval_videos (6 unique positive recordings, 6 clips cut from them, 7 negatives; ~21 min unique) and the first baseline. |
| Eval | `eval/benchmark_accuracy.py` | Alerts carry the person's normalized centre so labels can tell people apart. |
| Process | `eval/README.md`, `.github/pull_request_template.md` | How to run the suite, label format and rules, and how to accept a change; PRs that touch detection paste the suite summary. |
| Tests | `tests/test_eval_scoring.py` | 11 tests for the matching and regression rules. |

Baseline (draft labels): fall 1 TP / 1 FN / 1 FP, hand_sos 1 / 1 / 1, pose_sos 3 / 0 / 1 — 2.9 false alarms per hour per detector.

---

# Fall: Person Behind a Counter — 2026-11-30

| Severity | File(s) | Change |
|---|---|---|
| **High** | `detectors/fall_detector.py` | A person who bent down behind a counter and stood up again was confirmed as fallen ~4 s later: with hips, knees and ankles hidden, no upright check could pass, so the person never "recovered". Upright is now also recognised when the head is clearly above the shoulders (direction closer to vertical than horizontal) while the whole lower body is hidden; this also blocks the foreshortened-collapse path for that pose. |
| Eval | `eval/eval_folder.py`, `eval/benchmark_accuracy.py` | New `eval_folder.py` runs the production pipeline on `positive/` and `negative/` video folders and reports every alert with its snapshot. The benchmark records hand geometry for each Hand SOS alert (`features`) for false-positive analysis. |
| Tests | `tests/test_fall_occluded_upright.py` | Reproduces the counter case; fails before the fix. 128 tests total. |

Results on `eval_videos/videos` (12 positive, 7 negative, ~25 min; `eval/folder_eval_occlusion_fix`): the two false falls on the person behind the counter (positive7, rtsp9) and one in negative5 are gone; no other alert changed. The CCTV benchmark is unchanged (Fall 4/4, Pose SOS 4/4, Hand SOS 5 TP / 3 FP).

Hand SOS counts only the 3-step Signal for Help; raised open hands (positive3, rtsp3) are correct non-alerts.

Still open from the same review: a person lying far back in the frame is missed (positive7 / rtsp9 ~55 s, rtsp5 ~165 s); a real Signal for Help in positive6 is missed; Pose SOS fired on a seated person (rtsp6 153 s); people deliberately lying on the floor (negative5) raise a fall alert.

---

# Minor Fixes — 2026-11-30

Last batch of the production readiness review (same PR #16).

| Area | File(s) | Change |
|---|---|---|
| Security | `database.py`, `.env.example` | MongoDB TLS certificates are always verified (certifi CA bundle). `MONGODB_TLS_INSECURE=1` is a dev-only opt-in, ignored in production. Verified against Atlas with verification on. |
| Data | `database.py`, `scripts/migrate_incident_ttl.py` | Retention TTL on `resolvedAt` / `closedAt` (`INCIDENT_RETENTION_DAYS`) instead of `createdAt`, so unfinished incidents are never deleted. `insert_incident` upserts on `event_uuid` (the live index is not unique; outbox retries could duplicate). |
| Security | `model_server.py`, `config/env_manager.py` | Without `AI_SERVICE_KEY` and an explicit `MODEL_SERVER_HOST`, the model server binds `127.0.0.1`. `.env` is loaded once per process; secrets print as `*** (set, N chars)`. |
| Reliability | `stream_reader.py`, `model_server.py` | RTSP uses FFmpeg's `timeout` option. `stimeout` was removed in FFmpeg 5 and silently ignored: an unreachable camera blocked 30 s; now 5 s (measured). |
| Reliability | `help_request_dispatcher.py`, `main.py` | Queued help requests are journaled to `logs/help_requests.<camera>.db` and replayed after a worker restart (up to `HELP_WEBHOOK_REPLAY_MAX_AGE_S`, 1 h). |
| Config | `tracker.py`, `detectors/hands_over_head_detector.py`, `config/thresholds.yaml` | `tracker_iou_thresh`, `tracker_center_dist_norm` and `triangle_*_ratio` now take effect (yaml set to the values the code already used). Removed keys nothing read. |
| Tests | `tests/test_minor_fixes.py` | +10 tests (127 total). Accuracy benchmark unchanged (`eval/accuracy_audit_minor_fixes`: Fall 9/9, Pose SOS 4/4, Hand SOS 7 TP / 3 FP / 1 FN, 4.68 false alarms/hour). |

> ⚠️ Action needed: the live `createdAt_1` TTL index keeps deleting all incidents after 30 days until it is dropped. Review with the backend team, then run `python3 scripts/migrate_incident_ttl.py --apply`.

---

# High & Medium Risk Fixes — 2026-11-30

Follow-up to the production blockers below (same PR #16).

| Severity | File(s) | Change |
|---|---|---|
| **High** | `pipeline.py`, `main.py` | Lost fall incidents are re-linked only to a track that appeared after the victim was last seen **and** is lying down. A helper kneeling over the victim used to inherit the incident. |
| **High** | `pipeline.py`, `main.py` | Auto-recovery needs an upright torso (≥ 60°) held for 2 s; sitting or crouching no longer resolves an incident as Recovered. |
| **High** | `pipeline.py`, `main.py`, `eval/benchmark_accuracy.py` | Auto-detected furniture needs 3 detections, expires after 5 min unseen (kept while a person covers it), follows frame time, and only bench / couch / bed mark someone as resting. A person lying in a chair or table box is on the floor. |
| **High** | `security.py`, `model_server.py`, `.env.example` | Snapshots are protected by default in production (`PROTECT_SNAPSHOTS` unset = on). Optional `SNAPSHOT_URL_TTL_SECONDS` (signed `exp`) and `SNAPSHOT_SIGNING_KEY`. Startup warning when production runs unprotected. |
| **Medium** | `main.py` | A one-frame "not fallen" flicker no longer opens a second incident while the track's first incident is still open. |
| **Medium** | `detectors/hands_over_head_detector.py`, `main.py` | Pose SOS cooldown starts only when an alert is actually sent (`mark_triggered()`); a dropped trigger no longer silences the gesture for 30 s. |
| **Medium** | `help_request_dispatcher.py`, `.env.example` | Webhook queue bounded (`HELP_WEBHOOK_MAX_PENDING`, 200; overflow logged as `DROPPED`), 4 sender threads, no retries on permanent 4xx, optional HMAC body signature (`HELP_WEBHOOK_SECRET` → `X-SOS-Timestamp` / `X-SOS-Signature`). |
| **Medium** | `requirements.txt`, `Dockerfile`, `docker-compose.yml`, `README.md` | Dependencies pinned to the versions verified in the production image (pip-audit: no known vulnerabilities). Containers run as UID 1000 (`APP_UID` / `APP_GID` build args), compilers removed after install, log rotation and `init`, port binds configurable (`MODEL_SERVER_BIND`, `PIPELINE_BIND`; pipeline defaults to loopback). Verified: image builds, runs as `app`, model server healthy with read-only `models/`. |
| **Medium** | `.github/workflows/ci.yml` | CI now runs the unit tests, `pip-audit`, and gitleaks on PR commits. |
| **Tests** | `tests/test_high_risk_fixes.py`, `tests/test_medium_risk_fixes.py` | +22 tests (117 total). Accuracy benchmark unchanged after each batch (`eval/accuracy_audit_high_risk_fixes`, `eval/accuracy_audit_medium_risk_fixes`). |

> ⚠️ Linux hosts: bind-mounted `logs/ alerts/ models/` must be writable by UID 1000 (`sudo chown -R 1000:1000 logs alerts models`) or build with `--build-arg APP_UID=$(id -u)`.

---

# Production Blockers: Missed Alerts & Database Outages — 2026-11-30

| Severity | File(s) | Change |
|---|---|---|
| **Critical** | `detectors/fall_detector.py`, `config/thresholds.yaml` | New `fall.unexplained_lying_seconds` (default `30`). A track first seen already lying down had no fall evidence (never seen standing, no velocity spike), so `is_fallen` / `is_critical` were forced off forever. A victim whose track ID switched mid-fall, or who was on the floor when a worker restarted, was never alerted. Lying on the floor (not on furniture) this long now counts as evidence; short detection gaps (`unexplained_lying_gap_seconds`, 2 s) do not reset the timer. Set to `0` for the old behaviour. |
| **Critical** | `tracker.py`, `main.py`, `eval/benchmark_accuracy.py` | `SpatialAlertDeduplicator` now knows track IDs. Before, any recent alert within 0.12 of the frame silenced the next one for 60 s and latched `fall_ev`, so a second person collapsing next to the first was never alerted. An earlier alert from a different track that is still visible now only suppresses near-identical positions (duplicate boxes); re-acquired tracks are still suppressed. |
| **High** | `db_outbox.py` (new), `database.py`, `main.py`, `.env.example` | Camera workers no longer call MongoDB synchronously. Incident inserts, resolves, unknown/notes updates and object events go to a per-camera SQLite outbox (`SOS_DB_PATH` → `logs/sos_events.<camera>.db`) and a background thread delivers them in FIFO order, retrying with backoff during outages and after restarts (bounded at 5,000 rows). Heartbeat, zone and signal-config reads are skipped while the database is down. Mongo timeouts are now 3 s (`MONGODB_*_TIMEOUT_MS`). Before, each write could block the frame loop for 10 s and a failed incident insert was lost. |
| **High** | `database.py`, `main.py` | `--from-db` saves the last good camera list to `logs/camera_cache.json` (stream URLs AES-GCM encrypted with `RTSP_SECRET`) and starts from it when MongoDB is unreachable at startup, instead of starting zero cameras. |
| **High** | `supervisor.py`, `main.py` | Worker and supervisor now share `worker_key()` for heartbeat file names. They differed for `--dir` sources (`cam_N` vs. location), so the supervisor killed healthy workers every 180 s. |
| **Tests** | `tests/test_fall_unexplained_lying.py`, `tests/test_production_blockers.py` | +27 tests (95 total). Accuracy benchmark (`eval/accuracy_audit_production_blockers`) is unchanged: Fall 9/9, Pose SOS 4/4, Hand SOS 7 TP / 3 FP / 1 FN, 4.68 false alarms/hour. |

> ⚠️ Still open: rotate the camera / NVR credentials that remain in the public git history, and reduce Hand SOS false positives (all 3 false alarms in the benchmark).

---

# Security, Reliability & Accuracy Fixes — 2026-11-30

Pull requests #11–#14.

| PR | Severity | File(s) | Change |
|---|---|---|---|
| **#11** | Critical (Sec) | `eval/live_full_rtsp.py`, `scripts/record_dorm_dataset.py`, `archive/eval/debug_rtsp_skeleton.py`, `.env.example` | Removed hardcoded camera RTSP usernames/passwords from scripts in this public repo. URLs now come from `RTSP_URL` / `DORM_RTSP_URL` in `.env`, and every print, log, and saved label goes through `security.mask_url()` (`rtsp://***@host/path`). |
| **#12** | High | `pipeline.py`, `model_server.py`, `main.py` | Zone configs are validated on save and on load (`compile_zone()` / `validate_zones()`): coordinates must be finite and within 0–1, polygons need ≥3 points and non-zero area, rectangles need `x1<x2`, `y1<y2`; caps of 50 zones / 200 points. `POST /api/camera/{code}/zones` returns **400** with reasons and saves nothing. Before, a single `null` coordinate crashed the worker at startup and stopped the camera; pixel coordinates or empty point lists silently disabled detection or became full-frame. `ZoneManager.reload_zones()` now skips bad zones with a warning instead of raising. |
| **#14** | High | `detectors/fall_detector.py`, `config/thresholds.yaml` | New `fall.furniture_grace_seconds` (default `1.0`). A floor fall in front of a sofa was never confirmed because the hips grazed the sofa bbox and reset the fall timers on every graze (`fall1.mp4`: ~18 resets). A track seen upright must now stay on furniture continuously for the grace period before timers reset. Fall recall **88.9% → 100%** with 0 false positives and false alarms/hour unchanged (4.68). Set to `0` for the old behaviour. |
| **#14** | Critical | `model_server.py` | Moved `numpy` / `cv2` / `pathlib` imports above `_read_bounded_image()`. Its `Optional[np.ndarray]` annotation is evaluated at definition time on Python 3.11 (the container image), so the model server raised `NameError` on startup. |
| **#14** | High | `Dockerfile` | Installs `libegl1` and `libgles2`. MediaPipe needs EGL/GLES at import time even on CPU; without them Hand SOS was silently disabled in the container (`libEGL.so.1: cannot open shared object file`). Verified in a rebuilt image: model server healthy, `HandSOSDetector ready`. |
| **#13** | Process | 38 files, `README.md`, `CONTRIBUTING.md`, `.github/` | Codebase is English-only: comments, docstrings, logs, docs, and eval labels translated; README rewritten for the current layout. Added `CONTRIBUTING.md` (branch naming, Conventional Commits, PR rules), a PR template, and a CI check (`scripts/check_english_only.py`) that fails on Thai text in files or commit messages. |
| **Tests** | QA | `tests/test_zone_validation.py`, `tests/test_fall_furniture_grace.py` | +15 zone-validation tests and +6 furniture-grace tests (68 total). The repeated-graze test fails on the pre-fix code. |

> ⚠️ Action needed: rotate the camera / NVR password — the old credentials removed in #11 are still in git history (see "Still open" at the bottom).

---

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
  - Built interactive visual zone editor tool: `archive/scripts/zone_editor.html`.

## Still open (not code, needs you to act)
- **Force-push the scrubbed Git history and rotate legacy camera / NVR passwords** — historical RTSP credentials have been purged from Git history via `git-filter-repo`; force-push `--all` and `--tags` to the remote and rotate any camera password that is still active on the NVR.
- **Migrate the live MongoDB TTL index** — review with the backend team, then run `python3 scripts/migrate_incident_ttl.py --apply` so unfinished incidents are not deleted after 30 days.
- **`record_only_dangerous: true`** in `thresholds.yaml` — only critical events are recorded. Set it to `false` temporarily during lab testing so test events are visible, then switch it back.
