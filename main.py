#!/usr/bin/env python3
"""
main_production.py — SOS + Object Guardian — Production v2 (Patched)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Fixes applied (audit round 3):
  [B1] Removed alert_logger.log_sos_event() from main — prevents double writes
  [B2] HandSOSDetector uses per-track hand_states[tid] instead of a global _state
  [B3] sources.yaml had 3 duplicate ids — changed to unique ids
  [W3] import uuid moved to top level
  [W5] Object Guardian alerts call insert_object_event() in the pipeline
  [W6] Removed unused _get_db import

Fixes applied (audit round 4 — "fall not detected sometimes on RTSP"):
  [F1] SimpleTracker: IOU-only matching (thresh=0.3) lost the track ID
       mid-fall because bbox shape changes fast (tall→wide) between
       consecutive frames, dropping IOU below threshold right when a
       fall happens. Added a 2nd-pass centroid-distance fallback match
       so the same physical person keeps their track_id through a fall,
       instead of silently resetting all of fall_d's accumulated state
       (_since/_ground_time/etc.) onto a brand-new tid.
  [F2] Pass posture_class/posture_conf from /detect_all (if the optional
       custom laying/standing model is configured server-side) through
       to fall_d.process(), so FallDetector can use it as a direct
       geometry-independent lying signal.
"""
import uuid  # [W3] top-level
import cv2, sys, time, yaml, torch, requests, os
from pathlib import Path
from collections import defaultdict, deque
from datetime import datetime, timezone
from math import ceil
import numpy as np, multiprocessing, logging
from typing import Optional, Dict, Any  # [QA] was missing → NameError on Python < 3.14

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
logger = logging.getLogger("main")

import ctypes, glob
def silence_stream_noise():
    """Silences noisy C-level FFmpeg decoders and MediaPipe warnings in the terminal."""
    os.environ["OPENCV_FFMPEG_LOGLEVEL"] = "-8"
    os.environ["OPENCV_LOG_LEVEL"] = "OFF"
    os.environ["GLOG_minloglevel"] = "2"
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
    try:
        cv_dir = os.path.dirname(cv2.__file__)
        dylibs = glob.glob(os.path.join(cv_dir, ".dylibs", "libavutil*.dylib"))
        if dylibs:
            avutil = ctypes.CDLL(dylibs[0])
            avutil.av_log_set_level(-8)  # AV_LOG_QUIET
    except Exception:
        pass

silence_stream_noise()

# ──── Initialize environment (MUST BE FIRST) ────────────────────────────────
from config.env_manager import init_env
if not init_env(require_edit=False):
    print("Environment initialization failed. Exiting.")
    sys.exit(1)
# ────────────────────────────────────────────────────────────────────────────

import re

def _safe_name(s: str) -> str:
    """Sanitize a directory name while preserving Unicode (keeps Thai)."""
    if not s:
        return "unknown"
    name = re.sub(r"[\\/\x00-\x1f]+", "_", str(s)).strip()
    name = name.replace(" ", "_")
    name = re.sub(r"_+", "_", name)
    return name

from detectors.fall_detector            import FallDetector
from detectors.hand_sos_detector        import HandSOSDetector
from detectors.hands_over_head_detector import HandsOverHeadDetector
from detectors.object_guardian          import ObjectGuardian
from pipeline                    import (CooldownEngine, ZoneManager, AlertDispatcher, FallSceneVerifier,
                                         can_relink_lost_fall, is_recovered_posture, RECOVERY_MIN_SECONDS)
from help_request_dispatcher     import HelpRequestDispatcher
from utils                       import (preprocess, Visualizer, add_sos_badge,
                                         create_bbox_snapshot_base64, save_annotated_snapshot,
                                         cleanup_old_snapshots)
from vlc_stream                  import VLCStreamManager
from stream_reader               import LatestFrameReader
import database as db_module
from db_outbox                   import DbOutbox, outbox_path_for

cfg         = yaml.safe_load((ROOT / "config/thresholds.yaml").read_text())
GEN         = cfg.get("general", {})
STREAM_CFG  = cfg.get("streaming", {})
SAMPLING_FPS= STREAM_CFG.get("fps", 10)
ROLL_WIN    = STREAM_CFG.get("rolling_window", 90)
CONF_WIN    = STREAM_CFG.get("confirmation_window", 30)
TRIG_DELTA  = STREAM_CFG.get("trigger_angle_delta", 30)
TRIG_FRAMES = STREAM_CFG.get("trigger_frames", 5)
LYING_ANG   = STREAM_CFG.get("lying_angle_thresh", 45)
W, H        = 1920, 1080
SKIP        = GEN.get("frame_skip", 2)
DET_URL     = os.getenv("DETECTOR_URL", GEN.get("detector_url", "http://127.0.0.1:8000"))
DEVICE      = ("mps" if torch.backends.mps.is_available() else
               "cuda" if torch.cuda.is_available() else "cpu")
print(f"[main] Device: {DEVICE}")

# [F1] Tracker tuning — see SimpleTracker docstring below.
TRACKER_IOU_THRESH        = float(GEN.get("tracker_iou_thresh", 0.25))
TRACKER_CENTER_DIST_NORM  = float(GEN.get("tracker_center_dist_norm", 0.12))  # fraction of frame diagonal
TRACKER_MAX_LOST          = int(GEN.get("tracker_max_lost", max(15, int(SAMPLING_FPS * 1.5))))


class _W:
    def __init__(self,v): self.val=v
    def cpu(self): return self
    def numpy(self): return np.array(self.val)
    def __float__(self):
        try: return float(self.val)
        except Exception: return float(np.array(self.val))
    def __int__(self): return int(self.__float__())
    def __repr__(self): return f"_W({self.val!r})"

class BoxesWrapper:
    def __init__(self,xyxy,confs,ids):
        self.xyxy=[_W(x) for x in xyxy]; self.conf=[_W(c) for c in confs]
        self.id=[_W(i) for i in ids] if ids else None

class KeypointsWrapper:
    def __init__(self,data): self.data=[_W(d) for d in data] if data else None

from tracker import HungarianTracker, SimpleTracker, SpatialAlertDeduplicator, nms_containment


from security import auth_headers, mask_url
from supervisor import WorkerSupervisor, source_cam_id, worker_key, write_heartbeat
HEARTBEAT_DIR = ROOT / "logs" / "heartbeat"

# [PROD] Detector health + Keep-Alive HTTP session
_API_HEALTH = {"consecutive_fail": 0, "total_fail": 0, "last_error": "", "last_ok_ts": 0.0, "last_warn_ts": 0.0}
_HTTP_SESSION = requests.Session()

def _api(endpoint, frame, timeout=5):
    _,buf=cv2.imencode(".jpg",frame,[cv2.IMWRITE_JPEG_QUALITY,80])
    err = ""
    try:
        r=_HTTP_SESSION.post(DET_URL+endpoint,files={"image":("f.jpg",buf.tobytes(),"image/jpeg")},
                             headers=auth_headers(), timeout=timeout)
        if r.status_code==200:
            _API_HEALTH["consecutive_fail"] = 0
            _API_HEALTH["last_ok_ts"] = time.time()
            return r.json()
        err = f"HTTP {r.status_code}" + (" (check AI_SERVICE_KEY)" if r.status_code == 401 else "")
    except Exception as e:
        err = f"{type(e).__name__}: {e}"[:200]
    _API_HEALTH["consecutive_fail"] += 1
    _API_HEALTH["total_fail"] += 1
    _API_HEALTH["last_error"] = err
    now = time.time()
    if _API_HEALTH["consecutive_fail"] >= 3 and now - _API_HEALTH["last_warn_ts"] > 30:
        _API_HEALTH["last_warn_ts"] = now
        print(f"[main] [ERROR] Model server {DET_URL}{endpoint} failing "
              f"({_API_HEALTH['consecutive_fail']} consecutive): {err} — DETECTION IS OFFLINE")
    return {}

def _detector_ok() -> bool:
    return _API_HEALTH["consecutive_fail"] < 3

def _are_both_arms_over_head(kps, conf_thresh=0.25):
    """Checks if both arms are genuinely raised overhead in a wide V-shape (Pose SOS).
    Requires wrists to be spread apart, preventing Hand SOS or holding objects from being suppressed.
    """
    if len(kps) < 11:
        return False
    l_wr, r_wr = kps[9], kps[10]
    nose = kps[0]
    l_sh, r_sh = kps[5], kps[6]
    if float(l_wr[2]) < conf_thresh or float(r_wr[2]) < conf_thresh:
        return False
    if float(l_sh[2]) < conf_thresh or float(r_sh[2]) < conf_thresh:
        return False

    shoulder_y = min(float(l_sh[1]), float(r_sh[1]))
    shoulder_w = abs(float(l_sh[0]) - float(r_sh[0]))
    wrist_sep = abs(float(l_wr[0]) - float(r_wr[0]))

    # Must have genuine V-shape separation (arms spread apart)
    min_sep = max(18.0, 0.55 * shoulder_w)
    if wrist_sep < min_sep:
        return False

    head_ref = float(nose[1]) if float(nose[2]) >= conf_thresh else (shoulder_y - 15.0)

    # Both wrists must be near/above head AND clearly above shoulders
    return (
        float(l_wr[1]) <= head_ref + 5.0
        and float(r_wr[1]) <= head_ref + 5.0
        and float(l_wr[1]) <= shoulder_y - 12.0
        and float(r_wr[1]) <= shoulder_y - 12.0
    )



def main(src:str, port:int=8081, location:str="", cam_id:str="", use_vlc:bool=False, loop:bool=False, signal_config:Optional[Dict[str, Any]]=None):
    if isinstance(src, str):
        src = src.strip().strip("'\"").lstrip("=").strip().strip("'\"")
    hand_cfg = cfg.get("hand_sos", {})
    source_p = Path(src)
    is_file = source_p.is_file()
    # [SECURITY] Never store raw RTSP URLs (which contain camera credentials) in source_id / DB / logs
    source_id = str(source_p.resolve()) if is_file else (cam_id or mask_url(str(src)))

    vlc_mgr=None
    if is_file and not use_vlc:
        url = str(source_p.resolve())
        print(f"[main] Reading video file directly: {url}")
    elif src.startswith("http") or src.startswith("rtsp"):
        url=src
    else:
        vlc_mgr=VLCStreamManager(src=src,width=W,height=H,fps=SAMPLING_FPS,port=port)
        try:
            url=vlc_mgr.start()
        except RuntimeError as e:
            print(f"\n[ERROR] [VLC] {e}")
            import traceback
            traceback.print_exc()
            return

        print(f"[VLC] Waiting for stream at {url} ...")
        for attempt in range(10):
            if vlc_mgr.health_check():
                print(f"[VLC] Stream confirmed ready (attempt {attempt+1})")
                break
            time.sleep(1)
        else:
            print(f"[WARN] [VLC] Stream not responding after 10s — continuing anyway")

    # [QA-P0-1] Live sources (RTSP / HTTP / VLC) use a background reader
    # that keeps only the newest frame → no buffer build-up / lag / smear.
    # Video files are read sequentially (every frame matters for eval).
    is_live = not (is_file and not vlc_mgr)
    cap = None; reader = None; file_fps = 25.0; file_frame_idx = 0
    if is_live:
        reader = LatestFrameReader(url, name=source_id[-30:])
        if not reader.start():
            print(f"[cap] Cannot open: {mask_url(url)}")
            if vlc_mgr: vlc_mgr.stop()
            if db_module and cam_id:
                db_module.update_camera_ai_heartbeat(cam_id, "offline", {"reason": "cannot_open_stream"})
            return
    else:
        cap = cv2.VideoCapture(url)
        if not cap.isOpened():
            print(f"[cap] Cannot open: {mask_url(url)}")
            return
        file_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        if file_fps <= 1 or file_fps > 240: file_fps = 25.0

    print(f"[{source_id[-30:]}] Connected | location={location or '?'} | cam_id={cam_id or 'default'}")

    tracker = HungarianTracker(frame_w=W, frame_h=H, max_lost=TRACKER_MAX_LOST,
                               iou_thresh=TRACKER_IOU_THRESH, max_dist_norm=TRACKER_CENTER_DIST_NORM)
    fall_d  =FallDetector(cfg.get("fall",{}))
    hand_d  =HandSOSDetector(cfg.get("hand_sos",{}))
    head_d  =HandsOverHeadDetector(cfg.get("hands_over_head",{}))
    obj_grd =ObjectGuardian({**cfg.get("object_guardian",{}), "alert_dir":"alerts"})
    active_cam_id = cam_id or location or "default"
    # [PROD] All DB writes go through a local durable outbox so a MongoDB outage
    # never blocks the frame loop and no incident record is lost.
    outbox = DbOutbox(outbox_path_for(active_cam_id), db_module).start()
    zones   =ZoneManager(path=str(ROOT / "config/zones.yaml"), cam_id=active_cam_id, db=db_module)
    viz     =Visualizer()
    spatial_dedup = SpatialAlertDeduplicator(radius_norm=0.12, default_cooldown_sec=30.0)

    # ── Signal Config: Incidents Enabled/Disabled from DB (cctv_cameras) ─────
    if signal_config is None and db_module:
        current_signal_cfg = db_module.get_camera_signal_config(active_cam_id)
    elif isinstance(signal_config, dict):
        current_signal_cfg = dict(signal_config)
    else:
        current_signal_cfg = {}

    fall_active = bool(current_signal_cfg.get("fall", True))
    hand_active = bool(current_signal_cfg.get("hand_sos", True))
    pose_active = bool(current_signal_cfg.get("pose_sos", current_signal_cfg.get("hand_sos", True)))
    obj_active  = bool(current_signal_cfg.get("object", True))
    last_cfg_refresh_ts = time.time()

    print(f"[{source_id[-30:]}] [CONFIG] Incident Config from DB: "
          f"Fall={'[ON]' if fall_active else '[OFF]'} | "
          f"Hand SOS={'[ON]' if hand_active else '[OFF]'} | "
          f"Pose SOS={'[ON]' if pose_active else '[OFF]'} | "
          f"Object={'[ON]' if obj_active else '[OFF]'}")

    alert_cd     = GEN.get("alert_cooldown_seconds", cfg.get("fall",{}).get("cooldown_seconds",120))
    snapshot_dir = str(ROOT / "logs" / "snapshots")
    save_local_snapshots = bool(cfg.get("save_local_snapshots", True))
    if os.getenv("SAVE_LOCAL_SNAPSHOTS"):
        save_local_snapshots = os.getenv("SAVE_LOCAL_SNAPSHOTS").lower() in ("true", "1", "yes")

    webhook_url = os.getenv("HELP_WEBHOOK_URL")
    if not webhook_url:
        print("[WARN] HELP_WEBHOOK_URL is not set — help requests are disabled")

    # [FIX] db= was missing → help_requests collection stayed empty forever
    help_disp = HelpRequestDispatcher(
        webhook_url=webhook_url or "", db=db_module,
        journal_path=str(outbox_path_for(active_cam_id, base=str(ROOT / "logs" / "help_requests.db"))),
    )

    disp=AlertDispatcher(
        cooldowns={"fall":cfg.get("fall",{}).get("cooldown_seconds",alert_cd),
                   "hand_sos":cfg.get("hand_sos",{}).get("cooldown_seconds",alert_cd),
                   "pose_sos":cfg.get("hands_over_head",{}).get("cooldown_seconds",alert_cd)}, 
        default_cooldown=alert_cd,
        enforce_one_per_file=GEN.get("one_alert_per_file",False),
        snapshot_dir=snapshot_dir,
        help_dispatcher=help_disp)

    # [B2] per-track state — hand_d._state global is no longer used
    hand_states: dict[int, int] = {}
    hand_side_states: dict[int, dict[str, int]] = {}
    hand_side_miss: dict[int, dict[str, int]] = {}
    hand_side_step_time: dict[int, dict[str, float]] = {}
    hand_side_consec3: dict[int, dict[str, int]] = {}
    track_pos_hist: dict[int, deque] = {}
    hand_miss:   dict[int, int] = {}
    hand_first_seen: dict[int, float] = {}
    hand_temporal_window = max(1, int(hand_cfg.get("temporal_window", 10)))
    hand_temporal_threshold = min(1.0, max(0.0, float(hand_cfg.get("temporal_threshold", 0.20))))
    hand_temporal_hits_required = max(1, ceil(hand_temporal_window * hand_temporal_threshold))
    hand_min_bbox_area_norm = max(0.0, float(hand_cfg.get("min_hand_bbox_area_norm", 0.0)))
    hand_min_track_age_seconds = max(0.0, float(hand_cfg.get("min_track_age_seconds", 0.8)))
    hand_cooldown_seconds = max(0.0, float(hand_cfg.get("cooldown_seconds", alert_cd)))
    hand_recent_sos = defaultdict(lambda: deque(maxlen=hand_temporal_window))
    # [FIX-FP] count consecutive state=3 frames per track
    hand_consec3: dict[int, int] = {}
    MIN_CONSEC3 = max(1, int(hand_cfg.get("min_consec_sos_frames", 1)))
    hand_state1_time: dict[int, float] = {}
    GRACE_FRAMES = 8

    hand_ev={}; hand_bc={}; hand_bf={}; hand_bt={}
    _hand_last_event_ts: dict[int, float] = {}  # per-tid: cooldown timestamp
    _pose_last_event_ts: dict[int, float] = {}  # per-tid: cooldown timestamp
    hand_step_time: dict[int, float] = {}       # per-tid: step transition timestamp
    pose_cooldown_seconds = max(0.0, float(cfg.get("hands_over_head", {}).get("cooldown_seconds", 30)))
    fall_ev={}; fall_bc={}; fall_bf={}; fall_bt={}
    _fall_last_event_ts = {}  # per-tid: timestamp of last confirmed fall alert
    FALL_HYSTERESIS_FACTOR = cfg.get("fall", {}).get("fall_hysteresis_factor", 2.0)
    FALL_CONFIRM_S = cfg.get("fall", {}).get("confirm_seconds", 4.0)
    FALL_COOLDOWN_S = float(cfg.get("fall", {}).get("cooldown_seconds", 60))
    FALL_DISPATCH_DELAY = float(cfg.get("fall", {}).get("dispatch_delay_seconds", 10.0))
    UNKNOWN_GRACE_S = float(cfg.get("fall", {}).get("unknown_grace_seconds", 12.0))
    fall_first_down_ts = {}
    active_fall_alerts = {}
    lost_fall_alerts: list[dict] = []
    fall_stand_count = {}
    fall_recover_since: dict[int, float] = {}  # tid -> frame time upright recovery began
    track_first_seen: dict[int, float] = {}    # tid -> frame time the track first appeared
    FALL_DEBUG_CSV = os.getenv("FALL_DEBUG_CSV", "").lower() in ("1", "true", "yes")
    last_stats_ts = time.time(); frames_done = 0
    last_retention_ts = time.time()
    try:
        cleanup_old_snapshots()
    except Exception:
        pass
    s_states=defaultdict(lambda:{"angle_hist":deque(maxlen=TRIG_FRAMES),
                                  "motion_hist":deque(maxlen=TRIG_FRAMES),
                                  "triggered":False,"trigger_time":None,"frames_in_trigger":0})
    track_prev_center: dict[int, tuple[float, float, float]] = {}
    retry_count = 0
    max_retries = 10
    n=0
    # [PROD] liveness heartbeat (file for docker healthcheck + DB for dashboards)
    hb_file = HEARTBEAT_DIR / f"{_safe_name(active_cam_id)}.json"
    last_hb_file_ts = 0.0; last_hb_db_ts = 0.0; last_hb_status = None
    try:
        while True:
            if is_live:
                ret, raw, frame_ts = reader.read(timeout=5.0)
                if not ret:
                    retry_count += 1
                    print(f" [{source_id[-30:]}] No frame for 5s (stall {retry_count}/{max_retries}) — reader is reconnecting")
                    if retry_count >= 2 and db_module:
                        for _af in list(active_fall_alerts.values()) + lost_fall_alerts:
                            if not _af.get("recovered") and not _af.get("unknown_marked") and _af.get("uuid"):
                                _af["unknown_marked"] = True
                                try:
                                    outbox.submit("mark_incident_unknown",
                                        event_uuid=_af["uuid"],
                                        reason="UNKNOWN_SIGNAL_LOST",
                                        notes=f"Camera stream interrupted or signal degraded during active fall incident (stall={retry_count*5}s)",
                                    )
                                    print(f"  [UNKNOWN] Incident {_af['uuid'][:8]} marked Unknown (UNKNOWN_SIGNAL_LOST)")
                                except Exception as _e:
                                    print(f"[DB] mark_incident_unknown error: {_e}")
                    if vlc_mgr and not vlc_mgr.is_alive():
                        print(" [VLC] Process died — restarting ...")
                        try:
                            url = vlc_mgr.restart()
                            reader.reopen(url)
                        except Exception as restart_err:
                            print(f"[ERROR] [VLC] Restart failed: {restart_err}")
                    if retry_count > max_retries:
                        print(f" [{source_id[-30:]}] Max retries ({max_retries}) reached — exiting (supervisor will restart)")
                        if db_module and cam_id:
                            db_module.update_camera_ai_heartbeat(cam_id, "offline", {"reason": "stream_stalled", "stall_s": retry_count * 5})
                        break
                    continue
                retry_count = 0
                n += 1  # reader already drops stale frames → no SKIP for live
            else:
                ret, raw = cap.read()
                if not ret:
                    if loop:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        continue
                    print(f"[{source_id[-30:]}] Video file reached end of stream — completed.")
                    break
                file_frame_idx += 1
                n += 1
                if n % max(1, SKIP) != 0: continue
                # [QA-P0-4] video time, monotonic across loops
                frame_ts = file_frame_idx / file_fps

            frame=preprocess(raw,W,H)
            h,w=frame.shape[:2]
            clean_frame=frame.copy()
            # [QA-P0-3] zones are drawn AFTER detection (was drawn onto the
            # frame sent to YOLO/MediaPipe, corrupting keypoints/hands)

            frames_done += 1
            if is_live and time.time() - last_stats_ts >= 30.0:
                el = time.time() - last_stats_ts
                print(f"[{source_id[-30:]}] proc {frames_done/el:.1f} fps | "
                      f"dropped {reader.dropped} | reconnects {reader.reconnects} | "
                      f"latency {time.time()-frame_ts:.2f}s")
                last_stats_ts = time.time(); frames_done = 0

            # [PROD] Heartbeat: file every 10s, DB every 60s or on status change
            _hb_now = time.time()
            if _hb_now - last_hb_file_ts >= 10.0:
                last_hb_file_ts = _hb_now
                hb_status = "online" if _detector_ok() else "degraded"
                hb_info = {
                    "source": source_id[-60:] if is_file else (cam_id or location),
                    "detector_ok": _detector_ok(),
                    "detector_error": _API_HEALTH["last_error"] if not _detector_ok() else "",
                    "reconnects": getattr(reader, "reconnects", 0) if reader else 0,
                    "latency_s": round(_hb_now - frame_ts, 2) if is_live else None,
                    "pid": os.getpid(),
                }
                write_heartbeat(hb_file, {"ts": _hb_now, "status": hb_status, **hb_info})
                if db_module and cam_id and outbox.db_available() and (hb_status != last_hb_status or _hb_now - last_hb_db_ts >= 60.0):
                    if hb_status != last_hb_status and hb_status == "degraded":
                        print(f"[{source_id[-30:]}] [ERROR] Camera DEGRADED — detector unavailable: {_API_HEALTH['last_error']}")
                    last_hb_db_ts = _hb_now; last_hb_status = hb_status
                    db_module.update_camera_ai_heartbeat(cam_id, hb_status, hb_info)

            # Periodic check for dynamic signal_config & zone updates in DB (every 10s)
            now_loop_t = time.time()
            if now_loop_t - last_retention_ts >= 3600.0:
                last_retention_ts = now_loop_t
                try:
                    cleanup_old_snapshots()
                except Exception:
                    pass
            if db_module and outbox.db_available() and (now_loop_t - last_cfg_refresh_ts > 10.0):
                last_cfg_refresh_ts = now_loop_t
                try:
                    zones.refresh_from_db()  # [PROD] cross-process zone hot-reload
                except Exception as _ze:
                    logger.warning(f"[{active_cam_id}] zone refresh failed: {_ze}")
                try:
                    new_sig_cfg = db_module.get_camera_signal_config(active_cam_id)
                    if new_sig_cfg != current_signal_cfg:
                        current_signal_cfg = new_sig_cfg
                        fall_active = bool(current_signal_cfg.get("fall", True))
                        hand_active = bool(current_signal_cfg.get("hand_sos", True))
                        pose_active = bool(current_signal_cfg.get("pose_sos", current_signal_cfg.get("hand_sos", True)))
                        obj_active  = bool(current_signal_cfg.get("object", True))
                        print(f"[{source_id[-30:]}] [REFRESH] Live Refreshed Incident Config: "
                              f"Fall={'[ON]' if fall_active else '[OFF]'} | "
                              f"Hand SOS={'[ON]' if hand_active else '[OFF]'} | "
                              f"Pose SOS={'[ON]' if pose_active else '[OFF]'} | "
                              f"Object={'[ON]' if obj_active else '[OFF]'}")
                except Exception:
                    pass

            now_time=time.strftime("%Y-%m-%d %H:%M:%S")
            resp=_api("/detect_all",frame)
            pdets=resp.get("people",[])
            odets=resp.get("objects",[])

            # ── [FALL-DEBUG] no-person vs not-confirmed diagnostic ──
            if not pdets:
                logger.debug(
                    "[FALL-DEBUG] frame %d (%.1fs): "
                    "no person bbox detected at all (detector returned 0 people)",
                    n, n / max(1, SAMPLING_FPS),
                )

            # ── People tracking ──────────────────────────────────────────
            if pdets:
                pdets = nms_containment(pdets)
                assigned=tracker.update(pdets)
                boxes=BoxesWrapper([d["bbox"] for d in assigned],
                                   [d.get("conf",0.0) for d in assigned],
                                   [d.get("track_id") for d in assigned])
                kpts=KeypointsWrapper([d.get("keypoints",[]) for d in assigned])
                # [F2] posture_class/posture_conf from the optional custom
                # laying/standing model (present only if configured server-
                # side in model_server.py; empty dicts otherwise → no-op).
                posture_by_idx = [
                    (d.get("posture_class"), float(d.get("posture_conf", 0.0)))
                    for d in assigned
                ]
            else:
                tracker.update([])  # [FIX] advance `lost` counter & prune expired tracks even on empty frames
                assigned=[]
                boxes=None; kpts=None; posture_by_idx=[]

            zones.update_auto_furniture(
                odets, w, h, person_bboxes=[d["bbox"] for d in assigned] if assigned else None,
                now=frame_ts,
            )

            # ── Object Guardian (Gated by DB signal_config) ──────────────
            if obj_active:
                for oa in obj_grd.update(clean_frame, odets, assigned, source_id=source_id, location=location, t_sec=frame_ts):
                    obbox = oa.get("bbox") or [0, 0, 0, 0]
                    ocx, ocy = (obbox[0] + obbox[2]) / 2 / max(1, w), (obbox[1] + obbox[3]) / 2 / max(1, h)
                    if not zones.in_zone(ocx, ocy, detector_type="object_guardian"):
                        continue
                    matched_obj_zone = zones.zone_name_at(ocx, ocy, detector_type="object_guardian")
                    # [W5] call insert_object_event with the real signature from database.py
                    try:
                        outbox.submit("insert_object_event",
                            event_type         = oa.get("event_type", "object_event"),
                            source_id          = source_id,
                            location           = matched_obj_zone or location or active_cam_id,
                            track_id           = oa.get("track_id"),
                            person_track_id    = oa.get("person_track_id") or oa.get("owner_track_id") or oa.get("suspect_track_id"),
                            class_name         = oa.get("class_name", ""),
                            confidence         = float(oa.get("confidence", 0.0)),
                            bbox               = oa.get("bbox"),
                            image_path         = oa.get("image_path"),
                            seconds_unattended = float(oa.get("seconds_unattended", 0.0)),
                            alert_raised       = bool(oa.get("alert_raised", True)),
                            meta               = oa,
                        )
                    except Exception as e:
                        print(f"[DB] object_event insert error: {e}")
                obj_grd.draw(frame)

            # [W2] clean up tracks that disappeared from the frame
            # [FIX-tracking] This used to check `active` (only track_ids seen in the current
            # frame), so hand_states / fall state were wiped as soon as detection missed even 1
            # frame (e.g. motion blur when someone stands up and walks quickly) — even though
            # SimpleTracker had not dropped the track yet (it keeps tracks until >5 consecutive misses).
            # As a result, state machine progress (e.g. hand_sos at state 2, about to reach 3) was
            # frequently lost mid-gesture → now check tracker.tracks instead, so
            # cleanup follows the same grace period the tracker actually uses
            # [FIX] Run track cleanup EVERY frame (even when 0 people are detected) so
            # disappeared fallen subjects transition to `lost_fall_alerts` -> `Unknown`
            # on schedule and per-track dicts never leak memory.
            alive = set(tracker.tracks.keys())
            known_tracks = (
                set(fall_d._was_upright.keys())
                | set(fall_d._since.keys())
                | set(fall_d._hist.keys())
                | set(hand_states.keys())
                | set(head_d._since.keys())
                | set(active_fall_alerts.keys())
                | set(fall_ev.keys())
                | set(s_states.keys())
                | set(track_prev_center.keys())
                | set(_fall_last_event_ts.keys())
                | set(hand_state1_time.keys())
            )
            dropped = known_tracks - alive
            for tid in dropped:
                fall_d.cleanup_track(tid)
                head_d.cleanup_track(tid)
                if tid in active_fall_alerts:
                    af = active_fall_alerts.pop(tid)
                    if af.get("recovered") and db_module and af.get("uuid"):
                        try:
                            outbox.submit("update_incident_notes",
                                event_uuid=af["uuid"],
                                notes=f"Subject recovered and safely departed the scene at t={frame_ts:.1f}s",
                                extra_meta={"post_event_status": "RECOVERED_AND_DEPARTED"}
                            )
                            print(f"  [ACTION] tid={tid} safely left camera view after recovery (uuid={af['uuid'][:8]})")
                        except Exception:
                            pass
                    elif not af.get("recovered") and not af.get("unknown_marked") and af.get("uuid"):
                        af["lost_ts"] = frame_ts
                        af["old_tid"] = tid
                        lost_fall_alerts.append(af)
                        print(f"  [WARN] tid={tid} lost while fallen at t={frame_ts:.1f}s — holding in re-link buffer (uuid={af['uuid'][:8]})")
                fall_first_down_ts.pop(tid, None)
                fall_stand_count.pop(tid, None)
                fall_recover_since.pop(tid, None)
                track_first_seen.pop(tid, None)
                for d in [hand_states, hand_side_states, hand_side_miss, hand_side_step_time,
                          hand_side_consec3, track_pos_hist, hand_miss, hand_ev, fall_ev, hand_bc, hand_bf,
                          hand_bt, fall_bc, fall_bf, fall_bt, hand_first_seen, hand_consec3,
                          _hand_last_event_ts, _pose_last_event_ts, hand_step_time,
                          s_states, track_prev_center, _fall_last_event_ts, hand_state1_time]:
                    d.pop(tid, None)
                hand_recent_sos.pop(tid, None)

            if boxes and kpts and kpts.data:
                all_frame_tracks = [
                    {
                        "track_id": int(boxes.id[j].cpu()) if boxes.id else j,
                        "bbox": boxes.xyxy[j].cpu().numpy().tolist(),
                    }
                    for j in range(len(boxes.xyxy))
                ]
                all_bboxes = [t["bbox"] for t in all_frame_tracks]
                visible_tids = {int(t["track_id"]) for t in all_frame_tracks}
                for i in range(len(boxes.xyxy)):
                    bbox=boxes.xyxy[i].cpu().numpy().tolist()
                    conf=float(boxes.conf[i].cpu())
                    tid=int(boxes.id[i].cpu()) if boxes.id else i
                    track_first_seen.setdefault(tid, frame_ts)
                    if i>=len(kpts.data): continue
                    kp=kpts.data[i].cpu().numpy()
                    x1,y1,x2,y2=bbox
                    cx, cy = (x1+x2)/2/max(1, w), (y1+y2)/2/max(1, h)
                    in_fall_zone = zones.in_zone(cx, cy, detector_type="fall")
                    in_pose_zone = zones.in_zone(cx, cy, detector_type="pose_sos")
                    in_hand_zone = zones.in_zone(cx, cy, detector_type="hand_sos")
                    if not (in_fall_zone or in_pose_zone or in_hand_zone):
                        continue

                    # ── Fall Detection (Zone-gated, Auto-Furniture, & Stage-2 FallSceneVerifier) ──
                    posture_class, posture_conf = posture_by_idx[i] if i < len(posture_by_idx) else (None, 0.0)
                    if fall_active and in_fall_zone:
                        fr=fall_d.process(tid,kp,bbox,h,w,
                                           posture_class=posture_class,
                                           posture_conf=posture_conf,  # [F2]
                                           timestamp=frame_ts,          # [QA-P0-4]
                                           on_furniture=bool(zones.furniture_at(kp, bbox, w, h)))
                    else:
                        fr={"is_fallen":False, "danger_lying":False, "is_critical":False}

                    # ── Streaming trigger ────────────────────────────────
                    try:
                        st=s_states[tid]
                        angle=float(fr.get("spine_angle") or 0.0)
                        avn=float(fr.get("avg_vel_norm") or 0.0)
                        st["angle_hist"].append(angle); st["motion_hist"].append(abs(avn))
                        trig=False
                        if len(st["angle_hist"])>=TRIG_FRAMES:
                            if (max(st["angle_hist"])-min(st["angle_hist"]))>=TRIG_DELTA: trig=True
                        mth=cfg.get("fall",{}).get("motion_thresh_norm",0.02)
                        if len(st["motion_hist"])>=2:
                            if st["motion_hist"][-2]>mth*3 and st["motion_hist"][-1]<mth and angle>=LYING_ANG: trig=True
                        if sum(1 for a in st["angle_hist"] if a>=LYING_ANG)>=TRIG_FRAMES: trig=True
                        if trig and not st["triggered"]:
                            st.update(triggered=True,trigger_time=frame_ts,frames_in_trigger=0)
                        if st["triggered"]:
                            st["frames_in_trigger"]+=1
                            if fr.get("recovered_quickly") or abs(avn)>mth*4:
                                st.update(triggered=False,trigger_time=None,frames_in_trigger=0)
                            elif st["trigger_time"] and (frame_ts-st["trigger_time"])>CONF_WIN:
                                st.update(triggered=False,trigger_time=None,frames_in_trigger=0)
                    except Exception: pass

                    # ── Hand SOS (Zone-gated) ────────────────────────────
                    now_t = frame_ts  # [QA-P0-4] frame time, not processing time
                    prev_c_info = track_prev_center.get(tid)
                    track_prev_center[tid] = (cx, cy, now_t)
                    phist = track_pos_hist.setdefault(tid, deque(maxlen=40))
                    phist.append((cx, cy, now_t))
                    while len(phist) > 2 and (now_t - phist[0][2]) > 1.25:
                        phist.popleft()
                    vel_norm_s = 0.0
                    if len(phist) >= 2 and (now_t - phist[0][2]) >= 0.65:
                        dt_w = max(1e-3, now_t - phist[0][2])
                        vel_norm_s = (((cx - phist[0][0])**2 + (cy - phist[0][1])**2)**0.5) / dt_w

                    # Spatial Re-Link: if camera stuttered/occluded and subject reappeared with new tid
                    if tid not in active_fall_alerts and lost_fall_alerts:
                        for idx_laf, laf in enumerate(lost_fall_alerts):
                            dist_laf = ((cx - laf.get("last_cx", -1.0))**2 + (cy - laf.get("last_cy", -1.0))**2) ** 0.5
                            # Only a NEW track that is lying down may take over the incident
                            # (never a bystander/helper who was already in the scene).
                            if can_relink_lost_fall(laf, cx, cy, track_first_seen.get(tid), fr):
                                active_fall_alerts[tid] = laf
                                fall_ev[tid] = True
                                _fall_last_event_ts[tid] = now_t
                                lost_fall_alerts.pop(idx_laf)
                                print(f"  [RE-LINK] Re-linked lost fall incident {laf['uuid'][:8]} from tid={laf.get('old_tid')} -> tid={tid} (dist={dist_laf:.3f})")
                                break

                    # Post-Alert Recovery & Stood-Up Tracking (Action Plan)
                    if tid in active_fall_alerts:
                        af = active_fall_alerts[tid]
                        af["last_bbox"] = bbox
                        af["last_cx"] = cx
                        af["last_cy"] = cy
                        af["last_seen_ts"] = now_t
                        af["last_frame"] = clean_frame.copy()
                        # Sitting up or crouching is not recovery: require an upright
                        # torso held continuously for RECOVERY_MIN_SECONDS.
                        is_standing_now = is_recovered_posture(fr)
                        if is_standing_now:
                            fall_stand_count[tid] = fall_stand_count.get(tid, 0) + 1
                            rec_start = fall_recover_since.setdefault(tid, now_t)
                            if (now_t - rec_start) >= RECOVERY_MIN_SECONDS and fall_stand_count[tid] >= 3 and not af.get("recovered"):
                                af["recovered"] = True
                                print(f"  [RECOVERY] tid={tid} stood up & recovered at {now_t:.1f}s!")
                                rec_b64, rec_file = save_annotated_snapshot(
                                    clean_frame,
                                    event_type="recovery",
                                    bbox=bbox,
                                    label=f"RECOVERED [tid={tid}] Stood Up {fr.get('spine_angle', 0.0):.0f}deg",
                                    color=(0, 200, 0),
                                    coord_size=(w, h),
                                    snapshot_dir=snapshot_dir,
                                    save_local=save_local_snapshots,
                                    extra_meta={
                                        "source_id": source_id,
                                        "track_id": tid,
                                        "event_uuid": af.get("uuid"),
                                        "status": "RECOVERED_STAND_UP",
                                    },
                                    all_tracks=None,
                                )
                                if db_module and af.get("uuid"):
                                    try:
                                        outbox.submit("resolve_incident",
                                            event_uuid=af["uuid"],
                                            resolved_by="auto_recovery",
                                            notes=f"Subject recovered and stood up at t={now_t:.1f}s (upright angle={fr.get('spine_angle')}deg)",
                                            post_event_status="RECOVERED_STAND_UP",
                                            recovery_snapshot_url=rec_b64,
                                            recovery_image_path=rec_file,
                                        )
                                        print(f"  [RECOVERY PROOF] Saved snapshot proof for {af['uuid'][:8]} -> {rec_file or 'base64'}")
                                    except Exception as e:
                                        print(f"[DB] resolve_incident error: {e}")
                        else:
                            fall_stand_count[tid] = 0
                            fall_recover_since.pop(tid, None)

                    both_overhead = _are_both_arms_over_head(kp)
                    is_lying = (
                        posture_class == "laying" or
                        fr.get("is_fallen") or
                        fr.get("danger_lying") or
                        (fr.get("spine_angle") is not None and float(fr.get("spine_angle")) < 40.0) or
                        (fr.get("bbox_ratio") is not None and float(fr.get("bbox_ratio")) > 1.2)
                    )
                    recently_fallen = (now_t - _fall_last_event_ts.get(tid, -1e9)) < 25.0
                    # Suppress Hand SOS if walking briskly across the frame (>8.5% frame span/s over 0.7-1.2s window)
                    is_moving_fast = vel_norm_s > 0.085

                    # ── Distance-Adaptive Scale & Pose SOS Processing ────
                    bbox_h = max(0.0, float(bbox[3] - bbox[1]))
                    is_distant = bool(bbox_h < 350.0)

                    head_res = {}
                    if (
                        pose_active
                        and in_pose_zone
                        and not fall_ev.get(tid)
                        and not is_lying
                        and not is_moving_fast
                        and not (fr.get("is_fallen") or fr.get("danger_lying"))
                    ):
                        head_res = head_d.process(tid, kp, h, w, timestamp=now_t)

                    # [FIX] Always initialize `hs` per person so Pose SOS never hits
                    # UnboundLocalError or reads a previous person's `hs` value.
                    hs = 0
                    # Suppress Hand SOS if disabled by signal_config, both arms overhead (Pose SOS), fallen, lying, or moving fast
                    if (not hand_active) or both_overhead or fall_ev.get(tid) or is_lying or recently_fallen or is_moving_fast:
                        hand_states[tid] = 0
                        hand_side_states[tid] = {"left": 0, "right": 0}
                        hand_side_consec3[tid] = {"left": 0, "right": 0}
                        hand_consec3[tid] = 0
                        hand_recent_sos[tid].clear()
                    else:
                        if tid not in hand_first_seen:
                            hand_first_seen[tid] = now_t
                        x1, y1, x2, y2 = bbox
                        bbox_area_norm = (max(0.0, x2 - x1) * max(0.0, y2 - y1)) / max(1.0, float(w * h))
                        track_age_sec = now_t - hand_first_seen[tid]
                        hand_eligible = (
                            in_hand_zone and
                            conf >= 0.25 and
                            bbox_h >= 0.14 * float(h) and
                            bbox_area_norm >= hand_min_bbox_area_norm and
                            track_age_sec >= hand_min_track_age_seconds
                        )
                        side_states = hand_side_states.setdefault(tid, {"left": 0, "right": 0})
                        side_miss = hand_side_miss.setdefault(tid, {"left": 0, "right": 0})
                        side_t = hand_side_step_time.setdefault(tid, {"left": now_t, "right": now_t})
                        side_c3 = hand_side_consec3.setdefault(tid, {"left": 0, "right": 0})
                        by_side = {}
                        try:
                            if hand_eligible:
                                by_side = hand_d.process_wrist_crops_by_side(clean_frame, kp, h, w)
                        except Exception:
                            by_side = {}

                        for sname in ("right", "left"):
                            prev_s = side_states[sname]
                            cur_s = prev_s
                            hl_s = by_side.get(sname)
                            if hl_s is not None:
                                cur_s = hand_d.check_sos_step(cur_s, hl_s)
                                side_miss[sname] = 0
                            else:
                                side_miss[sname] += 1
                                if side_miss[sname] >= GRACE_FRAMES:
                                    cur_s = max(0, cur_s - 1)
                                    side_miss[sname] = 0
                            if cur_s != prev_s:
                                side_t[sname] = now_t
                            elif cur_s >= 1 and (now_t - side_t.get(sname, now_t)) > 2.8:
                                cur_s = 0
                                side_c3[sname] = 0
                            side_states[sname] = cur_s
                            is_fist_s = bool(hl_s is not None and cur_s == 3 and not hand_d._palm_open(hl_s) and hand_d._fingers_closed(hl_s))
                            if is_fist_s:
                                side_c3[sname] += 1
                            elif hl_s is not None:
                                side_c3[sname] = 0

                        hs = max(side_states["left"], side_states["right"])
                        hand_states[tid] = hs
                        hand_consec3[tid] = max(side_c3["left"], side_c3["right"])
                        has_live_sos_fist = bool(hs == 3 and hand_consec3[tid] >= MIN_CONSEC3)
                        is_sos_frame = bool(hand_eligible and has_live_sos_fist)
                        recent_sos = hand_recent_sos[tid]
                        recent_sos.append(is_sos_frame)
                        sos_hits = sum(1 for ok in recent_sos if ok)
                        temporal_confirmed = (
                            len(recent_sos) >= hand_temporal_hits_required
                            and sos_hits >= hand_temporal_hits_required
                        )
                        sos_confirmed = temporal_confirmed

                        # ── Multi-Modal Hand SOS Dispatch ──
                        if sos_confirmed and not fall_ev.get(tid) and not is_lying and not recently_fallen:
                            can_emit = (now_t - _hand_last_event_ts.get(tid, -1e9)) >= hand_cooldown_seconds
                            if (
                                can_emit
                                and not hand_ev.get(tid)
                                and not spatial_dedup.should_suppress("hand_sos", cx, cy, now_t, cooldown_sec=hand_cooldown_seconds, track_id=tid, visible_tids=visible_tids)
                            ):
                                is_pose_fused = bool(
                                    head_res.get("time_held", 0.0) >= 1.0 or
                                    (now_t - _pose_last_event_ts.get(tid, -1e9)) < 10.0
                                )
                                ev_type = "critical_sos" if is_pose_fused else "hand_sos"
                                ev_label = f"CRITICAL SOS [tid={tid}] Hand+Pose Multi-Modal" if is_pose_fused else f"HAND SOS [tid={tid}]"
                                ev_color = (0, 0, 255) if is_pose_fused else (0, 255, 0)
                                ev_sev = "Critical" if is_pose_fused else "Medium"
                                ev_sev_int = 3 if is_pose_fused else 1
                                ev_conf = max(conf, 0.98 if is_pose_fused else 0.90)

                                b64_snap, snap_file = save_annotated_snapshot(
                                    clean_frame,
                                    event_type=ev_type,
                                    bbox=bbox,
                                    label=ev_label,
                                    color=ev_color,
                                    coord_size=(w, h),
                                    snapshot_dir=snapshot_dir,
                                    save_local=save_local_snapshots,
                                    extra_meta={
                                        "source_id": source_id,
                                        "track_id": tid,
                                        "confidence": ev_conf,
                                        "location": location,
                                        "is_multi_modal": is_pose_fused,
                                    },
                                    all_tracks=None,
                                )
                                ev_uuid = str(uuid.uuid4())
                                iso_ts = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
                                matched_hand_zone = zones.zone_name_at(cx, cy, detector_type="hand_sos")
                                inc_hand_zone = matched_hand_zone or location or active_cam_id or "Unknown"
                                try:
                                    outbox.submit("insert_incident",
                                        event_uuid     = ev_uuid,
                                        detection_type = "Gesture",
                                        zone           = inc_hand_zone,
                                        confidence     = ev_conf,
                                        timestamp      = iso_ts,
                                        severity       = ev_sev,
                                        metadata       = {
                                            "cameraId":         active_cam_id,
                                            "source_id":        source_id,
                                            "location":         location,
                                            "zone_name":        matched_hand_zone,
                                            "track_id":         tid,
                                            "originalSeverity": ev_sev_int,
                                            "severity_name":    ev_sev.upper(),
                                            "snapshotUrl":      b64_snap,
                                            "imagePath":        snap_file,
                                            "snapshot_file":    snap_file,
                                            "gesture":          ev_type,
                                            "fused_signals":    ["hand_sos", "pose_sos"] if is_pose_fused else ["hand_sos"],
                                            "bbox":             [int(v) for v in bbox],
                                            "bbox_norm":        [round(bbox[0]/w, 4), round(bbox[1]/h, 4), round(bbox[2]/w, 4), round(bbox[3]/h, 4)],
                                            "frame_size":       [w, h],
                                        },
                                    )
                                    print(f"  [DB INSERTED] {ev_label} uuid={ev_uuid} | file={snap_file or 'base64'}")
                                except Exception as e:
                                    print(f"[DB] {ev_type} insert error: {e}")
                                if help_disp and help_disp.should_send_help_request(ev_type, ev_sev_int):
                                    try:
                                        help_disp.dispatch_help_request(
                                            event_uuid=ev_uuid,
                                            event_type=ev_type,
                                            severity=ev_sev_int,
                                            severity_name=ev_sev.upper(),
                                            location=location or "unknown",
                                            source_id=source_id,
                                            track_id=tid,
                                            image_path=snap_file or b64_snap,
                                            frame=clean_frame,
                                            extra={"confidence": ev_conf, "gesture": ev_type, "is_multi_modal": is_pose_fused},
                                        )
                                    except Exception as e:
                                        print(f"[Webhook] {ev_type} help request error: {e}")
                                _hand_last_event_ts[tid] = now_t
                                if is_pose_fused:
                                    _pose_last_event_ts[tid] = now_t  # Suppress duplicate pose alert
                                hand_states[tid] = 0
                                hand_side_states[tid] = {"left": 0, "right": 0}
                                hand_side_consec3[tid] = {"left": 0, "right": 0}
                                hand_consec3[tid] = 0
                                hand_recent_sos[tid].clear()
                                hand_ev[tid] = True
                        else:
                            if not sos_confirmed:
                                hand_ev[tid] = False

                    # ── Multi-Modal Pose SOS Dispatch (Option 1: Triangle / Option 2: Hands Up) ──
                    if pose_active and in_pose_zone and not fall_ev.get(tid) and not (fr.get("is_fallen") or fr.get("danger_lying")):
                        can_emit_pose = (now_t - _pose_last_event_ts.get(tid, -1e9)) >= pose_cooldown_seconds
                        hand_recently_emitted = (now_t - _hand_last_event_ts.get(tid, -1e9)) < 3.0
                        if (
                            head_res.get("triggered")
                            and can_emit_pose
                            and not hand_recently_emitted
                            and not spatial_dedup.should_suppress("pose_sos", cx, cy, now_t, cooldown_sec=pose_cooldown_seconds, track_id=tid, visible_tids=visible_tids)
                        ):
                            is_hand_co_active = bool(hs >= 1 or hand_consec3.get(tid, 0) >= 1)
                            held_s = head_res.get('time_held', 0.0)
                            g_opt = head_res.get('gesture_option', 'hands_overhead_v')
                            g_name = "Triangle Overhead" if g_opt == "triangle_overhead" else "Hands Overhead (V)"
                            ev_label = f"GESTURE SOS [tid={tid}] {g_name} Multi-Modal held={held_s:.1f}s" if is_hand_co_active else f"GESTURE SOS [tid={tid}] {g_name} held={held_s:.1f}s"
                            ev_color = (0, 0, 255) if is_hand_co_active else (0, 165, 255)
                            ev_sev = "Critical" if is_hand_co_active else "Medium"
                            ev_sev_int = 3 if is_hand_co_active else 1
                            ev_conf = head_res.get("event_confidence") or (0.98 if is_hand_co_active else 0.90)

                            b64_snap, snap_file = save_annotated_snapshot(
                                clean_frame,
                                event_type="gesture",
                                bbox=bbox,
                                label=ev_label,
                                color=ev_color,
                                coord_size=(w, h),
                                snapshot_dir=snapshot_dir,
                                save_local=save_local_snapshots,
                                extra_meta={
                                    "source_id": source_id,
                                    "track_id": tid,
                                    "confidence": ev_conf,
                                    "person_confidence": conf,
                                    "location": location,
                                    "time_held": held_s,
                                    "gesture_option": g_opt,
                                    "is_multi_modal": is_hand_co_active,
                                },
                                all_tracks=None,
                            )
                            ev_uuid = str(uuid.uuid4())
                            iso_ts = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
                            matched_pose_zone = zones.zone_name_at(cx, cy, detector_type="pose_sos")
                            inc_pose_zone = matched_pose_zone or location or active_cam_id or "Unknown"
                            try:
                                outbox.submit("insert_incident",
                                    event_uuid     = ev_uuid,
                                    detection_type = "Gesture",
                                    zone           = inc_pose_zone,
                                    confidence     = ev_conf,
                                    timestamp      = iso_ts,
                                    severity       = ev_sev,
                                    metadata       = {
                                        "cameraId":          active_cam_id,
                                        "source_id":         source_id,
                                        "location":          location,
                                        "zone_name":         matched_pose_zone,
                                        "track_id":          tid,
                                        "originalSeverity":  ev_sev_int,
                                        "severity_name":     ev_sev.upper(),
                                        "person_confidence": conf,
                                        "snapshotUrl":       b64_snap,
                                        "imagePath":         snap_file,
                                        "snapshot_file":     snap_file,
                                        "gesture":           g_opt,
                                        "fused_signals":     ["pose_sos", "hand_sos"] if is_hand_co_active else ["pose_sos"],
                                        "time_held":         held_s,
                                        "bbox":              [int(v) for v in bbox],
                                        "bbox_norm":         [round(bbox[0]/w, 4), round(bbox[1]/h, 4), round(bbox[2]/w, 4), round(bbox[3]/h, 4)],
                                        "frame_size":        [w, h],
                                    },
                                )
                                print(f"  [DB INSERTED] {ev_label} uuid={ev_uuid} | file={snap_file or 'base64'} (Event Conf: {ev_conf:.2f}, Person Conf: {conf:.2f})")
                            except Exception as e:
                                print(f"[DB] gesture insert error: {e}")
                            if help_disp and help_disp.should_send_help_request("pose_sos", ev_sev_int):
                                try:
                                    help_disp.dispatch_help_request(
                                        event_uuid=ev_uuid,
                                        event_type="pose_sos",
                                        severity=ev_sev_int,
                                        severity_name=ev_sev.upper(),
                                        location=location or "unknown",
                                        source_id=source_id,
                                        track_id=tid,
                                        image_path=snap_file or b64_snap,
                                        frame=clean_frame,
                                        extra={"confidence": ev_conf, "gesture": g_opt, "time_held": held_s, "is_multi_modal": is_hand_co_active},
                                    )
                                except Exception as e:
                                    print(f"[Webhook] pose_sos help request error: {e}")
                            _pose_last_event_ts[tid] = now_t
                            head_d.mark_triggered(tid, now_t)
                            if is_hand_co_active:
                                _hand_last_event_ts[tid] = now_t

                    # ── Fall CSV ─────────────────────────────────────────
                    if not fr.get("recovered_quickly"):
                        # [FALL-DEBUG] person found but fall not confirmed
                        if not fr.get("is_fallen"):
                            logger.debug(
                                "[FALL-DEBUG] frame %d (%.1fs) tid=%d: "
                                "person detected but fall NOT confirmed — "
                                "ratio=%.2f angle=%.1f is_down=%s ground_time=%s "
                                "model_lying=%s geom_time=%.1f used_stale_angle=%s",
                                n, n / max(1, SAMPLING_FPS), tid,
                                fr.get("bbox_ratio", 0), fr.get("spine_angle", 0),
                                fr.get("is_down"), fr.get("ground_time"),
                                fr.get("model_confident_lying"), fr.get("geometry_time", 0),
                                fr.get("used_stale_angle"),
                            )
                        if FALL_DEBUG_CSV:
                          try:
                            from pipeline import LOG_DIR
                            lp=LOG_DIR/"fall_vels.csv"
                            if not lp.exists():
                                lp.write_text("ts,tid,vel_y_px_s,vel_y_norm,avg_vel_px_s,avg_vel_norm,"
                                              "is_down,is_fallen,is_critical,spike_time,ground_time,"
                                              "time_to_ground,time_lying,danger_lying\n")
                            with open(lp,"a") as lf:
                                lf.write(f"{now_time},{tid},{fr.get('vel_y',0)},{fr.get('vel_y_norm',0)},"
                                         f"{fr.get('avg_vel',0)},{fr.get('avg_vel_norm',0)},"
                                         f"{int(fr.get('is_down',0))},{int(fr.get('is_fallen',0))},"
                                         f"{int(fr.get('is_critical',0))},{fr.get('spike_time')},"
                                         f"{fr.get('ground_time')},{fr.get('time_to_ground')},"
                                         f"{fr.get('time_lying')},{int(fr.get('danger_lying',0))}\n")
                          except Exception: pass

                    # ── Critical Fall & Confirmed Fall (Stage-2 FallSceneVerifier) ──
                    scene_verified = FallSceneVerifier.verify_fall_candidate(tid, fr, kp, bbox, all_bboxes, w, h)
                    esc=fr.get("danger_lying") and not fr.get("recovered_quickly") and scene_verified
                    is_critical=fr.get("is_critical") and not fr.get("recovered_quickly") and scene_verified
                    is_confirmed=(fr.get("is_fallen") or esc) and not fr.get("recovered_quickly") and scene_verified
                    is_down = fr.get("is_down", False)

                    # Fall 10-second timeline (4s detect + 5s recovery window = 10s alert)
                    if fall_active and (is_critical or is_confirmed):
                        fall_stand_count[tid] = 0
                        if tid not in fall_first_down_ts:
                            fall_first_down_ts[tid] = fr.get("ground_time") or (now_t - 4.0)

                        time_down_total = max(now_t - fall_first_down_ts[tid], (fr.get("time_lying") or 0.0) + 4.0)
                        should_dispatch_fall = (time_down_total >= FALL_DISPATCH_DELAY) or is_critical

                        if should_dispatch_fall:
                            prev_ts = _fall_last_event_ts.get(tid)
                            dedup_window = max(FALL_CONFIRM_S * FALL_HYSTERESIS_FACTOR, FALL_COOLDOWN_S)
                            is_flap = bool(
                                prev_ts is not None
                                and (now_t - prev_ts) < dedup_window
                            )
                            open_incident = active_fall_alerts.get(tid)
                            if open_incident and not open_incident.get("recovered"):
                                # Same person, incident still open: one flickering frame of
                                # "not fallen" must not open a second incident (and orphan
                                # the first). A new incident needs a confirmed recovery.
                                fall_ev[tid] = True
                            elif is_flap or fall_ev.get(tid):
                                fall_ev[tid] = True
                            elif spatial_dedup.should_suppress("fall", cx, cy, now_t, cooldown_sec=dedup_window, track_id=tid, visible_tids=visible_tids):
                                logger.debug(
                                    "[FALL-DEDUP] tid=%d: suppressed spatial duplicate alert",
                                    tid,
                                )
                                fall_ev[tid] = True
                            else:
                                fall_bc[tid] = conf; fall_bt[tid] = now_time
                                event_conf = fr.get("event_confidence") or (0.95 if is_critical else 0.88)
                                ex = {
                                    "track_id": tid, "source": source_id, "location": location,
                                    "recovered_quickly": fr.get("recovered_quickly"), "fall_result": fr,
                                    "flags": []
                                }
                                if is_critical: ex["critical"] = True
                                if esc: ex["auto_escalated_immobile"] = True
                                lv, ln, flags = disp._assess_alert_level("fall", ex)
                                ex["flags"] = flags
                                _sev_map = {0: "Low", 1: "Medium", 2: "High", 3: "Critical"}
                                sev_str = _sev_map.get(int(lv), "High")

                                b64_snap, snap_file = save_annotated_snapshot(
                                    clean_frame,
                                    event_type="fall",
                                    bbox=bbox,
                                    label=f"FALL [tid={tid}] {fr.get('spine_angle', 0.0):.0f}deg down={time_down_total:.1f}s",
                                    color=(0, 0, 255),
                                    coord_size=(w, h),
                                    snapshot_dir=snapshot_dir,
                                    save_local=save_local_snapshots,
                                    extra_meta={
                                        **ex,
                                        "severity_name": ln,
                                        "confidence": event_conf,
                                        "person_confidence": conf,
                                    },
                                    all_tracks=None,
                                )
                                ev_uuid = str(uuid.uuid4())
                                iso_ts = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
                                matched_fall_zone = zones.zone_name_at(cx, cy, detector_type="fall")
                                inc_fall_zone = matched_fall_zone or location or active_cam_id or "Unknown"
                                try:
                                    outbox.submit("insert_incident",
                                        event_uuid     = ev_uuid,
                                        detection_type = "Fall",
                                        zone           = inc_fall_zone,
                                        confidence     = event_conf,
                                        timestamp      = iso_ts,
                                        severity       = sev_str,
                                        metadata       = {
                                            **ex,
                                            "cameraId":          active_cam_id,
                                            "zone_name":         matched_fall_zone,
                                            "originalSeverity":  int(lv),
                                            "severity_name":     ln,
                                            "source_id":         source_id,
                                            "track_id":          tid,
                                            "person_confidence": conf,
                                            "snapshotUrl":       b64_snap,
                                            "imagePath":         snap_file,
                                            "snapshot_file":     snap_file,
                                            "bbox":              [int(v) for v in bbox],
                                            "bbox_norm":         [round(bbox[0]/w, 4), round(bbox[1]/h, 4), round(bbox[2]/w, 4), round(bbox[3]/h, 4)],
                                            "frame_size":        [w, h],
                                        }
                                    )
                                    print(f"  [DB INSERTED] Fall uuid={ev_uuid} | severity={sev_str} ({ln}) | file={snap_file or 'base64'} (Event Conf: {event_conf:.2f}, Person Conf: {conf:.2f})")
                                except Exception as e:
                                    print(f"[DB] fall insert error: {e}")
                                if help_disp and help_disp.should_send_help_request("fall", max(2, int(lv))):
                                    try:
                                        help_disp.dispatch_help_request(
                                            event_uuid=ev_uuid,
                                            event_type="fall",
                                            severity=max(2, int(lv)),
                                            severity_name=ln,
                                            location=location or "unknown",
                                            source_id=source_id,
                                            track_id=tid,
                                            image_path=snap_file or b64_snap,
                                            frame=clean_frame,
                                            extra=ex,
                                        )
                                    except Exception as e:
                                        print(f"[Webhook] fall help request error: {e}")
                                _fall_last_event_ts[tid] = now_t
                                fall_ev[tid] = True
                                active_fall_alerts[tid] = {
                                    "uuid": ev_uuid,
                                    "alert_ts": now_t,
                                    "recovered": False,
                                    "last_bbox": bbox,
                                    "last_cx": cx,
                                    "last_cy": cy,
                                    "last_seen_ts": now_t,
                                    "last_frame": clean_frame.copy(),
                                }
                    else:
                        # Recovery suppression within window (requires >=2 consecutive frames of upright standing or sitting)
                        is_recovery_stand = bool(
                            fr.get("recovered_quickly")
                            or fr.get("is_sitting")
                            or (not is_down and not fr.get("is_fallen") and float(fr.get("spine_angle", 0) or 0) >= 60.0)
                        )
                        if is_recovery_stand:
                            rec_c = fall_stand_count.get(tid, 0) + 1
                            fall_stand_count[tid] = rec_c
                            if rec_c >= 2 or fr.get("is_seated_resting"):
                                if tid in fall_first_down_ts and (now_t - fall_first_down_ts[tid]) < FALL_DISPATCH_DELAY:
                                    print(f"  [INFO] [{now_t:.1f}s] Fall recovery detected within window (tid={tid}) — Alert suppressed.")
                                fall_first_down_ts.pop(tid, None)
                        if fall_ev.get(tid) and not fr.get("is_fallen"):
                            fall_ev[tid]=False;fall_bc[tid]=0;fall_bf[tid]=None;fall_bt[tid]=None
                        if fr.get("is_seated_resting"):
                            fall_first_down_ts.pop(tid, None)

            # Check lost fall alerts that exceeded UNKNOWN_GRACE_S without re-linking
            if lost_fall_alerts:
                still_lost = []
                for laf in lost_fall_alerts:
                    if (frame_ts - laf.get("lost_ts", frame_ts)) >= UNKNOWN_GRACE_S:
                        if not laf.get("unknown_marked"):
                            laf["unknown_marked"] = True
                            last_b64, last_file = "", None
                            if laf.get("last_frame") is not None:
                                last_b64, last_file = save_annotated_snapshot(
                                    laf["last_frame"],
                                    event_type="unknown",
                                    bbox=laf.get("last_bbox"),
                                    label=f"UNKNOWN [tid={laf.get('old_tid')}] Subject Lost @ {laf.get('last_seen_ts', frame_ts):.1f}s",
                                    color=(0, 165, 255),
                                    coord_size=(w, h),
                                    snapshot_dir=snapshot_dir,
                                    save_local=save_local_snapshots,
                                    extra_meta={
                                        "source_id": source_id,
                                        "track_id": laf.get("old_tid"),
                                        "event_uuid": laf.get("uuid"),
                                        "status": "UNKNOWN_SUBJECT_LOST",
                                    },
                                    all_tracks=None,
                                )
                            if db_module and laf.get("uuid"):
                                try:
                                    outbox.submit("mark_incident_unknown",
                                        event_uuid=laf["uuid"],
                                        reason="UNKNOWN_SUBJECT_LOST",
                                        notes=(
                                            f"Subject (tid={laf.get('old_tid')}) disappeared from camera view or was occluded "
                                            f"at t={laf.get('last_seen_ts', frame_ts):.1f}s without confirmed standing recovery."
                                        ),
                                        last_seen_snapshot_url=last_b64,
                                        last_seen_image_path=last_file,
                                    )
                                    print(f"  [UNKNOWN] Incident {laf['uuid'][:8]} marked Unknown (UNKNOWN_SUBJECT_LOST)")
                                except Exception as e:
                                    print(f"[DB] mark_incident_unknown error: {e}")
                    else:
                        still_lost.append(laf)
                lost_fall_alerts = still_lost

            zones.draw(frame)  # [QA-P0-3] overlay only after detection
            viz.fps(frame)


    except KeyboardInterrupt:
        print(f"\n[{source_id[-30:]}] Stopped.")
    finally:
        if cap is not None: cap.release()
        if reader is not None: reader.release()
        hand_d.release()
        if vlc_mgr: vlc_mgr.stop()
        try: help_disp.shutdown(wait=True)  # [PROD] flush queued webhooks before exit
        except Exception: pass
        try: outbox.stop(flush_timeout_s=5.0)  # undelivered writes stay on disk for the next start
        except Exception: pass
        print(f"[{source_id[-30:]}] Done.")

def run_source(s):
    # [PROD] SIGTERM from supervisor/docker → KeyboardInterrupt so main()'s
    # finally-block runs (releases stream, flushes queued webhooks).
    import signal
    def _term(signum, frame): raise KeyboardInterrupt
    try: signal.signal(signal.SIGTERM, _term)
    except Exception: pass
    try:
        silence_stream_noise()
        cid = source_cam_id(s)
        main(
            s["path"],
            port=s.get("port", 8081),
            location=s.get("location", ""),
            cam_id=cid,
            use_vlc=s.get("use_vlc", False),
            loop=s.get("loop", False),
            signal_config=s.get("signal_config"),
        )
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"[run_source] {s.get('id')} error: {e}")

if __name__=="__main__":
    try: multiprocessing.set_start_method("spawn",force=True)
    except RuntimeError: pass

    import argparse
    parser = argparse.ArgumentParser(description="Multi-Source SOS Detection System")
    parser.add_argument("--source", "-s", type=str, help="Single RTSP stream URL or video file path")
    parser.add_argument("--dir", "-d", "-dir", dest="dir", type=str, help="Directory containing video files")
    parser.add_argument("--location", "-l", type=str, default="", help="Location name")
    parser.add_argument("--cam-id", "-c", type=str, default="", help="Camera ID")
    parser.add_argument("--port", "-p", type=int, default=8081, help="Streaming port (base)")
    parser.add_argument("--use-vlc", action="store_true", help="Force transcoding via VLC HTTP stream")
    parser.add_argument("--loop", action="store_true", help="Loop video file continuously")
    parser.add_argument("--from-db", action="store_true", help="Load active cameras dynamically from MongoDB Atlas (cctv_cameras)")
    args, unknown = parser.parse_known_args()

    sources = []
    if args.from_db:
        target_cam = args.cam_id if args.cam_id else None
        target_msg = f"for cam_id={target_cam}" if target_cam else "(all active)"
        print(f"[main] Fetching cameras from MongoDB Atlas {target_msg}...")
        db_cams = db_module.get_active_cameras(cam_id=target_cam)
        # [PROD] Keep the last good camera list on disk (URLs encrypted) so an
        # Atlas outage at startup does not leave every camera unmonitored.
        cam_cache = ROOT / "logs" / "camera_cache.json"
        if db_cams and not target_cam:
            db_module.save_camera_cache(db_cams, cam_cache)
        elif not db_cams and not db_module.ping():
            db_cams = db_module.load_camera_cache(cam_cache, cam_id=target_cam)
            print(f"[WARN] MongoDB unreachable — starting {len(db_cams)} camera(s) from the local cache {cam_cache}")
        for i, c in enumerate(db_cams):
            if not c.get("path"):
                print(f"[WARN] Camera {c.get('code')} has no RTSP URL or could not be decrypted — skipping")
                continue
            sources.append({
                "id": c.get("code") or f"cam_{i+1}",
                "cam_id": c.get("code") or c.get("id") or "",
                "path": c["path"],
                "location": c.get("location") or c.get("name", ""),
                "port": args.port + i,
                "use_vlc": args.use_vlc,
                "loop": False,
                "signal_config": c.get("signal_config"),
                "enabled": True,
            })
        print(f"[main] Loaded {len(sources)} active camera(s) from database.")
    elif args.source:
        p = Path(args.source)
        loc = args.location or (p.stem if p.exists() else "stream")
        lookup_cam = args.cam_id or args.location or (p.stem if p.exists() else "")
        sig_cfg = db_module.get_camera_signal_config(lookup_cam) if (lookup_cam and db_module) else None
        sources.append({
            "id": args.cam_id or loc or "source_1",
            "cam_id": args.cam_id or "",
            "path": args.source,
            "location": loc,
            "port": args.port,
            "use_vlc": args.use_vlc,
            "loop": args.loop,
            "signal_config": sig_cfg,
            "enabled": True,
        })
    elif args.dir:
        p = Path(args.dir)
        if not p.exists():
            print(f"[ERROR] Directory not found: {args.dir}")
            sys.exit(1)
        vids = sorted([f for f in p.iterdir() if f.suffix.lower() in [".mp4", ".avi", ".mkv", ".m4v", ".mov"]])
        if not vids:
            print(f"[WARN] No video files found in directory: {args.dir}")
            sys.exit(1)
        for i, v in enumerate(vids):
            sources.append({
                "id": f"cam_{i+1}",
                "cam_id": "",
                "path": str(v),
                "location": v.stem,
                "port": args.port + i,
                "use_vlc": args.use_vlc,
                "loop": args.loop,
                "enabled": True,
            })
    elif (ROOT / "config/sources.yaml").exists():
        try:
            all_sources = yaml.safe_load((ROOT / "config/sources.yaml").read_text()).get("sources", [])
            sources = [s for s in all_sources if s.get("enabled", True)]
        except Exception as e:
            print(f"[WARN] Failed to read config/sources.yaml: {e}")
    else:
        print("[ERROR] config/sources.yaml not found and no --source, --dir, or --from-db provided")
        print("\nUsage examples:")
        print("  python3 main.py --from-db")
        print("  python3 main.py --source 'rtsp://...'")
        print("  python3 main.py --source '/path/to/video.mp4'")
        print("  python3 main.py --dir '/path/to/videos_folder'")
        sys.exit(1)

    if not sources:
        print("[WARN] No active sources to process — exiting")
        sys.exit(0)

    print(f"\n{'='*60}")
    print(f"Multi-Source Detection System")
    print(f"{'='*60}")
    print(f"Enabled: {len(sources)} sources")
    for s in sources:
        print(f"  [OK] {s.get('id','?'):20} | {s.get('location','?'):15} | port {s.get('port',8081)}")
    print(f"{'='*60}\n")
    # [PROD] Supervisor restarts dead camera workers (with backoff) instead of
    # silently losing coverage when one camera process exits.
    import signal
    def _on_sigterm(signum, frame):  # docker stop → graceful shutdown
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, _on_sigterm)

    def _spawn(s):
        p = multiprocessing.Process(target=run_source, args=(s,), name=f"cam-{s.get('id','?')}")
        p.daemon = False
        return p

    def _on_exit(s, exitcode, will_restart):
        if s.get("id") and db_module and not Path(str(s.get("path",""))).is_file():
            try:
                db_module.update_camera_ai_heartbeat(
                    str(s["id"]), "offline",
                    {"reason": "worker_exited", "exitcode": exitcode, "will_restart": will_restart})
            except Exception:
                pass

    sup = WorkerSupervisor(
        sources, _spawn, heartbeat_path=HEARTBEAT_DIR / "_supervisor.json",
        on_worker_exit=_on_exit,
        worker_heartbeat_fn=lambda s: HEARTBEAT_DIR / f"{_safe_name(worker_key(s))}.json",
    )
    try:
        sup.run(interval=5.0)
    except KeyboardInterrupt: print("\nStopping …")
    finally:
        sup.stop(timeout=15.0)
        print("Main exiting.")
