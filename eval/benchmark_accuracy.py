#!/usr/bin/env python3
"""
eval/benchmark_accuracy.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Production-faithful Accuracy & False-Alarm Benchmark for SOS Detectors
(Fall Detection, Hand SOS, Pose SOS — EXCLUDING Object Guardian).

Mirrors the exact post-audit pipeline logic of `main.py` & `model_server.py`:
  - CLAHE contrast normalization before YOLO pose + FallGuard posture overlay
  - nms_containment + HungarianTracker (including empty-frame `update([])`)
  - ZoneManager auto-furniture context (so bench resting is not misclassified as a fall)
  - FallDetector + Stage-2 FallSceneVerifier + 10s recovery window
  - HandSOSDetector (3-step Open -> Thumb-in -> Fist, persisted `hand_states[tid] = hs`)
  - HandsOverHeadDetector (Triangle Overhead & Hands Overhead V-shape / Waving)
  - SpatialAlertDeduplicator + per-track cooldowns
"""
import argparse
import concurrent.futures
import json
import math
import os
import sys
import time
from collections import defaultdict, deque
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from detectors.fall_detector import FallDetector
from detectors.hand_sos_detector import HandSOSDetector
from detectors.hands_over_head_detector import HandsOverHeadDetector
from pipeline import ZoneManager, FallSceneVerifier
from tracker import HungarianTracker, SpatialAlertDeduplicator, nms_containment
from utils import preprocess

# ─── Ground Truth for the 7 Multi-Camera Real CCTV Benchmark Videos ──────────
CCTV_7_GROUND_TRUTH: Dict[str, Dict[str, Any]] = {
    "C1-FL1-Lift.avi": {
        "falls": [{"start": 310.0, "end": 335.0, "desc": "Subject falls and remains on floor"}],
        "pose_sos": [
            {"start": 135.0, "end": 148.0, "desc": "Subject performs Hands Overhead V SOS"},
            {"start": 168.0, "end": 188.0, "desc": "Multi-person Hands Overhead V SOS"},
        ],
        "hand_sos": [],
        # Visually verified staged Hand SOS actor tests in lobby (x < 0.60*W); stair hair-touching (x >= 0.60*W) stays FP!
        "staged_hand_sos": [
            {"start": 33.0, "end": 41.5, "max_cx": 0.60, "desc": "Actor performs staged Hand SOS in lift lobby"},
            {"start": 76.0, "end": 83.0, "max_cx": 0.60, "desc": "Actor performs staged Hand SOS in lift lobby"},
        ],
        "negatives": ["Walking out of lift", "Standing idle near buttons", "Luggage handling"],
    },
    "D1-1st-Floor.mp4": {
        "falls": [{"start": 40.0, "end": 55.0, "desc": "Subject trips and falls on walkway"}],
        "pose_sos": [],
        "hand_sos": [],
        "staged_hand_sos": [],
        "negatives": ["Normal corridor walking", "Walking past camera", "Bending forward"],
    },
    "D1-Carpark.mp4": {
        "falls": [],
        "pose_sos": [],
        "hand_sos": [],
        "staged_hand_sos": [
            {"start": 98.0, "end": 108.0, "max_cx": 1.0, "desc": "Actor performs staged Hand SOS in carpark"},
            {"start": 168.0, "end": 178.0, "max_cx": 1.0, "desc": "5 actors perform staged Hand SOS in carpark"},
            {"start": 234.0, "end": 252.0, "max_cx": 1.0, "desc": "Actor performs staged Hand SOS in carpark"},
            {"start": 330.0, "end": 342.0, "max_cx": 1.0, "desc": "Actor performs staged Hand SOS in carpark"},
        ],
        "negatives": [
            "Walking across open carpark",
            "Crouching between vehicles",
            "Bending to open car trunk",
            "Carrying objects",
        ],
    },
    "D1-Stair-FL2 1.mp4": {
        "falls": [{"start": 135.0, "end": 155.0, "desc": "Subject slips and falls on stair landing"}],
        "pose_sos": [],
        "hand_sos": [],
        "staged_hand_sos": [
            {"start": 97.0, "end": 105.0, "max_cx": 1.0, "desc": "3 actors perform staged Hand SOS by stair doorway"},
        ],
        "negatives": [
            "Ascending staircase",
            "Descending staircase (sloped vertical motion)",
            "Pausing on staircase landing",
        ],
    },
    "D1-Stair-FL2 2.mp4": {
        "falls": [],
        "pose_sos": [
            {"start": 15.0, "end": 35.0, "desc": "Subject performs Pose SOS on stairs"},
            {"start": 110.0, "end": 120.0, "desc": "Two actors perform Hands Overhead V SOS by stair doorway"},
        ],
        "hand_sos": [],
        "negatives": ["Fast stair descent", "Turning around stair rail"],
    },
    "E1-Hall 1.mp4": {
        "falls": [{"start": 120.0, "end": 145.0, "desc": "Standing subject collapses on hallway floor"}],
        "pose_sos": [],
        "hand_sos": [],
        "negatives": [
            "Subject resting/reclining on corridor bench",
            "Walking along corridor",
            "Slow crouch near wall",
        ],
    },
    "E1-Hall 2.mp4": {
        "falls": [],
        "pose_sos": [],
        "hand_sos": [],
        "negatives": ["Normal hallway walking", "Entering and exiting rooms", "Brief arm motions"],
    },
}


def _are_both_arms_over_head(kps, conf_thresh: float = 0.25) -> bool:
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
    if wrist_sep < max(18.0, 0.55 * shoulder_w):
        return False
    head_ref = float(nose[1]) if float(nose[2]) >= conf_thresh else (shoulder_y - 15.0)
    return (
        float(l_wr[1]) <= head_ref + 5.0
        and float(r_wr[1]) <= head_ref + 5.0
        and float(l_wr[1]) <= shoulder_y - 12.0
        and float(r_wr[1]) <= shoulder_y - 12.0
    )


class InProcessModelRunner:
    """Exact replica of `model_server.py` inference logic without HTTP/JPEG overhead."""

    def __init__(self, cfg: dict, prefer_device: Optional[str] = None):
        gen = cfg.get("general", {})
        clahe_cfg = cfg.get("clahe", {})
        self.clahe_enabled = bool(clahe_cfg.get("enabled", True))
        self.clahe_clip = float(clahe_cfg.get("clip_limit", 2.0))
        self.clahe_grid = tuple(clahe_cfg.get("tile_grid_size", [8, 8]))

        self.person_conf = float(gen.get("person_conf", 0.30))
        self.fall_pose_conf = float(gen.get("fall_pose_conf", self.person_conf))
        self.object_conf = float(gen.get("object_conf", cfg.get("object_guardian", {}).get("min_confidence", 0.4)))
        self.fall_pose_class_map = {
            int(k): v for k, v in gen.get("fall_pose_class_map", {0: "laying", 1: "standing"}).items()
        }
        self.fall_pose_iou_thresh = float(cfg.get("fall", {}).get("fall_pose_iou_thresh", 0.3))
        self.fall_pose_containment = bool(cfg.get("fall", {}).get("fall_pose_containment_fallback", True))

        # Match model_server.py default device (CUDA on Linux GPU, CPU on macOS to avoid PyTorch MPS NMS 2.05s timeouts)
        if prefer_device:
            self.device = prefer_device
        elif torch.cuda.is_available():
            self.device = "cuda"
        else:
            self.device = "cpu"

        pose_path = str((ROOT / gen.get("yolo_model", "models/yolov8m-pose.pt")).resolve())
        obj_path = str((ROOT / gen.get("object_model", "models/yolov8n.pt")).resolve())
        fp_rel = gen.get("fall_pose_model")
        fp_path = str((ROOT / fp_rel).resolve()) if fp_rel else ""

        self.yolo_pose = YOLO(pose_path)
        self.yolo_obj = YOLO(obj_path) if Path(obj_path).exists() else None
        self.obj_names = self.yolo_obj.names if self.yolo_obj else {}
        self.yolo_fall_pose = YOLO(fp_path) if (fp_path and Path(fp_path).exists()) else None

        # Verify MPS works cleanly on pose head; fallback to CPU if any runtime issue
        if self.device == "mps":
            try:
                dummy = np.zeros((320, 320, 3), dtype=np.uint8)
                self.yolo_pose(dummy, conf=0.5, classes=[0], device="mps", verbose=False)
            except Exception as e:
                print(f"[runner] MPS pose sanity check failed ({e}) -> falling back to CPU")
                self.device = "cpu"

    def _apply_clahe(self, frame: np.ndarray) -> np.ndarray:
        if not self.clahe_enabled:
            return frame
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        clahe = cv2.createCLAHE(clipLimit=self.clahe_clip, tileGridSize=self.clahe_grid)
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    def _extract_pose_dets(self, results, h: int, w: int, with_posture: bool = False) -> List[Dict[str, Any]]:
        people = []
        if not results or results[0].boxes is None:
            return people
        boxes = results[0].boxes
        kpts = getattr(results[0], "keypoints", None)
        xy = boxes.xyxy.cpu().numpy() if boxes.xyxy is not None else []
        confs = boxes.conf.cpu().numpy().tolist() if boxes.conf is not None else []
        classes = boxes.cls.cpu().numpy().astype(int).tolist() if (with_posture and boxes.cls is not None) else None

        kpts_all = []
        if kpts is not None and getattr(kpts, "data", None) is not None:
            karr = kpts.data.cpu().numpy()
            for kp in karr:
                kp_list = []
                for x, y, c in kp:
                    if 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0:
                        kp_list.append([float(x * w), float(y * h), float(c)])
                    else:
                        kp_list.append([float(x), float(y), float(c)])
                kpts_all.append(kp_list)

        for i_box, box in enumerate(xy.tolist() if hasattr(xy, "tolist") else xy):
            x1, y1, x2, y2 = [float(v) for v in box]
            conf = float(confs[i_box]) if i_box < len(confs) else 0.0
            kp = kpts_all[i_box] if i_box < len(kpts_all) else []
            person: Dict[str, Any] = {"bbox": [x1, y1, x2, y2], "conf": conf, "keypoints": kp}
            if with_posture and classes is not None and i_box < len(classes):
                cls_id = classes[i_box]
                person["posture_class"] = self.fall_pose_class_map.get(cls_id, str(cls_id))
                person["posture_conf"] = conf
            people.append(person)
        return people

    def detect_frame(self, raw_frame: np.ndarray, run_furniture_obj: bool = True) -> Tuple[List[dict], List[dict]]:
        h, w = raw_frame.shape[:2]
        frame = self._apply_clahe(raw_frame)

        res_pose = self.yolo_pose(frame, conf=self.person_conf, classes=[0], device=self.device, verbose=False)
        people = self._extract_pose_dets(res_pose, h, w, with_posture=False)

        if self.yolo_fall_pose is not None and people:
            fp_res = self.yolo_fall_pose(frame, conf=self.fall_pose_conf, device=self.device, verbose=False)
            fp_dets = self._extract_pose_dets(fp_res, h, w, with_posture=True)
            for person in people:
                best_iou, best_fp = 0.0, None
                px1, py1, px2, py2 = person["bbox"]
                for fp in fp_dets:
                    fx1, fy1, fx2, fy2 = fp["bbox"]
                    ix1, iy1 = max(px1, fx1), max(py1, fy1)
                    ix2, iy2 = min(px2, fx2), min(py2, fy2)
                    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                    area_p = max(1e-6, (px2 - px1) * (py2 - py1))
                    area_f = max(1e-6, (fx2 - fx1) * (fy2 - fy1))
                    iou = inter / (area_p + area_f - inter)
                    if iou > best_iou:
                        best_iou, best_fp = iou, fp
                if best_fp is not None and best_iou >= self.fall_pose_iou_thresh:
                    person["posture_class"] = best_fp.get("posture_class")
                    person["posture_conf"] = best_fp.get("posture_conf", 0.0)
                elif best_fp is not None and self.fall_pose_containment:
                    fxc = (best_fp["bbox"][0] + best_fp["bbox"][2]) / 2.0
                    fyc = (best_fp["bbox"][1] + best_fp["bbox"][3]) / 2.0
                    if px1 <= fxc <= px2 and py1 <= fyc <= py2:
                        person["posture_class"] = best_fp.get("posture_class")
                        person["posture_conf"] = best_fp.get("posture_conf", 0.0)

        objects = []
        # Furniture context ONLY (bench/chair/couch/bed for FallDetector); ObjectGuardian is NOT run
        if run_furniture_obj and self.yolo_obj is not None and people:
            res_obj = self.yolo_obj(frame, conf=self.object_conf, device=self.device, verbose=False)
            if res_obj and res_obj[0].boxes is not None:
                boxes = res_obj[0].boxes
                xy = boxes.xyxy.cpu().numpy() if boxes.xyxy is not None else []
                confs = boxes.conf.cpu().numpy().tolist() if boxes.conf is not None else []
                classes = boxes.cls.cpu().numpy().astype(int).tolist() if boxes.cls is not None else []
                for i_box, box in enumerate(xy.tolist() if hasattr(xy, "tolist") else xy):
                    cls_id = classes[i_box] if i_box < len(classes) else -1
                    if cls_id == 0:
                        continue
                    cname = self.obj_names.get(cls_id, str(cls_id))
                    if cname.lower() in ZoneManager.FURNITURE_COCO_CLASSES:
                        objects.append({
                            "bbox": [float(v) for v in box],
                            "conf": float(confs[i_box]) if i_box < len(confs) else 0.0,
                            "confidence": float(confs[i_box]) if i_box < len(confs) else 0.0,
                            "class_name": cname,
                        })
        return people, objects


def save_box_snap(path: Path, frame: np.ndarray, bbox: list, label: str, color: tuple) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = frame.copy()
    x1, y1, x2, y2 = [int(v) for v in bbox]
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)
    (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
    cv2.rectangle(img, (x1, max(0, y1 - lh - 10)), (min(img.shape[1] - 1, x1 + lw + 10), y1), color, -1)
    cv2.putText(img, label, (x1 + 5, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite(str(path), img, [int(cv2.IMWRITE_JPEG_QUALITY), 88])


def run_video_pipeline(
    video_path: Path,
    cfg: dict,
    runner: Optional[InProcessModelRunner],
    snap_root: Path,
    frame_skip: int = 1,
    cache_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run exact production Fall + Hand SOS + Pose SOS pipeline on a single video."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {"video": video_path.name, "error": "cannot_open", "duration_s": 0.0, "events": [], "stage1_falls": []}

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    if fps <= 1.0 or fps > 240.0:
        fps = 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    W, H = 1920, 1080

    gen = cfg.get("general", {})
    fall_cfg = cfg.get("fall", {})
    hand_cfg = cfg.get("hand_sos", {})
    pose_cfg = cfg.get("hands_over_head", {})
    stream_cfg = cfg.get("streaming", {})
    sampling_fps = stream_cfg.get("fps", 10)
    tracker_max_lost = int(gen.get("tracker_max_lost", max(15, int(sampling_fps * 1.5))))

    tracker = HungarianTracker(frame_w=W, frame_h=H, max_lost=tracker_max_lost,
                               iou_thresh=float(gen.get("tracker_iou_thresh", 0.25)),
                               max_dist_norm=float(gen.get("tracker_center_dist_norm", 0.12)))
    zones = ZoneManager(cam_id=video_path.stem, db=None)
    spatial_dedup = SpatialAlertDeduplicator(radius_norm=0.12, default_cooldown_sec=30.0)
    fall_d = FallDetector(fall_cfg)
    hand_d = HandSOSDetector(hand_cfg)
    head_d = HandsOverHeadDetector(pose_cfg)

    hand_states: Dict[int, int] = {}
    hand_side_states: Dict[int, Dict[str, int]] = {}
    hand_side_miss: Dict[int, Dict[str, int]] = {}
    hand_side_step_time: Dict[int, Dict[str, float]] = {}
    hand_side_consec3: Dict[int, Dict[str, int]] = {}
    track_pos_hist: Dict[int, deque] = {}
    hand_miss: Dict[int, int] = {}
    hand_first_seen: Dict[int, float] = {}
    hand_consec3: Dict[int, int] = {}
    hand_step_time: Dict[int, float] = {}
    hand_temporal_window = max(1, int(hand_cfg.get("temporal_window", 10)))
    hand_temporal_thresh = min(1.0, max(0.0, float(hand_cfg.get("temporal_threshold", 0.20))))
    hand_temporal_hits_req = max(1, math.ceil(hand_temporal_window * hand_temporal_thresh))
    hand_min_bbox_area = max(0.0, float(hand_cfg.get("min_hand_bbox_area_norm", 0.0)))
    hand_min_track_age = max(0.0, float(hand_cfg.get("min_track_age_seconds", 0.8)))
    hand_cooldown = max(0.0, float(hand_cfg.get("cooldown_seconds", 30)))
    pose_cooldown = max(0.0, float(pose_cfg.get("cooldown_seconds", 30)))
    min_consec3 = max(1, int(hand_cfg.get("min_consec_sos_frames", 1)))
    hand_recent_sos = defaultdict(lambda: deque(maxlen=hand_temporal_window))
    GRACE_FRAMES = 8

    _hand_last_ts: Dict[int, float] = {}
    _pose_last_ts: Dict[int, float] = {}
    hand_step_log: Dict[Tuple[int, str], Dict[int, float]] = {}  # (tid, side) -> {step: time entered}
    _fall_last_ts: Dict[int, float] = {}
    _stage1_fall_logged: Dict[int, float] = {}
    hand_ev: Dict[int, bool] = {}
    fall_ev: Dict[int, bool] = {}
    track_prev_center: Dict[int, Tuple[float, float, float]] = {}

    FALL_CONFIRM_S = float(fall_cfg.get("confirm_seconds", 4.0))
    FALL_HYST = float(fall_cfg.get("fall_hysteresis_factor", 2.0))
    FALL_COOLDOWN_S = float(fall_cfg.get("cooldown_seconds", 60))
    FALL_DISPATCH_DELAY = float(fall_cfg.get("dispatch_delay_seconds", 10.0))

    fall_first_down_ts: Dict[int, float] = {}
    active_fall_alerts: Dict[int, dict] = {}
    lost_fall_alerts: List[dict] = []
    fall_stand_count: Dict[int, int] = {}

    events: List[Dict[str, Any]] = []
    stage1_falls: List[Dict[str, Any]] = []
    max_hand_state_seen = 0

    frame_idx = 0
    t0 = time.time()
    snap_dir = snap_root / video_path.stem

    cached_frames: Optional[Dict[int, Tuple[List[dict], List[dict]]]] = None
    cache_file: Optional[Path] = None
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file = cache_dir / f"{video_path.name}.skip{frame_skip}.json"
        if cache_file.exists():
            try:
                raw_c = json.loads(cache_file.read_text(encoding="utf-8"))
                cached_frames = {int(k): (v[0], v[1]) for k, v in raw_c.items()}
            except Exception:
                cached_frames = None
    new_cache: Dict[str, Any] = {}

    while True:
        ret, raw = cap.read()
        if not ret:
            break
        frame_idx += 1
        if frame_skip > 1 and (frame_idx % frame_skip) != 0:
            continue

        frame_ts = frame_idx / fps
        frame = preprocess(raw, W, H)
        clean_frame = frame.copy()
        h, w = frame.shape[:2]

        # Furniture objects only need refresh every 5 processed frames (benches/beds don't move)
        if cached_frames is not None and frame_idx in cached_frames:
            pdets_raw, odets = cached_frames[frame_idx]
        else:
            assert runner is not None
            pdets_raw, odets = runner.detect_frame(frame, run_furniture_obj=(frame_idx % 5 == 1))
            if cache_file is not None:
                new_cache[str(frame_idx)] = [pdets_raw, odets]
        if pdets_raw:
            pdets = nms_containment(pdets_raw)
            assigned = tracker.update(pdets)
        else:
            tracker.update([])
            assigned = []

        zones.update_auto_furniture(
            odets, w, h, person_bboxes=[d["bbox"] for d in assigned] if assigned else None,
            now=frame_ts,
        )

        # Unconditional per-frame track cleanup (mirrors fixed main.py)
        alive = set(tracker.tracks.keys())
        known_tracks = (
            set(fall_d._was_upright.keys())
            | set(fall_d._since.keys())
            | set(fall_d._hist.keys())
            | set(hand_states.keys())
            | set(head_d._since.keys())
            | set(active_fall_alerts.keys())
            | set(fall_ev.keys())
            | set(track_prev_center.keys())
            | set(_fall_last_ts.keys())
        )
        for tid in (known_tracks - alive):
            fall_d.cleanup_track(tid)
            head_d.cleanup_track(tid)
            if tid in active_fall_alerts:
                af = active_fall_alerts.pop(tid)
                if not af.get("recovered"):
                    af["lost_ts"] = frame_ts
                    af["old_tid"] = tid
                    lost_fall_alerts.append(af)
            fall_first_down_ts.pop(tid, None)
            fall_stand_count.pop(tid, None)
            for d in (
                hand_states, hand_side_states, hand_side_miss, hand_side_step_time,
                hand_side_consec3, track_pos_hist, hand_miss, hand_ev, fall_ev, hand_first_seen,
                hand_consec3, _hand_last_ts, _pose_last_ts, hand_step_time,
                track_prev_center, _fall_last_ts, _stage1_fall_logged,
            ):
                d.pop(tid, None)
            hand_recent_sos.pop(tid, None)

        all_bboxes = [d["bbox"] for d in assigned]
        visible_tids = {int(d["track_id"]) for d in assigned}

        for det in assigned:
            bbox = det["bbox"]
            conf = float(det.get("conf", 0.0))
            tid = int(det["track_id"])
            kp = np.array(det.get("keypoints", []))
            if kp.size == 0:
                continue
            posture_class = det.get("posture_class")
            posture_conf = float(det.get("posture_conf", 0.0))

            x1, y1, x2, y2 = bbox
            cx, cy = (x1 + x2) / 2.0 / max(1, w), (y1 + y2) / 2.0 / max(1, h)
            in_fall_zone = zones.in_zone(cx, cy, detector_type="fall")
            in_pose_zone = zones.in_zone(cx, cy, detector_type="pose_sos")
            in_hand_zone = zones.in_zone(cx, cy, detector_type="hand_sos")
            if not (in_fall_zone or in_pose_zone or in_hand_zone):
                continue

            if in_fall_zone:
                fr = fall_d.process(
                    tid, kp, bbox, h, w,
                    posture_class=posture_class,
                    posture_conf=posture_conf,
                    timestamp=frame_ts,
                    on_furniture=bool(zones.furniture_at(kp, bbox, w, h)),
                )
            else:
                fr = {"is_fallen": False, "danger_lying": False, "is_critical": False}

            now_t = frame_ts
            prev_c = track_prev_center.get(tid)
            track_prev_center[tid] = (cx, cy, now_t)
            phist = track_pos_hist.setdefault(tid, deque(maxlen=40))
            phist.append((cx, cy, now_t))
            while len(phist) > 2 and (now_t - phist[0][2]) > 1.25:
                phist.popleft()
            vel_norm_s = 0.0
            if len(phist) >= 2 and (now_t - phist[0][2]) >= 0.65:
                dt_w = max(1e-3, now_t - phist[0][2])
                vel_norm_s = (((cx - phist[0][0]) ** 2 + (cy - phist[0][1]) ** 2) ** 0.5) / dt_w

            # Spatial re-link
            if tid not in active_fall_alerts and lost_fall_alerts:
                for idx_laf, laf in enumerate(lost_fall_alerts):
                    dist_laf = ((cx - laf.get("last_cx", -1.0)) ** 2 + (cy - laf.get("last_cy", -1.0)) ** 2) ** 0.5
                    if dist_laf <= 0.18:
                        active_fall_alerts[tid] = laf
                        fall_ev[tid] = True
                        _fall_last_ts[tid] = now_t
                        lost_fall_alerts.pop(idx_laf)
                        break

            # Post-alert recovery check
            if tid in active_fall_alerts:
                af = active_fall_alerts[tid]
                af.update(last_bbox=bbox, last_cx=cx, last_cy=cy, last_seen_ts=now_t)
                is_standing_now = (
                    not fr.get("is_down")
                    and not fr.get("is_fallen")
                    and (float(fr.get("spine_angle", 0) or 0) >= 50.0 or fr.get("is_sitting") or fr.get("is_crouching"))
                )
                if is_standing_now:
                    fall_stand_count[tid] = fall_stand_count.get(tid, 0) + 1
                    if fall_stand_count[tid] >= 3 and not af.get("recovered"):
                        af["recovered"] = True
                else:
                    fall_stand_count[tid] = 0

            both_overhead = _are_both_arms_over_head(kp)
            is_lying = (
                posture_class == "laying"
                or fr.get("is_fallen")
                or fr.get("danger_lying")
                or (fr.get("spine_angle") is not None and float(fr.get("spine_angle")) < 40.0)
                or (fr.get("bbox_ratio") is not None and float(fr.get("bbox_ratio")) > 1.2)
            )
            recently_fallen = (now_t - _fall_last_ts.get(tid, -1e9)) < 25.0
            is_moving_fast = vel_norm_s > 0.085

            head_res = {}
            if (
                in_pose_zone
                and not fall_ev.get(tid)
                and not is_lying
                and not is_moving_fast
                and not (fr.get("is_fallen") or fr.get("danger_lying"))
            ):
                head_res = head_d.process(tid, kp, h, w, timestamp=now_t)

            # ── Hand SOS (exact fixed main.py logic) ──
            hs = 0
            if both_overhead or fall_ev.get(tid) or is_lying or recently_fallen or is_moving_fast:
                hand_states[tid] = 0
                hand_side_states[tid] = {"left": 0, "right": 0}
                hand_side_consec3[tid] = {"left": 0, "right": 0}
                hand_consec3[tid] = 0
                hand_recent_sos[tid].clear()
            else:
                if tid not in hand_first_seen:
                    hand_first_seen[tid] = now_t
                bbox_h = max(0.0, y2 - y1)
                bbox_area_norm = (max(0.0, x2 - x1) * bbox_h) / max(1.0, float(w * h))
                track_age_sec = now_t - hand_first_seen[tid]
                hand_eligible = (
                    in_hand_zone
                    and conf >= 0.25
                    and bbox_h >= 0.14 * float(h)
                    and bbox_area_norm >= hand_min_bbox_area
                    and track_age_sec >= hand_min_track_age
                )
                side_states = hand_side_states.setdefault(tid, {"left": 0, "right": 0})
                side_miss = hand_side_miss.setdefault(tid, {"left": 0, "right": 0})
                side_t = hand_side_step_time.setdefault(tid, {"left": now_t, "right": now_t})
                side_c3 = hand_side_consec3.setdefault(tid, {"left": 0, "right": 0})
                by_side = {}
                if hand_eligible:
                    try:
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
                        if cur_s > prev_s:
                            hand_step_log.setdefault((tid, sname), {})[cur_s] = now_t
                        if cur_s == 0:
                            hand_step_log.pop((tid, sname), None)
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
                if hs > max_hand_state_seen:
                    max_hand_state_seen = hs
                hand_consec3[tid] = max(side_c3["left"], side_c3["right"])
                has_live_sos_fist = bool(hs == 3 and hand_consec3[tid] >= min_consec3)
                is_sos_frame = bool(hand_eligible and has_live_sos_fist)
                recent_sos = hand_recent_sos[tid]
                recent_sos.append(is_sos_frame)
                sos_hits = sum(1 for ok in recent_sos if ok)
                sos_confirmed = len(recent_sos) >= hand_temporal_hits_req and sos_hits >= hand_temporal_hits_req

                if sos_confirmed and not fall_ev.get(tid) and not is_lying and not recently_fallen:
                    can_emit = (now_t - _hand_last_ts.get(tid, -1e9)) >= hand_cooldown
                    if (
                        can_emit
                        and not hand_ev.get(tid)
                        and not spatial_dedup.should_suppress("hand_sos", cx, cy, now_t, cooldown_sec=hand_cooldown, track_id=tid, visible_tids=visible_tids)
                    ):
                        is_pose_fused = bool(
                            head_res.get("time_held", 0.0) >= 1.0
                            or (now_t - _pose_last_ts.get(tid, -1e9)) < 10.0
                        )
                        lbl = f"HAND SOS [tid={tid}]" + (" Multi-Modal" if is_pose_fused else "")
                        snap_file = snap_dir / f"hand_sos_tid{tid}_{int(now_t)}s.jpg"
                        save_box_snap(snap_file, clean_frame, bbox, lbl, (0, 255, 0))
                        events.append({
                            "video": video_path.name,
                            "timestamp_sec": round(now_t, 2),
                            "event_type": "Gesture",
                            "sub_type": "hand_sos",
                            "label": lbl,
                            "track_id": tid,
                            "center": [round(cx, 4), round(cy, 4)],  # normalized, for label regions
                            "confidence": round(max(conf, 0.98 if is_pose_fused else 0.90), 2),
                            "person_confidence": round(conf, 2),
                            "cx": round(cx, 4),
                            "snapshot": str(snap_file),
                            "features": _hand_sos_features(kp, h, w, side_c3, hand_step_log, tid, now_t),
                        })
                        _hand_last_ts[tid] = now_t
                        if is_pose_fused:
                            _pose_last_ts[tid] = now_t
                        hand_states[tid] = 0
                        hand_side_states[tid] = {"left": 0, "right": 0}
                        hand_side_consec3[tid] = {"left": 0, "right": 0}
                        hand_consec3[tid] = 0
                        hand_recent_sos[tid].clear()
                        hand_ev[tid] = True
                else:
                    if not sos_confirmed:
                        hand_ev[tid] = False

            # ── Pose SOS (exact fixed main.py logic) ──
            if in_pose_zone and not fall_ev.get(tid) and not (fr.get("is_fallen") or fr.get("danger_lying")):
                can_emit_pose = (now_t - _pose_last_ts.get(tid, -1e9)) >= pose_cooldown
                hand_recently_emitted = (now_t - _hand_last_ts.get(tid, -1e9)) < 3.0
                if (
                    head_res.get("triggered")
                    and can_emit_pose
                    and not hand_recently_emitted
                    and not spatial_dedup.should_suppress("pose_sos", cx, cy, now_t, cooldown_sec=pose_cooldown, track_id=tid, visible_tids=visible_tids)
                ):
                    is_hand_co = bool(hs >= 1 or hand_consec3.get(tid, 0) >= 1)
                    held_s = head_res.get("time_held", 0.0)
                    g_opt = head_res.get("gesture_option", "hands_overhead_v")
                    g_name = "Triangle Overhead" if g_opt == "triangle_overhead" else "Hands Overhead (V)"
                    lbl = f"GESTURE SOS [tid={tid}] {g_name} held={held_s:.1f}s"
                    snap_file = snap_dir / f"pose_sos_tid{tid}_{int(now_t)}s.jpg"
                    save_box_snap(snap_file, clean_frame, bbox, lbl, (0, 165, 255))
                    events.append({
                        "video": video_path.name,
                        "timestamp_sec": round(now_t, 2),
                        "event_type": "Gesture",
                        "sub_type": "pose_sos",
                        "gesture_option": g_opt,
                        "label": lbl,
                        "track_id": tid,
                        "center": [round(cx, 4), round(cy, 4)],  # normalized, for label regions
                        "confidence": float(head_res.get("event_confidence") or 0.90),
                        "person_confidence": round(conf, 2),
                        "snapshot": str(snap_file),
                    })
                    _pose_last_ts[tid] = now_t
                    head_d.mark_triggered(tid, now_t)
                    if is_hand_co:
                        _hand_last_ts[tid] = now_t

            # ── Fall Detection + Stage-2 Verifier + 10s Dispatch Timeline ──
            scene_verified = FallSceneVerifier.verify_fall_candidate(tid, fr, kp, bbox, all_bboxes, w, h)
            esc = fr.get("danger_lying") and not fr.get("recovered_quickly") and scene_verified
            is_critical = fr.get("is_critical") and not fr.get("recovered_quickly") and scene_verified
            is_confirmed = (fr.get("is_fallen") or esc) and not fr.get("recovered_quickly") and scene_verified
            is_down = fr.get("is_down", False)

            if is_critical or is_confirmed:
                fall_stand_count[tid] = 0
                if tid not in fall_first_down_ts:
                    fall_first_down_ts[tid] = fr.get("ground_time") or (now_t - 4.0)
                if tid not in _stage1_fall_logged or (now_t - _stage1_fall_logged[tid]) >= FALL_COOLDOWN_S:
                    _stage1_fall_logged[tid] = now_t
                    stage1_falls.append({
                        "video": video_path.name,
                        "timestamp_sec": round(now_t, 2),
                        "track_id": tid,
                        "center": [round(cx, 4), round(cy, 4)],  # normalized, for label regions
                        "spine_angle": fr.get("spine_angle"),
                        "bbox_ratio": fr.get("bbox_ratio"),
                    })

                time_down_total = max(now_t - fall_first_down_ts[tid], (fr.get("time_lying") or 0.0) + 4.0)
                should_dispatch_fall = (time_down_total >= FALL_DISPATCH_DELAY) or is_critical
                if should_dispatch_fall:
                    prev_ts = _fall_last_ts.get(tid)
                    dedup_win = max(FALL_CONFIRM_S * FALL_HYST, FALL_COOLDOWN_S)
                    is_flap = bool(prev_ts is not None and (now_t - prev_ts) < dedup_win)
                    if is_flap or fall_ev.get(tid):
                        fall_ev[tid] = True
                    elif spatial_dedup.should_suppress("fall", cx, cy, now_t, cooldown_sec=dedup_win, track_id=tid, visible_tids=visible_tids):
                        fall_ev[tid] = True
                    else:
                        ev_conf = fr.get("event_confidence") or (0.95 if is_critical else 0.88)
                        lbl = f"FALL [tid={tid}] {fr.get('spine_angle', 0.0):.0f}deg down={time_down_total:.1f}s"
                        snap_file = snap_dir / f"fall_tid{tid}_{int(now_t)}s.jpg"
                        save_box_snap(snap_file, clean_frame, bbox, lbl, (0, 0, 255))
                        events.append({
                            "video": video_path.name,
                            "timestamp_sec": round(now_t, 2),
                            "event_type": "Fall",
                            "sub_type": "fall",
                            "label": lbl,
                            "track_id": tid,
                            "center": [round(cx, 4), round(cy, 4)],  # normalized, for label regions
                            "confidence": round(float(ev_conf), 2),
                            "person_confidence": round(conf, 2),
                            "snapshot": str(snap_file),
                        })
                        _fall_last_ts[tid] = now_t
                        fall_ev[tid] = True
                        active_fall_alerts[tid] = {
                            "alert_ts": now_t,
                            "recovered": False,
                            "last_bbox": bbox,
                            "last_cx": cx,
                            "last_cy": cy,
                            "last_seen_ts": now_t,
                        }
            else:
                is_recovery_stand = bool(
                    fr.get("recovered_quickly")
                    or fr.get("is_sitting")
                    or (not is_down and not fr.get("is_fallen") and float(fr.get("spine_angle", 0) or 0) >= 60.0)
                )
                if is_recovery_stand:
                    rec_c = fall_stand_count.get(tid, 0) + 1
                    fall_stand_count[tid] = rec_c
                    if rec_c >= 2 or fr.get("is_seated_resting"):
                        fall_first_down_ts.pop(tid, None)
                if fall_ev.get(tid) and not fr.get("is_fallen"):
                    fall_ev[tid] = False
                if fr.get("is_seated_resting"):
                    fall_first_down_ts.pop(tid, None)

    cap.release()
    hand_d.release()
    if cache_file is not None and cached_frames is None and new_cache:
        try:
            cache_file.write_text(json.dumps(new_cache), encoding="utf-8")
        except Exception:
            pass
    duration_s = (frame_idx / fps) if frame_idx > 0 else 0.0
    elapsed_s = time.time() - t0
    print(
        f"[DONE] {video_path.name:<22} | dur={duration_s:6.1f}s | proc={elapsed_s:5.1f}s "
        f"({frame_idx / max(1e-3, elapsed_s):4.1f} fps) | alerts={len(events)} "
        f"(stage1_falls={len(stage1_falls)}, max_hand_step={max_hand_state_seen})"
    )
    return {
        "video": video_path.name,
        "duration_s": round(duration_s, 2),
        "frames": frame_idx,
        "proc_seconds": round(elapsed_s, 2),
        "max_hand_step": max_hand_state_seen,
        "events": events,
        "stage1_falls": stage1_falls,
    }


def _eval_worker(args_tuple):
    vpath_str, cfg, snap_root_str, frame_skip, cache_dir_str = args_tuple
    os.environ["OPENCV_FFMPEG_LOGLEVEL"] = "-8"
    os.environ["GLOG_minloglevel"] = "2"
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
    torch.set_num_threads(2)
    cdir = Path(cache_dir_str) if cache_dir_str else None
    cfile = (cdir / f"{Path(vpath_str).name}.skip{frame_skip}.json") if cdir else None
    runner = None if (cfile and cfile.exists()) else InProcessModelRunner(cfg, prefer_device="cpu")
    return run_video_pipeline(Path(vpath_str), cfg, runner, Path(snap_root_str), frame_skip=frame_skip, cache_dir=cdir)


def score_cctv_7(results_by_name: Dict[str, dict]) -> Dict[str, Any]:
    metrics = {
        "Fall": {"TP": 0, "FP": 0, "FN": 0, "TN": 0},
        "Pose_SOS": {"TP": 0, "FP": 0, "FN": 0, "TN": 0},
        "Hand_SOS": {"TP": 0, "FP": 0, "FN": 0, "TN": 0},
    }
    chronology = []
    total_duration_s = 0.0

    for vname, gt in CCTV_7_GROUND_TRUTH.items():
        r = results_by_name.get(vname)
        if not r or r.get("error"):
            continue
        total_duration_s += r.get("duration_s", 0.0)
        evs = r.get("events", [])

        # 1. Fall
        det_falls = [e for e in evs if e["sub_type"] == "fall"]
        matched_f = set()
        for e in det_falls:
            t = e["timestamp_sec"]
            hit = False
            for idx, exp in enumerate(gt["falls"]):
                if (exp["start"] - 2.0) <= t <= (exp["end"] + 5.0):
                    hit = True
                    matched_f.add(idx)
                    chronology.append({"video": vname, "detector": "Fall", "verdict": "TP", "t": t, "label": e["label"], "note": exp["desc"]})
                    break
            if not hit:
                metrics["Fall"]["FP"] += 1
                chronology.append({"video": vname, "detector": "Fall", "verdict": "FP", "t": t, "label": e["label"], "note": "Unexpected fall alert"})
        metrics["Fall"]["TP"] += len(matched_f)
        for idx, exp in enumerate(gt["falls"]):
            if idx not in matched_f:
                metrics["Fall"]["FN"] += 1
                chronology.append({"video": vname, "detector": "Fall", "verdict": "FN", "t": exp["start"], "label": "-", "note": f"MISSED: {exp['desc']}"})

        # 2. Pose SOS
        det_pose = [e for e in evs if e["sub_type"] == "pose_sos"]
        matched_p = set()
        for e in det_pose:
            t = e["timestamp_sec"]
            hit = False
            for idx, exp in enumerate(gt["pose_sos"]):
                if (exp["start"] - 2.0) <= t <= (exp["end"] + 5.0):
                    hit = True
                    matched_p.add(idx)
                    chronology.append({"video": vname, "detector": "Pose_SOS", "verdict": "TP", "t": t, "label": e["label"], "note": exp["desc"]})
                    break
            if not hit:
                metrics["Pose_SOS"]["FP"] += 1
                chronology.append({"video": vname, "detector": "Pose_SOS", "verdict": "FP", "t": t, "label": e["label"], "note": "Unexpected pose SOS alert"})
        metrics["Pose_SOS"]["TP"] += len(matched_p)
        for idx, exp in enumerate(gt["pose_sos"]):
            if idx not in matched_p:
                metrics["Pose_SOS"]["FN"] += 1
                chronology.append({"video": vname, "detector": "Pose_SOS", "verdict": "FN", "t": exp["start"], "label": "-", "note": f"MISSED: {exp['desc']}"})

        # 3. Hand SOS (check visually verified staged actor tests first; any other Hand SOS alert is an FP)
        det_hand = [e for e in evs if e["sub_type"] == "hand_sos"]
        staged_windows = gt.get("staged_hand_sos", [])
        matched_staged = set()
        for e in det_hand:
            t = e["timestamp_sec"]
            ecx = float(e.get("cx", 0.5))
            staged_hit = False
            for idx_s, sw in enumerate(staged_windows):
                # +2.0s tolerance for temporal-confirmation latency (alert fires after 3-of-10 fist frames)
                if sw["start"] <= t <= (sw["end"] + 2.0) and ecx <= float(sw.get("max_cx", 1.0)):
                    staged_hit = True
                    matched_staged.add(idx_s)
                    chronology.append({
                        "video": vname,
                        "detector": "Hand_SOS",
                        "verdict": "TP",
                        "t": t,
                        "label": e["label"],
                        "note": sw["desc"],
                    })
                    break
            if not staged_hit:
                metrics["Hand_SOS"]["FP"] += 1
                chronology.append({"video": vname, "detector": "Hand_SOS", "verdict": "FP", "t": t, "label": e["label"], "note": "Unexpected hand SOS alert"})
        metrics["Hand_SOS"]["TP"] += len(matched_staged)

        neg_cnt = len(gt["negatives"])
        metrics["Fall"]["TN"] += neg_cnt
        metrics["Pose_SOS"]["TN"] += neg_cnt
        metrics["Hand_SOS"]["TN"] += neg_cnt

    return {"metrics": metrics, "chronology": chronology, "total_duration_s": round(total_duration_s, 1)}


def score_labeled_clips(results_by_name: Dict[str, dict], labels_dir: Path) -> Dict[str, Any]:
    """Score labeled clips in `eval/labels/*.json` (ignoring `object_left` / `object_theft` events,
    while treating `obj_*.avi` clips as hard-negative footage for Fall/Hand/Pose SOS!)."""
    metrics = {
        "Fall_10s_Dispatch": {"TP": 0, "FP": 0, "FN": 0},
        "Fall_4s_Stage1": {"TP": 0, "FP": 0, "FN": 0},
        "Hand_SOS": {"TP": 0, "FP": 0, "FN": 0},
        "Pose_SOS": {"TP": 0, "FP": 0, "FN": 0},
    }
    details = []
    total_duration_s = 0.0

    label_map: Dict[str, List[dict]] = {}
    for lf in sorted(labels_dir.glob("*.json")):
        if lf.name == "example.json":
            continue
        data = json.loads(lf.read_text(encoding="utf-8"))
        vname = data.get("video")
        if vname:
            # Exclude object_left / object_theft from GT — keep only fall / hand_sos / pose_sos
            evs = [
                e for e in data.get("events", [])
                if e.get("event_type") in ("fall", "hand_sos", "pose_sos")
            ]
            label_map[vname] = evs

    for vname, r in sorted(results_by_name.items()):
        if r.get("error"):
            continue
        # If clip is in eval_videos (e.g. fall6.mp4 without JSON), only score clips with known GT or obj_* hard negatives
        if vname not in label_map:
            continue
        total_duration_s += r.get("duration_s", 0.0)
        gt_evs = label_map[vname]
        gt_falls = [e for e in gt_evs if e["event_type"] == "fall"]
        gt_hands = [e for e in gt_evs if e["event_type"] == "hand_sos"]
        gt_poses = [e for e in gt_evs if e["event_type"] == "pose_sos"]

        evs = r.get("events", [])
        det_falls = [e for e in evs if e["sub_type"] == "fall"]
        det_s1_falls = r.get("stage1_falls", [])
        det_hands = [e for e in evs if e["sub_type"] == "hand_sos"]
        det_poses = [e for e in evs if e["sub_type"] == "pose_sos"]

        # 1a. Fall 10s Dispatch
        mf10 = set()
        for e in det_falls:
            t = e["timestamp_sec"]
            hit = False
            for i, g in enumerate(gt_falls):
                if (g["start_sec"] - 2.0) <= t <= (g["end_sec"] + 12.0):
                    hit = True
                    mf10.add(i)
                    break
            if not hit:
                metrics["Fall_10s_Dispatch"]["FP"] += 1
                details.append({"video": vname, "detector": "Fall_10s", "verdict": "FP", "t": t, "note": e["label"]})
            else:
                details.append({"video": vname, "detector": "Fall_10s", "verdict": "TP", "t": t, "note": e["label"]})
        metrics["Fall_10s_Dispatch"]["TP"] += len(mf10)
        for i, g in enumerate(gt_falls):
            if i not in mf10:
                metrics["Fall_10s_Dispatch"]["FN"] += 1
                details.append({
                    "video": vname,
                    "detector": "Fall_10s",
                    "verdict": "FN",
                    "t": g["start_sec"],
                    "note": f"Clip dur={r.get('duration_s')}s (GT {g['start_sec']}-{g['end_sec']}s)",
                })

        # 1b. Fall 4s Stage-1 Confirmation (for short clips that end before 10s recovery window)
        mf4 = set()
        for e in det_s1_falls:
            t = e["timestamp_sec"]
            hit = False
            for i, g in enumerate(gt_falls):
                if (g["start_sec"] - 2.0) <= t <= (g["end_sec"] + 6.0):
                    hit = True
                    mf4.add(i)
                    break
            if not hit:
                metrics["Fall_4s_Stage1"]["FP"] += 1
                details.append({"video": vname, "detector": "Fall_4s_Stage1", "verdict": "FP", "t": t, "note": f"angle={e.get('spine_angle')}"})
            else:
                details.append({"video": vname, "detector": "Fall_4s_Stage1", "verdict": "TP", "t": t, "note": f"angle={e.get('spine_angle')}"})
        metrics["Fall_4s_Stage1"]["TP"] += len(mf4)
        for i, g in enumerate(gt_falls):
            if i not in mf4:
                metrics["Fall_4s_Stage1"]["FN"] += 1
                details.append({"video": vname, "detector": "Fall_4s_Stage1", "verdict": "FN", "t": g["start_sec"], "note": f"MISSED Stage-1 ({g['start_sec']}-{g['end_sec']}s)"})

        # 2. Hand SOS
        mh = set()
        for e in det_hands:
            t = e["timestamp_sec"]
            hit = False
            for i, g in enumerate(gt_hands):
                if (g["start_sec"] - 2.0) <= t <= (g["end_sec"] + 6.0):
                    hit = True
                    mh.add(i)
                    break
            if not hit:
                metrics["Hand_SOS"]["FP"] += 1
                details.append({"video": vname, "detector": "Hand_SOS", "verdict": "FP", "t": t, "note": e["label"]})
            else:
                details.append({"video": vname, "detector": "Hand_SOS", "verdict": "TP", "t": t, "note": e["label"]})
        metrics["Hand_SOS"]["TP"] += len(mh)
        for i, g in enumerate(gt_hands):
            if i not in mh:
                metrics["Hand_SOS"]["FN"] += 1
                details.append({
                    "video": vname,
                    "detector": "Hand_SOS",
                    "verdict": "FN",
                    "t": g["start_sec"],
                    "note": f"MISSED Hand SOS (max_hand_step={r.get('max_hand_step')})",
                })

        # 3. Pose SOS
        mp_set = set()
        for e in det_poses:
            t = e["timestamp_sec"]
            hit = False
            for i, g in enumerate(gt_poses):
                if (g["start_sec"] - 2.0) <= t <= (g["end_sec"] + 8.0):
                    hit = True
                    mp_set.add(i)
                    break
            if not hit:
                metrics["Pose_SOS"]["FP"] += 1
                details.append({"video": vname, "detector": "Pose_SOS", "verdict": "FP", "t": t, "note": e["label"]})
        metrics["Pose_SOS"]["TP"] += len(mp_set)
        metrics["Pose_SOS"]["FN"] += len(gt_poses) - len(mp_set)

    return {"metrics": metrics, "details": details, "total_duration_s": round(total_duration_s, 1)}


def _prf(tp: int, fp: int, fn: int) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    prec = (tp / (tp + fp)) if (tp + fp) > 0 else (1.0 if fp == 0 else 0.0)
    rec = (tp / (tp + fn)) if (tp + fn) > 0 else None
    f1 = (2 * prec * rec / (prec + rec)) if (rec is not None and (prec + rec) > 0) else None
    return prec, rec, f1


def _hand_sos_features(kp, h, w, side_c3, step_log, tid, now_t) -> Dict[str, Any]:
    """Geometry of the hand that triggered a Hand SOS alert (for FP analysis)."""
    side = max(("left", "right"), key=lambda s_: side_c3.get(s_, 0))
    wi, ei, si = (9, 7, 5) if side == "left" else (10, 8, 6)
    k = np.asarray(kp, dtype=float)
    def pt(i):
        return float(k[i][0]), float(k[i][1]), float(k[i][2])
    nx, ny, nc = pt(0)
    wx, wy, wc = pt(wi); ex, ey, ec = pt(ei); sx, sy, sc = pt(si)
    lsx, _, _ = pt(5); rsx, _, _ = pt(6)
    sh_w = max(25.0, abs(lsx - rsx))
    face_pts = [pt(i) for i in range(0, 5) if pt(i)[2] >= 0.3]
    d_face = min((((wx - fx) ** 2 + (wy - fy) ** 2) ** 0.5 for fx, fy, _ in face_pts), default=-1.0)
    steps = step_log.get((tid, side), {})
    t1 = steps.get(1)
    return {
        "side": side,
        "wrist_conf": round(wc, 2),
        "wrist_nose_d_sh": round(((wx - nx) ** 2 + (wy - ny) ** 2) ** 0.5 / sh_w, 2),
        "wrist_face_min_d_sh": round(d_face / sh_w, 2) if d_face >= 0 else None,
        "wrist_above_nose_sh": round((ny - wy) / sh_w, 2),
        "wrist_above_shoulder_sh": round((sy - wy) / sh_w, 2),
        "forearm_sh": round((((wx - ex) ** 2 + (wy - ey) ** 2) ** 0.5) / sh_w, 2) if ec >= 0.3 else None,
        "upper_arm_sh": round((((ex - sx) ** 2 + (ey - sy) ** 2) ** 0.5) / sh_w, 2) if ec >= 0.3 else None,
        "sh_w_px": round(sh_w, 1),
        "secs_since_step1": round(now_t - t1, 2) if t1 is not None else None,
        "step_times": {str(k_): round(v - (t1 or v), 2) for k_, v in sorted(steps.items())},
    }


def main():
    parser = argparse.ArgumentParser(description="Full Accuracy Benchmark (Fall, Hand SOS, Pose SOS)")
    parser.add_argument("--cctv-dir", type=str, default=os.path.expanduser(os.getenv("SOS_CCTV_DIR", "~/Downloads/Today dataset videos")))
    parser.add_argument("--clips-dir", type=str, default=os.path.expanduser(os.getenv("SOS_CLIPS_DIR", "~/Downloads/eval_videos")))
    parser.add_argument("--labels-dir", type=str, default=str(ROOT / "eval" / "labels"))
    parser.add_argument("--out-dir", type=str, default=str(ROOT / "eval" / "accuracy_audit_20261126"))
    parser.add_argument("--cache-dir", type=str, default="/tmp/sos_yolo_cache")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--skip", type=int, default=1)
    args = parser.parse_args()

    cfg = yaml.safe_load((ROOT / "config/thresholds.yaml").read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    snap_root = out_dir / "snapshots"
    cache_dir = Path(args.cache_dir) if args.cache_dir else None

    cctv_videos = []
    if Path(args.cctv_dir).is_dir():
        cctv_videos = sorted(
            p for p in Path(args.cctv_dir).iterdir()
            if p.suffix.lower() in (".mp4", ".avi", ".mov", ".mkv", ".m4v")
        )

    clip_videos = []
    if Path(args.clips_dir).is_dir():
        clip_videos = sorted(
            p for p in Path(args.clips_dir).iterdir()
            if p.is_file() and p.suffix.lower() in (".mp4", ".avi", ".mov", ".mkv", ".m4v")
        )
        sub_v = Path(args.clips_dir) / "videos"
        if sub_v.is_dir():
            seen = {p.name for p in clip_videos}
            for p in sorted(sub_v.iterdir()):
                if p.is_file() and p.suffix.lower() in (".mp4", ".avi", ".mov", ".mkv", ".m4v") and p.name not in seen:
                    clip_videos.append(p)

    all_videos = cctv_videos + clip_videos
    print(f"Starting Production Accuracy Benchmark on {len(all_videos)} videos "
          f"({len(cctv_videos)} CCTV benchmark + {len(clip_videos)} labeled clips) | workers={args.workers} | skip={args.skip}")

    t_all = time.time()
    tasks = [(str(v), cfg, str(snap_root), args.skip, str(cache_dir) if cache_dir else "") for v in all_videos]
    raw_results: Dict[str, dict] = {}

    if args.workers > 1:
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
            for res in ex.map(_eval_worker, tasks):
                raw_results[res["video"]] = res
    else:
        torch.set_num_threads(4)
        runner = InProcessModelRunner(cfg, prefer_device="cpu")
        for v in all_videos:
            res = run_video_pipeline(v, cfg, runner, snap_root, frame_skip=args.skip, cache_dir=cache_dir)
            raw_results[res["video"]] = res

    cctv_res = {v.name: raw_results[v.name] for v in cctv_videos if v.name in raw_results}
    clips_res = {v.name: raw_results[v.name] for v in clip_videos if v.name in raw_results}

    cctv_score = score_cctv_7(cctv_res)
    clips_score = score_labeled_clips(clips_res, Path(args.labels_dir))

    # Combined Aggregate across both suites (using Fall 4s Stage-1 for short <20s clips and 10s Dispatch for full CCTV + long clips)
    combined = {
        "Fall": {
            "TP": cctv_score["metrics"]["Fall"]["TP"] + clips_score["metrics"]["Fall_4s_Stage1"]["TP"],
            "FP": cctv_score["metrics"]["Fall"]["FP"] + clips_score["metrics"]["Fall_4s_Stage1"]["FP"],
            "FN": cctv_score["metrics"]["Fall"]["FN"] + clips_score["metrics"]["Fall_4s_Stage1"]["FN"],
        },
        "Hand_SOS": {
            "TP": cctv_score["metrics"]["Hand_SOS"]["TP"] + clips_score["metrics"]["Hand_SOS"]["TP"],
            "FP": cctv_score["metrics"]["Hand_SOS"]["FP"] + clips_score["metrics"]["Hand_SOS"]["FP"],
            "FN": cctv_score["metrics"]["Hand_SOS"]["FN"] + clips_score["metrics"]["Hand_SOS"]["FN"],
        },
        "Pose_SOS": {
            "TP": cctv_score["metrics"]["Pose_SOS"]["TP"] + clips_score["metrics"]["Pose_SOS"]["TP"],
            "FP": cctv_score["metrics"]["Pose_SOS"]["FP"] + clips_score["metrics"]["Pose_SOS"]["FP"],
            "FN": cctv_score["metrics"]["Pose_SOS"]["FN"] + clips_score["metrics"]["Pose_SOS"]["FN"],
        },
    }
    total_hours = max(1e-4, (cctv_score["total_duration_s"] + clips_score["total_duration_s"]) / 3600.0)
    total_fp = sum(combined[k]["FP"] for k in combined)
    fa_per_hour = round(total_fp / total_hours, 2)

    report_obj = {
        "evaluated_at": datetime.now().isoformat(),
        "wall_clock_seconds": round(time.time() - t_all, 1),
        "total_video_seconds": round(cctv_score["total_duration_s"] + clips_score["total_duration_s"], 1),
        "false_alarms_per_hour": fa_per_hour,
        "combined_metrics": {},
        "suite_cctv_7": cctv_score,
        "suite_labeled_clips": clips_score,
        "per_video": raw_results,
    }

    for k, m in combined.items():
        p, r, f1 = _prf(m["TP"], m["FP"], m["FN"])
        report_obj["combined_metrics"][k] = {
            **m,
            "precision_pct": round(p * 100, 1) if p is not None else None,
            "recall_pct": round(r * 100, 1) if r is not None else None,
            "f1_pct": round(f1 * 100, 1) if f1 is not None else None,
        }

    (out_dir / "accuracy_report.json").write_text(json.dumps(report_obj, indent=2, ensure_ascii=False), encoding="utf-8")

    # Summary printout
    print("\n" + "=" * 80)
    print(" COMBINED ACCURACY SUMMARY (FALL + HAND SOS + POSE SOS — NO OBJECT DETECTION)")
    print("=" * 80)
    print(f"Total Footage Analyzed : {report_obj['total_video_seconds']:.1f}s ({report_obj['total_video_seconds']/60:.1f} min)")
    print(f"False Alarms / Hour    : {fa_per_hour} FA/hr (Total FP = {total_fp})")
    for k, cm in report_obj["combined_metrics"].items():
        print(
            f"  - {k:<10} | TP={cm['TP']:<2} FP={cm['FP']:<2} FN={cm['FN']:<2} | "
            f"Precision={cm['precision_pct']}% | Recall={cm['recall_pct']}% | F1={cm['f1_pct']}%"
        )
    print("=" * 80)


if __name__ == "__main__":
    main()
