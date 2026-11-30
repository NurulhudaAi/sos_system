#!/usr/bin/env python3
"""
detectors/object_guardian.py
Detects left-behind objects (object_left) and stolen objects (object_theft).

[REFACTOR Steps 1 & 2]:
1. Event definitions:
   - object_left: object still present + owner absent for longer than left_behind_seconds (counted from owner_left_at)
   - object_theft: object gone from its spot + another person (not the owner) was near it when it disappeared
   - clean removal: object gone while the owner was nearby = owner took their own item (no alert)
   - background: objects with no confirmed owner = part of the scene (no alert)
2. Owner Binding & Timer:
   - Bind an owner (owner_tid) once a person stays near continuously for >= ownership_confirm_seconds
   - Unattended time is measured from owner_left_at (when the owner walked away), not first_seen
   - Owner returns nearby -> owner_left_at is reset immediately
3. Proximity measurement (replaces the old IoU check):
   - Wrist signal (keypoints 9, 10): touching / handling at close range
   - Object center inside the person's bbox (center containment)
   - Normalized edge-to-edge distance relative to person height <= proximity_norm
"""
import cv2
import os
import time
import uuid
import logging
from pathlib import Path
from datetime import datetime, timezone
from typing import List, Dict, Optional, Tuple
from security import mask_url

ROOT = Path(__file__).resolve().parent.parent
logger = logging.getLogger(__name__)


class ObjectGuardian:
    def __init__(self, cfg: dict):
        self.cfg                = cfg
        raw_alert_dir           = Path(cfg.get("alert_dir", "alerts"))
        self.alert_dir          = raw_alert_dir if raw_alert_dir.is_absolute() else (ROOT / raw_alert_dir)
        self.alert_dir.mkdir(parents=True, exist_ok=True)

        # Thresholds
        self.left_seconds       = float(cfg.get("left_behind_seconds", 15))
        self.theft_seconds      = float(cfg.get("theft_window_seconds", cfg.get("theft_seconds", 8)))
        self.ownership_confirm_seconds = float(cfg.get("ownership_confirm_seconds", 2.0))
        self.proximity_norm     = float(cfg.get("proximity_norm", 0.20))
        self.min_confidence     = float(cfg.get("min_confidence", 0.25))
        self.track_iou_threshold = float(cfg.get("track_iou_threshold", 0.15))
        self.track_max_missed   = int(cfg.get("track_max_missed", 15))
        self.missing_confirm_frames = int(cfg.get("missing_confirm_frames", 3))
        self.cooldown_seconds   = float(cfg.get("cooldown_seconds", 60))

        # Classes to ignore — static furniture that triggers false alerts
        _default_ignore = {
            "chair", "dining table", "bench", "couch", "bed",
            "toilet", "oven", "tv", "sink", "refrigerator",
            "parking meter", "fire hydrant", "stop sign",
            "traffic light", "bird",
        }
        self.ignore_classes = set(
            cfg.get("ignore_classes", _default_ignore)
        )
        # [QA] Whitelist of carry-able items. alerts/ contained theft_boat and
        # left_potted plant — scene objects should never be guarded.
        # Set watch_classes: [] in thresholds.yaml to disable the whitelist.
        _default_watch = ["backpack", "handbag", "suitcase", "laptop",
                          "cell phone", "umbrella"]
        self.watch_classes = set(cfg.get("watch_classes", _default_watch) or [])
        # [QA] time-based (FPS-independent) missing/expiry thresholds
        self.missing_confirm_seconds = float(cfg.get("missing_confirm_seconds", 2.0))
        self.track_max_missed_seconds = float(cfg.get("track_max_missed_seconds", 6.0))
        self._last_now = time.time()

        # State tracking: track_id -> dict
        self._tracked: Dict[int, dict] = {}
        self._next_track_id = 0

    # ─── Proximity & Geometry ────────────────────────────────────────────────

    def _iou(self, a, b) -> float:
        x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
        x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
        w  = max(0.0, x2 - x1); h = max(0.0, y2 - y1)
        inter = w * h
        aa = max(1e-6, (a[2]-a[0])*(a[3]-a[1]))
        ab = max(1e-6, (b[2]-b[0])*(b[3]-b[1]))
        return inter / (aa + ab - inter)

    def _is_person_near(self, obj_bbox: list, person: dict, proximity_norm: float = None) -> Tuple[bool, str, float]:
        """
        Check whether a person is near obj_bbox using three signals:
        1. Wrist keypoint (touching / handling)
        2. Center containment (object inside the person's box)
        3. Normalized edge distance (edge-to-edge gap relative to person height)
        Returns: (is_near, reason, distance_score)
        """
        p_norm = proximity_norm if proximity_norm is not None else self.proximity_norm
        p_bbox = person.get("bbox")
        if not p_bbox or len(p_bbox) < 4:
            return False, "none", 999.0

        p_h = max(10.0, float(p_bbox[3] - p_bbox[1]))

        # Signal 1: wrist keypoints (joint 9: left wrist, joint 10: right wrist)
        kpts = person.get("keypoints")
        if kpts and len(kpts) > 10:
            pad_x = max(20.0, 0.25 * (obj_bbox[2] - obj_bbox[0]))
            pad_y = max(20.0, 0.25 * (obj_bbox[3] - obj_bbox[1]))
            for w_idx in (9, 10):
                kp = kpts[w_idx]
                if len(kp) >= 3:
                    wx, wy, c = kp[0], kp[1], kp[2]
                    if c >= 0.30:
                        if (obj_bbox[0] - pad_x <= wx <= obj_bbox[2] + pad_x and
                            obj_bbox[1] - pad_y <= wy <= obj_bbox[3] + pad_y):
                            return True, "wrist", 0.0

        # Signal 2: center containment (object center lies inside the person box)
        ox = (obj_bbox[0] + obj_bbox[2]) / 2.0
        oy = (obj_bbox[1] + obj_bbox[3]) / 2.0
        if (p_bbox[0] <= ox <= p_bbox[2] and p_bbox[1] <= oy <= p_bbox[3]):
            return True, "containment", 0.0

        # Signal 3: edge-to-edge distance relative to person height
        dx = max(0.0, max(p_bbox[0] - obj_bbox[2], obj_bbox[0] - p_bbox[2]))
        dy = max(0.0, max(p_bbox[1] - obj_bbox[3], obj_bbox[1] - p_bbox[3]))
        edge_dist = (dx * dx + dy * dy) ** 0.5
        norm_dist = edge_dist / p_h

        if norm_dist <= p_norm:
            return True, "proximity", norm_dist

        return False, "none", norm_dist

    def _find_nearby_people(self, obj_bbox: list, people: list, proximity_norm: float = None) -> List[Tuple[dict, str, float]]:
        """
        Find every person near obj_bbox, sorted by proximity.
        Returns a list of (person_dict, reason, distance_score).
        """
        nearby = []
        for p in people:
            is_near, reason, dist = self._is_person_near(obj_bbox, p, proximity_norm=proximity_norm)
            if is_near:
                nearby.append((p, reason, dist))
        nearby.sort(key=lambda item: item[2])
        return nearby

    def _match_track(self, class_name: str, bbox) -> Optional[int]:
        """Match existing tracks across frames by IoU."""
        best_id = None
        best_iou = 0.0
        for tid, t in self._tracked.items():
            if t["class_name"] != class_name:
                continue
            iou = self._iou(bbox, t["bbox"])
            if iou > best_iou:
                best_iou = iou
                best_id = tid
        if best_iou >= self.track_iou_threshold:
            return best_id
        return None

    # ─── Snapshot ────────────────────────────────────────────────────────────

    def _save_snapshot(self, frame, label: str) -> Optional[str]:
        save_local = self.cfg.get("save_local_snapshots", True)
        if os.getenv("SAVE_LOCAL_SNAPSHOTS"):
            save_local = os.getenv("SAVE_LOCAL_SNAPSHOTS", "true").lower() in ("true", "1", "yes")

        if not save_local:
            try:
                from utils import frame_to_base64
                return frame_to_base64(frame)
            except Exception as e:
                logger.error(f"Base64 snapshot error: {e}")
                return None
        try:
            ts   = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            safe_label = "".join(c if c.isalnum() or c in ("_", "-") else "_" for c in str(label))
            path = self.alert_dir / f"{safe_label}_{ts}_{uuid.uuid4().hex[:10]}.jpg"
            cv2.imwrite(str(path), frame)

            # Record in logs/alerts.log
            log_dir = ROOT / "logs"
            log_dir.mkdir(parents=True, exist_ok=True)
            with open(log_dir / "alerts.log", "a", encoding="utf-8") as lf:
                lf.write(f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | ALERT: OBJECT GUARDIAN | file={path.name} | label={safe_label}\n")
            print(f"  [SNAPSHOT SAVED] {path} (logged to logs/alerts.log)")
            return str(path)
        except Exception as e:
            logger.error(f"Snapshot save error: {e}")
            return None

    # ─── Main Update Loop ────────────────────────────────────────────────────

    def update(
        self,
        frame,
        objects: list,
        people:  list,
        source_id: str = "",
        location:  str = "",
        t_sec: float = None,
    ) -> List[dict]:
        """
        Update state every frame:
        people: list of dicts from SimpleTracker (must contain 'track_id', 'bbox', and 'keypoints' for wrists)
        objects: list of dicts from model_server ('bbox', 'class_name', 'confidence')
        """
        alerts = []
        now = t_sec if t_sec is not None else time.time()
        self._last_now = now
        seen_track_ids = set()

        # ── 1. Process objects detected in this frame ──
        for obj in objects:
            conf = obj.get("confidence", obj.get("conf", 0.0))
            if conf < self.min_confidence:
                continue

            bbox = obj.get("bbox", [0, 0, 0, 0])
            class_name = obj.get("class_name", "object")

            if class_name in self.ignore_classes:
                continue
            if self.watch_classes and class_name not in self.watch_classes:
                continue

            tid = self._match_track(class_name, bbox)
            nearby_people = self._find_nearby_people(bbox, people)

            if tid is None:
                tid = self._next_track_id
                self._next_track_id += 1
                self._tracked[tid] = {
                    "track_id":              tid,
                    "first_seen":            now,
                    "last_seen":             now,
                    "bbox":                  bbox,
                    "class_name":            class_name,
                    "confidence":            conf,
                    "state":                 "NEW",
                    "owner_tid":             None,
                    "candidate_owner_tid":   None,
                    "candidate_first_near":  None,
                    "owner_left_at":         None,
                    "alert_sent":            False,
                    "alert_type":            None,
                    "missed":                0,
                    "recent_nearby_people":  [],
                }
            else:
                t = self._tracked[tid]
                t["last_seen"]  = now
                t["bbox"]       = bbox
                t["confidence"] = conf
                t["missed"]     = 0

            seen_track_ids.add(tid)
            t = self._tracked[tid]

            # Remember who is near in this frame so we can look back if the object disappears
            current_near_summary = [
                {"track_id": p[0].get("track_id"), "reason": p[1], "dist": p[2]}
                for p in nearby_people if p[0].get("track_id") is not None
            ]
            t["recent_nearby_people"] = current_near_summary

            # ── [Owner Binding & Left Detection Logic] ──
            if t["owner_tid"] is None:
                # Object has no owner yet: look for a likely owner (candidate)
                if nearby_people:
                    best_person, best_reason, _ = nearby_people[0]
                    cand_tid = best_person.get("track_id")
                    if cand_tid is not None:
                        if t["candidate_owner_tid"] == cand_tid:
                            # Same person is still nearby
                            cand_duration = now - t["candidate_first_near"]
                            if cand_duration >= self.ownership_confirm_seconds:
                                t["owner_tid"] = cand_tid
                                t["state"] = "OWNED"
                                t["owner_left_at"] = None
                                logger.info(
                                    f"[ObjectGuardian] Object #{tid} ({class_name}) "
                                    f"bound to owner person_id={cand_tid} ({best_reason})"
                                )
                        else:
                            t["candidate_owner_tid"] = cand_tid
                            t["candidate_first_near"] = now
                else:
                    t["candidate_owner_tid"] = None
                    t["candidate_first_near"] = None

            else:
                # Object already has an owner: check whether the owner is still nearby
                owner_is_near = any(
                    p[0].get("track_id") == t["owner_tid"] for p in nearby_people
                )

                if owner_is_near:
                    # Owner is still nearby, or came back -> reset owner_left_at
                    t["owner_left_at"] = None
                    t["state"] = "OWNED"
                else:
                    # Owner is not nearby
                    if t["owner_left_at"] is None:
                        t["owner_left_at"] = now
                    t["state"] = "UNATTENDED"

                    unattended_elapsed = now - t["owner_left_at"]

                    # ── Event: object left behind (object_left) ──
                    if (unattended_elapsed >= self.left_seconds
                            and not t["alert_sent"]):
                        img_path = self._save_snapshot(frame, f"left_{class_name}")
                        alert_dict = {
                            "event_type":         "object_left",
                            "class_name":         class_name,
                            "confidence":         conf,
                            "bbox":               bbox,
                            "seconds_unattended": unattended_elapsed,
                            "source_id":          mask_url(source_id),
                            "location":           location,
                            "image_path":         img_path,
                            "timestamp":          datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                            "alert_raised":       True,
                            "track_id":           tid,
                            "object_id":          tid,
                            "owner_track_id":     t["owner_tid"],
                            "suspect_track_id":   None,
                            "person_track_id":    t["owner_tid"],
                        }
                        alerts.append(alert_dict)
                        t["alert_sent"] = True
                        t["alert_type"] = "object_left"
                        logger.info(
                            f"[ObjectGuardian] LEFT BEHIND detected: {class_name} "
                            f"(owner {t['owner_tid']} left for {unattended_elapsed:.1f}s) @ {location}"
                        )

        # ── 2. Check objects that disappeared from the frame (lost / theft detection) ──
        lost_ids = set(self._tracked.keys()) - seen_track_ids
        for tid in lost_ids:
            t = self._tracked[tid]
            t["missed"] += 1

            missing_s = now - t.get("last_seen", now)

            # Object had an owner and no alert has been sent yet
            if t.get("owner_tid") is not None and not t["alert_sent"]:
                # [QA] must be missing for N frames AND N seconds (FPS-independent)
                occluded = False
                if t["missed"] >= self.missing_confirm_frames and missing_s >= self.missing_confirm_seconds:
                    # [QA] A passer-by standing in front of the object makes it
                    # "disappear" → used to be reported as THEFT. If someone's
                    # bbox still covers the object's location, treat it as
                    # occlusion and wait (up to theft_seconds) before deciding.
                    ox = (t["bbox"][0] + t["bbox"][2]) / 2.0
                    oy = (t["bbox"][1] + t["bbox"][3]) / 2.0
                    occluded = any(
                        p.get("bbox") and p["bbox"][0] <= ox <= p["bbox"][2] and p["bbox"][1] <= oy <= p["bbox"][3]
                        for p in people
                    ) and missing_s < self.theft_seconds
                if (t["missed"] >= self.missing_confirm_frames
                        and missing_s >= self.missing_confirm_seconds
                        and not occluded):
                    # Check who is near the object's location in the current frame
                    nearby_curr = self._find_nearby_people(t["bbox"], people)
                    curr_tids = {p[0].get("track_id") for p in nearby_curr if p[0].get("track_id") is not None}

                    # ...and who was near in the last frame before the object disappeared
                    recent_tids = {p["track_id"] for p in t.get("recent_nearby_people", []) if p.get("track_id") is not None}

                    combined_near_tids = curr_tids | recent_tids

                    owner_id = t["owner_tid"]
                    if owner_id in combined_near_tids:
                        # The owner took the item -> clean removal, no alert
                        t["state"] = "RETRIEVED_BY_OWNER"
                        t["alert_sent"] = True
                        logger.info(f"[ObjectGuardian] Object #{tid} ({t['class_name']}) retrieved by owner {owner_id}")
                    else:
                        # Is another person (not the owner) near the scene?
                        other_tids = [pid for pid in combined_near_tids if pid != owner_id]
                        if other_tids:
                            # ── Event: object stolen (object_theft) ──
                            suspect_id = other_tids[0]
                            img_path = self._save_snapshot(frame, f"theft_{t['class_name']}")
                            elapsed_unattended = (now - t["owner_left_at"]) if t.get("owner_left_at") else 0.0

                            alert_dict = {
                                "event_type":         "object_theft",
                                "class_name":         t["class_name"],
                                "confidence":         t["confidence"],
                                "bbox":               t["bbox"],
                                "seconds_unattended": elapsed_unattended,
                                "source_id":          mask_url(source_id),
                                "location":           location,
                                "image_path":         img_path,
                                "timestamp":          datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                                "alert_raised":       True,
                                "track_id":           tid,
                                "object_id":          tid,
                                "owner_track_id":     owner_id,
                                "suspect_track_id":   suspect_id,
                                "person_track_id":    suspect_id,
                            }
                            alerts.append(alert_dict)
                            t["state"] = "STOLEN"
                            t["alert_sent"] = True
                            t["alert_type"] = "object_theft"
                            logger.info(
                                f"[ObjectGuardian] THEFT detected: {t['class_name']} "
                                f"stolen by suspect {suspect_id} (owner: {owner_id}) @ {location}"
                            )

            # Drop tracks that have been missing longer than the limit
            if t["missed"] > self.track_max_missed and missing_s > self.track_max_missed_seconds:
                del self._tracked[tid]

        return alerts

    # ─── Draw Overlays ───────────────────────────────────────────────────────

    def draw(self, frame):
        for tid, t in self._tracked.items():
            x1, y1, x2, y2 = [int(v) for v in t["bbox"]]
            state = t.get("state", "NEW")
            owner = t.get("owner_tid")

            if t["alert_sent"]:
                color = (0, 0, 255)        # red: alert sent
            elif state == "UNATTENDED":
                color = (0, 165, 255)      # orange: unattended
            elif state == "OWNED":
                color = (0, 255, 0)        # green: owner nearby
            else:
                color = (200, 200, 200)    # grey: new / no owner yet

            owner_str = f"owner:{owner}" if owner is not None else "no-owner"
            label = f"{t['class_name']} #{tid} [{owner_str}] {state}"

            if state == "UNATTENDED" and t.get("owner_left_at"):
                unattended_s = int(self._last_now - t["owner_left_at"])
                label += f" {unattended_s}s/{int(self.left_seconds)}s"

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, label, (x1, max(12, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.50, color, 2)