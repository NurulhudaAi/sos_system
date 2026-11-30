import cv2, yaml, time, logging, requests, threading, os, json, uuid
from logging.handlers import RotatingFileHandler
import numpy as np
from pathlib import Path
from collections import deque
from datetime import datetime, timezone
from typing import Optional, List, Dict, Any

from utils import frame_to_base64

ROOT = Path(__file__).resolve().parent
ALERT_DIR = ROOT / "alerts"
LOG_DIR   = ROOT / "logs"
ALERT_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)
STUMBLE_DIR = LOG_DIR / "stumbles"
STUMBLE_DIR.mkdir(parents=True, exist_ok=True)

logger = logging.getLogger("pipeline")

# ─── Global ZoneManager Registry for Hot-Reloading ───────────────────────────
ZONE_MANAGERS: Dict[str, "ZoneManager"] = {}

def get_zone_manager(cam_id: str) -> Optional["ZoneManager"]:
    """Look up the active ZoneManager instance for a camera."""
    return ZONE_MANAGERS.get(str(cam_id))


# ─── Zone validation (shared by POST /zones and the camera worker) ───────────
# Zone coordinates are fractions (0–1) of the full frame. One bad zone used to
# crash ZoneManager() at worker startup (restart loop → camera offline), and
# pixel coordinates silently disabled detection, so every zone is checked here.
ZONE_COORD_TOLERANCE = 0.02   # UI drag can overshoot the image edge slightly → clamp
MAX_ZONES_PER_CAMERA = 50
MAX_POINTS_PER_ZONE  = 200
_MIN_POLY_AREA       = 1e-6   # in normalized units² — rejects collinear / duplicate points


def _zone_label(z: Any, i: int) -> str:
    if isinstance(z, dict):
        for k in ("name", "label", "id"):
            if z.get(k):
                return str(z[k])
    return f"#{i + 1}"


def _to_unit_coord(v: Any, axis: str) -> float:
    if v is None or isinstance(v, bool):
        raise ValueError(f"{axis} is {v!r}")
    try:
        f = float(v)
    except (TypeError, ValueError):
        raise ValueError(f"{axis} is not a number ({v!r})")
    if not np.isfinite(f):
        raise ValueError(f"{axis} is not finite ({v!r})")
    if f < -ZONE_COORD_TOLERANCE or f > 1.0 + ZONE_COORD_TOLERANCE:
        raise ValueError(f"{axis}={f:g} is outside 0–1 (pixel coordinates? zones must be fractions of the frame)")
    return min(1.0, max(0.0, f))


def _parse_zone_point(p: Any) -> List[float]:
    if isinstance(p, dict):
        for kx, ky in (("x", "y"), ("X", "Y"), ("lng", "lat")):
            if kx in p and ky in p:
                return [_to_unit_coord(p[kx], kx), _to_unit_coord(p[ky], ky)]
        raise ValueError(f"point {p!r} has no x/y")
    if isinstance(p, (list, tuple)) and len(p) >= 2:
        return [_to_unit_coord(p[0], "x"), _to_unit_coord(p[1], "y")]
    raise ValueError(f"point {p!r} is not {{x, y}} or [x, y]")


def compile_zone(z: Any) -> Optional[np.ndarray]:
    """Validate one zone. Returns its polygon (N×2 float32, normalized) or None for a
    rectangle zone. Raises ValueError with a human-readable reason if the zone is invalid.

    A zone with non-empty `points` is a polygon (≥3 valid points, non-zero area);
    otherwise it must be a rectangle with all of x1, y1, x2, y2 and x1<x2, y1<y2.
    """
    if not isinstance(z, dict):
        raise ValueError(f"zone must be an object, got {type(z).__name__}")
    pts = z.get("points")
    if pts not in (None, []):
        if not isinstance(pts, (list, tuple)):
            raise ValueError("points must be a list")
        if len(pts) > MAX_POINTS_PER_ZONE:
            raise ValueError(f"too many points ({len(pts)} > {MAX_POINTS_PER_ZONE})")
        cleaned = []
        for j, p in enumerate(pts):
            try:
                cleaned.append(_parse_zone_point(p))
            except ValueError as e:
                raise ValueError(f"points[{j}]: {e}")
        if len(cleaned) < 3:
            raise ValueError(f"polygon needs at least 3 points, got {len(cleaned)}")
        poly = np.array(cleaned, dtype=np.float32)
        if abs(cv2.contourArea(poly)) < _MIN_POLY_AREA:
            raise ValueError("polygon has zero area (points are duplicate or on one line)")
        return poly

    missing = [k for k in ("x1", "y1", "x2", "y2") if k not in z]
    if missing:
        raise ValueError(f"needs points (≥3) or a rectangle x1,y1,x2,y2 (missing {', '.join(missing)})")
    x1, y1 = _to_unit_coord(z["x1"], "x1"), _to_unit_coord(z["y1"], "y1")
    x2, y2 = _to_unit_coord(z["x2"], "x2"), _to_unit_coord(z["y2"], "y2")
    if not (x1 < x2 and y1 < y2):
        raise ValueError(f"rectangle needs x1<x2 and y1<y2 (got {x1:g},{y1:g} → {x2:g},{y2:g})")
    return None


def validate_zones(zones: Any) -> List[str]:
    """Return a list of errors for a zones payload ([] = valid). Used by POST /zones
    to reject the whole payload before anything is written to MongoDB."""
    if not isinstance(zones, list):
        return [f"'zones' must be a list, got {type(zones).__name__}"]
    if len(zones) > MAX_ZONES_PER_CAMERA:
        return [f"too many zones ({len(zones)} > {MAX_ZONES_PER_CAMERA})"]
    errors = []
    for i, z in enumerate(zones):
        try:
            compile_zone(z)
        except ValueError as e:
            errors.append(f"zone[{i}] ({_zone_label(z, i)}): {e}")
    return errors

class CooldownEngine:
    def __init__(self, name, cfg):
        self.name      = name
        self.threshold = cfg.get("temporal_threshold", 0.6)
        self.cooldown  = cfg.get("cooldown_seconds",   30)
        self._buf      = deque(maxlen=cfg.get("temporal_window", 20))
        self._last     = 0.0

    def update(self, detected):
        self._buf.append(1 if detected else 0)
        if self._buf.maxlen is not None and len(self._buf) < self._buf.maxlen:
            return False
        if sum(self._buf)/len(self._buf) >= self.threshold:
            now = time.time()
            if now - self._last > self.cooldown:
                self._last = now
                return True
        return False

class ZoneManager:
    """Manages spatial zones (Rectangles & Polygons) with per-detector filtering and hot-reload.

    Supports:
      1. Polygons:   {"name": "stairs", "type": "polygon", "points": [[x,y],...], "detectors": ["fall"]}
      2. Rectangles: {"name": "room", "x1": 0.1, "y1": 0.2, "x2": 0.8, "y2": 0.9, "detectors": ["hand_sos"]}
    """
    FURNITURE_COCO_CLASSES = {"bench", "chair", "couch", "bed", "dining table", "sofa"}
    # Only these can hold a person lying down. A lying person whose hips fall
    # inside a chair or table box is on the floor next to / under it, so those
    # classes must not suppress a fall.
    LIE_ON_FURNITURE_CLASSES = {"bench", "couch", "bed", "sofa"}
    # An auto-detected zone needs this many detections before it is trusted...
    AUTO_FURNITURE_MIN_HITS = 3
    # ...and is forgotten after this long without being detected while its
    # area is visible (moved chair, one-off misdetection).
    AUTO_FURNITURE_TTL_S = 300.0

    def __init__(self, path: Optional[str] = None, cam_id: str = "default", db=None):
        self.cam_id = str(cam_id)
        self.path = Path(path) if path else None
        self.db = db
        self.zones: List[Dict[str, Any]] = []
        self._compiled_polys: List[Optional[np.ndarray]] = []
        # Last zones list as received (incl. ones skipped as invalid) — compared by
        # refresh_from_db() so a skipped zone doesn't trigger a reload every 10s.
        self._raw_zones: List[Dict[str, Any]] = []
        self._auto_furniture: List[Dict[str, Any]] = []

        # Register instance for hot-reloads
        ZONE_MANAGERS[self.cam_id] = self
        self.load_zones()

    @staticmethod
    def _cam_query(cam_id: str) -> Dict[str, Any]:
        cid = str(cam_id).strip()
        clauses: List[Dict[str, Any]] = [
            {"code": cid},
            {"id": cid},
            {"name": cid},
            {"position_note": cid},
        ]
        try:
            from bson import ObjectId
            if ObjectId.is_valid(cid):
                clauses.append({"_id": ObjectId(cid)})
        except Exception:
            pass
        return {"$or": clauses}

    @classmethod
    def _sanitize_zone_value(cls, val: Any) -> Any:
        try:
            from bson import ObjectId
            if isinstance(val, ObjectId):
                return str(val)
        except Exception:
            pass
        if isinstance(val, datetime):
            return val.isoformat()
        if isinstance(val, dict):
            return {str(k): cls._sanitize_zone_value(v) for k, v in val.items()}
        if isinstance(val, (list, tuple)):
            return [cls._sanitize_zone_value(i) for i in val]
        return val

    def load_zones(self, zones_list: Optional[List[Dict[str, Any]]] = None) -> None:
        """Load zones from a direct list, MongoDB, or fallback YAML file."""
        if zones_list is not None:
            self.reload_zones(zones_list)
            return

        loaded = None

        # 1. Try loading from MongoDB cctv_cameras if db available
        if self.db is not None:
            try:
                database = self.db._get_db() if hasattr(self.db, "_get_db") else self.db
                col = database["cctv_cameras"]
                cam = col.find_one(self._cam_query(self.cam_id))
                if cam and "zones" in cam and isinstance(cam["zones"], list):
                    loaded = cam["zones"]
            except Exception as e:
                logger.debug(f"[ZoneManager] DB load failed for {self.cam_id}: {e}")

        # 2. Fall back to YAML file
        if loaded is None and self.path and self.path.exists():
            try:
                d = yaml.safe_load(self.path.read_text(encoding="utf-8")) or {}
                cams = d.get("cameras", {})
                cam_cfg = cams.get(self.cam_id) or cams.get("default")
                if cam_cfg:
                    loaded = cam_cfg.get("zones", [])
            except Exception as e:
                print(f"[WARN] [ZoneManager] Could not load zones from {self.path} (cam_id={self.cam_id!r}): {e}")

        self.reload_zones(loaded or [])

    def _fetch_db_zones(self) -> Optional[List[Dict[str, Any]]]:
        """Return the camera's zones from MongoDB (JSON-safe), [] if the camera has none,
        or None if the DB / camera is unavailable (→ keep current zones)."""
        if self.db is None:
            return None
        try:
            database = self.db._get_db() if hasattr(self.db, "_get_db") else self.db
            cam = database["cctv_cameras"].find_one(
                self._cam_query(self.cam_id),
                {"zones": 1},
            )
        except Exception as e:
            logger.debug(f"[ZoneManager] DB refresh failed for {self.cam_id}: {e}")
            return None
        if not cam:
            return None
        zones = cam.get("zones")
        if not isinstance(zones, list):
            return []
        return [self._sanitize_zone_value(dict(z)) for z in zones if isinstance(z, dict)]

    def refresh_from_db(self) -> bool:
        """[PROD] Cross-process hot-reload: poll MongoDB and apply zones if changed.

        The in-memory ZONE_MANAGERS registry only works inside one process, but the
        model server (which receives POST /zones) and every camera worker are
        separate processes/containers — so zone edits never reached the pipeline
        until restart. Called periodically from the camera loop.
        Returns True if zones changed.
        """
        loaded = self._fetch_db_zones()
        if loaded is None or loaded == self._raw_zones:
            return False
        self.reload_zones(loaded)
        print(f"[ZoneManager] Zones hot-reloaded from DB for '{self.cam_id}': {len(self.zones)} zone(s)")
        return True

    def reload_zones(self, zones_list: List[Dict[str, Any]]) -> None:
        """Hot-swap active zones in memory safely.

        Never raises on bad data: an invalid zone (null / non-numeric / pixel
        coordinates, <3 points, incomplete rectangle) is skipped with a warning so
        the camera keeps running with its valid zones. If no valid zone is left,
        the camera falls back to full-frame detection (fail-open, as with zones: []).
        """
        if not isinstance(zones_list, (list, tuple)):
            logger.warning(f"[ZoneManager] '{self.cam_id}': zones is {type(zones_list).__name__}, not a list — ignored")
            zones_list = []
        raw = [self._sanitize_zone_value(dict(z)) for z in zones_list if isinstance(z, dict)]
        new_zones = []
        new_compiled = []
        for i, z_copy in enumerate(raw):
            try:
                poly_pts = compile_zone(z_copy)
            except ValueError as e:
                logger.warning(f"[ZoneManager] '{self.cam_id}': skipping invalid zone "
                               f"{_zone_label(z_copy, i)}: {e}")
                continue
            new_zones.append(z_copy)
            new_compiled.append(poly_pts)

        skipped = len(zones_list) - len(new_zones)
        self._compiled_polys = new_compiled
        self.zones = new_zones
        self._raw_zones = raw
        logger.info(f"[ZoneManager] Active zones for '{self.cam_id}': {len(self.zones)}"
                    + (f" ({skipped} invalid skipped)" if skipped else ""))

    @staticmethod
    def _is_furniture(z: Dict[str, Any]) -> bool:
        """Furniture zones (bench/bed/sofa) are NOT inclusion/exclusion zones.
        Detection stays active everywhere; they only tell the fall detector that a
        person lying inside them is resting on furniture, not lying on the floor."""
        return z.get("type") == "furniture" or bool(z.get("furniture", False))

    def _point_in(self, i: int, z: Dict[str, Any], cx: float, cy: float) -> bool:
        poly = self._compiled_polys[i] if i < len(self._compiled_polys) else None
        if poly is not None:
            return cv2.pointPolygonTest(poly, (float(cx), float(cy)), False) >= 0
        x1 = float(z.get("x1", 0.0)); y1 = float(z.get("y1", 0.0))
        x2 = float(z.get("x2", 1.0)); y2 = float(z.get("y2", 1.0))
        return x1 <= cx <= x2 and y1 <= cy <= y2

    def update_auto_furniture(
        self,
        odets: Optional[List[Dict[str, Any]]],
        w: int,
        h: int,
        person_bboxes: Optional[List[List[float]]] = None,
        now: Optional[float] = None,
    ) -> None:
        """Automatically accumulate persistent furniture bounding boxes from YOLO object detections.

        `now` should be the frame timestamp (video time for files) so expiry
        follows the footage, not processing speed. Zones expire after
        AUTO_FURNITURE_TTL_S without a detection, except while a person
        overlaps them (furniture hidden under someone lying on it is still there).
        """
        if w <= 0 or h <= 0:
            return
        now = time.time() if now is None else float(now)
        for od in (odets or []):
            cls_name = str(od.get("class_name") or od.get("label") or od.get("name") or "").lower().strip()
            if cls_name not in self.FURNITURE_COCO_CLASSES:
                continue
            conf = float(od.get("confidence", od.get("conf", 0.0)))
            if conf < 0.28:
                continue
            obbox = od.get("bbox")
            if not obbox or len(obbox) < 4:
                continue
            # Ignore false furniture detections where YOLO misclassifies a lying person/mat as a bench/couch/bed
            if person_bboxes:
                ox1, oy1, ox2, oy2 = [float(v) for v in obbox[:4]]
                oarea = max(1e-6, (ox2 - ox1) * (oy2 - oy1))
                person_overlap = False
                for pb in person_bboxes:
                    if not pb or len(pb) < 4:
                        continue
                    px1, py1, px2, py2 = [float(v) for v in pb[:4]]
                    ix1, iy1 = max(ox1, px1), max(oy1, py1)
                    ix2, iy2 = min(ox2, px2), min(oy2, py2)
                    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                    parea = max(1e-6, (px2 - px1) * (py2 - py1))
                    iou_op = inter / max(1e-6, oarea + parea - inter)
                    if iou_op >= 0.45:
                        person_overlap = True
                        break
                if person_overlap:
                    continue
            nx1 = max(0.0, min(1.0, float(obbox[0]) / float(w)))
            ny1 = max(0.0, min(1.0, float(obbox[1]) / float(h)))
            nx2 = max(0.0, min(1.0, float(obbox[2]) / float(w)))
            ny2 = max(0.0, min(1.0, float(obbox[3]) / float(h)))
            # Reject floor mats / carpets misclassified as giant couches/beds covering bottom >=30% of frame.
            # Scoped to soft-furniture classes: a large near-camera bench is real seating, not a carpet.
            if (cls_name in {"couch", "sofa", "bed"}
                    and (nx2 - nx1) * (ny2 - ny1) >= 0.30 and ny2 >= 0.90):
                continue
            if (nx2 - nx1) <= 0.02 or (ny2 - ny1) <= 0.02:
                continue

            matched = False
            for fz in self._auto_furniture:
                ix1, iy1 = max(nx1, fz["x1"]), max(ny1, fz["y1"])
                ix2, iy2 = min(nx2, fz["x2"]), min(ny2, fz["y2"])
                inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                area_a = (nx2 - nx1) * (ny2 - ny1)
                area_b = (fz["x2"] - fz["x1"]) * (fz["y2"] - fz["y1"])
                iou = inter / max(1e-6, area_a + area_b - inter)
                if iou >= 0.25:
                    fz["x1"] = 0.7 * fz["x1"] + 0.3 * nx1
                    fz["y1"] = 0.7 * fz["y1"] + 0.3 * ny1
                    fz["x2"] = 0.7 * fz["x2"] + 0.3 * nx2
                    fz["y2"] = 0.7 * fz["y2"] + 0.3 * ny2
                    fz["hits"] = fz.get("hits", 1) + 1
                    fz["last_seen"] = now
                    matched = True
                    break
            if not matched and len(self._auto_furniture) < 32:
                self._auto_furniture.append({
                    "name": f"auto-{cls_name}-{len(self._auto_furniture)+1}",
                    "class_name": cls_name,
                    "x1": nx1, "y1": ny1, "x2": nx2, "y2": ny2,
                    "hits": 1,
                    "last_seen": now,
                })

        # Occluded by a person -> still present; otherwise expire stale zones.
        if person_bboxes and self._auto_furniture:
            for fz in self._auto_furniture:
                fx1, fy1, fx2, fy2 = fz["x1"] * w, fz["y1"] * h, fz["x2"] * w, fz["y2"] * h
                f_area = max(1e-6, (fx2 - fx1) * (fy2 - fy1))
                for pb in person_bboxes:
                    if not pb or len(pb) < 4:
                        continue
                    px1, py1, px2, py2 = [float(v) for v in pb[:4]]
                    inter = max(0.0, min(fx2, px2) - max(fx1, px1)) * max(0.0, min(fy2, py2) - max(fy1, py1))
                    if inter / f_area >= 0.20:
                        fz["last_seen"] = max(fz.get("last_seen", now), now)
                        break
        self._auto_furniture = [
            fz for fz in self._auto_furniture
            if (now - fz.get("last_seen", now)) <= self.AUTO_FURNITURE_TTL_S
        ]

    def furniture_at(self, kps, bbox, w: int, h: int) -> Optional[str]:
        """Return the furniture zone name if the person's body anchor lies inside one.

        Anchor = hip midpoint (most reliable for "what is the body resting on");
        falls back to the bbox centre when hips are not visible.
        Coordinates are normalised (0..1) like all other zones.
        Also checks auto-detected furniture from YOLO object detections.
        """
        if w <= 0 or h <= 0:
            return None
        ax = ay = None
        try:
            hips = [kps[i] for i in (11, 12) if i < len(kps) and float(kps[i][2]) >= 0.25]
            if hips:
                ax = sum(float(p[0]) for p in hips) / len(hips)
                ay = sum(float(p[1]) for p in hips) / len(hips)
        except Exception:
            pass
        if ax is None:
            ax = (bbox[0] + bbox[2]) / 2.0
            ay = (bbox[1] + bbox[3]) / 2.0
        nx, ny = ax / float(w), ay / float(h)
        for i, z in enumerate(self.zones):
            if self._is_furniture(z) and self._point_in(i, z, nx, ny):
                return z.get("name") or f"furniture-{i+1}"
        for fz in self._auto_furniture:
            if (fz.get("hits", 0) >= self.AUTO_FURNITURE_MIN_HITS
                    and fz.get("class_name", "") in self.LIE_ON_FURNITURE_CLASSES):
                fw = max(1e-4, fz["x2"] - fz["x1"])
                fh = max(1e-4, fz["y2"] - fz["y1"])
                pad_x = 0.04 * fw
                pad_y = 0.04 * fh
                if (fz["x1"] + pad_x) <= nx <= (fz["x2"] - pad_x) and (fz["y1"] + pad_y) <= ny <= (fz["y2"] - pad_y):
                    return fz.get("name", "auto-furniture")
        return None

    def in_zone(self, cx: float, cy: float, detector_type: Optional[str] = None) -> bool:
        """Check if point (cx, cy) is inside a valid zone for detector_type.

        Supports both inclusion and exclusion zones.
        If no zones are configured for this camera, returns True (full frame active).
        Furniture zones are ignored here (they never disable detection).
        """
        if not self.zones:
            return True

        # 1. First check exclusion zones: if inside an exclusion zone, reject immediately
        for i, z in enumerate(self.zones):
            if self._is_furniture(z):
                continue
            if not z.get("exclusion", False) and z.get("type") != "exclusion":
                continue
            allowed = z.get("detectors")
            if allowed and isinstance(allowed, list) and len(allowed) > 0:
                if "all" not in allowed:
                    if detector_type is None or detector_type not in allowed:
                        continue
            poly = self._compiled_polys[i] if i < len(self._compiled_polys) else None
            if poly is not None:
                if cv2.pointPolygonTest(poly, (float(cx), float(cy)), False) >= 0:
                    return False
            else:
                x1 = float(z.get("x1", 0.0))
                y1 = float(z.get("y1", 0.0))
                x2 = float(z.get("x2", 1.0))
                y2 = float(z.get("y2", 1.0))
                if x1 <= cx <= x2 and y1 <= cy <= y2:
                    return False

        # 2. Check inclusion zones
        has_inclusion_zone = False
        inside_any_inclusion = False

        for i, z in enumerate(self.zones):
            if self._is_furniture(z):
                continue
            if z.get("exclusion", False) or z.get("type") == "exclusion":
                continue
            allowed = z.get("detectors")
            if allowed and isinstance(allowed, list) and len(allowed) > 0:
                if detector_type and detector_type not in allowed and "all" not in allowed:
                    continue

            has_inclusion_zone = True
            poly = self._compiled_polys[i] if i < len(self._compiled_polys) else None
            if poly is not None:
                if cv2.pointPolygonTest(poly, (float(cx), float(cy)), False) >= 0:
                    inside_any_inclusion = True
                    break
            else:
                x1 = float(z.get("x1", 0.0))
                y1 = float(z.get("y1", 0.0))
                x2 = float(z.get("x2", 1.0))
                y2 = float(z.get("y2", 1.0))
                if x1 <= cx <= x2 and y1 <= cy <= y2:
                    inside_any_inclusion = True
                    break

        if has_inclusion_zone:
            return inside_any_inclusion

        # If no inclusion zones configured (only exclusion zones exist), default to True
        return True

    def zone_name_at(self, cx: float, cy: float, detector_type: Optional[str] = None) -> Optional[str]:
        """Return the matched inclusion zone's name/label/id at normalized point (cx, cy),
        or None if full-frame / no inclusion zone matched / rejected by an exclusion zone."""
        if not self.zones:
            return None

        # Reject if inside an applicable exclusion zone
        for i, z in enumerate(self.zones):
            if self._is_furniture(z):
                continue
            if not z.get("exclusion", False) and z.get("type") != "exclusion":
                continue
            allowed = z.get("detectors")
            if allowed and isinstance(allowed, list) and len(allowed) > 0:
                if "all" not in allowed:
                    if detector_type is None or detector_type not in allowed:
                        continue
            if self._point_in(i, z, cx, cy):
                return None

        # Return first matching inclusion zone name
        for i, z in enumerate(self.zones):
            if self._is_furniture(z):
                continue
            if z.get("exclusion", False) or z.get("type") == "exclusion":
                continue
            allowed = z.get("detectors")
            if allowed and isinstance(allowed, list) and len(allowed) > 0:
                if detector_type and detector_type not in allowed and "all" not in allowed:
                    continue
            if self._point_in(i, z, cx, cy):
                return str(z.get("name") or z.get("label") or z.get("id") or f"Zone-{i+1}")

        return None

    def draw(self, frame: np.ndarray, color: tuple = (255, 255, 0)) -> None:
        """Draw zone boundaries and detector tags on the video frame."""
        if not self.zones:
            return
        h, w = frame.shape[:2]
        base_color = color
        for i, z in enumerate(self.zones):
            name = z.get("name") or z.get("label") or z.get("id") or f"Zone-{i+1}"
            dets = z.get("detectors")
            tag = f"{name} ({','.join(dets)})" if dets else name
            if self._is_furniture(z):
                color, tag = (200, 120, 255), f"[FURNITURE] {name}"
            else:
                color = base_color

            poly = self._compiled_polys[i] if i < len(self._compiled_polys) else None
            if poly is not None:
                pts_px = (poly * np.array([w, h], dtype=np.float32)).astype(np.int32)
                cv2.polylines(frame, [pts_px], isClosed=True, color=color, thickness=2)
                if len(pts_px) > 0:
                    cv2.putText(frame, tag, (pts_px[0][0], max(20, pts_px[0][1] - 6)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
            else:
                x1, y1 = int(z.get("x1", 0.0) * w), int(z.get("y1", 0.0) * h)
                x2, y2 = int(z.get("x2", 1.0) * w), int(z.get("y2", 1.0) * h)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, tag, (x1 + 4, max(20, y1 - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

class FallSceneVerifier:
    """Stage-2 Multi-Frame Scene & Biomechanical Fall Verifier.

    Inspects 3D/2D scene geometry, inter-person lower-body occlusion,
    bottom-border frame truncation, and seated-furniture context before
    allowing a Fall alert to be dispatched.
    """
    @staticmethod
    def is_lower_body_occluded(bbox: List[float], all_bboxes: List[List[float]], w: int, h: int) -> bool:
        """Return True if another foreground person occludes the bottom edge (y2) of `bbox`."""
        if not bbox or len(bbox) < 4 or not all_bboxes:
            return False
        x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
        box_w = max(1.0, x2 - x1)
        for ob in all_bboxes:
            if not ob or len(ob) < 4:
                continue
            ox1, oy1, ox2, oy2 = [float(v) for v in ob[:4]]
            if abs(ox1 - x1) < 2.0 and abs(oy1 - y1) < 2.0 and abs(ox2 - x2) < 2.0 and abs(oy2 - y2) < 2.0:
                continue
            # Foreground person's box spans across this person's bottom y2 and extends deeper down
            if (oy1 - 0.02 * h) <= y2 <= (oy2 + 0.02 * h) and oy2 > (y2 + 0.04 * h):
                inter_w = max(0.0, min(x2, ox2) - max(x1, ox1))
                if inter_w >= 0.35 * box_w:
                    return True
        return False

    @classmethod
    def verify_fall_candidate(
        cls,
        tid: int,
        fr: Dict[str, Any],
        kps: Any,
        bbox: List[float],
        all_bboxes: List[List[float]],
        w: int,
        h: int,
    ) -> bool:
        """Verify that a candidate fall alert is a genuine floor fall and not an occlusion/edge/furniture artifact."""
        if fr.get("on_furniture") or fr.get("is_sitting") or fr.get("is_crouching") or fr.get("is_seated_resting"):
            return False
        angle = float(fr.get("spine_angle", 90.0) or 90.0)
        ratio = float(fr.get("bbox_ratio", 0.5) or 0.5)
        if (
            not fr.get("detect_foreshortened_fall")
            and cls.is_lower_body_occluded(bbox, all_bboxes, w, h)
            and angle >= 38.0
            and ratio < 1.35
        ):
            return False
        if len(bbox) >= 4 and h > 0 and w > 0:
            x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
            # Bottom-edge or corner partial body truncation with upright/diagonal spine
            if (y2 >= 0.965 * h or y1 >= 0.72 * h) and angle >= 40.0 and ratio < 1.35:
                return False
        return True

RELINK_RADIUS_NORM = 0.18       # max centre distance for re-linking a lost fall incident
RELINK_FIRST_SEEN_SLACK_S = 0.5 # tracker may spawn the new ID a moment before the old one is last seen
RECOVERY_MIN_SPINE_ANGLE = 60.0 # upright torso required for auto-recovery
RECOVERY_MIN_SECONDS = 2.0      # continuous upright time before an incident is auto-resolved


def _is_lying_result(fr: Dict[str, Any]) -> bool:
    angle = fr.get("spine_angle")
    ratio = fr.get("bbox_ratio")
    return bool(
        fr.get("is_down") or fr.get("is_fallen") or fr.get("danger_lying")
        or (angle is not None and float(angle) < 45.0)
        or (ratio is not None and float(ratio) >= 1.0)
    )


def can_relink_lost_fall(
    lost_alert: Dict[str, Any], cx: float, cy: float, track_first_seen_ts: Optional[float], fr: Dict[str, Any],
) -> bool:
    """Decide whether a track may take over a fall incident whose track was lost.

    Re-linking used to accept ANY track near the victim's last position. A
    helper kneeling over the victim (hiding them, so the victim's track drops)
    was re-linked, and their crouching then auto-resolved the incident while
    the victim was still on the floor. Now the track must:
      * be near the last position,
      * have first appeared only after the victim was last seen (a person who
        was already in the scene is someone else), and
      * be lying / down right now (the victim, not a standing bystander).
    A victim who reappears already standing is not re-linked; the incident
    then goes to Unknown for an operator to check, which is the safe outcome.
    """
    last_cx, last_cy = lost_alert.get("last_cx"), lost_alert.get("last_cy")
    if last_cx is None or last_cy is None:
        return False
    if ((cx - last_cx) ** 2 + (cy - last_cy) ** 2) ** 0.5 > RELINK_RADIUS_NORM:
        return False
    last_seen = lost_alert.get("last_seen_ts")
    if last_seen is not None and track_first_seen_ts is not None:
        if track_first_seen_ts < float(last_seen) - RELINK_FIRST_SEEN_SLACK_S:
            return False
    return _is_lying_result(fr)


def is_recovered_posture(fr: Dict[str, Any]) -> bool:
    """True only for a genuinely upright person (sitting or crouching is not recovery).

    Auto-recovery previously counted sitting and crouching as "standing", so a
    victim who sat up, or a helper crouching next to them, resolved the
    incident as Recovered.
    """
    if fr.get("is_down") or fr.get("is_fallen") or fr.get("danger_lying"):
        return False
    if fr.get("is_sitting") or fr.get("is_crouching") or fr.get("is_seated_resting"):
        return False
    return float(fr.get("spine_angle", 0) or 0) >= RECOVERY_MIN_SPINE_ANGLE


class AlertDispatcher:
    LABELS = {
        "fall":"FALL DETECTED",
        "hand_sos":"SILENT SOS HAND",
        "pose_sos":"HANDS UP SOS",
        "critical_sos":"CRITICAL SOS (MULTI-MODAL)",
        "fall_warning":"FALL WARNING",
    }

    def __init__(
        self,
        webhook=None,
        cooldowns=None,
        default_cooldown=300,
        enforce_one_per_file=False,
        reset_file=None,
        reset_check_interval=1.0,
        help_dispatcher=None,
        db=None,
        snapshot_dir: Optional[str] = None,   # FIX 1: added snapshot_dir
    ):
        self.webhook = webhook
        self.help_dispatcher = help_dispatcher
        self.db = db
        self.snapshot_dir = Path(snapshot_dir) if snapshot_dir else ALERT_DIR  # FIX 1
        self._cooldowns = cooldowns or {}
        self._default_cooldown = default_cooldown
        self._enforce_one_per_file = enforce_one_per_file
        self._file_alerted: set[str] = set()
        self._last_event: Dict[str, float] = {}  # [QA-P0-6] was never initialized
        self.save_local = os.getenv("SAVE_LOCAL_SNAPSHOTS", "true").lower() in ("true", "1", "yes")

        try:
            cfg = yaml.safe_load((ROOT / "config/thresholds.yaml").read_text(encoding="utf-8"))
        except Exception:
            cfg = {}
        if "save_local_snapshots" in cfg:
            self.save_local = bool(cfg["save_local_snapshots"])
        self._danger_cfg = cfg.get('danger', {})
        self._record_only_dangerous = cfg.get('record_only_dangerous', True)
        self._record_threshold = self._danger_cfg.get('record_threshold_level', 2)

        self._reset_file = Path(reset_file) if reset_file else LOG_DIR/"reset_alerts"
        self._reset_check_interval = float(reset_check_interval)
        self._reset_mtime = None
        self._reset_thread = None

        self._log = logging.getLogger("alert")
        self._log.setLevel(logging.WARNING)
        if not self._log.handlers:
            try:
                handler = RotatingFileHandler(
                    str(LOG_DIR / "alerts.log"),
                    maxBytes=10 * 1024 * 1024,
                    backupCount=5,
                    encoding="utf-8",
                )
                handler.setFormatter(logging.Formatter("%(asctime)s | %(message)s"))
                self._log.addHandler(handler)
            except Exception:
                pass

        try:
            self._reset_thread = threading.Thread(target=self._reset_watcher, daemon=True)
            self._reset_thread.start()
        except Exception:
            pass

    def _assess_alert_level(self, atype, extra):
        """Return (level_int, level_name, flags)
        level_int: 0=LOG, 1=MED, 2=HIGH, 3=CRITICAL
        """
        if atype == "critical_sos":
            return 3, "CRITICAL", ["MULTI_MODAL_SOS", "SOS_GESTURE"]
        if atype in ("hand_sos", "pose_sos"):
            return 2, "HIGH", ["SOS_GESTURE"]

        level = 0
        level_name = "LOG"
        flags = []
        try:
            fr = None
            if isinstance(extra, dict):
                fr = extra.get('fall_result') or extra.get('fr')
            collapse = 'balance'
            post_state = 'active_recovery'
            env_modifier = 0
            if fr:
                time_to_ground  = fr.get('time_to_ground')
                is_critical     = fr.get('is_critical')
                recovered_quickly = fr.get('recovered_quickly')
                time_lying      = fr.get('time_lying') or 0
                vel_norm        = fr.get('vel_y_norm') or fr.get('avg_vel_norm') or 0.0

                if recovered_quickly:
                    collapse = 'balance'
                    flags.append('BALANCE_STUMBLE')
                else:
                    if is_critical and time_to_ground and time_to_ground > 1.0:
                        collapse = 'medical'
                        flags.append('MEDICAL_COLLAPSE')
                    elif is_critical and time_to_ground and time_to_ground <= 1.0:
                        collapse = 'environmental'
                        flags.append('IMPACT_FALL')
                    else:
                        collapse = 'environmental' if (vel_norm and vel_norm > 0.25) else 'balance'

                immobile_thresh = int(self._danger_cfg.get('immobile_seconds', 5))
                if time_lying >= immobile_thresh:
                    post_state = 'immobile'
                elif time_lying > 0:
                    post_state = 'limited_movement'
                else:
                    post_state = 'active_recovery'

            if isinstance(extra, dict):
                eflags = extra.get('flags') or []
                env_flags = [f for f in eflags if f in ('ROAD_ENVIRONMENT','OUTDOOR_HEAT_RISK','WORKPLACE_HAZARD')]
                if env_flags:
                    env_modifier += 1
                    flags.extend(env_flags)
                age = extra.get('age_group')
                if age in ('elderly', 'child'):
                    env_modifier += 1
                    flags.append('ELDERLY_PRIORITY' if age == 'elderly' else 'CHILD_PRIORITY')

            if collapse == 'medical':
                level = 3 if post_state in ('immobile', 'limited_movement') else 2
            elif collapse == 'environmental':
                level = 3 if post_state == 'immobile' else (2 if post_state == 'limited_movement' else 1)
            else:  # balance
                level = 2 if post_state == 'immobile' else (1 if post_state == 'limited_movement' else 0)

            level = min(3, level + env_modifier)
            level_name = ["LOG","MED","HIGH","CRITICAL"][level]
        except Exception:
            level = 0
            level_name = "LOG"
        return level, level_name, flags

    def _reset_watcher(self):
        while True:
            try:
                if self._reset_file.exists():
                    m = os.path.getmtime(str(self._reset_file))
                    if self._reset_mtime is None or m != self._reset_mtime:
                        self._reset_mtime = m
                        self.reset_file_alerts()
                time.sleep(self._reset_check_interval)
            except Exception:
                time.sleep(self._reset_check_interval)

    def reset_file_alerts(self):
        self._file_alerted.clear()
        print("RUNTIME: cleared file-alerted state")

    def dispatch(self, atype: str, frame, extra=None) -> Optional[Path]:
        track  = extra.get("track_id") if isinstance(extra, dict) else None
        source = extra.get("source")   if isinstance(extra, dict) else None
        key    = f"{atype}:{track}:{source}" if (track is not None or source is not None) else atype
        now_ts = time.time()

        # ── Stumble / quick recovery → log only, skip alert ──────────────
        try:
            if isinstance(extra, dict) and (extra.get('recovered_quickly') or extra.get('skip_if_recovered')):
                if self.save_local:
                    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                    img_path: Optional[Path] = None
                    try:
                        img_path = STUMBLE_DIR / f"stumble_{atype}_{ts}.jpg"
                        cv2.imwrite(str(img_path), frame)
                    except Exception:
                        img_path = None
                    try:
                        with open(LOG_DIR/"stumbles.log", "a") as lf:
                            lf.write(f"{datetime.now().isoformat()} | {atype} | {repr(extra)} | "
                                     f"{img_path.name if img_path else 'none'}\n")
                    except Exception:
                        pass
                print(f"STUMBLE RECORDED: {atype} (recovered quickly)")
                return None
        except Exception:
            pass

        # ── One-alert-per-file enforcement ────────────────────────────────
        if self._enforce_one_per_file and source:
            try:
                if Path(str(source)).exists():
                    file_key = f"{source}:{atype}"
                    if file_key in self._file_alerted:
                        print(f"ALERT SKIPPED: {self.LABELS.get(atype, atype.upper())} (already alerted for file+event)")
                        return None
            except Exception:
                pass

        # ── Assess level ONCE ─────────────────────────────────────────────
        level, level_name, flags = self._assess_alert_level(atype, extra)  # FIX 3: computed once

        # merge flags into extra
        if isinstance(extra, dict):
            extra['flags'] = list(set((extra.get('flags') or []) + flags))

        if self._record_only_dangerous and level < self._record_threshold:
            print(f"ALERT SKIPPED: {atype} (level {level_name} below record threshold)")
            return None

        # ── Cooldown check ────────────────────────────────────────────────
        cooldown = self._cooldowns.get(atype, self._default_cooldown)
        if now_ts - self._last_event.get(key, 0) < cooldown:
            print(f"ALERT SKIPPED: {self.LABELS.get(atype, atype.upper())} (duplicate within cooldown)")
            return None

        # ── Save image or encode Base64 ───────────────────────────────────
        ts         = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        event_uuid = str(uuid.uuid4())
        label      = self.LABELS.get(atype, atype.upper())
        self._last_event[key] = now_ts

        # Convert frame to in-memory Base64 data URL
        b64_url = frame_to_base64(frame)
        path = None

        if self.save_local:
            path = self.snapshot_dir / f"{atype}_{ts}.jpg"
            self.snapshot_dir.mkdir(parents=True, exist_ok=True)
            try:
                cv2.imwrite(str(path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            except Exception:
                cv2.imwrite(str(path), frame)
            print(f"[SNAPSHOT SAVED] {path}")

            # ── Write metadata JSON ───────────────────────────────────────────
            try:
                meta = {
                    'ts': ts, 'event': atype, 'label': label,
                    'file': path.name, 'level': int(level),
                    'level_name': level_name, 'flags': flags,
                    'extra': extra or {}
                }
                with open(path.with_suffix('.json'), 'w') as mf:
                    json.dump(meta, mf, indent=2)
            except Exception:
                pass

        snapshot_val = str(path) if (self.save_local and path) else b64_url

        # ── MongoDB persist ───────────────────────────────────────────────
        if self.db:
            try:
                _det_type_map = {"fall": "Fall", "hand_sos": "Gesture", "pose_sos": "Gesture", "critical_sos": "Gesture", "object_event": "ObjectMissing"}
                _sev_map = {0: "Low", 1: "Medium", 2: "High", 3: "Critical"}
                source_id   = extra.get("source_id") if isinstance(extra, dict) else None
                source_path = extra.get("source")    if isinstance(extra, dict) else None
                track_id    = extra.get("track_id")  if isinstance(extra, dict) else None
                location    = extra.get("location")  if isinstance(extra, dict) else None
                self.db.insert_incident(
                    event_uuid     = event_uuid,
                    detection_type = _det_type_map.get(atype, "Fall"),
                    zone           = location or "Unknown-0",
                    confidence     = float(extra.get("confidence", 0.0)) if isinstance(extra, dict) else 0.0,
                    timestamp      = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                    severity       = _sev_map.get(level, "High"),
                    metadata       = {
                        "cameraId": source_id or source_path,
                        "personCount": 1,
                        "trackId": track_id,
                        "imagePath": snapshot_val,
                        "originalEventType": atype,
                        "originalSeverity": level,
                        "originalSeverityName": level_name,
                        "flags": flags,
                        "extra": extra or {},
                    },
                )
            except Exception as e:
                self._log.warning(f"MongoDB event insert failed: {e}")
                print(f"[WARN] MongoDB event insert failed: {e}")

        # ── One-per-file mark ─────────────────────────────────────────────
        if self._enforce_one_per_file and source:
            try:
                if Path(str(source)).exists():
                    self._file_alerted.add(f"{source}:{atype}")
            except Exception:
                pass

        log_name = path.name if path else "in-memory (base64)"
        self._log.warning(f"{label} | {repr(extra)} | {log_name}")
        print(f"ALERT: {label} | {log_name}")

        # ── Help request ──────────────────────────────────────────────────
        if self.help_dispatcher:
            try:
                if self.help_dispatcher.should_send_help_request(atype, level):
                    self.help_dispatcher.dispatch_help_request(
                        event_uuid=event_uuid, event_type=atype,
                        severity=level, severity_name=level_name,
                        location=(extra.get("location") if isinstance(extra, dict) else None) or "unknown",
                        source_id=extra.get("source") if isinstance(extra, dict) else None,
                        track_id=extra.get("track_id") if isinstance(extra, dict) else None,
                        image_path=snapshot_val, frame=frame, extra=extra,
                    )
            except Exception as e:
                self._log.warning(f"Help request dispatch failed: {e}")
                print(f"[WARN] Help request error: {e}")

        return snapshot_val