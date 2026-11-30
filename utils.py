import cv2, os, time, uuid
import numpy as np
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from security import mask_url

ROOT = Path(__file__).resolve().parent

def preprocess(frame, w, h):
    if frame.shape[1]!=w or frame.shape[0]!=h:
        frame = cv2.resize(frame,(w,h))
    return frame

# ── Font paths ────────────────────────────────────────────────────────────────
# BUG FIX: NotoSansThai has no Latin glyphs → use two separate fonts
# - NotoSans     → Latin / ASCII / digits / symbols
# - NotoSansThai → Thai script (U+0E00–U+0E7F)

_LATIN_FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/System/Library/Fonts/Supplemental/Tahoma.ttf",
    "/Library/Fonts/Arial.ttf",
]

_THAI_FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/noto/NotoSansThai-Regular.ttf",
    "/usr/share/fonts/truetype/tlwg/Sarabun.ttf",
    "/Users/nurulhudaadamishaq/Library/Fonts/removed_by_sos_backup_20260430_223819/NotoSansThai-Regular.ttf",
    "/Users/nurulhudaadamishaq/Library/Fonts/NotoSansThai-Regular.ttf",
    "/Library/Fonts/NotoSansThai-Regular.ttf",
    "/System/Library/Fonts/Thonburi.ttf",
]

def _first_existing(candidates):
    for p in candidates:
        if Path(p).exists():
            return p
    return None

_latin_font_path = _first_existing(_LATIN_FONT_CANDIDATES)
_thai_font_path  = _first_existing(_THAI_FONT_CANDIDATES)

_font_cache: dict = {}

def _get_fonts(size: int):
    """Return (font_latin, font_thai), cached by size."""
    if size not in _font_cache:
        fl = (ImageFont.truetype(_latin_font_path, size)
              if _latin_font_path else ImageFont.load_default())
        ft = (ImageFont.truetype(_thai_font_path, size)
              if _thai_font_path else fl)
        _font_cache[size] = (fl, ft)
    return _font_cache[size]


def _is_thai(ch: str) -> bool:
    return '\u0e00' <= ch <= '\u0e7f'


def _split_segments(text: str):
    """Split text into a list of (is_thai, segment_str)."""
    if not text:
        return []
    segs, cur, cur_thai = [], [], _is_thai(text[0])
    for ch in text:
        t = _is_thai(ch)
        if t == cur_thai:
            cur.append(ch)
        else:
            segs.append((cur_thai, ''.join(cur)))
            cur, cur_thai = [ch], t
    segs.append((cur_thai, ''.join(cur)))
    return segs


def _measure_mixed(text: str, size: int) -> tuple[int, int]:
    """Measure (width, height) of mixed Thai/Latin text."""
    font_l, font_t = _get_fonts(size)
    tmp  = Image.new("RGB", (1, 1))
    draw = ImageDraw.Draw(tmp)
    total_w, max_h = 0, 0
    for is_thai, seg in _split_segments(text):
        font = font_t if is_thai else font_l
        bb   = draw.textbbox((0, 0), seg, font=font)
        total_w += bb[2] - bb[0]
        max_h    = max(max_h, bb[3] - bb[1])
    return int(total_w), int(max_h)


def _draw_mixed(draw: ImageDraw.ImageDraw, pos: tuple, text: str,
                size: int = 32, fill: tuple = (255, 255, 255)):
    """Draw mixed Thai/Latin text, rendering each segment with the correct font."""
    font_l, font_t = _get_fonts(size)
    x, y = pos
    for is_thai, seg in _split_segments(text):
        font = font_t if is_thai else font_l
        bb   = draw.textbbox((0, 0), seg, font=font)
        draw.text((x, y), seg, fill=fill, font=font)
        x   += bb[2] - bb[0]


def add_sos_badge(frame, event_type: str, location: str = "", time_str: str = ""):
    """
    Add an SOS event badge to the image (full-width, red background, Thai+English supported)

    Args:
        frame:      OpenCV image (BGR)
        event_type: "fall_warning" | "fall" | "hand_sos"
        location:   Location name (Thai script supported)
        time_str:   Time string

    Returns:
        Modified frame with badge
    """
    h, w = frame.shape[:2]
    badge_height = 60
    font_size    = 32

    # ── Label mapping ─────────────────────────────────────────────────────────
    labels = {
        "fall_warning": "FALL WARNING",
        "fall":         "FALL DETECTED",
        "hand_sos":     "SILENT SOS HAND",
        "pose_sos":     "HANDS UP SOS",
    }
    label = labels.get(event_type, "ALERT")

    # ── Badge background (red for all alert types) ────────────────────────────
    cv2.rectangle(frame, (0, 0), (w, badge_height), (0, 0, 200), -1)

    # ── Compose text ─────────────────────────────────────────────────────────
    parts = [label]
    if location:
        parts.append(f"@ {location}")
    if time_str:
        parts.append(time_str)
    text = "  |  ".join(parts)

    # ── Render with PIL (Thai-safe) ───────────────────────────────────────────
    try:
        pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        draw    = ImageDraw.Draw(pil_img)

        _, th = _measure_mixed(text, font_size)
        y_pos = max(0, (badge_height - th) // 2)

        _draw_mixed(draw, (20, y_pos), text, size=font_size, fill=(255, 255, 255))

        frame = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

    except Exception as e:
        # Fallback: ASCII-only cv2.putText
        print(f"[WARN] PIL text rendering failed: {e}")
        fallback = f"{label} @ {location} {time_str}".strip()
        cv2.putText(frame, fallback, (20, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)

    return frame


class Visualizer:
    def __init__(self):
        self._t = []

    def fps(self, frame):
        now = time.time()
        self._t = [t for t in self._t if now - t < 1.0]
        self._t.append(now)
        cv2.putText(frame, f"FPS {len(self._t)}", (10, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 200, 200), 1)

    def banner(self, frame, atype):
        c = {"fall_warning": (0, 165, 255),
             "fall":         (0, 0, 220),
             "hand_sos":     (0, 200, 0),
             "pose_sos":     (0, 165, 255),
             "critical_sos": (0, 0, 255)}.get(atype, (0, 0, 220))
        l = {"fall_warning": "FALL WARNING",
             "fall":         "FALL DETECTED",
             "hand_sos":     "SILENT SOS HAND",
             "pose_sos":     "HANDS UP SOS",
             "critical_sos": "CRITICAL SOS"}.get(atype, str(atype).upper())
        h, w = frame.shape[:2]
        cv2.rectangle(frame, (0, h - 50), (w, h), c, -1)
        cv2.putText(frame, f"!!! {l} !!!", (20, h - 14),
                    cv2.FONT_HERSHEY_DUPLEX, 1.0, (255, 255, 255), 2)

    def hand_state(self, frame, state):
        s = ["—", "open palm", "thumb in", "SOS!"]
        c = [(150, 150, 150), (255, 200, 0), (0, 165, 255), (0, 220, 0)]
        cv2.putText(frame, f"Hand: {s[state]}", (10, 56),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, c[state], 1)


def frame_to_base64(frame, max_width: int = 640, quality: int = 75) -> str:
    """Convert an OpenCV frame to a compressed JPEG Base64 Data URL in-memory without saving to disk."""
    if frame is None:
        return ""
    import base64
    try:
        h, w = frame.shape[:2]
        if max_width and w > max_width:
            scale = max_width / float(w)
            frame = cv2.resize(frame, (max_width, int(h * scale)), interpolation=cv2.INTER_AREA)
        success, buffer = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if not success:
            return ""
        b64 = base64.b64encode(buffer).decode('utf-8')
        return f"data:image/jpeg;base64,{b64}"
    except Exception as e:
        print(f"[WARN] frame_to_base64 error: {e}")
        return ""


def create_bbox_snapshot_base64(
    frame,
    bbox=None,
    label: str = "",
    color: tuple = (0, 0, 255),
    max_width: int = 1280,
    quality: int = 80,
    coord_size: tuple = None,
) -> str:
    """
    Creates an in-memory Base64 snapshot with bounding box only (NO BANNER).
    Does NOT write any JPEG file to disk.
    If coord_size=(coord_w, coord_h) is provided and differs from frame shape,
    bbox is automatically scaled to match the image dimensions.
    Returns: 'data:image/jpeg;base64,...'
    """
    if frame is None:
        return ""
    img = frame.copy()
    if bbox is not None:
        bx1, by1, bx2, by2 = [float(v) for v in bbox]
        ih, iw = img.shape[:2]
        if coord_size and len(coord_size) == 2:
            cw, ch = coord_size
            if cw > 0 and ch > 0 and (cw != iw or ch != ih):
                sx = iw / float(cw)
                sy = ih / float(ch)
                bx1, by1, bx2, by2 = bx1 * sx, by1 * sy, bx2 * sx, by2 * sy
        bx1, by1 = max(0, int(bx1)), max(0, int(by1))
        bx2, by2 = min(iw - 1, int(bx2)), min(ih - 1, int(by2))
        cv2.rectangle(img, (bx1, by1), (bx2, by2), color, 3)
        if label:
            (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
            bg_y1 = max(0, by1 - lh - 10)
            bg_y2 = by1
            cv2.rectangle(img, (bx1, bg_y1), (min(iw - 1, bx1 + lw + 10), bg_y2), color, -1)
            cv2.putText(
                img,
                label,
                (bx1 + 5, bg_y2 - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
    return frame_to_base64(img, max_width=max_width, quality=quality)


import json
from datetime import datetime
from typing import Union, Optional, Tuple

def _sanitize_meta(obj):
    if isinstance(obj, dict):
        return {
            k: (mask_url(v) if isinstance(v, str) and ("rtsp://" in v or "http://" in v or "https://" in v) else _sanitize_meta(v))
            for k, v in obj.items()
        }
    if isinstance(obj, list):
        return [_sanitize_meta(x) for x in obj]
    return obj


def _append_rotating_log(log_path: Path, line: str, max_bytes: int = 10 * 1024 * 1024, backups: int = 5) -> None:
    """Append line to log file with simple size-based rotation so disk never fills."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        if log_path.exists() and log_path.stat().st_size >= max_bytes:
            for idx in range(backups - 1, 0, -1):
                src = log_path.with_name(f"{log_path.name}.{idx}")
                dst = log_path.with_name(f"{log_path.name}.{idx + 1}")
                if src.exists():
                    os.replace(src, dst)
            os.replace(log_path, log_path.with_name(f"{log_path.name}.1"))
    except OSError:
        pass
    with open(log_path, "a", encoding="utf-8") as lf:
        lf.write(line)


def cleanup_old_snapshots(
    directories=None,
    retention_days: Optional[float] = None,
    now_ts: Optional[float] = None,
) -> int:
    """Delete snapshot/alert artifacts (`.jpg`, `.png`, `.json`) older than `retention_days`.
    Returns number of deleted files. Set `SNAPSHOT_RETENTION_DAYS=0` to disable.
    """
    if retention_days is None:
        try:
            retention_days = float(os.getenv("SNAPSHOT_RETENTION_DAYS", "14"))
        except ValueError:
            retention_days = 14.0
    if retention_days <= 0:
        return 0
    cutoff = (now_ts if now_ts is not None else time.time()) - (retention_days * 86400.0)
    dirs = directories or [ROOT / "logs" / "snapshots", ROOT / "alerts", ROOT / "logs" / "stumbles"]
    removed = 0
    for d in dirs:
        dp = Path(d)
        if not dp.is_dir():
            continue
        try:
            for entry in dp.iterdir():
                if not entry.is_file() or entry.name.startswith("."):
                    continue
                if entry.suffix.lower() not in (".jpg", ".jpeg", ".png", ".json"):
                    continue
                try:
                    if entry.stat().st_mtime < cutoff:
                        entry.unlink()
                        removed += 1
                except OSError:
                    pass
        except OSError:
            pass
    return removed


def save_annotated_snapshot(
    frame,
    event_type: str,
    bbox=None,
    label: str = "",
    color: tuple = (0, 0, 255),
    coord_size: tuple = None,
    snapshot_dir: Union[str, Path] = None,
    save_local: bool = True,
    extra_meta: dict = None,
    max_width: int = 1280,
    quality: int = 90,
    all_tracks: Optional[list] = None,
    status_code: Optional[int] = None,
    **_ignored_kwargs,
) -> Tuple[str, Optional[str]]:
    """
    Annotates frame with bounding box and label.
    1. Returns base64 data URL string.
    2. If save_local is True:
       - Saves JPEG image to snapshot_dir / f"{event_type}_{ts}_{rand}.jpg"
       - Saves JSON metadata to matching `.json`
       - Appends line to logs/alerts.log (with rotation)
       - Returns (base64_str, str(file_path))
    Otherwise returns (base64_str, None).
    """
    if frame is None:
        return "", None

    img = frame.copy()
    ih, iw = img.shape[:2]

    # Only draw the person involved in the incident (do not box uninvolved bystanders)
    if bbox is not None:
        bx1, by1, bx2, by2 = [float(v) for v in bbox]
        if coord_size and len(coord_size) == 2:
            cw, ch = coord_size
            if cw > 0 and ch > 0 and (cw != iw or ch != ih):
                sx = iw / float(cw)
                sy = ih / float(ch)
                bx1, by1, bx2, by2 = bx1 * sx, by1 * sy, bx2 * sx, by2 * sy
        bx1, by1 = max(0, int(bx1)), max(0, int(by1))
        bx2, by2 = min(iw - 1, int(bx2)), min(ih - 1, int(by2))
        cv2.rectangle(img, (bx1, by1), (bx2, by2), color, 3)
        if label:
            (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
            bg_y1 = max(0, by1 - lh - 10)
            bg_y2 = by1
            cv2.rectangle(img, (bx1, bg_y1), (min(iw - 1, bx1 + lw + 10), bg_y2), color, -1)
            cv2.putText(
                img,
                label,
                (bx1 + 5, bg_y2 - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

    b64_url = frame_to_base64(img, max_width=max_width, quality=quality)
    saved_path_str = None
    clean_meta = _sanitize_meta(extra_meta or {})
    if status_code is not None and isinstance(clean_meta, dict):
        clean_meta.setdefault("status_code", int(status_code))

    if save_local:
        try:
            s_dir = Path(snapshot_dir) if snapshot_dir else (ROOT / "logs" / "snapshots")
            if not s_dir.is_absolute():
                s_dir = ROOT / s_dir
            s_dir.mkdir(parents=True, exist_ok=True)
            safe_etype = "".join(c if c.isalnum() or c in ("_", "-") else "_" for c in str(event_type))
            ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            # [SECURITY + CONCURRENCY] 48-bit random suffix prevents multi-camera collision & URL enumeration
            rand_tag = uuid.uuid4().hex[:12]
            out_file = s_dir / f"{safe_etype}_{ts}_{rand_tag}.jpg"
            cv2.imwrite(str(out_file), img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
            saved_path_str = str(out_file)

            # Metadata JSON
            meta_file = out_file.with_suffix('.json')
            meta_data = {
                "timestamp": datetime.now().isoformat(),
                "event_type": event_type,
                "label": label,
                "image_file": out_file.name,
                "bbox": [int(v) for v in bbox] if bbox is not None else None,
                "extra": clean_meta,
            }
            with open(meta_file, 'w', encoding='utf-8') as f:
                json.dump(meta_data, f, indent=2, ensure_ascii=False, default=str)

            # Append to logs/alerts.log with size rotation
            log_line = f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S,%f')[:-3]} | ALERT: {label or event_type.upper()} | file={out_file.name} | {repr(clean_meta)}\n"
            _append_rotating_log(ROOT / "logs" / "alerts.log", log_line)

            print(f"  [SNAPSHOT SAVED] {out_file} (logged to logs/alerts.log)")
        except Exception as e:
            print(f"[ERROR] [SNAPSHOT ERROR] Failed to save snapshot: {e}")

    return b64_url, saved_path_str