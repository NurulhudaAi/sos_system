#!/usr/bin/env python3
"""
model_server.py

[FIX — Object Guardian zero-detection bug]
Root cause: `/detect_all` used ONLY the pose model (yolov8n-pose.pt) for
both people AND objects. Ultralytics pose models have exactly one class
(person, class_id=0), so the `else: objects.append(det)` branch could
NEVER fire — `objects` was always `[]`, so ObjectGuardian.update() never
saw anything to track (tp=0, fp=0, fn=all — confirmed via empty
raw_predictions_object.csv, only header row, zero data rows).

Fix: load a SECOND general-purpose YOLO model (COCO, 80 classes, e.g.
yolov8n.pt) purely for object detection. The pose model is still used
for people/keypoints (fall + hand_sos still need keypoints). Object
model results are merged in, skipping its own person (class 0)
detections since people already come from the pose model.

Config (config/thresholds.yaml -> general:):
    object_model: "../models/yolov8n.pt"   # optional override
    object_conf:  0.4                       # optional override
                                             # falls back to
                                             # object_guardian.min_confidence
                                             # then 0.4

If the object model file is missing, object detection is disabled with
a warning (fall/hand_sos pipeline keeps working — no hard crash).

[FIX — optional custom laying/standing pose model]
Root cause of "fall sometimes not detected on RTSP": the generic
COCO-pretrained yolov8n-pose.pt is trained overwhelmingly on standing /
walking people. Its person-detection confidence (and keypoint
confidence) commonly degrades — sometimes below `person_conf` entirely —
for someone lying flat, prone, or partially occluded. When that
happens, `_detect_people` returns NO bbox for that person at all, so
FallDetector.process() never even runs for them that frame, regardless
of how good its geometry/motion logic is downstream.

Fix: support an OPTIONAL second pose model fine-tuned specifically on
laying/standing posture (see the FallGuard notebook — trains
yolov8n-pose.pt further with a 2-class laying/standing head, still
17 keypoints). When configured and loadable, this model is used as the
PRIMARY person detector (better recall for lying poses, still gives
keypoints for FallDetector's geometry math) and its class output is
passed through as `posture_class` / `posture_conf` per person so
FallDetector can use it as a direct, geometry-independent "this is a
laying person" signal.

Config (config/thresholds.yaml -> general:):
    fall_pose_model: "../models/fallguard_yolov8pose.pt"   # optional
    fall_pose_class_map:                                    # optional override
      0: laying
      1: standing

If `fall_pose_model` is not set or the file can't be loaded, everything
falls back exactly to the previous behavior (generic pose model only,
no posture_class/posture_conf in the response) — fully backward
compatible.
"""
from fastapi import FastAPI, UploadFile, File, HTTPException, Response, Body, Query, Depends, Header
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from typing import Optional, List, Dict, Any
import uvicorn
import os
import yaml, time, io, logging
from pathlib import Path
import numpy as np
import cv2
try:  # [PROD] load .env so AI_SERVICE_KEY / CORS_ORIGINS apply when run outside docker
    from dotenv import load_dotenv
    load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))
except Exception:
    pass
from security import (check_api_key, cors_origins, is_allowed_frame_source,
                      safe_child_path, mask_url, expected_api_key, is_production,
                      snapshot_protection_enabled, verify_snapshot_access)

_ENV_LOADED = False


def _ensure_env_loaded() -> None:
    """Load and validate .env once per process (was re-run on every DB request,
    re-printing the config and able to create a default .env in the container)."""
    global _ENV_LOADED
    if _ENV_LOADED:
        return
    from config.env_manager import init_env
    init_env(require_edit=False)
    _ENV_LOADED = True


MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", str(10 * 1024 * 1024)))


def _read_bounded_image(image: UploadFile) -> Optional[np.ndarray]:
    """Read uploaded image with strict byte cap to prevent OOM DoS."""
    data = image.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Uploaded image exceeds maximum size ({MAX_UPLOAD_BYTES} bytes)",
        )
    if not data:
        return None
    arr = np.frombuffer(data, np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


from ultralytics import YOLO
import socket

logger = logging.getLogger("model_server")

app = FastAPI()
# [PROD] CORS origins configurable via CORS_ORIGINS (comma-separated).
# Wildcard origins + credentials is unsafe (and rejected by browsers) → only
# allow credentials when explicit origins are configured.
_CORS = cors_origins()
app.add_middleware(
    CORSMiddleware,
    allow_origins=_CORS,
    allow_credentials=("*" not in _CORS),
    allow_methods=["*"],
    allow_headers=["*"],
)


def require_api_key(
    x_api_key: Optional[str] = Header(None),
    x_ai_service_key: Optional[str] = Header(None),
):
    """[PROD] Require `X-API-Key: <AI_SERVICE_KEY>`. Fails CLOSED in production.

    `X-AI-Service-Key` is accepted as an alias because the Node.js backend
    (cctv service → POST /api/camera/{code}/zones) uses that header name.
    """
    if is_production() and not expected_api_key():
        raise HTTPException(
            status_code=503,
            detail="Server misconfigured: AI_SERVICE_KEY must be set in production",
        )
    if not check_api_key(x_api_key or x_ai_service_key):
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key")


if not expected_api_key():
    logging.getLogger("model_server").warning(
        "[SECURITY] AI_SERVICE_KEY not set — model server API is UNAUTHENTICATED")
    if is_production():
        print("[SECURITY] [WARN] APP_ENV=production but AI_SERVICE_KEY is not set — API is open!")
if is_production() and not snapshot_protection_enabled():
    print("[SECURITY] [WARN] PROTECT_SNAPSHOTS=false in production — emergency snapshots are publicly downloadable!")
ROOT = Path(__file__).resolve().parent
SNAPSHOT_ROOT = ROOT / "logs" / "snapshots"
cfg = yaml.safe_load((ROOT/"config/thresholds.yaml").read_text())
GENERAL = cfg.get('general', {})

def resolve_model_path(model_path_str: Optional[str], default_name: str = "") -> str:
    path_str = model_path_str or default_name
    if not path_str:
        return ""
    p = Path(path_str)
    if p.is_absolute() and p.exists():
        return str(p)
    # 1. Direct match relative to project ROOT
    if (ROOT / p).exists():
        return str((ROOT / p).resolve())
    # 2. Check inside project's models/ directory
    if (ROOT / "models" / p.name).exists():
        return str((ROOT / "models" / p.name).resolve())
    # 3. Check parent directory ../models/ (legacy support)
    if (ROOT.parent / "models" / p.name).exists():
        return str((ROOT.parent / "models" / p.name).resolve())
    return path_str

_yolo_model_str = GENERAL.get('yolo_model', 'models/yolov8m-pose.pt')
YOLO_MODEL = resolve_model_path(_yolo_model_str, 'models/yolov8m-pose.pt')
PERSON_CONF = GENERAL.get('person_conf', 0.30)

_object_model_str = GENERAL.get('object_model', 'models/yolov8n.pt')
OBJECT_MODEL = resolve_model_path(_object_model_str, 'models/yolov8n.pt')
OBJECT_CONF  = GENERAL.get(
    'object_conf',
    cfg.get('object_guardian', {}).get('min_confidence', 0.4)
)

_fall_pose_str = GENERAL.get('fall_pose_model')
FALL_POSE_MODEL = resolve_model_path(_fall_pose_str) if _fall_pose_str else None
FALL_POSE_CONF  = GENERAL.get('fall_pose_conf', PERSON_CONF)
FALL_POSE_CLASS_MAP = GENERAL.get('fall_pose_class_map', {0: 'laying', 1: 'standing'})
# normalize keys to int (yaml may load them as int already, but be safe)
FALL_POSE_CLASS_MAP = {int(k): v for k, v in FALL_POSE_CLASS_MAP.items()}

# [NEW] IoU / containment fallback config
FALL_POSE_IOU_THRESH = cfg.get('fall', {}).get('fall_pose_iou_thresh', 0.3)
FALL_POSE_CONTAINMENT_FALLBACK = cfg.get('fall', {}).get('fall_pose_containment_fallback', True)

# [CLAHE] Contrast Limited Adaptive Histogram Equalization
# Improves detection accuracy in low-contrast / variable-lighting conditions.
# Validated in eval: report_after_clahe showed F1=1.0 for both fall and hand_sos
# with 0 false alarms, vs 815+ false alarms/hr without CLAHE.
CLAHE_CFG    = cfg.get('clahe', {})
CLAHE_ENABLED = CLAHE_CFG.get('enabled', True)
CLAHE_CLIP    = CLAHE_CFG.get('clip_limit', 2.0)
CLAHE_GRID    = tuple(CLAHE_CFG.get('tile_grid_size', [8, 8]))

# choose device
import torch
DEVICE = ("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
print(f"[model-server] Device: {DEVICE}")

# load pose model once (people + keypoints — fall/hand_sos rely on this)
print(f"[model-server] Loading YOLO pose model: {YOLO_MODEL}")
yolo = YOLO(YOLO_MODEL)
print("[model-server] Pose model loaded")

# [FIX] load general-object model once (Object Guardian relies on this)
yolo_obj = None
try:
    print(f"[model-server] Loading YOLO object model: {OBJECT_MODEL}")
    yolo_obj = YOLO(OBJECT_MODEL)
    OBJ_NAMES = yolo_obj.names  # {class_id: class_name}
    print(f"[model-server] Object model loaded ({len(OBJ_NAMES)} classes)")
except Exception as e:
    OBJ_NAMES = {}
    print(f"[WARN] [model-server] Object model NOT loaded ({e}) — "
          f"Object Guardian will see zero objects until '{OBJECT_MODEL}' "
          f"is available. Fall/hand_sos detection is unaffected.")

# Optional custom laying/standing pose model.
# When present, this REPLACES the generic pose model as the primary
# person detector (better recall on lying/prone poses), while still
# providing 17-keypoint output for FallDetector's geometry math.
yolo_fall_pose = None
if FALL_POSE_MODEL:
    try:
        print(f"[model-server] Loading custom fall-pose model: {FALL_POSE_MODEL}")
        yolo_fall_pose = YOLO(FALL_POSE_MODEL)
        print(f"[model-server] Custom fall-pose model loaded "
              f"(classes={yolo_fall_pose.names})")
    except Exception as e:
        yolo_fall_pose = None
        print(f"[WARN] [model-server] Custom fall-pose model NOT loaded ({e}) — "
              f"falling back to generic pose model only. Set "
              f"general.fall_pose_model in thresholds.yaml once your "
              f"trained weights (e.g. FallGuard_YOLOv8Pose.pt) are in place.")

@app.get('/health')
def health():
    return {
        "status": "ok",
        "device": DEVICE,
        "object_model_loaded": yolo_obj is not None,
        "fall_pose_model_loaded": yolo_fall_pose is not None,
        "clahe_enabled": CLAHE_ENABLED,
    }

@app.post('/detect', dependencies=[Depends(require_api_key)])
def detect(image: UploadFile = File(...)):
    frame = _read_bounded_image(image)
    if frame is None:
        return {"detections": []}
    h, w = frame.shape[:2]
    try:
        with _INFER_LOCK:
            results = yolo(frame, conf=PERSON_CONF, classes=[0])
    except Exception as e:
        print('[model-server] inference error', e)
        return {"detections": []}
    dets = []
    if not results or results[0].boxes is None:
        return {"detections": []}
    boxes = results[0].boxes
    kpts = getattr(results[0], 'keypoints', None)
    # boxes.xyxy is an array of [x1,y1,x2,y2]
    xy = None
    try:
        xy = boxes.xyxy.cpu().numpy()
    except Exception:
        try:
            xy = np.array(boxes.xyxy)
        except Exception:
            xy = []
    confs = []
    try:
        confs = boxes.conf.cpu().numpy().tolist()
    except Exception:
        try:
            confs = list(boxes.conf)
        except Exception:
            confs = []
    # keypoints handling
    kpts_all = []
    if kpts is not None and getattr(kpts, 'data', None) is not None:
        try:
            karr = kpts.data.cpu().numpy()
            # karr: (N, K, 3)
            for kp in karr:
                # convert to pixel coords if normalized
                kp_list = []
                for x,y,c in kp:
                    if 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0:
                        kp_list.append([float(x*w), float(y*h), float(c)])
                    else:
                        kp_list.append([float(x), float(y), float(c)])
                kpts_all.append(kp_list)
        except Exception:
            # fallback iterate
            try:
                for item in kpts.data:
                    kp = np.array(item)
                    kp_list=[]
                    for x,y,c in kp:
                        if 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0:
                            kp_list.append([float(x*w), float(y*h), float(c)])
                        else:
                            kp_list.append([float(x), float(y), float(c)])
                    kpts_all.append(kp_list)
            except Exception:
                kpts_all = []

    for i_box, box in enumerate(xy.tolist() if hasattr(xy, 'tolist') else xy):
        x1,y1,x2,y2 = [float(v) for v in box]
        conf = float(confs[i_box]) if i_box < len(confs) else 0.0
        kp = kpts_all[i_box] if i_box < len(kpts_all) else []
        dets.append({
            'bbox':[x1,y1,x2,y2],
            'conf': conf,
            'keypoints': kp
        })
    return {"detections": dets}


def _apply_clahe(frame):
    """Apply CLAHE preprocessing to improve detection in variable lighting.
    
    Converts to LAB color space, applies CLAHE to the L (lightness) channel,
    then converts back to BGR. This normalizes contrast without affecting
    color balance, improving YOLO and MediaPipe detection accuracy.
    
    Toggle via config/thresholds.yaml → clahe.enabled (default: true).
    """
    if not CLAHE_ENABLED:
        return frame
    try:
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=CLAHE_GRID)
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    except Exception as e:
        print(f"[model-server] CLAHE error (returning original frame): {e}")
        return frame


def _extract_pose_dets(results, h, w, with_posture=False):
    """Shared parsing for a pose-model result set → list of person dicts.

    When with_posture=True, also reads results[0].boxes.cls (the
    laying/standing class head of the custom fall-pose model) and
    attaches posture_class/posture_conf per detection.
    """
    people = []
    if not results or results[0].boxes is None:
        return people

    boxes = results[0].boxes
    kpts = getattr(results[0], 'keypoints', None)

    try:
        xy = boxes.xyxy.cpu().numpy()
    except Exception:
        try:
            xy = np.array(boxes.xyxy)
        except Exception:
            xy = []

    try:
        confs = boxes.conf.cpu().numpy().tolist()
    except Exception:
        try:
            confs = list(boxes.conf)
        except Exception:
            confs = []

    classes = None
    if with_posture:
        try:
            classes = boxes.cls.cpu().numpy().astype(int).tolist()
        except Exception:
            try:
                classes = [int(c) for c in boxes.cls]
            except Exception:
                classes = None

    kpts_all = []
    if kpts is not None and getattr(kpts, 'data', None) is not None:
        try:
            karr = kpts.data.cpu().numpy()
            for kp in karr:
                kp_list = []
                for x, y, c in kp:
                    if 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0:
                        kp_list.append([float(x * w), float(y * h), float(c)])
                    else:
                        kp_list.append([float(x), float(y), float(c)])
                kpts_all.append(kp_list)
        except Exception:
            try:
                for item in kpts.data:
                    kp = np.array(item)
                    kp_list = []
                    for x, y, c in kp:
                        if 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0:
                            kp_list.append([float(x * w), float(y * h), float(c)])
                        else:
                            kp_list.append([float(x), float(y), float(c)])
                    kpts_all.append(kp_list)
            except Exception:
                kpts_all = []

    for i_box, box in enumerate(xy.tolist() if hasattr(xy, 'tolist') else xy):
        x1, y1, x2, y2 = [float(v) for v in box]
        conf = float(confs[i_box]) if i_box < len(confs) else 0.0
        kp = kpts_all[i_box] if i_box < len(kpts_all) else []
        person = {'bbox': [x1, y1, x2, y2], 'conf': conf, 'keypoints': kp}
        if with_posture and classes is not None and i_box < len(classes):
            cls_id = classes[i_box]
            person['posture_class'] = FALL_POSE_CLASS_MAP.get(cls_id, str(cls_id))
            person['posture_conf'] = conf
        people.append(person)

    return people


def _detect_people(frame, h, w):
    """People detection with keypoints.

    [FIX] Uses the generic COCO pose model as the PRIMARY person detector
    (best recall for all poses/distances), then OVERLAYS posture_class/
    posture_conf from the optional custom fall-pose model by IoU matching.

    Previously the custom model REPLACED the generic model, but it has
    much lower recall (92% miss rate on rtsp1.mp4) — it was trained on a
    small laying/standing dataset and doesn't generalize to all camera
    angles/distances.  The generic model detects people reliably; the
    custom model adds posture classification on top.
    """
    # Step 1: Generic YOLO for person bboxes + keypoints (primary)
    try:
        results = yolo(frame, conf=PERSON_CONF, classes=[0])
    except Exception as e:
        print('[model-server] pose inference error', e)
        return []

    people = _extract_pose_dets(results, h, w, with_posture=False)

    # Step 2: If FallGuard model is available, run it and overlay posture
    if yolo_fall_pose is not None and people:
        try:
            fp_results = yolo_fall_pose(frame, conf=FALL_POSE_CONF)
            fp_dets = _extract_pose_dets(fp_results, h, w, with_posture=True)

            logger.debug("FallGuard detected %d people, generic detected %d",
                         len(fp_dets), len(people))

            # Match FallGuard detections to generic detections by IoU
            for person in people:
                best_iou, best_fp = 0.0, None
                px1, py1, px2, py2 = person['bbox']
                for fp in fp_dets:
                    fx1, fy1, fx2, fy2 = fp['bbox']
                    ix1 = max(px1, fx1); iy1 = max(py1, fy1)
                    ix2 = min(px2, fx2); iy2 = min(py2, fy2)
                    iw = max(0, ix2 - ix1); ih = max(0, iy2 - iy1)
                    inter = iw * ih
                    area_p = max(1e-6, (px2-px1)*(py2-py1))
                    area_f = max(1e-6, (fx2-fx1)*(fy2-fy1))
                    iou = inter / (area_p + area_f - inter) if (area_p + area_f - inter) > 0 else 0
                    if iou > best_iou:
                        best_iou, best_fp = iou, fp

                matched = False
                if best_fp is not None and best_iou >= FALL_POSE_IOU_THRESH:
                    # Primary match: IoU is sufficient
                    person['posture_class'] = best_fp.get('posture_class')
                    person['posture_conf'] = best_fp.get('posture_conf', 0.0)
                    matched = True
                    logger.debug(
                        "IoU match OK: iou=%.3f posture=%s conf=%.2f "
                        "generic_bbox=[%.0f,%.0f,%.0f,%.0f] fg_bbox=[%.0f,%.0f,%.0f,%.0f]",
                        best_iou, best_fp.get('posture_class'), best_fp.get('posture_conf', 0.0),
                        px1, py1, px2, py2, *best_fp['bbox'],
                    )
                elif best_fp is not None and FALL_POSE_CONTAINMENT_FALLBACK:
                    # Fallback: IoU too low but check if FallGuard bbox center
                    # is inside the generic bbox — same person, just very
                    # different bbox shape (common when lying flat / prone).
                    fxc = (best_fp['bbox'][0] + best_fp['bbox'][2]) / 2.0
                    fyc = (best_fp['bbox'][1] + best_fp['bbox'][3]) / 2.0
                    if px1 <= fxc <= px2 and py1 <= fyc <= py2:
                        person['posture_class'] = best_fp.get('posture_class')
                        person['posture_conf'] = best_fp.get('posture_conf', 0.0)
                        matched = True
                        logger.info(
                            "IoU LOW (%.3f < %.1f) but center-containment matched → "
                            "applying posture=%s conf=%.2f  "
                            "generic_bbox=[%.0f,%.0f,%.0f,%.0f] fg_bbox=[%.0f,%.0f,%.0f,%.0f]",
                            best_iou, FALL_POSE_IOU_THRESH,
                            best_fp.get('posture_class'), best_fp.get('posture_conf', 0.0),
                            px1, py1, px2, py2, *best_fp['bbox'],
                        )
                    else:
                        logger.warning(
                            "IoU LOW (%.3f < %.1f) AND center NOT contained → "
                            "posture_class DROPPED for generic_bbox=[%.0f,%.0f,%.0f,%.0f] "
                            "fg_bbox=[%.0f,%.0f,%.0f,%.0f] fg_posture=%s fg_conf=%.2f",
                            best_iou, FALL_POSE_IOU_THRESH,
                            px1, py1, px2, py2, *best_fp['bbox'],
                            best_fp.get('posture_class'), best_fp.get('posture_conf', 0.0),
                        )
                elif best_fp is not None:
                    logger.warning(
                        "IoU LOW (%.3f < %.1f), containment fallback DISABLED → "
                        "posture_class DROPPED for generic_bbox=[%.0f,%.0f,%.0f,%.0f] "
                        "fg_bbox=[%.0f,%.0f,%.0f,%.0f] fg_posture=%s",
                        best_iou, FALL_POSE_IOU_THRESH,
                        px1, py1, px2, py2, *best_fp['bbox'],
                        best_fp.get('posture_class'),
                    )
        except Exception as e:
            logger.error('fall-pose overlay error (continuing without posture): %s', e)

    return people



def _detect_objects(frame):
    """[FIX] General-object detection via separate COCO model.
    Skips class_id==0 (person) since people already come from the pose
    model above — avoids double-counting people as 'objects'.
    """
    objects = []
    if yolo_obj is None:
        return objects
    try:
        results = yolo_obj(frame, conf=OBJECT_CONF)
    except Exception as e:
        print('[model-server] object inference error', e)
        return objects

    if not results or results[0].boxes is None:
        return objects

    boxes = results[0].boxes
    classes = getattr(boxes, 'cls', None)

    try:
        xy = boxes.xyxy.cpu().numpy()
    except Exception:
        try:
            xy = np.array(boxes.xyxy)
        except Exception:
            xy = []

    try:
        confs = boxes.conf.cpu().numpy().tolist()
    except Exception:
        try:
            confs = list(boxes.conf)
        except Exception:
            confs = []

    for i_box, box in enumerate(xy.tolist() if hasattr(xy, 'tolist') else xy):
        cls_id = int(classes[i_box]) if classes is not None and i_box < len(classes) else -1
        if cls_id == 0:
            continue  # person — handled by pose model, skip to avoid dup
        x1, y1, x2, y2 = [float(v) for v in box]
        conf = float(confs[i_box]) if i_box < len(confs) else 0.0
        class_name = OBJ_NAMES.get(cls_id, str(cls_id))
        objects.append({
            'bbox': [x1, y1, x2, y2],
            'conf': conf,
            'class_id': cls_id,
            'class_name': class_name,   # [FIX] was missing entirely before
            'confidence': conf,         # ObjectGuardian reads 'confidence'
        })

    return objects


import threading as _threading
_INFER_LOCK = _threading.Lock()

@app.post('/detect_all', dependencies=[Depends(require_api_key)])
def detect_all(image: UploadFile = File(...)):
    """Detect people (pose model, w/ keypoints, + optional posture_class
    from the custom fall-pose model) and objects (general COCO model) —
    returns both. See module docstring for the fix rationale.

    [QA-P0-7] Was `async def` running blocking YOLO inference directly on
    the event loop → every other request (multi-camera, /health, zones)
    queued behind it. Now a plain `def` (runs in Starlette's threadpool)
    with a lock around inference since Ultralytics models aren't
    thread-safe."""
    frame = _read_bounded_image(image)
    if frame is None:
        return {"people": [], "objects": []}
    h, w = frame.shape[:2]

    # [CLAHE] Apply contrast normalization before all detection
    frame = _apply_clahe(frame)

    with _INFER_LOCK:
        people = _detect_people(frame, h, w)
        objects = _detect_objects(frame)  # [FIX] now actually populated

    return {"people": people, "objects": objects}

@app.get('/snapshot/{filename}')
async def get_snapshot(
    filename: str,
    sig: Optional[str] = Query(None),
    exp: Optional[int] = Query(None),
    x_api_key: Optional[str] = Header(None),
):
    """Serve snapshot files from logs/snapshots directory."""
    filename = filename.strip('{}')
    if not verify_snapshot_access(filename, sig=sig, api_key=x_api_key, exp=exp):
        raise HTTPException(status_code=401, detail="Unauthorized snapshot access")
    snapshot_path = safe_child_path(SNAPSHOT_ROOT, filename)  # [PROD] resolve() + containment
    if snapshot_path is None:
        raise HTTPException(status_code=403, detail="Access denied")
    if not snapshot_path.is_file():
        raise HTTPException(status_code=404, detail=f"Snapshot not found: {filename}")
    return FileResponse(snapshot_path)

@app.get('/snapshot/hand/{filename}')
async def get_hand_snapshot(
    filename: str,
    sig: Optional[str] = Query(None),
    exp: Optional[int] = Query(None),
    x_api_key: Optional[str] = Header(None),
):
    """Serve hand SOS detection snapshot files."""
    filename = filename.strip('{}')
    if not filename.startswith('hand_sos_'):
        raise HTTPException(status_code=400, detail="Invalid hand SOS snapshot filename")
    if not verify_snapshot_access(filename, sig=sig, api_key=x_api_key, exp=exp):
        raise HTTPException(status_code=401, detail="Unauthorized snapshot access")
    snapshot_path = safe_child_path(SNAPSHOT_ROOT, filename)  # [PROD] resolve() + containment
    if snapshot_path is None:
        raise HTTPException(status_code=403, detail="Access denied")
    if not snapshot_path.is_file():
        raise HTTPException(status_code=404, detail=f"Hand snapshot not found: {filename}")
    return FileResponse(snapshot_path)

@app.get('/snapshots/hand', dependencies=[Depends(require_api_key)])
async def list_hand_snapshots(limit: int = 10):
    """List recent hand SOS detection snapshots."""
    if not SNAPSHOT_ROOT.exists():
        return {"snapshots": [], "total": 0}

    hand_files = sorted(
        [f for f in SNAPSHOT_ROOT.glob('hand_sos_*.jpg')],
        key=lambda p: p.stat().st_mtime,
        reverse=True
    )[:limit]

    snapshots = []
    for jpg_file in hand_files:
        json_file = jpg_file.with_suffix('.json')
        snap = {"filename": jpg_file.name, "url": f"/snapshot/hand/{jpg_file.name}"}
        if json_file.exists():
            try:
                import json
                snap["metadata"] = json.loads(json_file.read_text())
            except:
                pass
        snapshots.append(snap)

    return {"snapshots": snapshots, "total": len(snapshots)}

@app.get('/api/incidents/latest', dependencies=[Depends(require_api_key)])
async def get_latest_incident():
    """Retrieve the most recent incident with snapshotUrl from MongoDB Atlas."""
    try:
        import database as db
        col = db._get_db()[db.INCIDENTS_COLLECTION]
        doc = col.find_one({}, sort=[("createdAt", -1)])
        if not doc:
            doc = col.find_one({}, sort=[("_id", -1)])
        if doc:
            doc["_id"] = str(doc["_id"])
            return {"status": "ok", "incident": doc}
        return {"status": "empty", "incident": None}
    except Exception as e:
        logger.error(f"[get_latest_incident] DB query failed: {e}")
        raise HTTPException(status_code=500, detail="Internal database error")

# ─── Camera Frame Grab & Zone Management Endpoints ───────────────────────────

@app.get('/api/camera/{cam_id}/frame', dependencies=[Depends(require_api_key)])
def get_camera_frame(cam_id: str, source: Optional[str] = None):
    """Grab a single fresh JPEG frame from camera cam_id for boundary drawing.

    Resolves cam_id from sources.yaml or MongoDB cctv_cameras (including AES-256-GCM
    encrypted rtsp_url_encrypted). Direct `?source=` override is disabled in
    production unless ALLOW_CUSTOM_FRAME_SOURCE=true.
    """
    from_query = bool(source is not None and str(source).strip() != "")
    input_source = source.strip() if from_query else None
    if not input_source:
        # 1. Check sources.yaml
        sources_path = ROOT / "config" / "sources.yaml"
        if sources_path.exists():
            try:
                s_data = yaml.safe_load(sources_path.read_text(encoding="utf-8")) or {}
                for s in s_data.get("sources", []):
                    if str(s.get("id")) == cam_id or str(s.get("code")) == cam_id:
                        input_source = s.get("path")
                        break
            except Exception:
                pass

        # 2. Check MongoDB cctv_cameras (with AES-256-GCM decryption support)
        if not input_source:
            try:
                _ensure_env_loaded()
                import database as db
                database = db._get_db()
                cam = database["cctv_cameras"].find_one(db._camera_match_query(cam_id))
                if cam:
                    if cam.get("rtsp_url_encrypted") and cam.get("rtsp_iv"):
                        input_source = db.decrypt_rtsp_url(
                            cam["rtsp_url_encrypted"], cam["rtsp_iv"]
                        )
                    if not input_source:
                        input_source = (
                            cam.get("rtsp_url") or
                            cam.get("stream_url") or
                            cam.get("path") or
                            cam.get("source")
                        )
            except Exception as e:
                logger.debug(f"[get_camera_frame] MongoDB lookup failed: {e}")

        # 3. Dev-only fallback: allow cam_id itself if local file or stream in dev mode
        if not input_source and not is_production():
            if Path(cam_id).exists() or cam_id.startswith(("http://", "https://", "rtsp://")):
                input_source = cam_id

    if not input_source:
        raise HTTPException(
            status_code=404,
            detail=f"No video source found for camera '{cam_id}'"
        )

    # [PROD] Block local-file reads, cloud metadata SSRF, and untrusted ?source= overrides
    if not is_allowed_frame_source(
        str(input_source),
        from_query_param=from_query,
        allow_private_lan=(not from_query),
        resolve_dns=True,
    ):
        raise HTTPException(
            status_code=400,
            detail="Source not allowed by security policy",
        )

    if str(input_source).startswith(("rtsp://", "rtsps://")):
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
            "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay|timeout;5000000"
        )
        cap = cv2.VideoCapture(str(input_source), cv2.CAP_FFMPEG)
    else:
        cap = cv2.VideoCapture(str(input_source))
    if not cap.isOpened():
        logger.warning(f"[get_camera_frame] cannot open {mask_url(str(input_source))}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to open video source for '{cam_id}'"  # [PROD] never echo RTSP credentials
        )

    ret, frame = cap.read()
    cap.release()

    if not ret or frame is None:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to read frame from '{cam_id}'"
        )

    success, buf = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not success:
        raise HTTPException(status_code=500, detail="Failed to encode frame to JPEG")

    return Response(content=buf.tobytes(), media_type="image/jpeg")


@app.get('/api/camera/{cam_id}/zones', dependencies=[Depends(require_api_key)])
async def get_camera_zones(cam_id: str):
    """Retrieve active boundary zones for camera cam_id."""
    from pipeline import get_zone_manager, ZoneManager
    zm = get_zone_manager(cam_id)
    if zm is not None:
        safe_mem = [ZoneManager._sanitize_zone_value(z) for z in zm.zones]
        return {"cam_id": cam_id, "zones": safe_mem, "source": "memory"}

    try:
        _ensure_env_loaded()
        import database as db
        db_zones = db.find_camera_zones(cam_id)
        if db_zones is not None:
            return {"cam_id": cam_id, "zones": db_zones, "source": "mongodb"}
    except Exception as e:
        logger.debug(f"[get_camera_zones] MongoDB lookup failed for {cam_id}: {e}")

    zones_path = ROOT / "config" / "zones.yaml"
    if zones_path.exists():
        try:
            d = yaml.safe_load(zones_path.read_text(encoding="utf-8")) or {}
            cams = d.get("cameras", {})
            cfg = cams.get(cam_id) or cams.get("default")
            if cfg and "zones" in cfg:
                return {"cam_id": cam_id, "zones": cfg["zones"], "source": "yaml"}
        except Exception:
            pass

    return {"cam_id": cam_id, "zones": [], "source": "none"}


@app.post('/api/camera/{cam_id}/zones', dependencies=[Depends(require_api_key)])
async def save_camera_zones(cam_id: str, payload: Any = Body(...)):
    """Save zones for camera cam_id to MongoDB and hot-reload in-memory ZoneManager."""
    zones = None
    if isinstance(payload, dict):
        zones = payload.get("zones")
    elif isinstance(payload, list):
        zones = payload

    if zones is None:
        raise HTTPException(status_code=400, detail="Missing 'zones' array in request body")

    # Validate BEFORE writing: a bad zone stored in MongoDB used to crash the camera
    # worker on its next start (restart loop), and pixel coordinates silently
    # disabled detection. The web replaces the whole set, so reject it as a whole.
    from pipeline import validate_zones
    zone_errors = validate_zones(zones)
    if zone_errors:
        logger.warning(f"[save_camera_zones] rejected zones for {cam_id}: {zone_errors}")
        raise HTTPException(status_code=400, detail={
            "message": "Invalid zones — nothing was saved",
            "errors": zone_errors,
        })

    # Persist to MongoDB
    saved_in_db = False
    try:
        _ensure_env_loaded()
        import database as db
        saved_in_db = db.update_camera_zones(cam_id, zones)
    except Exception as e:
        logger.error(f"[save_camera_zones] DB save failed: {e}")

    # Hot-reload in-memory if pipeline is running for this camera
    from pipeline import get_zone_manager
    zm = get_zone_manager(cam_id)
    if zm:
        zm.reload_zones(zones)

    return {
        "status": "ok",
        "cam_id": cam_id,
        "zones_count": len(zones),
        "zones_saved": len(zones),
        "saved_in_db": saved_in_db,
        "hot_reloaded": zm is not None
    }

if __name__=='__main__':
    # port8000
    # [PROD] Was hard-coded to 127.0.0.1 → unreachable from the pipeline container
    # in docker-compose (healthcheck still passed because it curls localhost).
    # Without an API key every endpoint is open, so only listen on loopback
    # unless MODEL_SERVER_HOST is set explicitly (docker-compose sets 0.0.0.0).
    _host = os.getenv("MODEL_SERVER_HOST", "").strip() or ("0.0.0.0" if expected_api_key() else "127.0.0.1")
    if _host not in ("127.0.0.1", "localhost", "::1") and not expected_api_key():
        print(f"[SECURITY] [WARN] Listening on {_host} without AI_SERVICE_KEY — anyone on the network can use the API")
    _port = int(os.getenv("MODEL_SERVER_PORT", "8000"))
    uvicorn.run(app, host=_host, port=_port, log_level='info')
