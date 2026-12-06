#!/usr/bin/env python3
"""
scripts/fallguard_data.py — human-in-the-loop training data for FallGuard.

Why: the base pose model does not detect some lying people at all (e.g. lying
head-first towards the camera, seen from above). `prepare_and_train_fallguard.py
prepare` auto-labels with that same model, so those people never reach the
training set and fine-tuning cannot learn them. This tool lets a person fix
the labels.

Round trip:

  1. export  — sample frames from TRAINING videos and pre-label every person.
               Pre-labels merge the normal pose pass, FallGuard's posture class
               and pose passes on the frame rotated 90/270 degrees (a lying
               person rotated upright is often detected when the normal pass
               misses them). Writes images/ + annotations.json (COCO Keypoints,
               importable into CVAT or Label Studio).

  2. (human) — open annotations.json in CVAT / Label Studio, fix boxes and
               classes (laying / standing / sitting), add missed people,
               export again as COCO Keypoints. See docs/annotation_guide.md.

  3. build   — convert the corrected COCO file into a YOLO-pose dataset with a
               train/val split BY VIDEO (consecutive frames are near-identical,
               so a frame-level split leaks), and write the dataset YAML.

  4. train   — python3 scripts/prepare_and_train_fallguard.py train --data <yaml>

Videos that are part of the evaluation set (any file named in eval/labels/**)
are refused: training on the test set would make the regression suite lie.

Usage:
  python3 scripts/fallguard_data.py export --videos-dir <train_videos> --out-dir dataset/fallguard_annot
  python3 scripts/fallguard_data.py build  --coco <corrected.json> --images-dir dataset/fallguard_annot/images \\
      --out-dir dataset/fallguard_pose
"""
from __future__ import annotations

import argparse
import json
import random
import re
import shutil
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
VIDEO_EXTS = (".mp4", ".avi", ".mov", ".mkv", ".m4v")
CLASSES = ["laying", "standing", "sitting"]          # matches general.fall_pose_class_map
KPT_NAMES = ["nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder", "right_shoulder",
             "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_hip", "right_hip",
             "left_knee", "right_knee", "left_ankle", "right_ankle"]
SKELETON = [[16, 14], [14, 12], [17, 15], [15, 13], [12, 13], [6, 12], [7, 13], [6, 7], [6, 8], [7, 9],
            [8, 10], [9, 11], [2, 3], [1, 2], [1, 3], [2, 4], [3, 5], [4, 6], [5, 7]]
FLIP_IDX = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]


# ─── Pure helpers (unit-tested) ───────────────────────────────────────────────

def _stem_key(name: str) -> str:
    """Normalised video stem, matching how export names images (spaces etc. -> _)."""
    return re.sub(r"[^A-Za-z0-9_-]+", "_", Path(name).stem)


def _benchmark_video_names(benchmark: Path = ROOT / "eval" / "benchmark_accuracy.py") -> set:
    """Videos hard-coded as ground truth in the CCTV benchmark (also a test set)."""
    import ast
    try:
        tree = ast.parse(Path(benchmark).read_text(encoding="utf-8"))
    except Exception:
        return set()
    for node in ast.walk(tree):
        target = getattr(node, "target", None) or (node.targets[0] if isinstance(node, ast.Assign) else None)
        if isinstance(target, ast.Name) and target.id == "CCTV_7_GROUND_TRUTH" and isinstance(node.value, ast.Dict):
            return {k.value for k in node.value.keys if isinstance(k, ast.Constant)}
    return set()


def eval_video_names(labels_root: Path = ROOT / "eval" / "labels") -> set:
    """Every video name used by an evaluation set (must never be trained on)."""
    names = set(_benchmark_video_names())
    for lf in Path(labels_root).rglob("*.json"):
        try:
            v = json.loads(lf.read_text(encoding="utf-8")).get("video")
        except Exception:
            continue
        if v:
            names.add(v)
    return names


def unrotate_points(pts: Sequence[Tuple[float, float]], angle: int, w: int, h: int) -> List[Tuple[float, float]]:
    """Map points found on a frame rotated by `angle` (cv2 clockwise 90 / 270) back to the original frame.

    w, h are the ORIGINAL frame width and height.
      90 clockwise:  original (x, y) -> rotated (h - 1 - y, x);  inverse x = yr, y = h - 1 - xr
      270 clockwise: original (x, y) -> rotated (y, w - 1 - x);  inverse x = w - 1 - yr, y = xr
    """
    out = []
    for xr, yr in pts:
        xr, yr = float(xr), float(yr)  # numpy scalars are not JSON-serialisable
        if angle == 0:
            out.append((xr, yr))
        elif angle == 90:
            out.append((yr, h - 1 - xr))
        elif angle == 270:
            out.append((w - 1 - yr, xr))
        else:
            raise ValueError(f"unsupported angle {angle}")
    return out


def unrotate_box(box: Sequence[float], angle: int, w: int, h: int) -> List[float]:
    (ax, ay), (bx, by) = unrotate_points([(box[0], box[1]), (box[2], box[3])], angle, w, h)
    return [min(ax, bx), min(ay, by), max(ax, bx), max(ay, by)]


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def merge_detections(dets: List[dict], iou_thresh: float = 0.45) -> List[dict]:
    """Greedy NMS across passes; keeps the most confident box, records every source that saw it."""
    kept: List[dict] = []
    for d in sorted(dets, key=lambda x: -x["conf"]):
        for k in kept:
            if iou(k["box"], d["box"]) >= iou_thresh:
                k["sources"] = sorted(set(k["sources"]) | set(d["sources"]))
                if k.get("posture") is None and d.get("posture") is not None:
                    k["posture"] = d["posture"]
                break
        else:
            kept.append(dict(d, sources=list(d["sources"])))
    return kept


def guess_class(det: dict) -> str:
    """Pre-label class: FallGuard's posture if it saw the person, else box shape.

    A person found ONLY on a rotated frame is almost always lying (that is why
    the normal pass missed them), so it defaults to laying for review.
    """
    if det.get("posture") in CLASSES:
        return det["posture"]
    x1, y1, x2, y2 = det["box"]
    if set(det["sources"]) <= {"rot90", "rot270"}:
        return "laying"
    return "laying" if (x2 - x1) > 1.2 * (y2 - y1) else "standing"


def coco_to_yolo_lines(coco: dict) -> Dict[str, List[str]]:
    """COCO Keypoints (as exported by CVAT / Label Studio) -> {image file name: YOLO-pose lines}."""
    cat_to_cls = {}
    for c in coco.get("categories", []):
        name = str(c["name"]).strip().lower()
        if name not in CLASSES:
            raise ValueError(f"unknown category {c['name']!r}; expected one of {CLASSES}")
        cat_to_cls[c["id"]] = CLASSES.index(name)
    images = {im["id"]: im for im in coco["images"]}
    lines: Dict[str, List[str]] = {Path(im["file_name"]).name: [] for im in coco["images"]}
    for a in coco.get("annotations", []):
        im = images[a["image_id"]]
        w, h = float(im["width"]), float(im["height"])
        x, y, bw, bh = [float(v) for v in a["bbox"]]
        if bw <= 1 or bh <= 1:
            continue
        parts = [str(cat_to_cls[a["category_id"]]), f"{(x + bw / 2) / w:.6f}", f"{(y + bh / 2) / h:.6f}",
                 f"{bw / w:.6f}", f"{bh / h:.6f}"]
        kps = list(a.get("keypoints") or [])
        kps += [0] * (51 - len(kps))
        for i in range(17):
            kx, ky, v = float(kps[3 * i]), float(kps[3 * i + 1]), int(kps[3 * i + 2])
            if v <= 0:
                parts += ["0.000000", "0.000000", "0"]
            else:
                parts += [f"{min(1.0, max(0.0, kx / w)):.6f}", f"{min(1.0, max(0.0, ky / h)):.6f}", str(min(2, v))]
        lines[Path(im["file_name"]).name].append(" ".join(parts))
    return lines


def video_of(image_name: str) -> str:
    """Images are named <video_stem>__t<seconds>.jpg; the video stem groups the split."""
    return re.split(r"__t\d", Path(image_name).stem, maxsplit=1)[0]


def split_by_video(image_names: Iterable[str], val_fraction: float, seed: int = 42) -> Dict[str, str]:
    names = sorted(set(image_names))
    videos = sorted({video_of(n) for n in names})
    rng = random.Random(seed)
    rng.shuffle(videos)
    n_val = max(1, round(len(videos) * val_fraction)) if len(videos) > 1 else 0
    val_videos = set(videos[:n_val])
    return {n: ("val" if video_of(n) in val_videos else "train") for n in names}


# ─── export ───────────────────────────────────────────────────────────────────

def _run_pass(model, frame, angle: int, conf: float, imgsz: int, posture_names: Optional[dict] = None):
    import cv2
    h, w = frame.shape[:2]
    img = frame if angle == 0 else cv2.rotate(frame, {90: cv2.ROTATE_90_CLOCKWISE, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}[angle])
    r = model(img, imgsz=imgsz, conf=conf, verbose=False)[0]
    out = []
    boxes = r.boxes.xyxy.cpu().numpy() if r.boxes is not None else []
    confs = r.boxes.conf.cpu().numpy() if r.boxes is not None else []
    cls = r.boxes.cls.cpu().numpy().astype(int) if r.boxes is not None else []
    kpts = r.keypoints.data.cpu().numpy() if getattr(r, "keypoints", None) is not None else None
    for i, b in enumerate(boxes):
        kp = []
        if kpts is not None and i < len(kpts):
            pts = unrotate_points([(float(p[0]), float(p[1])) for p in kpts[i]], angle, w, h)
            kp = [(x, y, float(kpts[i][j][2])) for j, (x, y) in enumerate(pts)]
        out.append({
            "box": unrotate_box(b, angle, w, h), "conf": float(confs[i]), "keypoints": kp,
            "posture": posture_names.get(int(cls[i])) if posture_names else None,
            "sources": ["fallguard" if posture_names else ("normal" if angle == 0 else f"rot{angle}")],
        })
    return out


def export(args) -> int:
    import cv2
    import yaml
    from ultralytics import YOLO

    vdir = Path(args.videos_dir).expanduser()
    videos = sorted(p for p in vdir.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTS)
    forbidden = {_stem_key(v) for v in eval_video_names()}
    leaked = [p.name for p in videos if _stem_key(p.name) in forbidden]
    if leaked and not args.allow_eval_videos:
        print("REFUSED: these videos belong to the evaluation set and must not be used for training:\n  "
              + "\n  ".join(leaked) + "\nUse other footage (or --allow-eval-videos only to test this tool).")
        return 2
    if not videos:
        print(f"No videos under {vdir}")
        return 1

    gen = yaml.safe_load((ROOT / "config" / "thresholds.yaml").read_text())["general"]
    pose = YOLO(str(ROOT / gen["yolo_model"]))
    fg_path = ROOT / gen.get("fall_pose_model", "")
    fallguard = YOLO(str(fg_path)) if fg_path.is_file() else None
    fg_names = {int(k): str(v).lower() for k, v in (fallguard.names.items() if fallguard else [])}

    out = Path(args.out_dir)
    img_dir = out / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    coco = {
        "info": {"description": "FallGuard pre-labels — review every box and class before training"},
        "images": [], "annotations": [],
        "categories": [{"id": i + 1, "name": n, "supercategory": "person", "keypoints": KPT_NAMES,
                        "skeleton": SKELETON} for i, n in enumerate(CLASSES)],
    }
    stats = {"frames": 0, "people": 0, "rotation_only": 0}
    for vp in videos:
        cap = cv2.VideoCapture(str(vp))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        step = max(1, int(round(fps / max(0.1, args.sample_fps))))
        stem = re.sub(r"[^A-Za-z0-9_-]+", "_", vp.stem)
        for fi in range(0, n, step):
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok, frame = cap.read()
            if not ok:
                break
            dets = []
            for ang in (0, 90, 270):
                dets += _run_pass(pose, frame, ang, args.conf, args.imgsz)
            if fallguard is not None:
                dets += _run_pass(fallguard, frame, 0, args.conf, args.imgsz, posture_names=fg_names)
            people = [d for d in merge_detections(dets) if d["conf"] >= args.conf]
            if not people and not args.keep_empty:
                continue
            name = f"{stem}__t{fi / fps:08.2f}.jpg"
            cv2.imwrite(str(img_dir / name), frame)
            h, w = frame.shape[:2]
            img_id = len(coco["images"]) + 1
            coco["images"].append({"id": img_id, "file_name": name, "width": w, "height": h})
            for d in people:
                x1, y1, x2, y2 = d["box"]
                kp_flat, nvis = [], 0
                for (x, y, c) in (d["keypoints"] or [(0, 0, 0)] * 17):
                    v = 2 if c >= 0.5 else (1 if c >= 0.2 else 0)
                    nvis += v > 0
                    kp_flat += [round(x, 1) if v else 0, round(y, 1) if v else 0, v]
                rot_only = set(d["sources"]) <= {"rot90", "rot270"}
                stats["rotation_only"] += rot_only
                coco["annotations"].append({
                    "id": len(coco["annotations"]) + 1, "image_id": img_id,
                    "category_id": CLASSES.index(guess_class(d)) + 1,
                    "bbox": [round(x1, 1), round(y1, 1), round(x2 - x1, 1), round(y2 - y1, 1)],
                    "area": round((x2 - x1) * (y2 - y1), 1), "iscrowd": 0,
                    "keypoints": kp_flat, "num_keypoints": int(nvis),
                    "attributes": {"pre_label_sources": ",".join(d["sources"]),
                                   "check_first": bool(rot_only), "confidence": round(d["conf"], 2)},
                })
            stats["frames"] += 1
            stats["people"] += len(people)
        cap.release()
        print(f"  {vp.name}: {stats['frames']} frames so far")
    (out / "annotations.json").write_text(json.dumps(coco, indent=1))
    print(f"\nExported {stats['frames']} frames, {stats['people']} pre-labelled people "
          f"({stats['rotation_only']} found only on rotated frames — check these first).")
    print(f"Images: {img_dir}\nPre-labels (COCO Keypoints): {out / 'annotations.json'}")
    return 0


# ─── build ────────────────────────────────────────────────────────────────────

def build(args) -> int:
    import yaml

    coco = json.loads(Path(args.coco).read_text())
    forbidden = {_stem_key(v) for v in eval_video_names()}
    lines = coco_to_yolo_lines(coco)
    leaked = sorted({video_of(n) for n in lines} & forbidden)
    if leaked and not args.allow_eval_videos:
        print("REFUSED: images from evaluation-set videos: " + ", ".join(leaked))
        return 2
    split = split_by_video(lines.keys(), args.val_fraction, args.seed)
    out = Path(args.out_dir)
    counts = {"train": 0, "val": 0}
    cls_counts = [0] * len(CLASSES)
    for name, ls in lines.items():
        part = split[name]
        (out / "images" / part).mkdir(parents=True, exist_ok=True)
        (out / "labels" / part).mkdir(parents=True, exist_ok=True)
        src = Path(args.images_dir) / name
        if not src.exists():
            print(f"  missing image, skipped: {name}")
            continue
        shutil.copy2(src, out / "images" / part / name)
        (out / "labels" / part / (Path(name).stem + ".txt")).write_text("\n".join(ls) + ("\n" if ls else ""))
        counts[part] += 1
        for line in ls:
            cls_counts[int(line.split()[0])] += 1
    data_yaml = {
        "path": str(out.resolve()), "train": "images/train", "val": "images/val",
        "kpt_shape": [17, 3], "flip_idx": FLIP_IDX, "names": dict(enumerate(CLASSES)),
    }
    yp = out / "fallguard_pose.yaml"
    yp.write_text(yaml.safe_dump(data_yaml, sort_keys=False))
    print(f"Built {counts['train']} train / {counts['val']} val images "
          f"(split by video); people per class: {dict(zip(CLASSES, cls_counts))}")
    print(f"Dataset YAML: {yp}\nTrain: python3 scripts/prepare_and_train_fallguard.py train --data {yp}")
    if counts["val"] == 0:
        print("WARNING: no validation images — footage from at least 2 videos is needed for a by-video split.")
    if cls_counts[0] < 200:
        print(f"WARNING: only {cls_counts[0]} 'laying' examples — collect more lying-person footage "
              "before trusting a fine-tuned model.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export", help="sample frames and write pre-labels")
    e.add_argument("--videos-dir", required=True)
    e.add_argument("--out-dir", required=True)
    e.add_argument("--sample-fps", type=float, default=1.0, help="frames per second to sample (default 1)")
    e.add_argument("--conf", type=float, default=0.25)
    e.add_argument("--imgsz", type=int, default=1280)
    e.add_argument("--keep-empty", action="store_true", help="also keep frames with nobody detected")
    e.add_argument("--allow-eval-videos", action="store_true", help="testing only: allow evaluation-set videos")
    b = sub.add_parser("build", help="corrected COCO Keypoints -> YOLO-pose dataset")
    b.add_argument("--coco", required=True)
    b.add_argument("--images-dir", required=True)
    b.add_argument("--out-dir", required=True)
    b.add_argument("--val-fraction", type=float, default=0.2)
    b.add_argument("--seed", type=int, default=42)
    b.add_argument("--allow-eval-videos", action="store_true")
    args = ap.parse_args()
    return export(args) if args.cmd == "export" else build(args)


if __name__ == "__main__":
    sys.exit(main())
