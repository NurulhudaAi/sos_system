#!/usr/bin/env python3
"""
eval/eval_folder.py — run the production detection pipeline on a folder of
videos sorted into `positive/` (contains an emergency gesture or fall) and
`negative/` (normal activity only), and report video-level results.

Uses the exact per-video pipeline of eval/benchmark_accuracy.py
(`run_video_pipeline`: Fall + Hand SOS + Pose SOS with the production
post-processing). Every alert in a negative video is a false alarm. For
positive videos the report lists each alert with its snapshot so it can be
checked against what actually happens in the clip.

With --labels-dir the alerts are scored against timestamped labels
(eval/eval_scoring.py) and, with --baseline, compared to a saved run: the
command exits 1 if any true positive is lost or any false alarm is added.

Usage:
  # full run + score + regression check against the committed baseline
  python3 eval/eval_folder.py --videos-dir ~/Downloads/eval_videos/videos \\
      --labels-dir eval/labels/eval_videos --baseline eval/baselines/eval_videos.json \\
      --out-dir /tmp/eval_run

  # after an intended improvement: store the new numbers as the baseline
  python3 eval/eval_folder.py ... --save-baseline eval/baselines/eval_videos.json

  # re-score an existing run (e.g. after editing labels) without re-running models
  python3 eval/eval_folder.py --report /tmp/eval_run/folder_report.json \\
      --labels-dir eval/labels/eval_videos --out-dir /tmp/eval_run
"""
import argparse
import concurrent.futures
import json
import multiprocessing as mp
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

import yaml  # noqa: E402

from benchmark_accuracy import _eval_worker  # noqa: E402
from eval_scoring import compare, load_labels, markdown_summary, score_run  # noqa: E402

VIDEO_EXTS = (".mp4", ".avi", ".mov", ".mkv", ".m4v")
DETECTORS = ("fall", "hand_sos", "pose_sos")


def _detector_of(ev: dict) -> str:
    if ev.get("event_type") == "Fall":
        return "fall"
    return ev.get("sub_type") or "pose_sos"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos-dir", help="folder with positive/ and negative/ subfolders")
    ap.add_argument("--report", help="score this existing folder_report.json instead of running the models")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--labels-dir", help="timestamped labels to score against")
    ap.add_argument("--baseline", help="score.json of a previous run; exit 1 on regression")
    ap.add_argument("--save-baseline", help="write this run's score.json here as the new baseline")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--skip", type=int, default=1)
    ap.add_argument("--cache-dir", default="/tmp/sos_yolo_cache")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if args.report:
        report = json.loads(Path(args.report).read_text())
    elif args.videos_dir:
        report = run_models(args, out)
        if report is None:
            return 1
    else:
        ap.error("give --videos-dir (run the models) or --report (re-score)")
    return score_and_compare(args, out, report)


def score_and_compare(args, out: Path, report: dict) -> int:
    if not args.labels_dir:
        return 0
    score = score_run(report, load_labels(Path(args.labels_dir)))
    comparison = None
    if args.baseline and Path(args.baseline).exists():
        comparison = compare(json.loads(Path(args.baseline).read_text()), score)
    (out / "score.json").write_text(json.dumps(score, indent=2))
    md = markdown_summary(score, comparison)
    (out / "summary.md").write_text(md + "\n")
    print("\n" + md)
    if args.save_baseline:
        Path(args.save_baseline).parent.mkdir(parents=True, exist_ok=True)
        Path(args.save_baseline).write_text(json.dumps(score, indent=2))
        print(f"\nBaseline saved to {args.save_baseline}")
    if comparison and comparison["regressions"]:
        print("\nREGRESSION: accuracy got worse than the baseline")
        return 1
    return 0


def run_models(args, out: Path):
    vdir = Path(args.videos_dir).expanduser()
    snap_root = out / "snapshots"
    snap_root.mkdir(parents=True, exist_ok=True)
    cache = Path(args.cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load((ROOT / "config" / "thresholds.yaml").read_text())

    videos = []
    for cls in ("positive", "negative"):
        for p in sorted((vdir / cls).glob("*")):
            if p.is_file() and p.suffix.lower() in VIDEO_EXTS:
                videos.append((cls, p))
    if not videos:
        print(f"No videos under {vdir}/positive or {vdir}/negative")
        return None
    print(f"Evaluating {len(videos)} videos from {vdir} (workers={args.workers})")

    t0 = time.time()
    tasks = [(str(p), cfg, str(snap_root), args.skip, str(cache)) for _, p in videos]
    results = {}
    ctx = mp.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(max_workers=max(1, args.workers), mp_context=ctx) as ex:
        for res in ex.map(_eval_worker, tasks):
            results[res["video"]] = res
            print(f"  done {res['video']}: {len(res.get('events', []))} alert(s)")

    per_video = []
    neg_fp = Counter()
    neg_seconds = 0.0
    pos_with_alert = 0
    for cls, p in videos:
        r = results.get(p.name, {})
        evs = r.get("events", [])
        counts = Counter(_detector_of(e) for e in evs)
        if cls == "negative":
            neg_fp.update(counts)
            neg_seconds += float(r.get("duration_s") or 0.0)
        elif evs:
            pos_with_alert += 1
        per_video.append({
            "class": cls,
            "video": p.name,
            "duration_s": r.get("duration_s"),
            "error": r.get("error"),
            "max_hand_step": r.get("max_hand_step"),
            "alerts": {d: counts.get(d, 0) for d in DETECTORS},
            "events": [
                {
                    "detector": _detector_of(e),
                    "t": e.get("timestamp_sec"),
                    "label": e.get("label"),
                    "track_id": e.get("track_id"),
                    "center": e.get("center"),
                    "snapshot": str(Path(e["snapshot"]).relative_to(out)) if e.get("snapshot") else None,
                    "features": e.get("features"),
                }
                for e in evs
            ],
        })

    n_pos = sum(1 for c, _ in videos if c == "positive")
    hours = neg_seconds / 3600.0 if neg_seconds else 0.0
    summary = {
        # Only the last two path parts are stored, so reports never carry a home directory.
        "videos_dir": "/".join(vdir.parts[-2:]),
        "evaluated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "wall_clock_seconds": round(time.time() - t0, 1),
        "positive_videos": n_pos,
        "positive_videos_with_any_alert": pos_with_alert,
        "negative_videos": len(videos) - n_pos,
        "negative_seconds": round(neg_seconds, 1),
        "negative_false_alarms": {d: neg_fp.get(d, 0) for d in DETECTORS},
        "negative_false_alarms_per_hour": round(sum(neg_fp.values()) / hours, 2) if hours else None,
    }
    report = {"summary": summary, "per_video": per_video}
    (out / "folder_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=True))
    print(json.dumps(summary, indent=2))
    return report


if __name__ == "__main__":
    sys.exit(main())
