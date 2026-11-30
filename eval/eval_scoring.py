#!/usr/bin/env python3
"""
eval/eval_scoring.py — score detector alerts against timestamped labels, and
compare two scored runs (regression check).

Label file (one per video, JSON):
{
  "video": "rtsp9.avi",
  "set": "positive" | "negative",
  "status": "draft" | "reviewed",          # draft = not yet checked by a person
  "events": [                              # what really happens in the clip
    {"event_type": "fall" | "hand_sos" | "pose_sos",
     "start_sec": 52.0, "end_sec": 62.0, "notes": "...",
     "region": [x1, y1, x2, y2]}             # optional, normalized 0-1: where the person is
  ],
  "ignore": [                              # ambiguous spans: alerts here are neither TP nor FP
    {"start_sec": 33.0, "end_sec": 46.0, "detectors": ["fall"], "reason": "..."}
  ],
  "duplicate_of": "rtsp9.avi"              # optional: clip cut from another labeled
}                                          # recording; skipped so events count once
`events: []` marks a clip with nothing to detect: every alert is a false alarm.

Matching rules (per detector, per video):
  * An alert at time t matches a labeled event when
        start_sec - EARLY_S <= t <= end_sec + LATE_S[detector]
    (a fall is only dispatched after it has lasted ~10 s, so falls get a longer
    late window).
  * If the event has a `region`, the alert's person centre must also lie in
    it, so an alert on someone else at the same time does not count as a hit.
  * Each labeled event is matched by at most one alert (the earliest). Further
    alerts inside the same window are `duplicates` (repeat alerts for the same
    event), not false alarms.
  * Alerts inside an `ignore` span for that detector are skipped.
  * Everything else is a false alarm (FP). Unmatched events are misses (FN).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

DETECTORS = ("fall", "hand_sos", "pose_sos")
EARLY_S = 1.0
LATE_S = {"fall": 20.0, "hand_sos": 4.0, "pose_sos": 4.0}


def load_labels(labels_dir: Path) -> Dict[str, dict]:
    labels = {}
    for lf in sorted(Path(labels_dir).glob("*.json")):
        data = json.loads(lf.read_text(encoding="utf-8"))
        if data.get("video"):
            labels[data["video"]] = data
    return labels


def _in_span(t: float, span: dict, detector: str) -> bool:
    dets = span.get("detectors") or list(DETECTORS)
    return detector in dets and float(span["start_sec"]) <= t <= float(span["end_sec"])


def _in_region(alert: dict, event: dict) -> bool:
    region = event.get("region")
    center = alert.get("center")
    if not region or not center:
        return True  # no region on the label (or no position on the alert): time only
    x, y = float(center[0]), float(center[1])
    return region[0] <= x <= region[2] and region[1] <= y <= region[3]


def score_video(label: dict, alerts: List[dict]) -> Dict[str, Any]:
    """Score one video's alerts ([{"detector", "t", "center"?}]) against its label."""
    per_det: Dict[str, Any] = {}
    for det in DETECTORS:
        gt = sorted(
            (e for e in label.get("events", []) if e.get("event_type") == det),
            key=lambda e: float(e["start_sec"]),
        )
        ignore = label.get("ignore", [])
        dets = sorted((a for a in alerts if a.get("detector") == det), key=lambda a: float(a["t"]))
        matched = [None] * len(gt)
        fp, dup, ignored = [], [], []
        for a in dets:
            t = float(a["t"])
            hit = None
            for i, g in enumerate(gt):
                if (float(g["start_sec"]) - EARLY_S <= t <= float(g["end_sec"]) + LATE_S[det]
                        and _in_region(a, g)):
                    if matched[i] is None:
                        hit = i
                        break
                    hit = -1  # inside an already matched window
            if hit is not None and hit >= 0:
                matched[hit] = t
            elif hit == -1:
                dup.append(t)
            elif any(_in_span(t, s, det) for s in ignore):
                ignored.append(t)
            else:
                fp.append(t)
        per_det[det] = {
            "tp": sum(1 for m in matched if m is not None),
            "fn": sum(1 for m in matched if m is None),
            "fp": len(fp),
            "duplicates": len(dup),
            "ignored": len(ignored),
            "hits": [{"start_sec": g["start_sec"], "end_sec": g["end_sec"], "alert_t": m,
                      "notes": g.get("notes", "")} for g, m in zip(gt, matched)],
            "fp_times": fp,
        }
    return per_det


def score_run(report: dict, labels: Dict[str, dict]) -> Dict[str, Any]:
    """Score an eval_folder.py report. Videos without a label are listed, not scored."""
    totals = {d: {"tp": 0, "fn": 0, "fp": 0, "duplicates": 0, "ignored": 0} for d in DETECTORS}
    per_video, unlabeled, skipped = {}, [], []
    seconds = 0.0
    draft = 0
    for v in report["per_video"]:
        label = labels.get(v["video"])
        if label is None:
            unlabeled.append(v["video"])
            continue
        if label.get("duplicate_of"):
            skipped.append(v["video"])
            continue
        if v.get("error"):
            continue
        draft += label.get("status", "draft") != "reviewed"
        seconds += float(v.get("duration_s") or 0.0)
        alerts = [{"detector": e["detector"], "t": e["t"], "center": e.get("center")} for e in v.get("events", [])]
        sv = score_video(label, alerts)
        per_video[v["video"]] = sv
        for d in DETECTORS:
            for k in totals[d]:
                totals[d][k] += sv[d][k]
    hours = seconds / 3600.0
    for d in DETECTORS:
        t = totals[d]
        t["precision"] = round(t["tp"] / (t["tp"] + t["fp"]), 3) if (t["tp"] + t["fp"]) else None
        t["recall"] = round(t["tp"] / (t["tp"] + t["fn"]), 3) if (t["tp"] + t["fn"]) else None
        t["false_alarms_per_hour"] = round(t["fp"] / hours, 2) if hours else None
    return {
        "videos_scored": len(per_video),
        "videos_unlabeled": unlabeled,
        "videos_skipped_duplicate": skipped,
        "labels_still_draft": draft,
        "video_seconds": round(seconds, 1),
        "totals": totals,
        "per_video": per_video,
    }


def compare(baseline: dict, current: dict) -> Dict[str, Any]:
    """Regression check: any lost true positive or new false alarm is a regression."""
    regressions, improvements = [], []
    for d in DETECTORS:
        b, c = baseline["totals"][d], current["totals"][d]
        if c["tp"] < b["tp"]:
            regressions.append(f"{d}: true positives {b['tp']} -> {c['tp']}")
        elif c["tp"] > b["tp"]:
            improvements.append(f"{d}: true positives {b['tp']} -> {c['tp']}")
        if c["fp"] > b["fp"]:
            regressions.append(f"{d}: false alarms {b['fp']} -> {c['fp']}")
        elif c["fp"] < b["fp"]:
            improvements.append(f"{d}: false alarms {b['fp']} -> {c['fp']}")
        if c["duplicates"] > b["duplicates"]:
            regressions.append(f"{d}: duplicate alerts {b['duplicates']} -> {c['duplicates']}")
    changed_videos = []
    for name in sorted(set(baseline["per_video"]) | set(current["per_video"])):
        bv, cv = baseline["per_video"].get(name), current["per_video"].get(name)
        if bv is None or cv is None:
            continue
        for d in DETECTORS:
            if (bv[d]["tp"], bv[d]["fp"], bv[d]["duplicates"]) != (cv[d]["tp"], cv[d]["fp"], cv[d]["duplicates"]):
                changed_videos.append(
                    f"{name} [{d}] tp {bv[d]['tp']}->{cv[d]['tp']}, fp {bv[d]['fp']}->{cv[d]['fp']} "
                    f"(fp at {cv[d]['fp_times']})"
                )
    return {"regressions": regressions, "improvements": improvements, "changed_videos": changed_videos}


def markdown_summary(score: dict, comparison: Optional[dict] = None) -> str:
    lines = [
        f"Scored {score['videos_scored']} videos ({score['video_seconds'] / 60:.1f} min)"
        + (f", {score['labels_still_draft']} with DRAFT labels" if score["labels_still_draft"] else ""),
        "",
        "| Detector | TP | FN | FP | Duplicates | Precision | Recall | False alarms / h |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for d in DETECTORS:
        t = score["totals"][d]
        fmt = lambda x: "-" if x is None else (f"{x:.0%}" if isinstance(x, float) and x <= 1 else str(x))
        lines.append(f"| {d} | {t['tp']} | {t['fn']} | {t['fp']} | {t['duplicates']} | "
                     f"{fmt(t['precision'])} | {fmt(t['recall'])} | {t['false_alarms_per_hour']} |")
    if score.get("videos_skipped_duplicate"):
        lines += ["", "Skipped (cut from another recording): " + ", ".join(score["videos_skipped_duplicate"])]
    if score["videos_unlabeled"]:
        lines += ["", "Not scored (no label file): " + ", ".join(score["videos_unlabeled"])]
    if comparison is not None:
        lines += ["", "Regressions: " + ("none" if not comparison["regressions"] else "")]
        lines += [f"- {r}" for r in comparison["regressions"]]
        if comparison["improvements"]:
            lines += ["Improvements:"] + [f"- {r}" for r in comparison["improvements"]]
        if comparison["changed_videos"]:
            lines += ["Changed videos:"] + [f"- {r}" for r in comparison["changed_videos"]]
    return "\n".join(lines)
