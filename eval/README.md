# Evaluation & Regression Suite

Every change to detection logic (`detectors/`, `tracker.py`, `pipeline.py`,
`config/thresholds.yaml`) must be checked against the labeled video set
**before** it is merged. One fix must not silently break another case.

## The test set

| | |
|---|---|
| Videos | `eval_videos/videos/{positive,negative}/` — **not committed** (CCTV footage of people). Get the folder from the project owner. |
| Labels | `eval/labels/eval_videos/<video>.json` — one file per video, committed |
| Baseline | `eval/baselines/eval_videos.json` — scored result of the last accepted run, committed |
| Runner | `eval/eval_folder.py` (models + scoring), `eval/eval_scoring.py` (scoring rules) |

Positive recordings: `rtsp1`, `rtsp3`, `rtsp5`, `rtsp6`, `rtsp9`, `rtsp11`.
`positive1-7` are clips cut from those recordings (same camera and on-screen
clock), so their labels carry `duplicate_of` and they are skipped — otherwise
every event would be counted twice.

> **Labels are DRAFT.** They were written from a frame-by-frame review and
> still need a check by someone who knows what each clip was recorded for
> (`"status": "draft"` → `"reviewed"`). Until then treat the numbers as
> indicative. The summary prints how many draft labels were used.

## Run it

```bash
python3 eval/eval_folder.py \
  --videos-dir ~/Downloads/eval_videos/videos \
  --labels-dir eval/labels/eval_videos \
  --baseline eval/baselines/eval_videos.json \
  --out-dir /tmp/eval_run
```

- Prints a per-detector table (TP / FN / FP / duplicates / precision / recall /
  false alarms per hour) and writes `score.json`, `summary.md`,
  `folder_report.json` and alert snapshots to `--out-dir`.
- **Exits 1 on a regression**: any lost true positive, any new false alarm, or
  more duplicate alerts than the baseline. The output lists which videos changed.
- First run per video is slow (YOLO); detections are cached in `--cache-dir`
  (default `/tmp/sos_yolo_cache`), later runs reuse them.

Re-score an existing run after editing labels (no models):

```bash
python3 eval/eval_folder.py --report /tmp/eval_run/folder_report.json \
  --labels-dir eval/labels/eval_videos --out-dir /tmp/eval_run
```

### Accepting a change

1. Run the suite. If it reports a regression, fix it or explain it in the PR.
2. If the change is an intended improvement, re-run with
   `--save-baseline eval/baselines/eval_videos.json` and commit the new baseline
   in the same PR, so the improvement is locked in.
3. Paste the summary table into the PR description.

## Label format

```json
{
  "video": "rtsp9.avi",
  "set": "positive",
  "status": "draft",
  "events": [
    {"event_type": "fall", "start_sec": 52.0, "end_sec": 66.0,
     "region": [0.52, 0.10, 0.75, 0.38], "notes": "..."}
  ],
  "ignore": [
    {"start_sec": 160.0, "end_sec": 173.0, "detectors": ["fall"], "reason": "..."}
  ]
}
```

- `event_type`: `fall` | `hand_sos` | `pose_sos`.
- `start_sec` / `end_sec`: when the event really happens (fall: from going down
  until getting up; gesture: while it is shown).
- `region` (optional, normalized `x1, y1, x2, y2`): where the person is. Use it
  whenever several people are in view, so an alert on someone else at the same
  moment is not counted as a hit.
- `ignore`: genuinely ambiguous spans — alerts there count as neither hit nor
  false alarm. Use sparingly and always give a `reason`.
- `events: []` on a negative clip: every alert is a false alarm.

### Labeling rules (product definitions)

- **Hand SOS** = only the 3-step Signal for Help (open palm → thumb tucked →
  fingers folded over the thumb). A raised or waving open hand is *not* an SOS.
- **Pose SOS** = both hands held above the head.
- **Fall** = a person ends up on the floor and does not get up within ~10 s.
  Going down and getting up sooner is not an alert (put it in `ignore` if it
  looks like a fall).
- People lying down on purpose (e.g. reading on the floor) in a negative clip
  currently count as false alarms. Whether that should alert is an open
  product decision.

### Matching rules

An alert matches an event of the same detector when
`start_sec - 1 s <= t <= end_sec + late` (late = 20 s for falls because of the
dispatch delay, 4 s for gestures) and, if the event has a `region`, the alert's
person centre is inside it. Each event is matched once; further alerts in the
same window are *duplicates*. Everything else is a false alarm.

## Growing the set

The set is small (~21 min). Add footage from every camera, including hours of
normal activity, and add every real mistake reported in production as a new
labeled clip. A fix is done when it improves the suite without regressions,
not when one clip looks right.
