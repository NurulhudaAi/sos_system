"""
Unit tests for eval/eval_scoring.py (label matching and regression check).

Run:  python3 -m unittest discover -s tests -p "test_eval_scoring.py" -v
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))

from eval_scoring import compare, score_run, score_video  # noqa: E402

LABEL = {
    "video": "v.mp4",
    "set": "positive",
    "events": [
        {"event_type": "fall", "start_sec": 10.0, "end_sec": 20.0},
        {"event_type": "hand_sos", "start_sec": 30.0, "end_sec": 36.0},
    ],
    "ignore": [{"start_sec": 50.0, "end_sec": 60.0, "detectors": ["fall"], "reason": "lying on purpose"}],
}


def _report(alerts, video="v.mp4", duration=3600.0):
    return {"per_video": [{"video": video, "duration_s": duration, "events": alerts}]}


class ScoreVideoTests(unittest.TestCase):
    def test_fall_dispatched_after_the_event_window_still_matches(self):
        s = score_video(LABEL, [{"detector": "fall", "t": 31.0}])  # 10 s dispatch delay after end
        self.assertEqual((s["fall"]["tp"], s["fall"]["fp"]), (1, 0))

    def test_hand_alert_too_late_is_fp_and_event_is_missed(self):
        s = score_video(LABEL, [{"detector": "hand_sos", "t": 45.0}])
        self.assertEqual((s["hand_sos"]["tp"], s["hand_sos"]["fn"], s["hand_sos"]["fp"]), (0, 1, 1))

    def test_repeat_alerts_for_one_event_are_duplicates_not_fp(self):
        s = score_video(LABEL, [{"detector": "fall", "t": 21.0}, {"detector": "fall", "t": 25.0}])
        self.assertEqual((s["fall"]["tp"], s["fall"]["fp"], s["fall"]["duplicates"]), (1, 0, 1))

    def test_ignore_span_only_for_listed_detectors(self):
        s = score_video(LABEL, [{"detector": "fall", "t": 55.0}, {"detector": "pose_sos", "t": 55.0}])
        self.assertEqual((s["fall"]["fp"], s["fall"]["ignored"]), (0, 1))
        self.assertEqual(s["pose_sos"]["fp"], 1)

    def test_wrong_detector_does_not_match(self):
        s = score_video(LABEL, [{"detector": "pose_sos", "t": 32.0}])
        self.assertEqual((s["hand_sos"]["fn"], s["pose_sos"]["fp"]), (1, 1))

    def test_region_rejects_alert_on_another_person(self):
        lab = {"video": "r.mp4", "events": [
            {"event_type": "fall", "start_sec": 52.0, "end_sec": 66.0, "region": [0.45, 0.15, 0.78, 0.42]}]}
        wrong = score_video(lab, [{"detector": "fall", "t": 57.0, "center": [0.70, 0.55]}])
        right = score_video(lab, [{"detector": "fall", "t": 57.0, "center": [0.60, 0.30]}])
        self.assertEqual((wrong["fall"]["tp"], wrong["fall"]["fn"], wrong["fall"]["fp"]), (0, 1, 1))
        self.assertEqual(right["fall"]["tp"], 1)

    def test_negative_clip_every_alert_is_fp(self):
        s = score_video({"video": "n.mp4", "events": []}, [{"detector": "fall", "t": 5.0}])
        self.assertEqual(s["fall"]["fp"], 1)


class RunAndCompareTests(unittest.TestCase):
    def test_totals_rates_and_unlabeled_videos(self):
        rep = _report([{"detector": "fall", "t": 22.0}, {"detector": "fall", "t": 100.0}])
        rep["per_video"].append({"video": "nolabel.mp4", "duration_s": 10.0, "events": []})
        sc = score_run(rep, {"v.mp4": LABEL})
        f = sc["totals"]["fall"]
        self.assertEqual((f["tp"], f["fp"], f["precision"], f["recall"]), (1, 1, 0.5, 1.0))
        self.assertEqual(f["false_alarms_per_hour"], 1.0)
        self.assertEqual(sc["videos_unlabeled"], ["nolabel.mp4"])
        self.assertEqual(sc["labels_still_draft"], 1)

    def test_duplicate_clips_are_skipped(self):
        rep = _report([{"detector": "fall", "t": 22.0}])
        rep["per_video"].append({"video": "clip.mp4", "duration_s": 30.0, "events": [{"detector": "fall", "t": 5.0}]})
        sc = score_run(rep, {"v.mp4": LABEL, "clip.mp4": {"video": "clip.mp4", "duplicate_of": "v.mp4"}})
        self.assertEqual(sc["videos_skipped_duplicate"], ["clip.mp4"])
        self.assertEqual((sc["totals"]["fall"]["tp"], sc["totals"]["fall"]["fp"]), (1, 0))

    def test_compare_flags_lost_tp_and_new_fp(self):
        base = score_run(_report([{"detector": "fall", "t": 22.0}]), {"v.mp4": LABEL})
        worse = score_run(_report([{"detector": "fall", "t": 100.0}]), {"v.mp4": LABEL})
        c = compare(base, worse)
        self.assertEqual(len(c["regressions"]), 2)
        self.assertTrue(c["changed_videos"])
        self.assertEqual(compare(base, base)["regressions"], [])

    def test_compare_reports_improvement(self):
        base = score_run(_report([]), {"v.mp4": LABEL})
        better = score_run(_report([{"detector": "hand_sos", "t": 33.0}]), {"v.mp4": LABEL})
        c = compare(base, better)
        self.assertEqual(c["regressions"], [])
        self.assertIn("hand_sos: true positives 0 -> 1", c["improvements"])


if __name__ == "__main__":
    unittest.main()
