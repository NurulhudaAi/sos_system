"""
Unit tests for FallDetector's prolonged-floor-lying fallback
(fall.unexplained_lying_seconds).

A track that is already horizontal on its first frame has no fall evidence
(it was never seen standing and no velocity spike was observed). Before this
fallback the evidence gate forced is_fallen / is_critical to False forever, so
a victim whose track ID switched mid-fall, or who was on the floor when the
worker restarted, was never alerted.

Run:  python3 -m unittest discover -s tests -p "test_fall_unexplained_lying.py" -v
"""
import unittest

import yaml

from detectors.fall_detector import FallDetector
from test_fall_furniture_grace import FPS_STEP, H, LYING_BBOX, LYING_KPS, W

TID = 7
SECONDS = 40.0


class UnexplainedLyingTests(unittest.TestCase):
    def setUp(self):
        with open("config/thresholds.yaml", "r", encoding="utf-8") as f:
            self.cfg = yaml.safe_load(f)["fall"]

    def _detector(self, **overrides) -> FallDetector:
        cfg = dict(self.cfg)
        cfg.update(overrides)
        return FallDetector(cfg)

    def _lie_from_first_frame(self, det, seconds=SECONDS, on_furniture=lambda t: False, gap=lambda t: False):
        """Feed a track that is lying from its very first frame.

        Returns (first time is_fallen, first time is_critical, last result).
        """
        fallen_at = critical_at = None
        res = None
        steps = int(seconds / FPS_STEP)
        for step in range(steps):
            t = step * FPS_STEP
            if gap(t):
                continue  # detector missed the person on this frame
            res = det.process(TID, LYING_KPS, LYING_BBOX, H, W, timestamp=t, on_furniture=on_furniture(t))
            if res["is_fallen"] and fallen_at is None:
                fallen_at = t
            if res["is_critical"] and critical_at is None:
                critical_at = t
        return fallen_at, critical_at, res

    def test_default_is_configured(self):
        self.assertIn("unexplained_lying_seconds", self.cfg)
        self.assertGreater(self._detector().unexplained_lying_s, 0.0)

    def test_person_first_seen_lying_on_floor_is_alerted(self):
        det = self._detector()
        fallen_at, critical_at, res = self._lie_from_first_frame(det)
        self.assertIsNotNone(fallen_at, "a person lying on the floor must eventually be treated as fallen")
        self.assertIsNotNone(critical_at, "prolonged floor lying must escalate to critical")
        self.assertGreaterEqual(fallen_at, det.unexplained_lying_s - FPS_STEP)
        self.assertTrue(res["unexplained_lying"])
        self.assertTrue(res["has_fall_evidence"])

    def test_not_alerted_before_threshold(self):
        det = self._detector()
        fallen_at, _, _ = self._lie_from_first_frame(det, seconds=det.unexplained_lying_s - 2.0)
        self.assertIsNone(fallen_at, "short lying without an observed fall is still suppressed")

    def test_lying_on_furniture_is_never_alerted(self):
        det = self._detector()
        fallen_at, critical_at, _ = self._lie_from_first_frame(det, on_furniture=lambda t: True)
        self.assertIsNone(fallen_at, "resting on a bench or bed is not a fall")
        self.assertIsNone(critical_at)

    def test_short_detection_gaps_do_not_reset_timer(self):
        det = self._detector()
        # Drop 1 second of frames every 5 seconds (shorter than the gap tolerance).
        fallen_at, _, _ = self._lie_from_first_frame(det, gap=lambda t: (t % 5.0) >= 4.0)
        self.assertIsNotNone(fallen_at)

    def test_zero_disables_fallback(self):
        det = self._detector(unexplained_lying_seconds=0.0)
        fallen_at, critical_at, _ = self._lie_from_first_frame(det)
        self.assertIsNone(fallen_at, "0 restores the old behaviour")
        self.assertIsNone(critical_at)

    def test_cleanup_drops_fallback_state(self):
        det = self._detector()
        self._lie_from_first_frame(det)
        det.cleanup_track(TID)
        for d in (det._unexplained_since, det._unexplained_last, det._unexplained_fired):
            self.assertNotIn(TID, d)


if __name__ == "__main__":
    unittest.main()
