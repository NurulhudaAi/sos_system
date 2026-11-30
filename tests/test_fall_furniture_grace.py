"""
Unit tests for FallDetector's furniture grace period (fall.furniture_grace_seconds).

A person who falls onto the floor in front of a sofa has hips that jitter in and
out of the sofa bbox. Short on-furniture grazes must not reset the fall timers,
while genuinely lying on furniture (longer than the grace period) still must.

Run:  python3 -m unittest discover -s tests -p "test_fall_furniture_grace.py" -v
"""
import unittest

import numpy as np
import yaml

from detectors.fall_detector import FallDetector


def _make_pose(points):
    """Build a COCO-17 pose array (17, 3) from {index: (x, y, confidence)}."""
    kps = np.zeros((17, 3), dtype=np.float32)
    defaults = {
        1: (0, 0, 0.0), 2: (0, 0, 0.0),
        7: (0, 0, 0.0), 8: (0, 0, 0.0), 9: (0, 0, 0.0), 10: (0, 0, 0.0),
    }
    defaults.update(points)
    for idx, (x, y, c) in defaults.items():
        kps[idx] = [x, y, c]
    return kps


H, W = 720, 1280
FPS_STEP = 0.2  # 5 FPS, matching the existing fall tests
TID = 1

STAND_KPS = _make_pose({
    0: (600, 160, 0.9),
    5: (570, 220, 0.9), 6: (630, 220, 0.9),
    11: (575, 390, 0.9), 12: (625, 390, 0.9),
    13: (575, 510, 0.9), 14: (625, 510, 0.9),
    15: (575, 630, 0.9), 16: (625, 630, 0.9),
})
STAND_BBOX = [540, 140, 660, 640]

LYING_KPS = _make_pose({
    0: (430, 560, 0.9),
    5: (490, 565, 0.9), 6: (500, 580, 0.9),
    11: (650, 575, 0.9), 12: (660, 590, 0.9),
    13: (760, 580, 0.9), 14: (770, 590, 0.9),
    15: (850, 585, 0.9), 16: (860, 595, 0.9),
})
LYING_BBOX = [400, 520, 880, 630]

FALL_START = 1.0
MAX_STEPS = 100  # 20 s of lying, far beyond any confirm window


def _graze_pattern(step: int) -> bool:
    """3-frame (0.6 s) furniture grazes every 1.2 s, starting right after the fall.

    This mirrors fall1.mp4: grazes of up to ~0.66 s that begin before the
    person has been down for 1.5 s and last 3+ frames, so the older
    "already collapsed, f_streak < 3" tolerance does not cover them.
    """
    return step % 6 in (1, 2, 3)


class FallFurnitureGraceTests(unittest.TestCase):
    def setUp(self):
        with open("config/thresholds.yaml", "r", encoding="utf-8") as f:
            self.cfg = yaml.safe_load(f)["fall"]

    def _detector(self, **overrides) -> FallDetector:
        cfg = dict(self.cfg)
        cfg.update(overrides)
        return FallDetector(cfg)

    def _stand(self, det: FallDetector) -> None:
        for i in range(4):
            det.process(TID, STAND_KPS, STAND_BBOX, H, W, timestamp=i * FPS_STEP)
        self.assertTrue(det._was_upright.get(TID, False), "setup: track must be calibrated as upright")

    def _lie(self, det: FallDetector, on_furniture_at) -> bool:
        """Lie on the floor; return True if the fall is confirmed."""
        for step in range(MAX_STEPS):
            t = FALL_START + step * FPS_STEP
            res = det.process(TID, LYING_KPS, LYING_BBOX, H, W, timestamp=t,
                              on_furniture=on_furniture_at(step))
            if res["is_fallen"]:
                return True
        return False

    def test_default_grace_is_configured(self):
        self.assertIn("furniture_grace_seconds", self.cfg)
        self.assertGreater(self._detector().furniture_grace_s, 0.0)

    def test_repeated_short_grazes_do_not_block_floor_fall(self):
        det = self._detector()
        self._stand(det)
        self.assertTrue(self._lie(det, _graze_pattern),
                        "Floor fall next to a sofa must confirm despite repeated sub-grace grazes")

    def test_grace_zero_restores_old_reset_on_every_graze(self):
        det = self._detector(furniture_grace_seconds=0.0)
        self._stand(det)
        self.assertFalse(self._lie(det, _graze_pattern),
                         "With grace disabled, each multi-frame graze resets the timers (old behaviour)")

    def test_sustained_lying_on_furniture_never_confirms_fall(self):
        det = self._detector()
        self._stand(det)
        self.assertFalse(self._lie(det, lambda step: True),
                         "Lying on furniture longer than the grace period is resting, not a fall")

    def test_timers_reset_once_grace_expires(self):
        det = self._detector()
        self._stand(det)
        grace_steps = int(det.furniture_grace_s / FPS_STEP)
        res = None
        for step in range(grace_steps + 3):
            res = det.process(TID, LYING_KPS, LYING_BBOX, H, W,
                              timestamp=FALL_START + step * FPS_STEP, on_furniture=True)
        self.assertFalse(res["is_down"])
        self.assertEqual(res["time_down"], 0.0)

    def test_leaving_furniture_and_cleanup_clear_grace_state(self):
        det = self._detector()
        self._stand(det)
        det.process(TID, LYING_KPS, LYING_BBOX, H, W, timestamp=FALL_START, on_furniture=True)
        self.assertIn(TID, det._furniture_since)

        det.process(TID, LYING_KPS, LYING_BBOX, H, W, timestamp=FALL_START + FPS_STEP, on_furniture=False)
        self.assertNotIn(TID, det._furniture_since, "grace window must restart after leaving furniture")

        det.process(TID, LYING_KPS, LYING_BBOX, H, W, timestamp=FALL_START + 2 * FPS_STEP, on_furniture=True)
        det.cleanup_track(TID)
        self.assertNotIn(TID, det._furniture_since, "cleanup_track must drop per-track grace state")


if __name__ == "__main__":
    unittest.main()
