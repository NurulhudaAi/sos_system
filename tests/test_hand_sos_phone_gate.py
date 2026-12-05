"""
Hand SOS must not start on a hand holding a phone at chest height.

Regression for the eval_videos false alarm in rtsp5 at ~140 s: the wrist was
above the elbow and inside the chest band, so it passed the elevation gate,
but the forearm was almost horizontal. A real Signal for Help is shown with the
hand raised and the forearm pointing up.

Run:  python3 -m unittest discover -s tests -p "test_hand_sos_phone_gate.py" -v
"""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from detectors.hand_sos_detector import HandSOSDetector  # noqa: E402
from test_detector_accuracy_tuning import _make_pose  # noqa: E402

H, W = 720, 1280
FACE = {0: (500, 180, 0.92), 1: (490, 170, 0.88), 2: (510, 170, 0.88)}
TORSO = {5: (450, 260, 0.92), 6: (550, 260, 0.92), 11: (460, 500, 0.90), 12: (540, 500, 0.90)}
LEFT_ARM_DOWN = {7: (440, 380, 0.90), 9: (440, 470, 0.90)}


def _pose(right_elbow, right_wrist):
    pts = {**FACE, **TORSO, **LEFT_ARM_DOWN, 10: right_wrist}
    if right_elbow is not None:
        pts[8] = right_elbow
    return _make_pose(pts)


class PhoneAtChestGateTests(unittest.TestCase):
    def setUp(self):
        cfg = yaml.safe_load((ROOT / "config" / "thresholds.yaml").read_text(encoding="utf-8"))
        self.cfg = cfg["hand_sos"]
        self.assertGreater(self.cfg.get("forearm_min_rise_ratio", 0.0), 0.0,
                           "the forearm gate must be on in production config")
        with patch("detectors.hand_sos_detector.HandSOSDetector._download_hand_model",
                   side_effect=RuntimeError("skip mediapipe")):
            self.hand = HandSOSDetector(self.cfg)

    def _sides(self, kps):
        return [b["side"] for b in self.hand.get_elevated_wrist_boxes(kps, H, W)]

    def test_phone_held_at_chest_is_not_a_hand_sos_candidate(self):
        # Wrist slightly above the elbow, forearm close to horizontal.
        kps = _pose(right_elbow=(560, 395, 0.90), right_wrist=(640, 380, 0.92))
        self.assertEqual(self._sides(kps), [])

    def test_hand_raised_to_the_camera_still_is(self):
        kps = _pose(right_elbow=(580, 330, 0.90), right_wrist=(595, 230, 0.92))
        self.assertEqual(self._sides(kps), ["right"])

    def test_unseen_elbow_does_not_block(self):
        # The gate only removes hands it can see are held low.
        kps = _pose(right_elbow=None, right_wrist=(585, 220, 0.92))
        self.assertEqual(self._sides(kps), ["right"])

    def test_gate_off_restores_old_behaviour(self):
        with patch("detectors.hand_sos_detector.HandSOSDetector._download_hand_model",
                   side_effect=RuntimeError("skip mediapipe")):
            hand = HandSOSDetector({**self.cfg, "forearm_min_rise_ratio": 0.0})
        kps = _pose(right_elbow=(560, 395, 0.90), right_wrist=(640, 380, 0.92))
        self.assertEqual([b["side"] for b in hand.get_elevated_wrist_boxes(kps, H, W)], ["right"])


if __name__ == "__main__":
    unittest.main()
