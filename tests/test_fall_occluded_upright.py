"""
Regression test: a person standing behind a counter must not be confirmed as fallen.

Found on eval_videos (rtsp9 / positive7, camera LIB-FL4-6716): a staff member
bent down behind a counter, which started the foreshortened-fall timer. Once
she stood up again her hips, knees and ankles were still hidden by the
counter, so no upright check could pass, the person never "recovered", and a
fall was confirmed about 4 s later. Upright is now also recognised from the
head being clearly above the shoulders while the whole lower body is hidden.

Run:  python3 -m unittest discover -s tests -p "test_fall_occluded_upright.py" -v
"""
import unittest

import yaml

from detectors.fall_detector import FallDetector
from test_fall_furniture_grace import H, W, _make_pose

TID = 3
STEP = 0.2

# Full body visible, standing in front of the counter.
STAND = _make_pose({
    0: (600, 160, 0.9), 3: (585, 165, 0.8), 4: (615, 165, 0.8),
    5: (570, 220, 0.9), 6: (630, 220, 0.9),
    11: (575, 390, 0.9), 12: (625, 390, 0.9),
    13: (575, 510, 0.9), 14: (625, 510, 0.9),
    15: (575, 630, 0.9), 16: (625, 630, 0.9),
})
STAND_BOX = [540, 140, 660, 640]

# Bending down behind the counter: only head and shoulders visible, low in the box.
BEND = _make_pose({
    0: (610, 345, 0.4), 3: (595, 345, 0.4), 4: (625, 345, 0.4),
    5: (575, 365, 0.8), 6: (635, 365, 0.8),
    11: (580, 440, 0.1), 12: (620, 440, 0.1),
})
BEND_BOX = [545, 330, 665, 450]

# Standing again behind the counter, seen side-on: shoulders almost overlap,
# head clearly above them, everything below the waist hidden.
BEHIND = _make_pose({
    0: (612, 222, 0.3), 3: (598, 225, 0.9),
    5: (600, 282, 0.85), 6: (606, 282, 0.85),
    11: (600, 370, 0.15), 12: (606, 370, 0.15),
    13: (600, 380, 0.02), 14: (606, 380, 0.02),
})
BEHIND_BOX = [560, 200, 680, 380]


class OccludedUprightTests(unittest.TestCase):
    def setUp(self):
        with open("config/thresholds.yaml", "r", encoding="utf-8") as f:
            self.cfg = yaml.safe_load(f)["fall"]

    def test_bend_then_stand_behind_counter_is_never_a_fall(self):
        det = FallDetector(self.cfg)
        t = 0.0
        for _ in range(15):                      # 3 s standing, calibrates height
            det.process(TID, STAND, STAND_BOX, H, W, timestamp=t); t += STEP
        self.assertTrue(det._was_upright.get(TID))
        fallen = []
        for _ in range(8):                       # 1.6 s bending behind the counter
            r = det.process(TID, BEND, BEND_BOX, H, W, timestamp=t); t += STEP
            fallen.append(r["is_fallen"])
        for _ in range(75):                      # 15 s standing behind the counter
            r = det.process(TID, BEHIND, BEHIND_BOX, H, W, timestamp=t); t += STEP
            fallen.append(r["is_fallen"])
        self.assertFalse(any(fallen), "standing behind a counter must not be confirmed as a fall")
        self.assertFalse(r["is_down"], "the person must recover once upright again")


if __name__ == "__main__":
    unittest.main()
