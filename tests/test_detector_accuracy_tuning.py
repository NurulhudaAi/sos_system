import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import yaml

from detectors.fall_detector import FallDetector
from detectors.hand_sos_detector import HandSOSDetector
from detectors.hands_over_head_detector import HandsOverHeadDetector
from pipeline import ZoneManager
from tracker import SpatialAlertDeduplicator


def _make_lm(coords):
    """Build 21 MediaPipe-style landmark objects from dict {idx: (x, y)}."""
    pts = [SimpleNamespace(x=0.5, y=0.5, z=0.0) for _ in range(21)]
    for idx, (x, y) in coords.items():
        pts[idx] = SimpleNamespace(x=float(x), y=float(y), z=0.0)
    return pts


def _make_pose(overrides=None):
    """Build COCO-17 pose array (17, 3) with default camera-facing upright person."""
    kps = np.zeros((17, 3), dtype=np.float32)
    defaults = {
        0: (500, 180, 0.90),   # nose
        1: (490, 170, 0.85),   # l_eye
        2: (510, 170, 0.85),   # r_eye
        5: (450, 260, 0.92),   # l_shoulder
        6: (550, 260, 0.92),   # r_shoulder
        7: (430, 360, 0.88),   # l_elbow
        8: (570, 360, 0.88),   # r_elbow
        9: (430, 440, 0.85),   # l_wrist
        10: (570, 440, 0.85),  # r_wrist
        11: (465, 480, 0.92),  # l_hip
        12: (535, 480, 0.92),  # r_hip
        13: (465, 650, 0.90),  # l_knee
        14: (535, 650, 0.90),  # r_knee
        15: (465, 820, 0.88),  # l_ankle
        16: (535, 820, 0.88),  # r_ankle
    }
    if overrides:
        defaults.update(overrides)
    for idx, (x, y, c) in defaults.items():
        kps[idx] = [x, y, c]
    return kps


class FallDetectorAccuracyTuningTests(unittest.TestCase):
    def setUp(self):
        with open("config/thresholds.yaml", "r", encoding="utf-8") as f:
            self.cfg = yaml.safe_load(f)
        self.fall = FallDetector(self.cfg["fall"])

    def test_stair_descent_without_body_compression_does_not_trigger_foreshortened_fall(self):
        """Walking down stairs shifts y1 and y2 downward equally (0 net compression) -> NO fall."""
        h, w = 1080, 1920
        # Calibrate standing at top of stairs
        for i in range(6):
            t = i * 0.2
            dy = i * 25.0  # descending stairs
            kps = _make_pose({
                0: (500, 180 + dy, 0.9),
                5: (460, 250 + dy, 0.9), 6: (540, 250 + dy, 0.9),
                11: (470, 460 + dy, 0.9), 12: (530, 460 + dy, 0.9),
                13: (470, 620 + dy, 0.9), 14: (530, 620 + dy, 0.9),
                15: (470, 780 + dy, 0.9), 16: (530, 780 + dy, 0.9),
            })
            bbox = [430, 150 + dy, 570, 800 + dy]
            res = self.fall.process(1, kps, bbox, h, w, timestamp=t)
            self.assertFalse(res["is_fallen"])

        # Pause slightly crouched on landing (height 82% of peak, feet also shifted down -> no floor collapse)
        for i in range(25):
            t = 1.5 + i * 0.2
            dy = 160.0
            kps = _make_pose({
                0: (500, 220 + dy, 0.9),
                5: (455, 290 + dy, 0.9), 6: (545, 290 + dy, 0.9),
                11: (465, 470 + dy, 0.9), 12: (535, 470 + dy, 0.9),
                13: (465, 620 + dy, 0.9), 14: (535, 620 + dy, 0.9),
                15: (465, 730 + dy, 0.9), 16: (535, 730 + dy, 0.9),
            })
            # ratio = 420 / 535 = 0.785, box_h = 535 (82% of 650 -> > 0.74 * peak_h_norm)
            bbox = [290, 195 + dy, 710, 730 + dy]
            res = self.fall.process(1, kps, bbox, h, w, timestamp=t)
            self.assertFalse(res["is_fallen"], f"False fall triggered on stair descent at t={t:.1f}s")

    def test_close_range_standing_calibrates_and_vertical_posture_blocks_model_fp(self):
        """Close-range person touching bottom border still calibrates standing and blocks model lying FP."""
        h, w = 720, 1280
        kps = _make_pose({
            0: (640, 110, 0.95),
            5: (590, 200, 0.95), 6: (690, 200, 0.95),
            11: (605, 430, 0.95), 12: (675, 430, 0.95),
            13: (605, 570, 0.90), 14: (675, 570, 0.90),
            15: (605, 705, 0.85), 16: (675, 705, 0.85),
        })
        # Feet at y2=712 (>= 0.965 * 720), vertical standing
        bbox = [540, 80, 740, 712]
        for i in range(20):
            res = self.fall.process(
                7, kps, bbox, h, w,
                posture_class="laying", posture_conf=0.88,
                timestamp=i * 0.25,
            )
            self.assertFalse(res["is_fallen"], "Model 'laying' must not trigger on vertical 89-deg standing person")
        self.assertTrue(self.fall._was_upright.get(7, False), "Close-range standing person must calibrate _was_upright")

    def test_single_frame_furniture_graze_does_not_wipe_active_floor_fall(self):
        """A 1-frame on_furniture=True jitter during a confirmed floor collapse must not reset timers."""
        h, w = 720, 1280
        stand_kps = _make_pose({
            0: (600, 160, 0.9),
            5: (570, 220, 0.9), 6: (630, 220, 0.9),
            11: (575, 390, 0.9), 12: (625, 390, 0.9),
            13: (575, 510, 0.9), 14: (625, 510, 0.9),
            15: (575, 630, 0.9), 16: (625, 630, 0.9),
        })
        for i in range(4):
            self.fall.process(3, stand_kps, [540, 140, 660, 640], h, w, timestamp=i * 0.2)

        # Horizontal floor fall starting at t=1.0s
        lying_kps = _make_pose({
            0: (430, 560, 0.9),
            5: (490, 565, 0.9), 6: (500, 580, 0.9),
            11: (650, 575, 0.9), 12: (660, 590, 0.9),
            13: (760, 580, 0.9), 14: (770, 590, 0.9),
            15: (850, 585, 0.9), 16: (860, 595, 0.9),
        })
        lying_bbox = [400, 520, 880, 630]
        triggered = False
        for step in range(18):
            t = 1.0 + step * 0.2
            # Simulate 1-frame auto-bench corner graze at t=3.0s (after 2.0s already down)
            on_furn = (step == 10)
            res = self.fall.process(3, lying_kps, lying_bbox, h, w, timestamp=t, on_furniture=on_furn)
            if res["is_fallen"]:
                triggered = True
                break
        self.assertTrue(triggered, "Floor fall must still confirm despite 1-frame furniture graze")

    def test_inverted_torso_and_seat_standup_unlatch_confirm_falls(self):
        """Head-down inverted torso sets spine_angle=0, and standing up from a chair unlatches _seat_anchor."""
        h, w = 1080, 1920
        # 1. Sit on chair for 2.0s -> latches _seat_anchor
        sit_kps = _make_pose({
            0: (1380, 380, 0.95),
            5: (1340, 440, 0.95), 6: (1420, 440, 0.95),
            11: (1345, 560, 0.95), 12: (1415, 560, 0.95),
            13: (1340, 580, 0.95), 14: (1410, 580, 0.95),
            15: (1340, 740, 0.95), 16: (1410, 740, 0.95),
        })
        for i in range(10):
            res = self.fall.process(9, sit_kps, [1210, 350, 1550, 775], h, w, timestamp=i * 0.25)
            self.assertFalse(res["is_fallen"])
        self.assertIn(9, self.fall._seat_anchor)

        # 2. Stand straight up from chair -> must unlatch _seat_anchor and calibrate _was_upright
        stand_kps = _make_pose({
            0: (1320, 230, 0.95),
            5: (1280, 300, 0.95), 6: (1360, 300, 0.95),
            11: (1290, 500, 0.95), 12: (1350, 500, 0.95),
            13: (1290, 640, 0.95), 14: (1350, 640, 0.95),
            15: (1290, 780, 0.95), 16: (1350, 780, 0.95),
        })
        for i in range(8):
            self.fall.process(9, stand_kps, [1150, 200, 1480, 910], h, w, timestamp=3.0 + i * 0.25)
        self.assertNotIn(9, self.fall._seat_anchor)
        self.assertTrue(self.fall._was_upright.get(9, False))

        # 3. Collapse head-down (shoulders below hips -> spine_angle == 0.0) -> confirms fall
        inv_kps = _make_pose({
            0: (700, 820, 0.90),
            5: (760, 790, 0.92), 6: (820, 800, 0.92),   # shoulders lower in image (larger Y) than hips
            11: (920, 650, 0.92), 12: (980, 660, 0.92),
            13: (1080, 620, 0.90), 14: (1120, 630, 0.90),
            15: (1220, 610, 0.88), 16: (1260, 620, 0.88),
        })
        confirmed = False
        for i in range(16):
            res = self.fall.process(9, inv_kps, [600, 580, 1380, 880], h, w, timestamp=5.5 + i * 0.25)
            self.assertEqual(res["spine_angle"], 0.0)
            if res["is_fallen"]:
                confirmed = True
                break
        self.assertTrue(confirmed)


class HandSOSAccuracyTuningTests(unittest.TestCase):
    def setUp(self):
        with open("config/thresholds.yaml", "r", encoding="utf-8") as f:
            self.cfg = yaml.safe_load(f)
        with patch("detectors.hand_sos_detector.HandSOSDetector._download_hand_model", side_effect=RuntimeError("skip mp")):
            self.hand = HandSOSDetector(self.cfg["hand_sos"])

    def test_closed_fist_cannot_jump_from_state_1_to_state_2_or_3(self):
        """Ordinary fist (thumb outside or closed simultaneously) must NOT advance 1 -> 2 -> 3."""
        # Open palm -> state 1
        open_lm = _make_lm({
            0: (0.50, 0.80),
            4: (0.28, 0.55),  # thumb extended out
            5: (0.40, 0.55), 6: (0.40, 0.42), 8: (0.40, 0.25),
            9: (0.47, 0.53), 10: (0.47, 0.39), 12: (0.47, 0.22),
            13: (0.54, 0.54), 14: (0.54, 0.41), 16: (0.54, 0.25),
            17: (0.60, 0.57), 18: (0.60, 0.45), 20: (0.60, 0.30),
        })
        s = self.hand.check_sos_step(0, open_lm)
        self.assertEqual(s, 1)

        # Immediately closed fist (skipping open-finger thumb-tuck Step 2)
        fist_lm = _make_lm({
            0: (0.50, 0.80),
            4: (0.48, 0.56),  # thumb near palm
            5: (0.40, 0.55), 6: (0.40, 0.50), 8: (0.41, 0.60),
            9: (0.47, 0.53), 10: (0.47, 0.49), 12: (0.47, 0.59),
            13: (0.54, 0.54), 14: (0.54, 0.50), 16: (0.54, 0.60),
            17: (0.60, 0.57), 18: (0.60, 0.53), 20: (0.60, 0.62),
        })
        s2 = self.hand.check_sos_step(s, fist_lm)
        self.assertEqual(s2, 1, "Closed fist must not advance 1 -> 2 without open-palm thumb tuck")

        # Proper Step 2: fingers open + thumb tucked across palm -> state 2
        step2_lm = _make_lm({
            0: (0.50, 0.80),
            4: (0.50, 0.56),  # thumb tucked into palm center
            5: (0.40, 0.55), 6: (0.40, 0.42), 8: (0.40, 0.25),
            9: (0.47, 0.53), 10: (0.47, 0.39), 12: (0.47, 0.22),
            13: (0.54, 0.54), 14: (0.54, 0.41), 16: (0.54, 0.25),
            17: (0.60, 0.57), 18: (0.60, 0.45), 20: (0.60, 0.30),
        })
        s_step2 = self.hand.check_sos_step(1, step2_lm)
        self.assertEqual(s_step2, 2)

        # Proper Step 3: fingers fold down over tucked thumb (including flat RTSP fist) -> state 3
        s_step3 = self.hand.check_sos_step(s_step2, fist_lm)
        self.assertEqual(s_step3, 3)

    def test_back_turned_and_two_hand_hair_touching_are_suppressed(self):
        """get_elevated_wrist_boxes rejects back-turned faces and two-hand head/hair touching."""
        h, w = 720, 1280
        # 1. Back turned (low nose/eye conf) with raised right wrist
        back_kps = _make_pose({
            0: (500, 180, 0.10), 1: (490, 170, 0.08), 2: (510, 170, 0.08),
            10: (580, 210, 0.90),  # raised right wrist
        })
        self.assertEqual(self.hand.get_elevated_wrist_boxes(back_kps, h, w), [])

        # 2. Facing camera, BOTH hands near head/hair (tying hair / fixing glasses)
        hair_kps = _make_pose({
            0: (500, 180, 0.92), 1: (490, 170, 0.88), 2: (510, 170, 0.88),
            5: (450, 260, 0.92), 6: (550, 260, 0.92),
            9: (460, 190, 0.90), 10: (540, 190, 0.90),  # both wrists within 0.85 * sh_w of nose
        })
        self.assertEqual(self.hand.get_elevated_wrist_boxes(hair_kps, h, w), [])

        # 3. Facing camera, ONE hand raised for Signal for Help -> returns 1 elevated wrist box
        one_hand_kps = _make_pose({
            0: (500, 180, 0.92), 1: (490, 170, 0.88), 2: (510, 170, 0.88),
            5: (450, 260, 0.92), 6: (550, 260, 0.92),
            9: (440, 430, 0.90),   # left wrist down at hip
            10: (585, 220, 0.92),  # right wrist raised near shoulder
        })
        boxes = self.hand.get_elevated_wrist_boxes(one_hand_kps, h, w)
        self.assertEqual(len(boxes), 1)
        self.assertEqual(boxes[0]["side"], "right")

    def test_crouched_stair_sitting_and_thumb_out_fist_are_rejected(self):
        """Sitting with knees hugged up to hips or fist with thumb sticking out must NOT trigger Hand SOS."""
        h, w = 1080, 1920
        stair_sit_kps = _make_pose({
            0: (1500, 460, 0.92), 1: (1492, 452, 0.88), 2: (1508, 452, 0.88),
            5: (1460, 520, 0.92), 6: (1540, 520, 0.92),
            7: (1445, 580, 0.88), 8: (1555, 580, 0.88),
            9: (1455, 550, 0.90), 10: (1545, 500, 0.92),
            11: (1470, 620, 0.92), 12: (1530, 620, 0.92),
            13: (1465, 625, 0.90), 14: (1535, 625, 0.90),  # knees hugged up at hip level
            15: (1470, 720, 0.88), 16: (1530, 720, 0.88),
        })
        self.assertEqual(self.hand.get_elevated_wrist_boxes(stair_sit_kps, h, w), [])

        # Thumb sticking far outside fist (tr > 1.15) must stay in state 2, not jump to state 3
        thumb_out_fist = _make_lm({
            0: (0.50, 0.80),
            4: (0.15, 0.48),  # thumb far outside palm
            5: (0.40, 0.55), 6: (0.40, 0.50), 8: (0.41, 0.60),
            9: (0.47, 0.53), 10: (0.47, 0.49), 12: (0.47, 0.59),
            13: (0.54, 0.54), 14: (0.54, 0.50), 16: (0.54, 0.60),
            17: (0.60, 0.57), 18: (0.60, 0.53), 20: (0.60, 0.62),
        })
        self.assertEqual(self.hand.check_sos_step(2, thumb_out_fist), 2)


class ZoneManagerAutoFurnitureTuningTests(unittest.TestCase):
    def test_auto_furniture_ignores_person_overlapping_false_bench_or_couch_but_keeps_wide_bench(self):
        """Lying person tightly misclassified as 'couch'/'bench' is ignored, whereas a real multi-seat bench is kept."""
        zm = ZoneManager(cam_id="test_cam")
        zm.zones = []
        w, h = 1280, 720
        person_bbox = [200, 380, 820, 620]
        fake_bench_mat = [{"class_name": "bench", "conf": 0.65, "bbox": [205, 375, 825, 625]}]
        for _ in range(5):
            zm.update_auto_furniture(fake_bench_mat, w, h, person_bboxes=[person_bbox])
        self.assertIsNone(zm.furniture_at([], person_bbox, w, h))

        real_wide_bench = [{"class_name": "bench", "conf": 0.45, "bbox": [80, 350, 1180, 660]}]
        for _ in range(3):
            zm.update_auto_furniture(real_wide_bench, w, h, person_bboxes=[person_bbox])
        self.assertIsNotNone(zm.furniture_at([], person_bbox, w, h))


class PoseSOSSpatialDedupShortCircuitTests(unittest.TestCase):
    def test_spatial_dedup_only_registers_when_pose_sos_actually_triggers(self):
        """Regression test: calling should_suppress before head_res['triggered'] poisoned spatial_dedup."""
        with open("config/thresholds.yaml", "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        pose_d = HandsOverHeadDetector(cfg["hands_over_head"])
        dedup = SpatialAlertDeduplicator(radius_norm=0.12, default_cooldown_sec=30.0)
        h, w = 1080, 1920
        overhead_v_kps = _make_pose({
            0: (960, 300, 0.92),
            5: (910, 380, 0.95), 6: (1010, 380, 0.95),
            7: (870, 270, 0.92), 8: (1050, 270, 0.92),
            9: (840, 170, 0.92), 10: (1080, 170, 0.92),
        })
        emitted = 0
        last_pose_ts = -1e9
        for step in range(25):
            now_t = step * 0.2
            head_res = pose_d.process(1, overhead_v_kps, h, w, timestamp=now_t)
            can_emit = (now_t - last_pose_ts) >= 30.0
            if head_res.get("triggered") and can_emit and not dedup.should_suppress("pose_sos", 0.5, 0.5, now_t, cooldown_sec=30.0):
                emitted += 1
                last_pose_ts = now_t
        self.assertEqual(emitted, 1, "Pose SOS must emit once after 3.5s hold without premature spatial_dedup suppression")


if __name__ == "__main__":
    unittest.main()
