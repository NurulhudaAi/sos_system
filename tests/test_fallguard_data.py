"""
Unit tests for scripts/fallguard_data.py (no models needed).

Run:  python3 -m unittest discover -s tests -p "test_fallguard_data.py" -v
"""
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import fallguard_data as fd  # noqa: E402


class RotationTests(unittest.TestCase):
    def test_unrotate_matches_cv2_rotate(self):
        h, w = 108, 192
        img = np.zeros((h, w), np.uint8)
        x, y = 150, 20
        img[y, x] = 255
        for angle, code in ((90, cv2.ROTATE_90_CLOCKWISE), (270, cv2.ROTATE_90_COUNTERCLOCKWISE)):
            rot = cv2.rotate(img, code)
            yr, xr = map(int, np.argwhere(rot == 255)[0])
            (bx, by), = fd.unrotate_points([(xr, yr)], angle, w, h)
            self.assertEqual((round(bx), round(by)), (x, y), f"angle {angle}")

    def test_unrotate_box_is_ordered(self):
        b = fd.unrotate_box([10, 20, 50, 30], 90, 192, 108)
        self.assertLess(b[0], b[2])
        self.assertLess(b[1], b[3])


class MergeAndClassTests(unittest.TestCase):
    def test_merge_keeps_best_and_collects_sources(self):
        dets = [
            {"box": [0, 0, 10, 10], "conf": 0.5, "sources": ["normal"], "posture": None},
            {"box": [1, 1, 10, 10], "conf": 0.8, "sources": ["rot90"], "posture": None},
            {"box": [0, 0, 10, 10], "conf": 0.4, "sources": ["fallguard"], "posture": "laying"},
            {"box": [50, 50, 60, 60], "conf": 0.3, "sources": ["normal"], "posture": None},
        ]
        m = fd.merge_detections(dets)
        self.assertEqual(len(m), 2)
        self.assertEqual(m[0]["sources"], ["fallguard", "normal", "rot90"])
        self.assertEqual(m[0]["posture"], "laying")

    def test_rotation_only_person_defaults_to_laying(self):
        self.assertEqual(fd.guess_class({"box": [0, 0, 10, 30], "sources": ["rot90"]}), "laying")
        self.assertEqual(fd.guess_class({"box": [0, 0, 10, 30], "sources": ["normal"]}), "standing")
        self.assertEqual(fd.guess_class({"box": [0, 0, 10, 30], "sources": ["normal"], "posture": "sitting"}), "sitting")


class CocoAndSplitTests(unittest.TestCase):
    COCO = {
        "images": [{"id": 1, "file_name": "camA__t00012.00.jpg", "width": 200, "height": 100}],
        "categories": [{"id": 7, "name": "Laying"}, {"id": 8, "name": "standing"}],
        "annotations": [{"id": 1, "image_id": 1, "category_id": 7, "bbox": [20, 10, 100, 40],
                         "keypoints": [50, 20, 2] + [0, 0, 0] * 16}],
    }

    def test_coco_to_yolo_pose_line(self):
        lines = fd.coco_to_yolo_lines(self.COCO)["camA__t00012.00.jpg"]
        parts = lines[0].split()
        self.assertEqual(len(parts), 5 + 17 * 3)
        self.assertEqual(parts[0], "0")  # laying
        self.assertEqual(parts[1:5], ["0.350000", "0.300000", "0.500000", "0.400000"])
        self.assertEqual(parts[5:8], ["0.250000", "0.200000", "2"])
        self.assertEqual(parts[8:11], ["0.000000", "0.000000", "0"])

    def test_unknown_category_is_rejected(self):
        bad = dict(self.COCO, categories=[{"id": 7, "name": "dog"}])
        with self.assertRaises(ValueError):
            fd.coco_to_yolo_lines(bad)

    def test_split_keeps_each_video_on_one_side(self):
        names = [f"{v}__t{t:08.2f}.jpg" for v in ("camA", "camB", "camC", "camD", "camE") for t in range(20)]
        split = fd.split_by_video(names, 0.2)
        for v in ("camA", "camB", "camC", "camD", "camE"):
            self.assertEqual(len({split[n] for n in names if fd.video_of(n) == v}), 1, v)
        self.assertIn("val", split.values())
        self.assertIn("train", split.values())


class LeakageTests(unittest.TestCase):
    def test_eval_and_benchmark_videos_are_forbidden(self):
        names = fd.eval_video_names()
        self.assertIn("rtsp9.avi", names)            # eval/labels/eval_videos
        self.assertIn("C1-FL1-Lift.avi", names)      # hard-coded CCTV benchmark
        self.assertIn(fd._stem_key("D1-Stair-FL2 1.mp4"), {fd._stem_key(n) for n in names})


if __name__ == "__main__":
    unittest.main()
