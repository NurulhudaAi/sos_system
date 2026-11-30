"""Zone config validation: bad zones from the web must never crash a camera worker,
silently disable detection, or be written to MongoDB.

Run: PYTHONPATH=. python3 tests/test_zone_validation.py
"""
import os
import unittest
from unittest import mock

from pipeline import ZoneManager, ZONE_MANAGERS, validate_zones, compile_zone

GOOD = {"label": "door-1",
        "points": [{"x": 0.10, "y": 0.20}, {"x": 0.80, "y": 0.15},
                   {"x": 0.75, "y": 0.85}, {"x": 0.15, "y": 0.80}],
        "x1": 0.10, "y1": 0.15, "x2": 0.80, "y2": 0.85}


def _tri(*pts):
    return {"label": "z", "points": [{"x": x, "y": y} for x, y in pts]}


class _Col:
    def __init__(self, doc):
        self.doc = doc

    def find_one(self, query=None, projection=None):
        return self.doc


class ValidateZonesTests(unittest.TestCase):
    def test_web_payload_is_valid(self):
        self.assertEqual(validate_zones([GOOD]), [])
        self.assertEqual(validate_zones([]), [])

    def test_legacy_rectangle_and_list_points_are_valid(self):
        self.assertEqual(validate_zones([{"label": "r", "x1": 0.1, "y1": 0.1, "x2": 0.5, "y2": 0.6}]), [])
        self.assertEqual(validate_zones([{"type": "polygon", "points": [[0.1, 0.1], [0.9, 0.1], [0.5, 0.9]]}]), [])

    def test_numeric_strings_and_small_overshoot_are_accepted(self):
        self.assertEqual(validate_zones([_tri(("0.1", "0.1"), ("0.9", "0.1"), ("0.5", "0.9"))]), [])
        poly = compile_zone(_tri((-0.01, 0.0), (1.015, 0.0), (0.5, 1.0)))
        self.assertAlmostEqual(float(poly[0][0]), 0.0)
        self.assertAlmostEqual(float(poly[1][0]), 1.0)

    def test_rejects_bad_zones_with_reason(self):
        bad = {
            "null coord": _tri((None, 0.1), (0.9, 0.1), (0.5, 0.9)),
            "junk string": _tri(("abc", 0.1), (0.9, 0.1), (0.5, 0.9)),
            "boolean": _tri((True, 0.1), (0.9, 0.1), (0.5, 0.9)),
            "NaN": _tri((float("nan"), 0.1), (0.9, 0.1), (0.5, 0.9)),
            "pixel coords": _tri((64, 48), (576, 48), (576, 432)),
            "2 points": _tri((0.1, 0.1), (0.9, 0.9)),
            "collinear": _tri((0.1, 0.1), (0.5, 0.5), (0.9, 0.9)),
            "no points, no rect": {"label": "e", "points": []},
            "partial rect": {"label": "r", "x1": 0.1, "y1": 0.1},
            "inverted rect": {"label": "r", "x1": 0.8, "y1": 0.1, "x2": 0.2, "y2": 0.9},
            "point without x/y": {"label": "p", "points": [{"a": 1}, {"x": 0.9, "y": 0.1}, {"x": 0.5, "y": 0.9}]},
            "zone is a string": "door-1",
        }
        for name, zone in bad.items():
            with self.subTest(name):
                errors = validate_zones([GOOD, zone])
                self.assertEqual(len(errors), 1, errors)
                self.assertTrue(errors[0].startswith("zone[1]"), errors)

    def test_pixel_coords_error_says_why(self):
        (err,) = validate_zones([_tri((64, 48), (576, 48), (576, 432))])
        self.assertIn("outside 0–1", err)

    def test_payload_shape_and_limits(self):
        self.assertTrue(validate_zones({"label": "not a list"}))
        self.assertTrue(validate_zones([GOOD] * 51))
        many = {"label": "big", "points": [{"x": 0.5, "y": 0.5}] * 201}
        self.assertTrue(validate_zones([many]))


class ZoneManagerRobustnessTests(unittest.TestCase):
    def tearDown(self):
        ZONE_MANAGERS.pop("t-cam", None)

    def test_worker_startup_survives_bad_zone_in_db(self):
        """Previously ZoneManager() raised TypeError here → worker restart loop → camera offline."""
        doc = {"code": "t-cam", "zones": [_tri((None, 0.1), (0.9, 0.1), (0.5, 0.9)), GOOD]}
        zm = ZoneManager(path=None, cam_id="t-cam", db={"cctv_cameras": _Col(doc)})
        self.assertEqual([z["label"] for z in zm.zones], ["door-1"])
        self.assertTrue(zm.in_zone(0.45, 0.5, "fall"))
        self.assertFalse(zm.in_zone(0.95, 0.95, "fall"))

    def test_only_invalid_zones_falls_back_to_full_frame(self):
        zm = ZoneManager(path=None, cam_id="t-cam", db=None)
        zm.reload_zones([_tri(("abc", 0.1), (0.9, 0.1), (0.5, 0.9))])
        self.assertEqual(zm.zones, [])
        self.assertTrue(zm.in_zone(0.95, 0.95, "fall"))

    def test_non_list_zones_ignored(self):
        zm = ZoneManager(path=None, cam_id="t-cam", db=None)
        zm.reload_zones({"label": "d"})
        self.assertEqual(zm.zones, [])

    def test_refresh_with_invalid_zone_is_idempotent(self):
        """A skipped zone must not make every 10s refresh look like a change."""
        col = _Col({"code": "t-cam", "zones": [GOOD]})
        zm = ZoneManager(path=None, cam_id="t-cam", db={"cctv_cameras": col})
        col.doc = {"code": "t-cam", "zones": [GOOD, _tri((None, 0.1), (0.9, 0.1), (0.5, 0.9))]}
        self.assertTrue(zm.refresh_from_db())
        self.assertEqual(len(zm.zones), 1)
        self.assertFalse(zm.refresh_from_db())
        self.assertFalse(zm.refresh_from_db())

    def test_refresh_applies_valid_change(self):
        col = _Col({"code": "t-cam", "zones": [GOOD]})
        zm = ZoneManager(path=None, cam_id="t-cam", db={"cctv_cameras": col})
        self.assertFalse(zm.refresh_from_db())
        col.doc = {"code": "t-cam", "zones": []}
        self.assertTrue(zm.refresh_from_db())
        self.assertEqual(zm.zones, [])


class SaveZonesEndpointTests(unittest.TestCase):
    KEY = "unit-test-service-key-1234"

    @classmethod
    def setUpClass(cls):
        from fastapi.testclient import TestClient
        import model_server
        cls.client = TestClient(model_server.app)

    def _post(self, body):
        with mock.patch.dict(os.environ, {"AI_SERVICE_KEY": self.KEY}), \
             mock.patch("database.update_camera_zones", return_value=True) as save:
            r = self.client.post("/api/camera/t-cam/zones", json=body,
                                 headers={"x-ai-service-key": self.KEY})
        return r, save

    def test_valid_payload_saved(self):
        r, save = self._post({"zones": [GOOD]})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertTrue(r.json()["saved_in_db"])
        save.assert_called_once_with("t-cam", [GOOD])

    def test_invalid_payload_rejected_and_not_saved(self):
        r, save = self._post({"zones": [GOOD, _tri((None, 0.1), (0.9, 0.1), (0.5, 0.9))]})
        self.assertEqual(r.status_code, 400, r.text)
        detail = r.json()["detail"]
        self.assertEqual(len(detail["errors"]), 1)
        self.assertIn("zone[1]", detail["errors"][0])
        save.assert_not_called()

    def test_zones_not_a_list_rejected(self):
        r, save = self._post({"zones": {"label": "x"}})
        self.assertEqual(r.status_code, 400, r.text)
        save.assert_not_called()

    def test_empty_zones_allowed_full_frame(self):
        r, save = self._post({"zones": []})
        self.assertEqual(r.status_code, 200, r.text)
        save.assert_called_once_with("t-cam", [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
