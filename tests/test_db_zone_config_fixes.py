import asyncio
import unittest
from pathlib import Path
from unittest import mock

from bson import ObjectId
from fastapi.encoders import jsonable_encoder

import database
from pipeline import ZoneManager, ZONE_MANAGERS


ROOT = Path(__file__).resolve().parent.parent


class _CollectionStub:
    def __init__(self, docs):
        self.docs = list(docs)

    @staticmethod
    def _matches(doc, query):
        if not query:
            return True
        if "$or" in query:
            return any(_CollectionStub._matches(doc, sub) for sub in query["$or"])
        return all(doc.get(k) == v for k, v in query.items())

    def find_one(self, query=None, projection=None):
        for d in self.docs:
            if self._matches(d, query or {}):
                return d
        return None

    def find(self, query=None):
        return [d for d in self.docs if self._matches(d, query or {})]


class DbZoneConfigFixesTests(unittest.TestCase):
    def tearDown(self):
        ZONE_MANAGERS.pop("cam-s1", None)
        ZONE_MANAGERS.pop("LR", None)
        ZONE_MANAGERS.pop("f3", None)

    def test_zone_objectid_sanitized_for_fastapi_and_idempotent_refresh(self):
        """Zones saved by Web UI carry `_id: ObjectId(...)`; API & ZoneManager must be JSON-safe and idempotent."""
        cam_oid = ObjectId()
        zone_oid = ObjectId()
        raw_cam = {
            "_id": cam_oid,
            "code": "cam-s1",
            "name": "\u0e17\u0e32\u0e07\u0e40\u0e02\u0e49\u0e32",  # non-ASCII (Thai) camera name: real camera names are often Thai
            "active": True,
            "zones": [
                {
                    "_id": zone_oid,
                    "label": "zone-1",
                    "points": [
                        {"x": 0.1, "y": 0.1},
                        {"x": 0.9, "y": 0.1},
                        {"x": 0.9, "y": 0.9},
                        {"x": 0.1, "y": 0.9},
                    ],
                    "x1": 0.1,
                    "y1": 0.1,
                    "x2": 0.9,
                    "y2": 0.9,
                }
            ],
        }
        fake_db = {"cctv_cameras": _CollectionStub([raw_cam]), "cctv_buildings": _CollectionStub([])}

        with mock.patch.object(database, "_get_db", return_value=fake_db):
            # Lookup by code AND by 24-hex MongoDB _id both succeed and serialize cleanly in FastAPI
            zones_by_code = database.get_camera_zones("cam-s1")
            zones_by_oid = database.find_camera_zones(str(cam_oid))
            self.assertEqual(len(zones_by_code), 1)
            self.assertEqual(zones_by_code, zones_by_oid)
            self.assertEqual(zones_by_code[0]["_id"], str(zone_oid))
            encoded = jsonable_encoder({"cam_id": "cam-s1", "zones": zones_by_code, "source": "mongodb"})
            self.assertEqual(encoded["zones"][0]["label"], "zone-1")

            # Empty zones camera (`zones: []`) returns [] (not None) so source=='mongodb'
            fake_db["cctv_cameras"].docs.append({"_id": ObjectId(), "code": "LR", "zones": []})
            self.assertEqual(database.find_camera_zones("LR"), [])
            self.assertIsNone(database.find_camera_zones("NON_EXISTENT_CAM"))

        # ZoneManager lookup by ObjectId + idempotent refresh_from_db with ObjectId in DB
        db_wrapper = mock.Mock(_get_db=lambda: fake_db)
        zm = ZoneManager(cam_id=str(cam_oid), db=db_wrapper)
        self.assertEqual(len(zm.zones), 1)
        self.assertEqual(zm.zones[0]["_id"], str(zone_oid))
        self.assertIsNotNone(jsonable_encoder(zm.zones))
        # Polling refresh_from_db when DB still holds raw ObjectId must NOT trigger spurious reloads
        self.assertFalse(zm.refresh_from_db())

    def test_building_signal_config_fallback_when_camera_signal_config_is_null(self):
        """Cameras with `signal_config: null` inherit `cctv_buildings.signal_config`, while explicit camera config wins."""
        bldg_oid = ObjectId()
        bldg_doc = {
            "_id": bldg_oid,
            "code": "AS",
            "name": "AS",
            "enabled": True,
            "signal_config": {
                "hand_sos": True,
                "fall": True,
                "inactivity": False,
                "object": False,
            },
        }
        cam_inherit = {
            "_id": ObjectId(),
            "code": "f3",
            "name": "f3",
            "building_id": bldg_oid,
            "active": True,
            "rtsp_url": "rtsp://10.0.0.10/live",
            "signal_config": None,
            "zones": [],
        }
        cam_override = {
            "_id": ObjectId(),
            "code": "ls8",
            "name": "Ls",
            "building_id": bldg_oid,
            "active": True,
            "rtsp_url": "rtsp://10.0.0.11/live",
            "signal_config": {
                "hand_sos": True,
                "fall": False,
                "inactivity": False,
                "object": True,
            },
            "zones": [],
        }
        fake_db = {
            "cctv_cameras": _CollectionStub([cam_inherit, cam_override]),
            "cctv_buildings": _CollectionStub([bldg_doc]),
        }

        with mock.patch.object(database, "_get_db", return_value=fake_db):
            cfg_f3 = database.get_camera_signal_config("f3")
            self.assertTrue(cfg_f3["fall"])
            self.assertTrue(cfg_f3["hand_sos"])
            self.assertFalse(cfg_f3["object"])
            self.assertFalse(cfg_f3["inactivity"])

            cfg_ls8 = database.get_camera_signal_config("ls8")
            self.assertFalse(cfg_ls8["fall"])
            self.assertTrue(cfg_ls8["object"])

            active_cams = {c["code"]: c for c in database.get_active_cameras()}
            self.assertFalse(active_cams["f3"]["signal_config"]["object"])
            self.assertFalse(active_cams["ls8"]["signal_config"]["fall"])
            self.assertTrue(active_cams["ls8"]["signal_config"]["object"])

    def test_zone_name_at_resolves_name_label_id_and_respects_detectors_and_exclusions(self):
        """zone_name_at returns the matched zone name/label/id or None for full-frame / excluded regions."""
        zm = ZoneManager(cam_id="test_zone_names", db=None)
        self.assertIsNone(zm.zone_name_at(0.5, 0.5, detector_type="fall"))  # empty zones -> full-frame -> None

        zm.reload_zones([
            {
                "name": "excl_corner",
                "exclusion": True,
                "detectors": ["fall"],
                "x1": 0.0, "y1": 0.0, "x2": 0.3, "y2": 0.3,
            },
            {
                "label": "zone-web-1",
                "points": [{"x": 0.0, "y": 0.0}, {"x": 0.6, "y": 0.0}, {"x": 0.6, "y": 0.6}, {"x": 0.0, "y": 0.6}],
            },
            {
                "id": "luggage_zone",
                "detectors": ["object_guardian"],
                "x1": 0.7, "y1": 0.7, "x2": 0.95, "y2": 0.95,
            },
            {
                "name": "sofa_1",
                "type": "furniture",
                "x1": 0.0, "y1": 0.0, "x2": 1.0, "y2": 1.0,
            },
        ])
        # Inside exclusion for fall -> None, but hand_sos is not excluded -> 'zone-web-1'
        self.assertIsNone(zm.zone_name_at(0.15, 0.15, detector_type="fall"))
        self.assertEqual(zm.zone_name_at(0.15, 0.15, detector_type="hand_sos"), "zone-web-1")
        # Inside inclusion outside exclusion -> 'zone-web-1'
        self.assertEqual(zm.zone_name_at(0.45, 0.45, detector_type="fall"), "zone-web-1")
        # Detector-specific zone with `id`
        self.assertEqual(zm.zone_name_at(0.8, 0.8, detector_type="object_guardian"), "luggage_zone")
        self.assertIsNone(zm.zone_name_at(0.8, 0.8, detector_type="fall"))
        ZONE_MANAGERS.pop("test_zone_names", None)

    def test_main_and_live_camera_wire_db_zones_and_zone_name_at(self):
        """Verify main.py & test_live_camera.py pass db_module to ZoneManager and resolve zone_name_at."""
        main_src = (ROOT / "main.py").read_text(encoding="utf-8")
        live_src = (ROOT / "test_live_camera.py").read_text(encoding="utf-8")

        self.assertIn("zones.zone_name_at(cx, cy, detector_type=\"fall\")", main_src)
        self.assertIn("zones.zone_name_at(cx, cy, detector_type=\"hand_sos\")", main_src)
        self.assertIn("zones.zone_name_at(cx, cy, detector_type=\"pose_sos\")", main_src)
        self.assertIn("\"cam_id\": args.cam_id or \"\"", main_src)

        self.assertIn("ZoneManager(path=str(ROOT / \"config/zones.yaml\"), cam_id=cam_id, db=db_module)", live_src)
        self.assertIn("zones.refresh_from_db()", live_src)
        self.assertIn("zones.zone_name_at(", live_src)


if __name__ == "__main__":
    unittest.main()
