"""
Regression tests for the high-risk review findings:

  * Lost fall incidents are only re-linked to a NEW track that is lying down,
    and auto-recovery requires a genuinely upright person (not sitting or
    crouching) — a helper kneeling over the victim must not resolve it.
  * Auto-detected furniture zones need several detections, expire when the
    furniture is gone, stay while a person covers them, and only bench /
    couch / bed count (a lying person inside a chair box is on the floor).
  * Snapshot protection is on by default in production, and signed URLs can
    carry an expiry.

No models, database, or network are needed.
Run:  python3 -m unittest discover -s tests -p "test_high_risk_fixes.py" -v
"""
import os
import time
import unittest
from unittest import mock

import numpy as np

import security
from pipeline import ZoneManager, can_relink_lost_fall, is_recovered_posture

LYING = {"is_down": True, "is_fallen": True, "spine_angle": 10.0, "bbox_ratio": 2.0}
STANDING = {"is_down": False, "is_fallen": False, "spine_angle": 80.0, "bbox_ratio": 0.4}
CROUCHING = {"is_down": False, "is_fallen": False, "spine_angle": 70.0, "bbox_ratio": 0.8, "is_crouching": True}
SITTING = {"is_down": False, "is_fallen": False, "spine_angle": 75.0, "bbox_ratio": 0.7, "is_sitting": True}


class RelinkAndRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.lost = {"uuid": "u1", "last_cx": 0.50, "last_cy": 0.70, "last_seen_ts": 100.0, "lost_ts": 103.0}

    def test_new_lying_track_at_same_spot_is_relinked(self):
        self.assertTrue(can_relink_lost_fall(self.lost, 0.52, 0.71, 101.0, LYING))

    def test_existing_helper_track_is_not_relinked(self):
        # Helper was in the scene since t=60, long before the victim was last seen.
        self.assertFalse(can_relink_lost_fall(self.lost, 0.52, 0.68, 60.0, CROUCHING))
        self.assertFalse(can_relink_lost_fall(self.lost, 0.52, 0.68, 60.0, LYING))

    def test_new_standing_track_is_not_relinked(self):
        self.assertFalse(can_relink_lost_fall(self.lost, 0.51, 0.70, 102.0, STANDING))

    def test_far_track_is_not_relinked(self):
        self.assertFalse(can_relink_lost_fall(self.lost, 0.90, 0.20, 102.0, LYING))

    def test_track_created_just_before_last_seen_is_allowed(self):
        # The tracker can spawn the victim's new ID a moment before the old ID's last frame.
        self.assertTrue(can_relink_lost_fall(self.lost, 0.50, 0.70, 99.8, LYING))

    def test_recovery_requires_upright_posture(self):
        self.assertTrue(is_recovered_posture(STANDING))
        self.assertFalse(is_recovered_posture(CROUCHING), "a helper crouching is not recovery")
        self.assertFalse(is_recovered_posture(SITTING), "sitting up on the floor is not recovery")
        self.assertFalse(is_recovered_posture(LYING))
        self.assertFalse(is_recovered_posture({**STANDING, "spine_angle": 52.0}), "half-bent torso")


def _det(cls, box, conf=0.9):
    return {"class_name": cls, "confidence": conf, "bbox": box}


W, H = 1000, 1000
LYING_KPS = np.zeros((17, 3), dtype=np.float32)
LYING_KPS[11] = [500, 520, 0.9]
LYING_KPS[12] = [520, 520, 0.9]
PERSON_BBOX = [400, 480, 640, 560]


class FurnitureZoneTests(unittest.TestCase):
    def _zm(self):
        return ZoneManager(path=None, cam_id="t-furniture")

    def test_single_detection_is_not_trusted(self):
        zm = self._zm()
        zm.update_auto_furniture([_det("bench", [400, 450, 700, 600])], W, H, now=0.0)
        self.assertIsNone(zm.furniture_at(LYING_KPS, PERSON_BBOX, W, H))

    def test_repeated_bench_detection_is_furniture(self):
        zm = self._zm()
        for t in range(ZoneManager.AUTO_FURNITURE_MIN_HITS):
            zm.update_auto_furniture([_det("bench", [400, 450, 700, 600])], W, H, now=float(t))
        self.assertIsNotNone(zm.furniture_at(LYING_KPS, PERSON_BBOX, W, H))

    def test_chair_or_table_never_suppresses_a_fall(self):
        zm = self._zm()
        for t in range(5):
            zm.update_auto_furniture(
                [_det("chair", [400, 450, 700, 600]), _det("dining table", [380, 440, 720, 610])], W, H, now=float(t)
            )
        self.assertIsNone(zm.furniture_at(LYING_KPS, PERSON_BBOX, W, H),
                          "someone lying inside a chair/table box is on the floor next to or under it")

    def test_zone_expires_when_furniture_is_gone(self):
        zm = self._zm()
        for t in range(3):
            zm.update_auto_furniture([_det("couch", [400, 450, 700, 600])], W, H, now=float(t))
        zm.update_auto_furniture([], W, H, now=2.0 + ZoneManager.AUTO_FURNITURE_TTL_S + 1.0)
        self.assertIsNone(zm.furniture_at(LYING_KPS, PERSON_BBOX, W, H))

    def test_zone_kept_while_a_person_covers_it(self):
        zm = self._zm()
        for t in range(3):
            zm.update_auto_furniture([_det("bed", [400, 450, 700, 600])], W, H, now=float(t))
        # Someone lies on the bed for 20 minutes; the bed itself is no longer detected.
        for t in range(3, 1200, 30):
            zm.update_auto_furniture([], W, H, person_bboxes=[PERSON_BBOX], now=float(t))
        self.assertIsNotNone(zm.furniture_at(LYING_KPS, PERSON_BBOX, W, H))


class SnapshotProtectionTests(unittest.TestCase):
    KEY = "super_secret_service_key_12345"
    FNAME = "fall_20261130_120000_abcdef123456.jpg"

    def test_default_on_in_production_off_in_development(self):
        env = {"AI_SERVICE_KEY": self.KEY, "PROTECT_SNAPSHOTS": ""}
        with mock.patch.dict(os.environ, {**env, "APP_ENV": "production"}):
            self.assertTrue(security.snapshot_protection_enabled())
            self.assertFalse(security.verify_snapshot_access(self.FNAME))
        with mock.patch.dict(os.environ, {**env, "APP_ENV": "development"}):
            self.assertFalse(security.snapshot_protection_enabled())
            self.assertTrue(security.verify_snapshot_access(self.FNAME))

    def test_explicit_setting_wins(self):
        with mock.patch.dict(os.environ, {"APP_ENV": "production", "PROTECT_SNAPSHOTS": "false"}):
            self.assertFalse(security.snapshot_protection_enabled())
        with mock.patch.dict(os.environ, {"APP_ENV": "development", "PROTECT_SNAPSHOTS": "true"}):
            self.assertTrue(security.snapshot_protection_enabled())

    def test_expiring_urls(self):
        env = {"AI_SERVICE_KEY": self.KEY, "PROTECT_SNAPSHOTS": "true", "SNAPSHOT_URL_TTL_SECONDS": "600"}
        with mock.patch.dict(os.environ, env):
            url = security.append_snapshot_sig(f"http://h/snapshot/{self.FNAME}", self.FNAME)
            q = dict(p.split("=", 1) for p in url.split("?", 1)[1].split("&"))
            exp = int(q["exp"])
            self.assertTrue(security.verify_snapshot_access(self.FNAME, sig=q["sig"], exp=exp))
            # Tampering with exp breaks the signature.
            self.assertFalse(security.verify_snapshot_access(self.FNAME, sig=q["sig"], exp=exp + 3600))
            # A non-expiring legacy signature is refused while a TTL is configured.
            legacy = security.sign_snapshot_filename(self.FNAME)
            self.assertFalse(security.verify_snapshot_access(self.FNAME, sig=legacy))
            # The API key still works.
            self.assertTrue(security.verify_snapshot_access(self.FNAME, api_key=self.KEY))
            with mock.patch("security.time.time", return_value=time.time() + 601):
                self.assertFalse(security.verify_snapshot_access(self.FNAME, sig=q["sig"], exp=exp))

    def test_dedicated_signing_key(self):
        env = {"AI_SERVICE_KEY": self.KEY, "PROTECT_SNAPSHOTS": "true", "SNAPSHOT_SIGNING_KEY": "other-signing-key-xyz"}
        with mock.patch.dict(os.environ, env):
            sig = security.sign_snapshot_filename(self.FNAME)
            self.assertNotEqual(sig, security.sign_snapshot_filename(self.FNAME, secret=self.KEY))
            self.assertTrue(security.verify_snapshot_access(self.FNAME, sig=sig))


if __name__ == "__main__":
    unittest.main()
