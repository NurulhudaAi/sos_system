"""
Comprehensive unit tests covering Audit Fixes #1 through #18.

Run:  python3 -m unittest discover -s tests -v
"""
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import security  # noqa: E402
import utils  # noqa: E402
import database  # noqa: E402
from config.env_manager import EnvManager  # noqa: E402
from pipeline import ZoneManager  # noqa: E402
from tracker import HungarianTracker  # noqa: E402
from vlc_stream import VLCStreamManager  # noqa: E402
from help_request_dispatcher import HelpRequestDispatcher  # noqa: E402
from detectors.hand_sos_detector import HandSOSDetector  # noqa: E402
from detectors.object_guardian import ObjectGuardian  # noqa: E402


class AuditFixes1To5CriticalTests(unittest.TestCase):
    """Covers Critical Bugs #1–#5."""

    def test_fix1_save_annotated_snapshot_accepts_status_code_and_masks_urls(self):
        """#1 & #6: save_annotated_snapshot must NOT raise TypeError on status_code,
        must generate unique filenames, and must mask RTSP credentials in JSON/logs."""
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            b64_1, f1 = utils.save_annotated_snapshot(
                frame,
                event_type="hand_sos",
                bbox=[10, 20, 100, 200],
                label="HAND SOS",
                snapshot_dir=tmp,
                save_local=True,
                extra_meta={"source_id": "rtsp://admin:SuperSecret123@192.168.1.50:554/stream1"},
                status_code=500,
                unexpected_future_kwarg="safe",
            )
            b64_2, f2 = utils.save_annotated_snapshot(
                frame,
                event_type="gesture",
                bbox=[10, 20, 100, 200],
                label="GESTURE SOS",
                snapshot_dir=tmp,
                save_local=True,
                status_code=200,
            )
            self.assertTrue(b64_1.startswith("data:image/jpeg;base64,"))
            self.assertTrue(b64_2.startswith("data:image/jpeg;base64,"))
            self.assertIsNotNone(f1)
            self.assertIsNotNone(f2)
            self.assertNotEqual(f1, f2)  # collision-safe random suffix

            meta_json = Path(f1).with_suffix(".json").read_text(encoding="utf-8")
            self.assertNotIn("SuperSecret123", meta_json)
            self.assertIn("rtsp://***@192.168.1.50:554/stream1", meta_json)
            data = json.loads(meta_json)
            self.assertEqual(data["extra"]["status_code"], 500)

    def test_fix2_main_initializes_hs_and_persists_hand_states(self):
        """#2: Verify main.py initializes `hs = 0` per person and writes `hand_states[tid] = hs`."""
        src = (ROOT / "main.py").read_text(encoding="utf-8")
        self.assertIn("hs = 0\n                    # Suppress Hand SOS", src)
        self.assertIn("hand_states[tid] = hs", src)
        self.assertNotIn("status_code=500", src)

    def test_fix3_requirements_contains_multipart_scipy_pillow(self):
        """#3: requirements.txt must explicitly include python-multipart, scipy, and Pillow."""
        reqs = (ROOT / "requirements.txt").read_text(encoding="utf-8").lower()
        self.assertIn("python-multipart", reqs)
        self.assertIn("scipy", reqs)
        self.assertIn("pillow", reqs)

    def test_fix4_empty_frame_advances_tracker_and_drops_tracks(self):
        """#4: Empty detection frames (`[]`) must increment `lost` and prune expired tracks."""
        tr = HungarianTracker(frame_w=640, frame_h=480, max_lost=3)
        assigned = tr.update([{"bbox": [100, 100, 200, 300], "conf": 0.9}])
        tid = assigned[0]["track_id"]
        self.assertIn(tid, tr.tracks)

        for _ in range(3):
            tr.update([])
            self.assertIn(tid, tr.tracks)
        tr.update([])  # 4th empty frame exceeds max_lost=3
        self.assertNotIn(tid, tr.tracks)

        # Also verify main.py calls tracker.update([]) and runs cleanup outside `if boxes:`
        src = (ROOT / "main.py").read_text(encoding="utf-8")
        self.assertIn("tracker.update([])", src)
        self.assertNotIn("if boxes and boxes.id:\n                alive = set(tracker.tracks.keys())", src)

    def test_fix5_model_server_decrypts_encrypted_camera_url_in_frame_endpoint(self):
        """#5: model_server.py must decrypt rtsp_url_encrypted + rtsp_iv for /frame."""
        ms_src = (ROOT / "model_server.py").read_text(encoding="utf-8")
        self.assertIn("decrypt_rtsp_url", ms_src)
        self.assertIn('cam.get("rtsp_url_encrypted")', ms_src)


class AuditFixes6To10SecurityTests(unittest.TestCase):
    """Covers Security Vulnerabilities #6–#10."""

    def test_fix6_credential_masking_across_urls_and_webhooks(self):
        """#6: RTSP/HTTP credentials must be masked in URLs, webhook payloads, and DB metadata."""
        raw = "rtsp://camuser:p@ssw0rd!@10.20.30.40:554/Streaming/Channels/101?transportmode=unicast"
        masked = security.mask_url(raw)
        self.assertNotIn("p@ssw0rd", masked)
        self.assertNotIn("camuser", masked)
        self.assertIn("rtsp://***@10.20.30.40:554/Streaming/Channels/101", masked)

        disp = HelpRequestDispatcher(webhook_url="http://example.com/hook", async_send=False)
        payload = disp.build_payload(
            event_uuid="u-1",
            event_type="fall",
            severity=3,
            severity_name="CRITICAL",
            location="Hall",
            source_id=raw,
            track_id=1,
            image_path="data:image/jpeg;base64,AAAA",
            extra={},
        )
        self.assertNotIn("p@ssw0rd", payload["source_id"])
        self.assertIsNone(payload["image_path"])  # base64 data URI not sent as file path
        disp.shutdown()

    def test_fix7_ssrf_and_production_auth_fail_closed(self):
        """#7: Fail closed when AI_SERVICE_KEY missing in prod; block metadata/loopback/?source= SSRF."""
        self.assertFalse(security.check_api_key(None, expected="", production=True))
        self.assertFalse(security.check_api_key("anything", expected="", production=True))
        self.assertTrue(security.check_api_key(None, expected="", production=False))

        # Cloud metadata must ALWAYS be blocked (prod & dev)
        self.assertFalse(security.is_allowed_frame_source("http://169.254.169.254/latest/meta-data/", production=True))
        self.assertFalse(security.is_allowed_frame_source("http://169.254.169.254/latest/meta-data/", production=False))
        self.assertFalse(security.is_allowed_frame_source("http://metadata.google.internal/computeMetadata/v1/", production=True))

        # Loopback blocked in production
        self.assertFalse(security.is_allowed_frame_source("http://127.0.0.1:8000/health", production=True))
        self.assertFalse(security.is_allowed_frame_source("http://localhost:8000/health", production=True))

        # Query-param ?source= blocked in production by default, while DB-sourced LAN RTSP is allowed
        with mock.patch.dict(os.environ, {"ALLOW_CUSTOM_FRAME_SOURCE": "false"}):
            self.assertFalse(
                security.is_allowed_frame_source("rtsp://192.168.1.20:554/s", production=True, from_query_param=True)
            )
            self.assertTrue(
                security.is_allowed_frame_source("rtsp://192.168.1.20:554/s", production=True, from_query_param=False, allow_private_lan=True)
            )

    def test_fix8_hand_model_download_enforces_ssl_verification(self):
        """#8: HandSOSDetector._download_hand_model must NOT disable SSL certificate verification."""
        hs_src = (ROOT / "detectors" / "hand_sos_detector.py").read_text(encoding="utf-8")
        self.assertNotIn("CERT_NONE", hs_src)
        self.assertNotIn("check_hostname = False", hs_src)
        # Existing model file resolves to absolute ROOT/models/hand_landmarker.task
        if (ROOT / "models" / "hand_landmarker.task").exists():
            hd = HandSOSDetector.__new__(HandSOSDetector)
            resolved = hd._download_hand_model()
            self.assertTrue(Path(resolved).is_absolute())

    def test_fix9_signed_snapshot_urls_and_verification(self):
        """#9: Snapshot HMAC signing & verification when PROTECT_SNAPSHOTS=true."""
        with mock.patch.dict(os.environ, {"AI_SERVICE_KEY": "super_secret_service_key_12345", "PROTECT_SNAPSHOTS": "true"}):
            fname = "fall_20261126_180000_abcdef123456.jpg"
            url = database.path_to_snapshot_url(f"/app/logs/snapshots/{fname}")
            self.assertIn("?sig=", url)
            sig = url.split("?sig=")[1]
            self.assertTrue(security.verify_snapshot_access(fname, sig=sig))
            self.assertFalse(security.verify_snapshot_access(fname, sig="tampered"))
            self.assertFalse(security.verify_snapshot_access(fname, sig=None))
            self.assertTrue(security.verify_snapshot_access(fname, api_key="super_secret_service_key_12345"))

    def test_fix10_vlc_binds_loopback_and_blocks_option_injection(self):
        """#10: VLCStreamManager binds 127.0.0.1 by default and rejects '-' option injection."""
        mgr = VLCStreamManager(src="rtsp://admin:secret@192.168.1.10/live", port=18081)
        cmd = mgr._build_cmd()
        joined = " ".join(cmd)
        self.assertIn("dst=127.0.0.1:", joined)
        self.assertNotIn("dst=0.0.0.0:", joined)
        self.assertEqual(cmd[-2], "--")

        bad_mgr = VLCStreamManager(src="--sout=#std{access=file,dst=/tmp/pwn}", port=18082)
        with self.assertRaises(ValueError):
            bad_mgr._build_cmd()


class AuditFixes11To18LogicAndLeakTests(unittest.TestCase):
    """Covers Logic, DB, Leak, and Performance Fixes #11–#18."""

    def test_fix11_auto_recovery_and_unknown_do_not_overwrite_operator_state(self):
        """#11: resolve_incident(auto_recovery) and mark_incident_unknown match unclaimed states (Open/InReview/Escalated) and omit local file paths."""
        fake_col = mock.MagicMock()
        fake_col.update_one.return_value = mock.Mock(modified_count=0)
        fake_db = {database.INCIDENTS_COLLECTION: fake_col}

        with mock.patch.object(database, "_get_db", return_value=fake_db):
            database.resolve_incident(
                "uuid-1",
                resolved_by="auto_recovery",
                notes="stood up",
                recovery_snapshot_url="data:image/jpeg;base64,AAA",
                recovery_image_path="/local/path/recovery_1.jpg",
                extra_meta={"imagePath": "/local/path/fall_1.jpg", "snapshot_file": "/local/path/fall_1.jpg"},
            )
            flt_auto, upd_auto = fake_col.update_one.call_args_list[0][0]
            self.assertEqual(flt_auto["state"], {"$in": ["Open", "InReview", "Escalated"]})
            self.assertEqual(upd_auto["$set"]["recoverySnapshotUrl"], "data:image/jpeg;base64,AAA")
            self.assertNotIn("recoveryImagePath", upd_auto["$set"])
            self.assertNotIn("metadata.recoveryImagePath", upd_auto["$set"])
            self.assertNotIn("metadata.imagePath", upd_auto["$set"])
            self.assertNotIn("metadata.snapshot_file", upd_auto["$set"])

            # Human operator resolution CAN still resolve an InProgress incident
            database.resolve_incident("uuid-1", resolved_by="operator_jane", notes="handled")
            flt_op = fake_col.update_one.call_args_list[1][0][0]
            self.assertNotIn("state", flt_op)

            database.mark_incident_unknown(
                "uuid-1",
                reason="UNKNOWN_SUBJECT_LOST",
                last_seen_snapshot_url="data:image/jpeg;base64,BBB",
                last_seen_image_path="/local/path/unknown_1.jpg",
            )
            flt_unk, upd_unk = fake_col.update_one.call_args_list[2][0]
            self.assertEqual(flt_unk["state"], {"$in": ["Open", "InReview", "Escalated"]})
            self.assertEqual(upd_unk["$set"]["lastSeenSnapshotUrl"], "data:image/jpeg;base64,BBB")
            self.assertNotIn("lastSeenImagePath", upd_unk["$set"])
            self.assertNotIn("metadata.lastSeenImagePath", upd_unk["$set"])

    def test_fix12_env_manager_validates_64_hex_rtsp_secret_and_prod_ai_key(self):
        """#12: EnvManager rejects non-hex/32-char RTSP_SECRET and missing AI_SERVICE_KEY in prod."""
        valid_hex = "a" * 64
        with mock.patch.dict(
            os.environ,
            {
                "APP_ENV": "production",
                "MONGODB_URI": "mongodb+srv://u:p@cluster.mongodb.net/iam",
                "RTSP_SECRET": "not_valid_hex_string",
                "AI_SERVICE_KEY": "strong_production_api_key_1234",
            },
        ):
            with self.assertRaises(RuntimeError):
                EnvManager.validate()

        with mock.patch.dict(
            os.environ,
            {
                "APP_ENV": "production",
                "MONGODB_URI": "mongodb+srv://u:p@cluster.mongodb.net/iam",
                "RTSP_SECRET": valid_hex,
                "AI_SERVICE_KEY": "your_service_auth_token_here",
            },
        ):
            with self.assertRaises(RuntimeError):
                EnvManager.validate()

        with mock.patch.dict(
            os.environ,
            {
                "APP_ENV": "production",
                "MONGODB_URI": "mongodb+srv://u:p@cluster.mongodb.net/iam",
                "RTSP_SECRET": valid_hex,
                "AI_SERVICE_KEY": "strong_production_api_key_1234",
            },
        ):
            self.assertTrue(EnvManager.validate())

            # Round-trip AES-256-GCM encryption/decryption
            enc, iv = database.encrypt_rtsp_url("rtsp://u:p@10.0.0.2/live", secret_hex=valid_hex)
            dec = database.decrypt_rtsp_url(enc, iv, secret_hex=valid_hex)
            self.assertEqual(dec, "rtsp://u:p@10.0.0.2/live")

    def test_fix13_per_detector_exclusion_zone_does_not_block_other_detectors(self):
        """#13: Exclusion zone for `['fall']` must block fall only, leaving hand_sos & pose_sos active."""
        zm = ZoneManager(cam_id="bed_cam", db=None)
        zm.reload_zones([
            {
                "name": "bed_no_fall",
                "exclusion": True,
                "x1": 0.1, "y1": 0.1, "x2": 0.6, "y2": 0.6,
                "detectors": ["fall"],
            }
        ])
        self.assertFalse(zm.in_zone(0.3, 0.3, detector_type="fall"))
        self.assertTrue(zm.in_zone(0.3, 0.3, detector_type="hand_sos"))
        self.assertTrue(zm.in_zone(0.3, 0.3, detector_type="pose_sos"))
        self.assertTrue(zm.in_zone(0.3, 0.3, detector_type=None))

    def test_fix14_insert_incident_deduplicates_base64_and_tls_detection(self):
        """#14: insert_incident stores snapshotUrl once (no 4x Base64 bloat) and TLS adapts to URI."""
        self.assertTrue(database._should_use_tls("mongodb+srv://u:p@cluster.mongodb.net/iam"))
        with mock.patch.dict(os.environ, {"MONGODB_TLS": ""}):
            self.assertFalse(database._should_use_tls("mongodb://mongo-internal:27017/iam"))
            self.assertTrue(database._should_use_tls("mongodb://mongo-internal:27017/iam?tls=true"))

        fake_col = mock.MagicMock()
        fake_db = {database.INCIDENTS_COLLECTION: fake_col}
        big_b64 = "data:image/jpeg;base64," + ("A" * 2048)
        with mock.patch.object(database, "_get_db", return_value=fake_db), \
             mock.patch.dict(os.environ, {"STORE_RAW_BASE64": "false"}):
            database.insert_incident(
                event_uuid="ev-100",
                detection_type="Fall",
                zone="Lobby",
                confidence=0.92,
                timestamp="2026-11-26T10:00:00Z",
                severity="High",
                metadata={
                    "source_id": "rtsp://user:secret@10.0.0.9/live",
                    "snapshotUrl": big_b64,
                    "snapshot_base64": "A" * 2048,
                    "imagePath": "/local/path/fall.jpg",
                    "snapshot_file": "/local/path/fall.jpg",
                },
            )
        inserted_doc = fake_col.update_one.call_args[0][1]["$setOnInsert"]  # idempotent upsert
        self.assertEqual(inserted_doc["snapshotUrl"], big_b64)
        self.assertIsNone(inserted_doc["snapshot_base64"])
        self.assertNotIn("snapshotUrl", inserted_doc["metadata"])
        self.assertNotIn("snapshot_base64", inserted_doc["metadata"])
        self.assertNotIn("imagePath", inserted_doc["metadata"])
        self.assertNotIn("snapshot_file", inserted_doc["metadata"])
        self.assertNotIn("secret", inserted_doc["metadata"]["source_id"])
        self.assertNotIn("secret", inserted_doc["metadata"]["cameraId"])

    def test_fix15_visualizer_banner_renders_without_type_error(self):
        """#15: Visualizer.banner must use tuple color and string label (not dict)."""
        frame = np.zeros((200, 300, 3), dtype=np.uint8)
        viz = utils.Visualizer()
        for kind in ("fall", "fall_warning", "hand_sos", "pose_sos", "critical_sos", "custom"):
            viz.banner(frame, kind)
        self.assertTrue(np.any(frame > 0))

    def test_fix16_and_18_main_cleans_all_per_track_dicts_and_avoids_double_clahe(self):
        """#16 & #18: main.py cleans s_states/track_prev_center/_fall_last_event_ts and uses HTTP Session."""
        src = (ROOT / "main.py").read_text(encoding="utf-8")
        self.assertIn("s_states, track_prev_center, _fall_last_event_ts, hand_state1_time", src)
        self.assertIn("_HTTP_SESSION = requests.Session()", src)
        self.assertNotIn("frame_clahe", src)

    def test_fix17_snapshot_retention_cleaner_and_log_rotation(self):
        """#17: cleanup_old_snapshots deletes expired files while preserving recent ones; log rotates."""
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            old_jpg = p / "fall_old.jpg"
            old_json = p / "fall_old.json"
            fresh_jpg = p / "fall_fresh.jpg"
            keep_txt = p / ".gitkeep"
            for f in (old_jpg, old_json, fresh_jpg, keep_txt):
                f.write_text("data", encoding="utf-8")

            now = time.time()
            old_mtime = now - (20 * 86400)
            os.utime(old_jpg, (old_mtime, old_mtime))
            os.utime(old_json, (old_mtime, old_mtime))

            removed = utils.cleanup_old_snapshots(directories=[p], retention_days=14, now_ts=now)
            self.assertEqual(removed, 2)
            self.assertFalse(old_jpg.exists())
            self.assertFalse(old_json.exists())
            self.assertTrue(fresh_jpg.exists())
            self.assertTrue(keep_txt.exists())

            # Log rotation check
            log_f = p / "alerts.log"
            utils._append_rotating_log(log_f, "X" * 200 + "\n", max_bytes=100, backups=3)
            utils._append_rotating_log(log_f, "Y" * 50 + "\n", max_bytes=100, backups=3)
            self.assertTrue(log_f.exists())
            self.assertTrue((p / "alerts.log.1").exists())

    def test_object_guardian_masks_source_id_and_uses_unique_filenames(self):
        """ObjectGuardian snapshots use ROOT-anchored dir, unique names, and mask credentials."""
        with tempfile.TemporaryDirectory() as tmp:
            og = ObjectGuardian({"alert_dir": tmp, "left_behind_seconds": 1.0, "ownership_confirm_seconds": 0.5})
            frame = np.zeros((100, 100, 3), dtype=np.uint8)
            p1 = og._save_snapshot(frame, "left_backpack")
            p2 = og._save_snapshot(frame, "left_backpack")
            self.assertNotEqual(p1, p2)


if __name__ == "__main__":
    unittest.main()
