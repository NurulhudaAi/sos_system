"""
Regression tests for the minor review findings:

  * MongoDB TLS certificates are always verified (opt-out only in dev).
  * Incident retention: TTL only on finished incidents; inserts are idempotent.
  * Help requests survive a worker restart (on-disk journal).
  * Config values that used to be ignored now take effect.
  * Secrets are never partially printed; RTSP uses FFmpeg's current timeout option.

No models, database, or network are needed.
Run:  python3 -m unittest discover -s tests -p "test_minor_fixes.py" -v
"""
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import database
from config.env_manager import EnvManager
from detectors.hands_over_head_detector import HandsOverHeadDetector
from help_request_dispatcher import HelpRequestDispatcher
from tracker import HungarianTracker


class MongoTlsTests(unittest.TestCase):
    def _client_kwargs(self, env):
        captured = {}

        def fake_client(uri, **kw):
            captured.update(kw)
            return mock.Mock()

        with mock.patch.dict(os.environ, {"MONGODB_URI": "mongodb+srv://u:p@cluster.example/x", **env}), \
             mock.patch.object(database, "MongoClient", side_effect=fake_client):
            database._local.client = None
            database._get_client()
        database._local.client = None
        return captured

    def test_dev_verifies_certificates_by_default(self):
        kw = self._client_kwargs({"APP_ENV": "development", "MONGODB_TLS_INSECURE": ""})
        self.assertTrue(kw["tls"])
        self.assertNotIn("tlsAllowInvalidCertificates", kw)
        self.assertIn("tlsCAFile", kw)

    def test_insecure_only_with_explicit_opt_in_outside_production(self):
        kw = self._client_kwargs({"APP_ENV": "development", "MONGODB_TLS_INSECURE": "1"})
        self.assertTrue(kw.get("tlsAllowInvalidCertificates"))
        kw = self._client_kwargs({"APP_ENV": "production", "MONGODB_TLS_INSECURE": "1"})
        self.assertNotIn("tlsAllowInvalidCertificates", kw)


class RetentionAndIdempotencyTests(unittest.TestCase):
    def test_ttl_only_on_finished_incidents(self):
        db = mock.MagicMock()
        col = db.__getitem__.return_value
        database._create_indexes(db)
        ttl_fields = [
            c.args[0][0][0] for c in col.create_index.call_args_list
            if "expireAfterSeconds" in c.kwargs
        ]
        self.assertEqual(sorted(ttl_fields), ["closedAt", "resolvedAt"])
        self.assertNotIn("createdAt", ttl_fields, "a createdAt TTL deletes open incidents too")

    def test_insert_is_idempotent_upsert(self):
        fake_db = mock.MagicMock()
        col = fake_db.__getitem__.return_value
        with mock.patch.object(database, "_get_db", return_value=fake_db):
            for _ in range(2):  # outbox retry after a lost acknowledgement
                database.insert_incident(
                    event_uuid="ev-1", detection_type="Fall", zone="Lobby", confidence=0.9,
                    timestamp="2026-11-30T10:00:00Z", severity="High", metadata={},
                )
        col.insert_one.assert_not_called()
        for call in col.update_one.call_args_list:
            self.assertEqual(call.args[0], {"event_uuid": "ev-1"})
            self.assertIn("$setOnInsert", call.args[1])
            self.assertTrue(call.kwargs.get("upsert"))


class _Resp:
    def __init__(self, code):
        self.status_code = code
        self.text = ""
        self.elapsed = mock.Mock(total_seconds=lambda: 0.01)


class WebhookJournalTests(unittest.TestCase):
    def test_undelivered_request_is_replayed_after_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            journal = str(Path(tmp) / "help.db")
            block = threading.Event()

            def stuck_post(*a, **k):
                block.wait(5)
                return _Resp(200)

            # Run 1: the request is queued but the worker "dies" before sending it.
            with mock.patch("help_request_dispatcher.requests.post", side_effect=stuck_post):
                d1 = HelpRequestDispatcher(webhook_url="http://hook", journal_path=journal, secret="")
                d1.dispatch_help_request("lost-1", "fall", 3, "CRITICAL", "lobby", "cam1", 1, "")
                time.sleep(0.1)
                with d1._journal_lock:
                    rows = d1._journal.execute("SELECT COUNT(*) FROM pending").fetchone()[0]
                self.assertEqual(rows, 1, "queued request must be on disk")
                d1._journal.close()  # simulate the process being killed
                d1._journal = None
                block.set()
                d1._executor.shutdown(wait=True)

            # Run 2: a new dispatcher replays it.
            sent = []

            def ok_post(*a, **k):
                sent.append(k["data"])
                return _Resp(200)

            with mock.patch("help_request_dispatcher.requests.post", side_effect=ok_post):
                d2 = HelpRequestDispatcher(webhook_url="http://hook", journal_path=journal, secret="")
                d2._executor.shutdown(wait=True)
            self.assertEqual(len(sent), 1)
            self.assertIn(b'"lost-1"', sent[0])
            self.assertIn(b'"replayed":true', sent[0])

    def test_stale_requests_are_not_replayed(self):
        with tempfile.TemporaryDirectory() as tmp:
            journal = str(Path(tmp) / "help.db")
            import sqlite3
            conn = sqlite3.connect(journal)
            conn.execute("CREATE TABLE pending (id INTEGER PRIMARY KEY AUTOINCREMENT, payload TEXT NOT NULL, created_at REAL NOT NULL)")
            conn.execute("INSERT INTO pending (payload, created_at) VALUES (?, ?)", ('{"event_uuid": "old"}', time.time() - 7200))
            conn.commit(); conn.close()
            with mock.patch("help_request_dispatcher.requests.post", return_value=_Resp(200)) as post:
                d = HelpRequestDispatcher(webhook_url="http://hook", journal_path=journal, secret="", replay_max_age_s=3600)
                d.shutdown()
            post.assert_not_called()


class ConfigWiringTests(unittest.TestCase):
    def test_tracker_uses_configured_thresholds(self):
        t = HungarianTracker(frame_w=1000, frame_h=1000, iou_thresh=0.4, max_dist_norm=0.05)
        self.assertEqual(t.iou_thresh, 0.4)
        self.assertEqual(t.max_dist_norm, 0.05)
        # Upright box -> horizontal box (a fall): IoU 0.17 is below the IoU gate, so only
        # the distance fallback can match. The centre moves ~0.057 of the diagonal, so it
        # matches with max_dist_norm 0.12 but not with 0.05.
        for limit, expect_same in ((0.12, True), (0.05, False)):
            t = HungarianTracker(frame_w=1000, frame_h=1000, max_dist_norm=limit)
            a = t.update([{"bbox": [100, 100, 200, 400]}])[0]["track_id"]
            b = t.update([{"bbox": [60, 300, 260, 360]}])[0]["track_id"]
            self.assertEqual(a == b, expect_same, f"max_dist_norm={limit}")

    def test_triangle_ratios_come_from_config(self):
        d = HandsOverHeadDetector({"triangle_wrist_max_sep_ratio": 0.3, "triangle_elbow_min_ratio": 0.9})
        self.assertEqual(d.triangle_wrist_max_sep, 0.3)
        self.assertEqual(d.triangle_elbow_min, 0.9)


class SecretsAndStreamTests(unittest.TestCase):
    def test_secrets_are_never_partially_printed(self):
        secret = "b313" + "x" * 56 + "a5"
        masked = EnvManager._mask_sensitive(secret)
        self.assertNotIn("b313", masked)
        self.assertNotIn("a5", masked)

    def test_rtsp_uses_current_ffmpeg_timeout_option(self):
        src = Path("stream_reader.py").read_text() + Path("model_server.py").read_text()
        self.assertNotIn("stimeout;", src, "stimeout was removed in FFmpeg 5 and is ignored")
        self.assertIn("timeout;5000000", src)


if __name__ == "__main__":
    unittest.main()
