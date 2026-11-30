"""
Unit tests for the production-hardening changes (no models / DB / network needed).

Run:  python3 -m unittest discover -s tests -v
"""
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import security  # noqa: E402
from supervisor import WorkerSupervisor, is_restartable  # noqa: E402
from help_request_dispatcher import HelpRequestDispatcher  # noqa: E402


# ─── security.py ────────────────────────────────────────────────────────────
class SecurityTests(unittest.TestCase):
    def test_api_key_disabled_when_not_configured(self):
        self.assertTrue(security.check_api_key(None, expected=""))

    def test_api_key_required_when_configured(self):
        self.assertFalse(security.check_api_key(None, expected="s3cret"))
        self.assertFalse(security.check_api_key("wrong", expected="s3cret"))
        self.assertTrue(security.check_api_key("s3cret", expected="s3cret"))

    def test_placeholder_key_treated_as_unset(self):
        with mock.patch.dict(os.environ, {"AI_SERVICE_KEY": "your_service_auth_token_here"}):
            self.assertEqual(security.expected_api_key(), "")
            self.assertEqual(security.auth_headers(), {})
        with mock.patch.dict(os.environ, {"AI_SERVICE_KEY": "abc"}):
            self.assertEqual(security.auth_headers(), {"X-API-Key": "abc"})

    def test_frame_source_rules(self):
        self.assertTrue(security.is_allowed_frame_source("rtsp://u:p@1.2.3.4/s", production=True))
        self.assertTrue(security.is_allowed_frame_source("https://cam/x.mjpg", production=True))
        self.assertFalse(security.is_allowed_frame_source("/etc/passwd", production=True))
        self.assertFalse(security.is_allowed_frame_source("file:///etc/passwd", production=True))
        self.assertFalse(security.is_allowed_frame_source("gopher://x", production=False))
        self.assertTrue(security.is_allowed_frame_source("videos/a.mp4", production=False))
        self.assertFalse(security.is_allowed_frame_source("", production=False))

    def test_safe_child_path(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "a.jpg").write_text("x")
            self.assertIsNotNone(security.safe_child_path(root, "a.jpg"))
            self.assertIsNone(security.safe_child_path(root, ".."))
            self.assertIsNone(security.safe_child_path(root, "../etc/passwd"))
            self.assertIsNone(security.safe_child_path(root, ""))

    def test_mask_url(self):
        self.assertEqual(security.mask_url("rtsp://admin:pw@10.0.0.5:554/live"),
                         "rtsp://***@10.0.0.5:554/live")
        self.assertEqual(security.mask_url("rtsp://10.0.0.5/live"), "rtsp://10.0.0.5/live")


# ─── supervisor.py ──────────────────────────────────────────────────────────
class FakeProc:
    instances = []

    def __init__(self, source):
        self.source = source
        self.alive = False
        self.exitcode = None
        FakeProc.instances.append(self)

    def start(self):
        self.alive = True

    def is_alive(self):
        return self.alive

    def die(self, code=1):
        self.alive = False
        self.exitcode = code

    def terminate(self):
        self.die(-15)

    def kill(self):
        self.die(-9)

    def join(self, timeout=None):
        pass


class SupervisorTests(unittest.TestCase):
    def setUp(self):
        FakeProc.instances = []
        self.t = [1000.0]

    def clock(self):
        return self.t[0]

    def test_restartable_rules(self):
        with tempfile.NamedTemporaryFile(suffix=".mp4") as f:
            self.assertFalse(is_restartable({"path": f.name}))
            self.assertTrue(is_restartable({"path": f.name, "loop": True}))
        self.assertTrue(is_restartable({"path": "rtsp://cam/1"}))

    def test_dead_live_worker_is_restarted_with_backoff(self):
        exits = []
        sup = WorkerSupervisor([{"id": "cam1", "path": "rtsp://cam/1"}], FakeProc,
                               min_backoff=5, max_backoff=60, clock=self.clock,
                               on_worker_exit=lambda s, c, r: exits.append((s["id"], c, r)))
        sup.start_all()
        self.assertEqual(len(FakeProc.instances), 1)
        FakeProc.instances[0].die(1)

        self.assertTrue(sup.poll_once())           # detects exit, schedules restart
        self.assertEqual(exits, [("cam1", 1, True)])
        self.assertEqual(len(FakeProc.instances), 1)
        self.t[0] += 5
        sup.poll_once()                             # backoff elapsed → restart
        self.assertEqual(len(FakeProc.instances), 2)
        self.assertTrue(FakeProc.instances[1].is_alive())

        FakeProc.instances[1].die(1)                # quick second crash → backoff doubles
        sup.poll_once()
        self.t[0] += 5
        sup.poll_once()
        self.assertEqual(len(FakeProc.instances), 2)
        self.t[0] += 5
        sup.poll_once()
        self.assertEqual(len(FakeProc.instances), 3)

    def test_finite_file_is_not_restarted(self):
        with tempfile.NamedTemporaryFile(suffix=".mp4") as f:
            sup = WorkerSupervisor([{"id": "v", "path": f.name}], FakeProc, clock=self.clock)
            sup.start_all()
            FakeProc.instances[0].die(0)
            self.assertFalse(sup.poll_once())
            self.assertEqual(len(FakeProc.instances), 1)

    def test_heartbeat_file_written(self):
        with tempfile.TemporaryDirectory() as d:
            hb = Path(d) / "hb" / "_supervisor.json"
            sup = WorkerSupervisor([{"id": "cam1", "path": "rtsp://x"}], FakeProc,
                                   heartbeat_path=hb, clock=self.clock)
            sup.start_all()
            sup.poll_once()
            self.assertTrue(hb.exists())
            self.assertIn("cam1", hb.read_text())

    def test_hung_worker_is_killed_and_restarted(self):
        with tempfile.TemporaryDirectory() as d:
            hbfile = Path(d) / "cam1.json"
            sup = WorkerSupervisor([{"id": "cam1", "path": "rtsp://x"}], FakeProc,
                                   clock=self.clock, min_backoff=5, hang_after=180,
                                   worker_heartbeat_fn=lambda s: hbfile)
            sup.start_all()
            self.t[0] += 100
            sup.poll_once()
            self.assertTrue(FakeProc.instances[0].is_alive())   # still within grace
            self.t[0] += 100                                     # 200s, no heartbeat ever
            sup.poll_once()
            self.assertFalse(FakeProc.instances[0].is_alive())   # killed
            self.t[0] += 5
            sup.poll_once()
            self.assertEqual(len(FakeProc.instances), 2)

    def test_stop_does_not_restart(self):
        sup = WorkerSupervisor([{"id": "cam1", "path": "rtsp://x"}], FakeProc, clock=self.clock)
        sup.start_all()
        sup.stop()
        sup.poll_once()
        self.t[0] += 1000
        sup.poll_once()
        self.assertEqual(len(FakeProc.instances), 1)


# ─── help_request_dispatcher.py ─────────────────────────────────────────────
class _Resp:
    def __init__(self, code):
        self.status_code = code
        self.text = ""

        class _E:
            @staticmethod
            def total_seconds():
                return 0.01
        self.elapsed = _E()


class DispatcherTests(unittest.TestCase):
    def test_dispatch_is_non_blocking(self):
        release = threading.Event()

        def slow_post(*a, **k):
            release.wait(5)
            return _Resp(200)

        db = mock.Mock()
        db.path_to_snapshot_url = lambda p: "http://host/snapshot/" + Path(p).name
        d = HelpRequestDispatcher(webhook_url="http://hook", db=db)
        with mock.patch("help_request_dispatcher.requests.post", side_effect=slow_post) as post:
            t0 = time.time()
            fut = d.dispatch_help_request("u1", "fall", 3, "CRITICAL", "lobby", "cam1", 1,
                                          "/app/logs/snapshots/fall_1.jpg")
            self.assertLess(time.time() - t0, 0.5)   # returned immediately
            release.set()
            self.assertTrue(fut.result(timeout=5))
            payload = json.loads(post.call_args.kwargs["data"])
            self.assertEqual(payload["image_url"], "http://host/snapshot/fall_1.jpg")
        db.insert_help_request.assert_called_once()
        self.assertEqual(db.insert_help_request.call_args.kwargs["status"], "SENT")
        d.shutdown()

    def test_failure_is_logged_to_db(self):
        db = mock.Mock()
        d = HelpRequestDispatcher(webhook_url="http://hook", db=db, max_retries=2)
        with mock.patch("help_request_dispatcher.requests.post", return_value=_Resp(500)), \
             mock.patch("help_request_dispatcher.time.sleep"):
            fut = d.dispatch_help_request("u2", "hand_sos", 1, "MED", "x", "cam", 2, "data:image/jpeg;base64,AA")
            self.assertFalse(fut.result(timeout=5))
        self.assertEqual(db.insert_help_request.call_args.kwargs["status"], "FAILED")
        d.shutdown()

    def test_disabled_without_url(self):
        with mock.patch.dict(os.environ, {"HELP_WEBHOOK_URL": ""}):
            d = HelpRequestDispatcher(webhook_url="")
            self.assertFalse(d.should_send_help_request("fall", 3))
            self.assertFalse(d.dispatch_help_request("u", "fall", 3, "C", "l", "s", 1, ""))


# ─── pipeline.ZoneManager.refresh_from_db ───────────────────────────────────
class _FakeCol:
    def __init__(self, doc):
        self.doc = doc

    def find_one(self, *a, **k):
        return self.doc


class _FakeDB:
    def __init__(self):
        self.doc = {"code": "cam1", "zones": []}

    def _get_db(self):
        return {"cctv_cameras": _FakeCol(self.doc)}


class ZoneRefreshTests(unittest.TestCase):
    def test_refresh_applies_db_changes(self):
        try:
            from pipeline import ZoneManager
        except Exception as e:  # pragma: no cover - heavy deps missing
            self.skipTest(f"pipeline import failed: {e}")
        db = _FakeDB()
        zm = ZoneManager(cam_id="cam1", db=db)
        self.assertEqual(zm.zones, [])
        self.assertFalse(zm.refresh_from_db())  # unchanged
        db.doc["zones"] = [{"name": "z", "type": "polygon",
                            "points": [[0, 0], [1, 0], [1, 1]], "detectors": ["fall"]}]
        self.assertTrue(zm.refresh_from_db())
        self.assertEqual(len(zm.zones), 1)
        db.doc = None                            # DB/camera unavailable → keep zones
        zm.db = mock.Mock(_get_db=lambda: {"cctv_cameras": _FakeCol(None)})
        self.assertFalse(zm.refresh_from_db())
        self.assertEqual(len(zm.zones), 1)


if __name__ == "__main__":
    unittest.main()
