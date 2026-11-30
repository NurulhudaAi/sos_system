"""
Regression tests for the medium-risk review findings:

  * HandsOverHeadDetector no longer starts its cooldown when it merely reports
    `triggered`; the caller starts it with mark_triggered() once an alert is
    really sent. Before, a trigger the caller dropped silenced the gesture.
  * HelpRequestDispatcher: bounded queue, HMAC-signed body, and no retries on
    permanent 4xx errors.

No models, database, or network are needed.
Run:  python3 -m unittest discover -s tests -p "test_medium_risk_fixes.py" -v
"""
import hashlib
import hmac
import json
import threading
import unittest
from unittest import mock

import numpy as np
import yaml

from detectors.hands_over_head_detector import HandsOverHeadDetector
from help_request_dispatcher import HelpRequestDispatcher


def _overhead_v_kps():
    pts = {
        0: (960, 300, 0.95),
        5: (900, 380, 0.92), 6: (1020, 380, 0.92),
        7: (860, 280, 0.92), 8: (1060, 280, 0.92),
        9: (840, 170, 0.92), 10: (1080, 170, 0.92),
        11: (910, 600, 0.9), 12: (1010, 600, 0.9),
    }
    kps = np.zeros((17, 3), dtype=np.float32)
    for i, (x, y, c) in pts.items():
        kps[i] = [x, y, c]
    return kps


class PoseCooldownTests(unittest.TestCase):
    def setUp(self):
        with open("config/thresholds.yaml", "r", encoding="utf-8") as f:
            self.cfg = yaml.safe_load(f).get("hands_over_head", {})

    def _first_trigger(self, det, start=0.0, steps=60):
        kps = _overhead_v_kps()
        for i in range(steps):
            t = start + i * 0.2
            res = det.process(1, kps, 1080, 1920, timestamp=t)
            if res["triggered"]:
                return t
        return None

    def test_unsent_trigger_does_not_start_cooldown(self):
        det = HandsOverHeadDetector(self.cfg)
        t1 = self._first_trigger(det)
        self.assertIsNotNone(t1, "setup: held overhead gesture must trigger")
        # The caller dropped that trigger (e.g. spatial dedup) and never called
        # mark_triggered, so the very next frame may still trigger.
        res = det.process(1, _overhead_v_kps(), 1080, 1920, timestamp=t1 + 0.2)
        self.assertTrue(res["triggered"])

    def test_mark_triggered_starts_cooldown(self):
        det = HandsOverHeadDetector(self.cfg)
        t1 = self._first_trigger(det)
        det.mark_triggered(1, t1)
        res = det.process(1, _overhead_v_kps(), 1080, 1920, timestamp=t1 + 0.2)
        self.assertFalse(res["triggered"])
        self.assertTrue(res["is_confirmed"])


class _Resp:
    def __init__(self, code):
        self.status_code = code
        self.text = ""
        self.elapsed = mock.Mock(total_seconds=lambda: 0.01)


class WebhookTests(unittest.TestCase):
    def _dispatch(self, d, uuid="u1"):
        return d.dispatch_help_request(uuid, "fall", 3, "CRITICAL", "lobby", "cam1", 1, "")

    def test_body_is_signed_when_secret_set(self):
        d = HelpRequestDispatcher(webhook_url="http://hook", async_send=False, secret="s3cret")
        with mock.patch("help_request_dispatcher.requests.post", return_value=_Resp(200)) as post:
            self.assertTrue(self._dispatch(d))
        kw = post.call_args.kwargs
        body, headers = kw["data"], kw["headers"]
        expected = "sha256=" + hmac.new(b"s3cret", headers["X-SOS-Timestamp"].encode() + b"." + body,
                                        hashlib.sha256).hexdigest()
        self.assertEqual(headers["X-SOS-Signature"], expected)
        self.assertEqual(json.loads(body)["event_uuid"], "u1")

    def test_no_signature_without_secret(self):
        d = HelpRequestDispatcher(webhook_url="http://hook", async_send=False, secret="")
        with mock.patch("help_request_dispatcher.requests.post", return_value=_Resp(200)) as post:
            self._dispatch(d)
        self.assertNotIn("X-SOS-Signature", post.call_args.kwargs["headers"])

    def test_permanent_4xx_is_not_retried(self):
        d = HelpRequestDispatcher(webhook_url="http://hook", async_send=False, max_retries=3, secret="")
        with mock.patch("help_request_dispatcher.requests.post", return_value=_Resp(404)) as post, \
             mock.patch("help_request_dispatcher.time.sleep"):
            self.assertFalse(self._dispatch(d))
        self.assertEqual(post.call_count, 1)

    def test_429_is_retried(self):
        d = HelpRequestDispatcher(webhook_url="http://hook", async_send=False, max_retries=3, secret="")
        with mock.patch("help_request_dispatcher.requests.post", return_value=_Resp(429)) as post, \
             mock.patch("help_request_dispatcher.time.sleep"):
            self.assertFalse(self._dispatch(d))
        self.assertEqual(post.call_count, 3)

    def test_queue_is_bounded(self):
        release = threading.Event()

        def slow_post(*a, **k):
            release.wait(5)
            return _Resp(200)

        db = mock.Mock()
        d = HelpRequestDispatcher(webhook_url="http://hook", db=db, max_workers=1, max_pending=2, secret="")
        with mock.patch("help_request_dispatcher.requests.post", side_effect=slow_post):
            f1 = self._dispatch(d, "a")
            f2 = self._dispatch(d, "b")
            self.assertFalse(self._dispatch(d, "c"), "third request exceeds max_pending and is dropped")
            self.assertEqual(db.insert_help_request.call_args.kwargs["status"], "DROPPED")
            release.set()
            self.assertTrue(f1.result(timeout=5))
            self.assertTrue(f2.result(timeout=5))
        self.assertEqual(d.pending(), 0)
        d.shutdown()


if __name__ == "__main__":
    unittest.main()
