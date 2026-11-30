"""
Regression tests for the production blockers fixed together with the
prolonged-floor-lying fallback (see test_fall_unexplained_lying.py):

  * SpatialAlertDeduplicator: one person's alert must not silence a different
    person who is visible in the same frame.
  * DbOutbox: database writes are queued locally, survive outages and restarts,
    and are delivered in order.
  * Camera cache: --from-db can start from the last good camera list, stored
    with encrypted stream URLs.
  * worker_key: the worker and the supervisor agree on the heartbeat file name.

No MongoDB, models or network are needed.
Run:  python3 -m unittest discover -s tests -p "test_production_blockers.py" -v
"""
import json
import os
import secrets
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from pymongo.errors import ServerSelectionTimeoutError

from db_outbox import DbOutbox, outbox_path_for
from supervisor import source_cam_id, worker_key
from tracker import SpatialAlertDeduplicator


class SpatialDedupTests(unittest.TestCase):
    def setUp(self):
        self.d = SpatialAlertDeduplicator(radius_norm=0.12)

    def test_second_person_nearby_is_not_suppressed(self):
        self.assertFalse(self.d.should_suppress("fall", 0.50, 0.60, 0.0, 60, track_id=1, visible_tids={1, 2}))
        # Person 2 collapses 0.08 away while person 1 is still visible.
        self.assertFalse(self.d.should_suppress("fall", 0.58, 0.60, 5.0, 60, track_id=2, visible_tids={1, 2}))

    def test_duplicate_box_of_same_person_is_suppressed(self):
        self.assertFalse(self.d.should_suppress("fall", 0.50, 0.60, 0.0, 60, track_id=1, visible_tids={1, 2}))
        # Two overlapping boxes for one fallen person: near-identical centres.
        self.assertTrue(self.d.should_suppress("fall", 0.51, 0.605, 1.0, 60, track_id=2, visible_tids={1, 2}))

    def test_reacquired_track_is_suppressed(self):
        self.assertFalse(self.d.should_suppress("fall", 0.50, 0.60, 0.0, 60, track_id=1, visible_tids={1}))
        # Track 1 is gone and the same spot is re-detected as track 9.
        self.assertTrue(self.d.should_suppress("fall", 0.55, 0.60, 3.0, 60, track_id=9, visible_tids={9}))

    def test_same_track_is_suppressed(self):
        self.assertFalse(self.d.should_suppress("fall", 0.50, 0.60, 0.0, 60, track_id=1, visible_tids={1}))
        self.assertTrue(self.d.should_suppress("fall", 0.58, 0.60, 2.0, 60, track_id=1, visible_tids={1}))

    def test_legacy_call_without_track_ids_still_suppresses(self):
        self.assertFalse(self.d.should_suppress("fall", 0.50, 0.60, 0.0, 60))
        self.assertTrue(self.d.should_suppress("fall", 0.58, 0.60, 2.0, 60))

    def test_window_expiry(self):
        self.assertFalse(self.d.should_suppress("fall", 0.50, 0.60, 0.0, 60, track_id=1, visible_tids={1}))
        self.assertFalse(self.d.should_suppress("fall", 0.50, 0.60, 61.0, 60, track_id=1, visible_tids={1}))


class FakeDb:
    """Stands in for the database module."""

    def __init__(self):
        self.up = True
        self.calls = []

    def _call(self, name, kwargs):
        if not self.up:
            raise ServerSelectionTimeoutError("down")
        self.calls.append((name, kwargs))
        return True

    def insert_incident(self, **kw):
        return self._call("insert_incident", kw)

    def resolve_incident(self, **kw):
        return self._call("resolve_incident", kw)

    def mark_incident_unknown(self, **kw):
        return self._call("mark_incident_unknown", kw)

    def insert_object_event(self, **kw):
        return self._call("insert_object_event", kw)

    def update_incident_notes(self, **kw):
        return self._call("update_incident_notes", kw)

    def ping(self):
        return self.up


class DbOutboxTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "outbox.db"
        self.db = FakeDb()

    def tearDown(self):
        self.tmp.cleanup()

    def _drain(self, ob):
        while ob.process_once():
            pass

    def test_submit_returns_without_touching_database(self):
        self.db.up = False
        ob = DbOutbox(self.path, self.db)
        self.assertTrue(ob.submit("insert_incident", event_uuid="a", metadata={"x": 1}))
        self.assertEqual(ob.pending(), 1)
        self.assertEqual(self.db.calls, [])

    def test_outage_keeps_rows_and_delivers_in_order_after_recovery(self):
        ob = DbOutbox(self.path, self.db)
        self.db.up = False
        ob.submit("insert_incident", event_uuid="a")
        ob.submit("resolve_incident", event_uuid="a", resolved_by="auto_recovery")
        self.assertFalse(ob.process_once())
        self.assertFalse(ob.db_available())
        self.assertEqual(ob.pending(), 2)

        self.db.up = True
        self._drain(ob)
        self.assertEqual(ob.pending(), 0)
        self.assertEqual([c[0] for c in self.db.calls], ["insert_incident", "resolve_incident"])
        self.assertTrue(self.db.calls[1][1]["raise_on_error"], "updates must raise so outages are retried")
        self.assertTrue(ob.db_available())

    def test_rows_survive_restart(self):
        ob = DbOutbox(self.path, self.db)
        self.db.up = False
        ob.submit("insert_incident", event_uuid="kept")
        ob._conn.close()

        self.db.up = True
        ob2 = DbOutbox(self.path, self.db)
        self._drain(ob2)
        self.assertEqual(self.db.calls[0][1]["event_uuid"], "kept")

    def test_poison_row_is_dropped_after_retries(self):
        class BadDb(FakeDb):
            def insert_incident(self, **kw):
                raise ValueError("bad document")

        ob = DbOutbox(self.path, BadDb())
        ob.submit("insert_incident", event_uuid="bad")
        ob.submit("update_incident_notes", event_uuid="ok", notes="n")
        self._drain(ob)
        self.assertEqual(ob.pending(), 0)

    def test_queue_is_bounded(self):
        ob = DbOutbox(self.path, self.db, max_rows=3)
        for i in range(5):
            ob.submit("insert_incident", event_uuid=str(i))
        self.assertEqual(ob.pending(), 3)
        self._drain(ob)
        self.assertEqual([c[1]["event_uuid"] for c in self.db.calls], ["2", "3", "4"])

    def test_numpy_values_serialise(self):
        import numpy as np
        ob = DbOutbox(self.path, self.db)
        self.assertTrue(ob.submit("insert_incident", event_uuid="n", confidence=np.float32(0.9),
                                  metadata={"bbox": np.array([1, 2, 3, 4])}))
        self._drain(ob)
        self.assertEqual(self.db.calls[0][1]["metadata"]["bbox"], [1, 2, 3, 4])

    def test_rejects_unknown_ops(self):
        ob = DbOutbox(self.path, self.db)
        with self.assertRaises(ValueError):
            ob.submit("drop_database")

    def test_background_thread_delivers(self):
        ob = DbOutbox(self.path, self.db, idle_ping_s=0.05).start()
        try:
            ob.submit("insert_incident", event_uuid="bg")
            for _ in range(100):
                if self.db.calls:
                    break
                import time
                time.sleep(0.02)
            self.assertEqual(self.db.calls[0][1]["event_uuid"], "bg")
        finally:
            ob.stop(flush_timeout_s=0.5)

    def test_outbox_path_is_per_worker(self):
        a = outbox_path_for("cam A/1", base="logs/sos_events.db")
        b = outbox_path_for("cam_2", base="logs/sos_events.db")
        self.assertNotEqual(a, b)
        self.assertEqual(a.name, "sos_events.cam_A_1.db")


class CameraCacheTests(unittest.TestCase):
    def test_round_trip_keeps_urls_encrypted_on_disk(self):
        import database
        secret = secrets.token_hex(32)
        url = "rtsp://user:pass@10.0.0.5:554/stream1"
        cams = [{"id": "C1", "code": "C1", "location": "Lift", "path": url, "rtsp_url": url,
                 "zones": [], "signal_config": {"fall": True}, "enabled": True}]
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {"RTSP_SECRET": secret}):
            path = Path(tmp) / "camera_cache.json"
            self.assertTrue(database.save_camera_cache(cams, path))
            raw = path.read_text()
            self.assertNotIn("pass@", raw, "credentials must never be stored in plain text")
            self.assertNotIn("10.0.0.5", raw)
            loaded = database.load_camera_cache(path)
            self.assertEqual(loaded[0]["path"], url)
            self.assertEqual(loaded[0]["code"], "C1")
            self.assertEqual(database.load_camera_cache(path, cam_id="other"), [])
            self.assertEqual(json.loads(raw)["cameras"][0]["location"], "Lift")

    def test_no_secret_writes_nothing(self):
        import database
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {"RTSP_SECRET": ""}):
            path = Path(tmp) / "camera_cache.json"
            self.assertFalse(database.save_camera_cache([{"code": "C1", "path": "rtsp://u:p@h/s"}], path))
            self.assertFalse(path.exists())


class WorkerKeyTests(unittest.TestCase):
    def test_dir_source_uses_location_like_the_worker(self):
        s = {"id": "cam_1", "cam_id": "", "location": "E1-Hall 1"}
        self.assertEqual(source_cam_id(s), "")
        self.assertEqual(worker_key(s), "E1-Hall 1")

    def test_db_source_uses_code(self):
        s = {"id": "C1", "cam_id": "C1", "location": "Lift"}
        self.assertEqual(worker_key(s), "C1")

    def test_yaml_source_without_cam_id_falls_back_to_code_then_id(self):
        self.assertEqual(worker_key({"id": "cam_x", "location": "Hall"}), "cam_x")
        self.assertEqual(worker_key({"location": "Hall"}), "Hall")
        self.assertEqual(worker_key({}), "default")


if __name__ == "__main__":
    unittest.main()
