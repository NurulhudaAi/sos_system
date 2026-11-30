#!/usr/bin/env python3
"""
db_outbox.py — durable, non-blocking delivery of database writes.

Camera workers used to call MongoDB synchronously from the frame loop. During
an Atlas outage every call blocked for the full server-selection timeout and a
failed incident insert was only logged, so the record was lost for good.

`DbOutbox` fixes both:
  * `submit()` appends the write to a local SQLite file (``SOS_DB_PATH``) and
    returns immediately, so the frame loop never waits on the network.
  * A background thread replays the queue into MongoDB in FIFO order. FIFO
    keeps an incident insert ahead of later updates to the same incident
    (resolve / mark unknown / notes).
  * Connection errors keep the row and retry with exponential backoff; rows
    survive a worker crash or restart and are delivered on the next start.
  * `db_available()` lets the frame loop skip optional reads (zone refresh,
    signal config, heartbeat) while the database is known to be down.

One SQLite file is used per camera worker so two processes never replay the
same row.
"""
from __future__ import annotations

import json
import logging
import os
import re
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional

logger = logging.getLogger("db_outbox")

ROOT = Path(__file__).resolve().parent

# Writes the outbox is allowed to replay (function names in database.py).
ALLOWED_OPS = frozenset({
    "insert_incident",
    "insert_object_event",
    "resolve_incident",
    "mark_incident_unknown",
    "update_incident_notes",
})
# Update functions swallow errors and return False unless asked to raise.
_RAISE_FLAG_OPS = frozenset({"resolve_incident", "mark_incident_unknown", "update_incident_notes"})

# Non-connection errors (bad payload etc.) are dropped after this many tries so
# one poison row cannot block the queue forever.
MAX_NON_TRANSIENT_ATTEMPTS = 5


def _is_transient(exc: BaseException) -> bool:
    """True for errors caused by the database being unreachable."""
    try:
        from pymongo.errors import AutoReconnect, ConnectionFailure, NetworkTimeout, ServerSelectionTimeoutError
        if isinstance(exc, (AutoReconnect, ConnectionFailure, NetworkTimeout, ServerSelectionTimeoutError)):
            return True
    except Exception:
        pass
    return isinstance(exc, (ConnectionError, TimeoutError, OSError))


def _json_default(value: Any) -> Any:
    """Make numpy scalars/arrays and other odd values JSON-serialisable."""
    for attr in ("tolist", "item"):
        fn = getattr(value, attr, None)
        if callable(fn):
            try:
                return fn()
            except Exception:
                pass
    if isinstance(value, (set, tuple)):
        return list(value)
    if isinstance(value, Path):
        return str(value)
    return str(value)


def outbox_path_for(worker_key: str, base: Optional[str] = None) -> Path:
    """Per-worker SQLite path derived from SOS_DB_PATH (default logs/sos_events.db)."""
    base_path = Path(base or os.getenv("SOS_DB_PATH", "logs/sos_events.db"))
    if not base_path.is_absolute():
        base_path = ROOT / base_path
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", worker_key or "default")[:80] or "default"
    return base_path.with_name(f"{base_path.stem}.{safe}{base_path.suffix or '.db'}")


class DbOutbox:
    def __init__(
        self,
        path: Path,
        db_module: Any,
        max_rows: int = 5000,
        max_backoff_s: float = 60.0,
        idle_ping_s: float = 15.0,
        sleep_fn: Callable[[float], None] = None,
    ):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._db = db_module
        self.max_rows = int(max_rows)
        self.max_backoff_s = float(max_backoff_s)
        self.idle_ping_s = float(idle_ping_s)
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._failures = 0
        self._available = True
        self._unavailable_until = 0.0
        self._sleep = sleep_fn  # test hook; None → wait on the stop event
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False, timeout=10.0)
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS outbox ("
                " id INTEGER PRIMARY KEY AUTOINCREMENT,"
                " op TEXT NOT NULL,"
                " payload TEXT NOT NULL,"
                " attempts INTEGER NOT NULL DEFAULT 0,"
                " created_at REAL NOT NULL)"
            )
            self._conn.commit()

    # ── Producer side (frame loop) ─────────────────────────────────────────
    def submit(self, op: str, **kwargs: Any) -> bool:
        """Queue a database write. Never blocks on the network."""
        if op not in ALLOWED_OPS:
            raise ValueError(f"unsupported outbox op: {op}")
        try:
            payload = json.dumps(kwargs, default=_json_default)
        except Exception as e:
            logger.error(f"[outbox] could not serialise {op}: {e}")
            return False
        with self._lock:
            n = self._conn.execute("SELECT COUNT(*) FROM outbox").fetchone()[0]
            if n >= self.max_rows:
                # Keep the newest records: drop the oldest so the file stays bounded.
                drop = n - self.max_rows + 1
                self._conn.execute(
                    "DELETE FROM outbox WHERE id IN (SELECT id FROM outbox ORDER BY id LIMIT ?)", (drop,)
                )
                logger.error(f"[outbox] queue full ({n} rows) — dropped {drop} oldest write(s)")
            self._conn.execute(
                "INSERT INTO outbox (op, payload, created_at) VALUES (?, ?, ?)",
                (op, payload, time.time()),
            )
            self._conn.commit()
        self._wake.set()
        return True

    def pending(self) -> int:
        with self._lock:
            return int(self._conn.execute("SELECT COUNT(*) FROM outbox").fetchone()[0])

    def db_available(self) -> bool:
        """False while the database is known to be unreachable (skip optional reads)."""
        return self._available or time.time() >= self._unavailable_until

    # ── Consumer side (background thread) ──────────────────────────────────
    def start(self) -> "DbOutbox":
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(target=self._run, name="db-outbox", daemon=True)
            self._thread.start()
        return self

    def stop(self, flush_timeout_s: float = 5.0) -> None:
        """Try to deliver what is queued, then stop. Undelivered rows stay on disk."""
        deadline = time.time() + max(0.0, flush_timeout_s)
        while self._available and self.pending() and time.time() < deadline:
            if not self.process_once():
                break
        self._stop.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        with self._lock:
            try:
                self._conn.close()
            except Exception:
                pass

    def _wait(self, seconds: float) -> None:
        if self._sleep is not None:
            self._sleep(seconds)
        else:
            self._stop.wait(seconds)

    def _mark_ok(self) -> None:
        if not self._available:
            logger.warning("[outbox] database reachable again — delivering queued writes")
        self._failures = 0
        self._available = True
        self._unavailable_until = 0.0

    def _mark_down(self) -> float:
        self._failures += 1
        backoff = min(self.max_backoff_s, 2.0 ** min(self._failures, 10))
        if self._available:
            logger.error("[outbox] database unreachable — writes are queued locally")
        self._available = False
        self._unavailable_until = time.time() + backoff
        return backoff

    def process_once(self) -> bool:
        """Deliver the oldest queued write. Returns True if a row was handled."""
        with self._lock:
            row = self._conn.execute(
                "SELECT id, op, payload, attempts FROM outbox ORDER BY id LIMIT 1"
            ).fetchone()
        if row is None:
            return False
        row_id, op, payload, attempts = row
        try:
            kwargs = json.loads(payload)
            fn = getattr(self._db, op)
            if op in _RAISE_FLAG_OPS:
                kwargs["raise_on_error"] = True
            fn(**kwargs)
        except Exception as e:
            if _is_transient(e):
                self._mark_down()
                return False
            attempts += 1
            if attempts >= MAX_NON_TRANSIENT_ATTEMPTS:
                logger.error(f"[outbox] dropping {op} after {attempts} failed attempts: {e}")
                self._delete(row_id)
            else:
                with self._lock:
                    self._conn.execute("UPDATE outbox SET attempts=? WHERE id=?", (attempts, row_id))
                    self._conn.commit()
                logger.warning(f"[outbox] {op} failed (attempt {attempts}): {e}")
            return True
        self._delete(row_id)
        self._mark_ok()
        return True

    def _delete(self, row_id: int) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM outbox WHERE id=?", (row_id,))
            self._conn.commit()

    def _ping(self) -> None:
        try:
            ping = getattr(self._db, "ping", None) or self._db.health_check
            ok = bool(ping())
        except Exception:
            ok = False
        if ok:
            self._mark_ok()
        else:
            self._mark_down()

    def _run(self) -> None:
        while not self._stop.is_set():
            if not self._available and time.time() < self._unavailable_until:
                self._wait(max(0.05, self._unavailable_until - time.time()))
                continue
            # Clear before reading the queue so a submit() racing with an empty
            # read still wakes the next wait instead of sleeping idle_ping_s.
            self._wake.clear()
            try:
                handled = self.process_once()
            except Exception as e:  # never let the writer thread die
                logger.error(f"[outbox] unexpected error: {e}")
                handled = False
            if handled:
                continue
            if not self._available:
                continue  # backoff set by _mark_down; loop waits at the top
            if not self._wake.wait(self.idle_ping_s) and not self._stop.is_set():
                self._ping()  # idle: refresh db_available() for the frame loop
