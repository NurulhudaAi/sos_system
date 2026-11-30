import hashlib
import hmac
import json
import os
import sqlite3
import threading
import time
import requests
import logging
from concurrent.futures import ThreadPoolExecutor, Future
from datetime import datetime, timezone
from typing import Optional, Dict, Any, Union
import numpy as np
from security import mask_url

logger = logging.getLogger("help_dispatcher")


class HelpRequestDispatcher:
    """Handles real-time help request webhook notifications for SOS events.

    [PROD] Webhooks are sent on a background thread pool. Previously the
    HTTP call + retries (up to ~17 s) ran inside the camera's frame loop,
    freezing detection for that camera exactly when an emergency happened.
    """

    # Status codes that will not succeed on retry (bad URL, auth, payload).
    # 408 / 429 are client-side codes that are worth retrying.
    _RETRYABLE_4XX = (408, 429)

    def __init__(self, webhook_url: str = "", timeout: int = 5, db=None,
                 max_retries: int = 3, async_send: bool = True, max_workers: int = 4,
                 max_pending: Optional[int] = None, secret: Optional[str] = None,
                 journal_path: Optional[str] = None, replay_max_age_s: Optional[float] = None):
        self.webhook_url = webhook_url or os.getenv("HELP_WEBHOOK_URL", "")
        self.timeout = timeout
        self.db = db
        self.max_retries = max(1, int(max_retries))
        self.async_send = async_send
        self.enabled = bool(self.webhook_url)
        # [PROD] Optional HMAC signing so the receiver can verify the sender.
        self.secret = (secret if secret is not None else os.getenv("HELP_WEBHOOK_SECRET", "")).strip()
        # [PROD] Bound the in-memory queue: if the receiver is down during an
        # alert storm, an unbounded queue grows forever and new alerts wait
        # behind minutes of retries for old ones.
        self.max_pending = int(max_pending if max_pending is not None
                               else os.getenv("HELP_WEBHOOK_MAX_PENDING", "200"))
        self._pending = 0
        self._pending_lock = threading.Lock()
        self._session = requests.Session()
        # [PROD] Optional on-disk journal: a request is recorded before it is
        # queued and removed once it is delivered or has finally failed, so
        # help requests still queued when a worker is killed (e.g. by the hang
        # watchdog) are sent on the next start instead of being lost.
        self.replay_max_age_s = float(replay_max_age_s if replay_max_age_s is not None
                                      else os.getenv("HELP_WEBHOOK_REPLAY_MAX_AGE_S", "3600"))
        self._journal: Optional[sqlite3.Connection] = None
        self._journal_lock = threading.Lock()
        self._executor: Optional[ThreadPoolExecutor] = (
            ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="help-webhook")
            if (self.enabled and async_send) else None
        )

        if journal_path and self.enabled and self._executor is not None:
            self._open_journal(journal_path)

        if self.enabled:
            logger.info(f"[OK] Help dispatcher enabled: {self._mask_url(self.webhook_url)}")
        else:
            logger.info("[WARN] Help dispatcher disabled (no webhook URL)")

    def should_send_help_request(self, event_type: str, severity: int) -> bool:
        """Determine if event should trigger help request.

        Rules:
        - hand_sos / pose_sos / critical_sos / gesture: ALL severities
        - fall: severity >= 2 (HIGH or CRITICAL)
        - others: NO
        """
        if not self.enabled:
            return False

        etype = str(event_type).lower()
        if etype in ("hand_sos", "pose_sos", "critical_sos", "gesture"):
            return True  # ALL SOS gestures — explicit human gesture for help

        if etype == "fall" and int(severity) >= 2:  # MED (1) < HIGH (2) <= CRITICAL (3)
            return True

        return False

    def _image_url(self, image_path: Optional[str]) -> Optional[str]:
        """Convert a local snapshot path into an HTTP URL the receiver can open."""
        if not image_path or str(image_path).startswith("data:"):
            return None
        if str(image_path).startswith(("http://", "https://")):
            return str(image_path)
        fn = getattr(self.db, "path_to_snapshot_url", None) if self.db else None
        if callable(fn):
            try:
                return fn(image_path)
            except Exception:
                return None
        return None

    def build_payload(self, event_uuid, event_type, severity, severity_name, location,
                      source_id, track_id, image_path, extra=None) -> Dict[str, Any]:
        safe_image_path = None if (isinstance(image_path, str) and image_path.startswith("data:")) else image_path
        return {
            "event_uuid": event_uuid,
            "event_type": event_type,
            "severity": severity,
            "severity_name": severity_name,
            "location": location,
            "timestamp": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "track_id": track_id,
            "source_id": mask_url(str(source_id)) if source_id else source_id,
            "image_path": safe_image_path,             # kept for backward compatibility
            "image_url": self._image_url(image_path),  # [PROD] usable by the receiver
            "status": "PENDING_RESPONSE",
            "meta": self._serialize_meta(extra or {}),
        }

    def dispatch_help_request(
        self,
        event_uuid: str,
        event_type: str,
        severity: int,
        severity_name: str,
        location: str,
        source_id: str,
        track_id: int,
        image_path: str,
        frame=None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> Union[bool, Future]:
        """Send help request webhook.

        Async mode (default): returns a Future immediately (truthy); the camera
        loop is never blocked. Sync mode: returns success bool.
        """
        if not self.enabled:
            return False
        try:
            payload = self.build_payload(event_uuid, event_type, severity, severity_name,
                                         location, source_id, track_id, image_path, extra)
        except Exception as e:
            logger.error(f"[ERROR] Help request payload failed: {e}")
            return False

        if self._executor is not None:
            with self._pending_lock:
                if self._pending >= self.max_pending:
                    logger.error(f"[ERROR] Help request queue full ({self._pending}) — dropping "
                                 f"{event_type} {str(event_uuid)[:8]}")
                    print(f"[Webhook] [ERROR] queue full ({self._pending} pending) — help request DROPPED "
                          f"(event={event_type} uuid={str(event_uuid)[:8]})")
                    self._log_to_db(payload, "DROPPED", "Webhook queue full")
                    return False
                self._pending += 1
            row_id = self._journal_add(payload)
            return self._executor.submit(self._deliver_tracked, payload, row_id)
        return self._deliver(payload)

    def pending(self) -> int:
        with self._pending_lock:
            return self._pending

    def _deliver_tracked(self, payload: Dict[str, Any], row_id: Optional[int] = None) -> bool:
        try:
            return self._deliver(payload)
        finally:
            self._journal_remove(row_id)
            with self._pending_lock:
                self._pending -= 1

    # ── Journal (crash-safe queue) ─────────────────────────────────────────
    def _open_journal(self, path: str) -> None:
        try:
            from pathlib import Path as _P
            _P(path).parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(path), check_same_thread=False, timeout=10.0)
            conn.execute("CREATE TABLE IF NOT EXISTS pending ("
                         " id INTEGER PRIMARY KEY AUTOINCREMENT, payload TEXT NOT NULL, created_at REAL NOT NULL)")
            conn.commit()
            self._journal = conn
        except Exception as e:
            logger.error(f"[ERROR] Help request journal unavailable ({e}); queue is memory-only")
            self._journal = None
            return
        self._replay_journal()

    def _journal_add(self, payload: Dict[str, Any]) -> Optional[int]:
        if self._journal is None:
            return None
        try:
            with self._journal_lock:
                cur = self._journal.execute(
                    "INSERT INTO pending (payload, created_at) VALUES (?, ?)",
                    (json.dumps(payload, default=str), time.time()),
                )
                self._journal.commit()
                return int(cur.lastrowid)
        except Exception as e:
            logger.warning(f"Help request journal write failed: {e}")
            return None

    def _journal_remove(self, row_id: Optional[int]) -> None:
        if self._journal is None or row_id is None:
            return
        try:
            with self._journal_lock:
                self._journal.execute("DELETE FROM pending WHERE id=?", (row_id,))
                self._journal.commit()
        except Exception as e:
            logger.warning(f"Help request journal delete failed: {e}")

    def _replay_journal(self) -> int:
        """Re-queue help requests left over from a previous run. Returns how many."""
        with self._journal_lock:
            rows = self._journal.execute("SELECT id, payload, created_at FROM pending ORDER BY id").fetchall()
        replayed = 0
        for row_id, raw, created_at in rows:
            age = time.time() - float(created_at)
            try:
                payload = json.loads(raw)
            except Exception:
                payload = None
            if payload is None or age > self.replay_max_age_s:
                logger.error(f"[ERROR] Discarding stale help request from a previous run (age {age:.0f}s)")
                if payload is not None:
                    self._log_to_db(payload, "FAILED", "Not delivered before worker restart (too old to replay)")
                self._journal_remove(row_id)
                continue
            payload["replayed"] = True
            payload["delay_seconds"] = round(age, 1)
            with self._pending_lock:
                self._pending += 1
            self._executor.submit(self._deliver_tracked, payload, row_id)
            replayed += 1
        if replayed:
            print(f"[Webhook] Re-sending {replayed} help request(s) left from the previous run")
        return replayed

    def _log_to_db(self, payload: Dict[str, Any], status: str, error: Optional[str]) -> None:
        if not self.db:
            return
        try:
            self.db.insert_help_request(
                event_uuid=payload.get("event_uuid"),
                webhook_url=self._mask_url(self.webhook_url),
                status=status,
                error=error,
            )
        except Exception as e:
            logger.warning(f"Could not log help request: {e}")

    def sign_body(self, body: bytes, timestamp: str) -> str:
        """HMAC-SHA256 over "<timestamp>.<body>" (hex), sent as X-SOS-Signature."""
        msg = timestamp.encode("utf-8") + b"." + body
        return "sha256=" + hmac.new(self.secret.encode("utf-8"), msg, hashlib.sha256).hexdigest()

    def _deliver(self, payload: Dict[str, Any]) -> bool:
        success = False
        try:
            success = self._send_with_retries(payload, self.max_retries)
        except Exception as e:
            logger.error(f"[ERROR] Help request failed: {e}")
        if not success:
            print(f"[Webhook] [ERROR] help request FAILED after {self.max_retries} attempts "
                  f"(event={payload.get('event_type')} uuid={str(payload.get('event_uuid'))[:8]})")
        self._log_to_db(payload, "SENT" if success else "FAILED",
                        None if success else "Max retries exceeded")
        return success

    def _send_with_retries(self, payload: Dict, max_retries: int = 3) -> bool:
        """Send webhook with retry logic (exponential backoff 1s, 2s, 4s ...)."""
        body = json.dumps(payload, separators=(",", ":"), default=str).encode("utf-8")
        for attempt in range(max_retries):
            last = attempt >= max_retries - 1
            try:
                post_fn = (
                    requests.post
                    if getattr(requests.post, "__module__", "") != "requests.api"
                    else self._session.post
                )
                headers = {"Content-Type": "application/json"}
                if self.secret:
                    ts = str(int(time.time()))
                    headers["X-SOS-Timestamp"] = ts
                    headers["X-SOS-Signature"] = self.sign_body(body, ts)
                response = post_fn(
                    self.webhook_url,
                    data=body,
                    timeout=self.timeout,
                    headers=headers,
                )
                if response.status_code in (200, 201, 202, 204):
                    logger.info(
                        f"[OK] Help request sent (attempt {attempt + 1}): "
                        f"{response.status_code} in {response.elapsed.total_seconds():.2f}s"
                    )
                    return True
                logger.warning(f"[WARN] Help request returned {response.status_code}: {response.text[:100]}")
                if 400 <= response.status_code < 500 and response.status_code not in self._RETRYABLE_4XX:
                    return False  # misconfiguration; retrying only delays other alerts
            except requests.Timeout:
                logger.warning(f"[WARN] Webhook timeout (attempt {attempt + 1}/{max_retries})")
            except Exception as e:
                logger.error(f"[ERROR] Webhook error (attempt {attempt + 1}): {e}")
            if not last:
                time.sleep(min(8, 2 ** attempt))
        return False

    def shutdown(self, wait: bool = True) -> None:
        """Flush pending webhooks (call on worker exit)."""
        if self._executor is not None:
            self._executor.shutdown(wait=wait)
        if self._journal is not None:
            with self._journal_lock:
                try:
                    self._journal.close()
                except Exception:
                    pass
            self._journal = None
        try:
            self._session.close()
        except Exception:
            pass

    def _serialize_meta(self, extra: Dict) -> Dict:
        """Convert metadata to JSON-serializable format."""
        if not extra:
            return {}

        serialized = {}
        for key, value in extra.items():
            try:
                if isinstance(value, (np.integer, np.floating)):
                    serialized[key] = float(value) if isinstance(value, np.floating) else int(value)
                elif isinstance(value, np.ndarray):
                    serialized[key] = value.tolist()
                elif isinstance(value, (list, dict, str, int, float, bool, type(None))):
                    serialized[key] = value
                else:
                    serialized[key] = str(value)
            except Exception:
                serialized[key] = str(value)

        return serialized

    @staticmethod
    def _mask_url(url: str) -> str:
        """Mask sensitive parts of webhook URL."""
        if not url:
            return "(empty)"
        if len(url) > 40:
            return url[:30] + "..."
        return url
