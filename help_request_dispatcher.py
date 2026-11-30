import os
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

    def __init__(self, webhook_url: str = "", timeout: int = 5, db=None,
                 max_retries: int = 3, async_send: bool = True, max_workers: int = 2):
        self.webhook_url = webhook_url or os.getenv("HELP_WEBHOOK_URL", "")
        self.timeout = timeout
        self.db = db
        self.max_retries = max(1, int(max_retries))
        self.async_send = async_send
        self.enabled = bool(self.webhook_url)
        self._session = requests.Session()
        self._executor: Optional[ThreadPoolExecutor] = (
            ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="help-webhook")
            if (self.enabled and async_send) else None
        )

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
            return self._executor.submit(self._deliver, payload)
        return self._deliver(payload)

    def _deliver(self, payload: Dict[str, Any]) -> bool:
        success = False
        try:
            success = self._send_with_retries(payload, self.max_retries)
        except Exception as e:
            logger.error(f"[ERROR] Help request failed: {e}")
        if not success:
            print(f"[Webhook] [ERROR] help request FAILED after {self.max_retries} attempts "
                  f"(event={payload.get('event_type')} uuid={str(payload.get('event_uuid'))[:8]})")
        if self.db:
            try:
                self.db.insert_help_request(
                    event_uuid=payload.get("event_uuid"),
                    webhook_url=self._mask_url(self.webhook_url),
                    status="SENT" if success else "FAILED",
                    error=None if success else "Max retries exceeded",
                )
            except Exception as e:
                logger.warning(f"Could not log help request: {e}")
        return success

    def _send_with_retries(self, payload: Dict, max_retries: int = 3) -> bool:
        """Send webhook with retry logic (exponential backoff 1s, 2s, 4s ...)."""
        for attempt in range(max_retries):
            last = attempt >= max_retries - 1
            try:
                post_fn = (
                    requests.post
                    if getattr(requests.post, "__module__", "") != "requests.api"
                    else self._session.post
                )
                response = post_fn(
                    self.webhook_url,
                    json=payload,
                    timeout=self.timeout,
                    headers={"Content-Type": "application/json"}
                )
                if response.status_code in (200, 201, 202, 204):
                    logger.info(
                        f"[OK] Help request sent (attempt {attempt + 1}): "
                        f"{response.status_code} in {response.elapsed.total_seconds():.2f}s"
                    )
                    return True
                logger.warning(f"[WARN] Help request returned {response.status_code}: {response.text[:100]}")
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
