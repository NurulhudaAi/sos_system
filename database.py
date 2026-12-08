#!/usr/bin/env python3
"""
database.py — MongoDB backend for the SOS System (PRD schema)
Connects to the Atlas cluster: iam database → cctv_incidents collection

Schema matches PRD Section 10.1 — Incident Collection:
  detectionType, zone, state, severity, confidence,
  duplicateCount, escalationLevel, escalationHistory,
  reviewedBy, resolvedBy, metadata, etc.
"""
import os
import sys
import logging
import threading
import uuid
from datetime import datetime, timedelta, UTC
from typing import Optional, Dict, Any, List, Tuple
from pathlib import Path
import base64
from security import append_snapshot_sig, mask_url, is_valid_rtsp_secret_hex
try:
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
except Exception:
    AESGCM = None

try:
    from dotenv import load_dotenv
    # Load .env from current directory or project root
    env_file = Path(__file__).resolve().parent / ".env"
    if env_file.exists():
        load_dotenv(env_file)
    else:
        load_dotenv()
except ImportError:
    pass

from pymongo import MongoClient
from pymongo.errors import DuplicateKeyError, ServerSelectionTimeoutError

logger = logging.getLogger("database")

# ─── Config from .env ─────────────────────────────────────────────────────────
MONGODB_URI            = os.getenv("MONGODB_URI", "mongodb://localhost:27017")
MONGODB_DB_NAME        = os.getenv("MONGODB_DB_NAME", "iam")
INCIDENTS_COLLECTION   = os.getenv("MONGODB_INCIDENTS_COLLECTION", "Incidents")
SNAPSHOT_SERVER_URL    = os.getenv("SNAPSHOT_SERVER_URL", "http://127.0.0.1:8000")
SOURCE_EVENTS_COLLECTION = os.getenv("MONGODB_SOURCE_EVENTS_COLLECTION", "source_events")

# ─── Thread-local connection pool (one client per thread) ────────────────────
_local = threading.local()
_indexes_lock = threading.Lock()
_indexes_ensured = False


def path_to_snapshot_url(file_path: Optional[str]) -> Optional[str]:
    """Convert a local file path to an HTTP snapshot URL (appends an HMAC ?sig= when AI_SERVICE_KEY is set)."""
    if not file_path:
        return None
    p = Path(file_path)
    filename = p.name
    base_url = os.getenv("SNAPSHOT_SERVER_URL", SNAPSHOT_SERVER_URL).rstrip("/")
    raw_url = f"{base_url}/snapshot/{filename}"
    return append_snapshot_sig(raw_url, filename)


def _should_use_tls(uri: str) -> bool:
    """Enable TLS automatically for Atlas (`mongodb+srv://`) or explicit TLS flags,
    while allowing plain TCP for local/on-prem MongoDB instances without TLS."""
    explicit = os.getenv("MONGODB_TLS", "").strip().lower()
    if explicit in ("1", "true", "yes"):
        return True
    if explicit in ("0", "false", "no"):
        return False
    low = uri.lower()
    if "tls=false" in low or "ssl=false" in low:
        return False
    return low.startswith("mongodb+srv://") or ("tls=true" in low) or ("ssl=true" in low)


def _timeout_ms(name: str, default: int) -> int:
    try:
        return max(100, int(os.getenv(name, default)))
    except (TypeError, ValueError):
        return default


def _get_client() -> MongoClient:
    """Return a thread-local MongoClient, created once per thread."""
    uri = os.getenv("MONGODB_URI", MONGODB_URI)
    if not hasattr(_local, "client") or _local.client is None or getattr(_local, "uri", None) != uri:
        app_env = os.getenv("APP_ENV", "development").strip().lower()
        use_tls = _should_use_tls(uri)
        kwargs: Dict[str, Any] = dict(
            retryWrites=True,
            # Kept short so a database outage cannot stall a camera loop for long.
            # Writes go through db_outbox and are retried; reads are optional.
            serverSelectionTimeoutMS=_timeout_ms("MONGODB_SERVER_SELECTION_TIMEOUT_MS", 3000),
            connectTimeoutMS=_timeout_ms("MONGODB_CONNECT_TIMEOUT_MS", 3000),
            socketTimeoutMS=_timeout_ms("MONGODB_SOCKET_TIMEOUT_MS", 10000),
            maxPoolSize=50,
            minPoolSize=0,
        )
        if use_tls:
            kwargs["tls"] = True
            # Certificates are always verified. Some local Python builds (e.g.
            # python.org on macOS) ship without a CA bundle, which is why dev
            # mode used to skip verification; certifi's bundle fixes that.
            try:
                import certifi
                kwargs["tlsCAFile"] = certifi.where()
            except Exception:
                pass
            insecure = os.getenv("MONGODB_TLS_INSECURE", "").strip().lower() in ("1", "true", "yes")
            if insecure and app_env != "production":
                logger.warning("MONGODB_TLS_INSECURE=1: TLS certificates are NOT verified (dev only).")
                kwargs["tlsAllowInvalidCertificates"] = True
            elif insecure:
                logger.error("MONGODB_TLS_INSECURE is ignored in production; certificates are verified.")

        _local.client = MongoClient(uri, **kwargs)
        _local.uri = uri
        logger.info("MongoDB client created")
    return _local.client


def _get_db(ensure_indexes: bool = False):
    """Return the database instance (indexes are created lazily on the first write)."""
    global _indexes_ensured
    db_name = os.getenv("MONGODB_DB_NAME", MONGODB_DB_NAME)
    db = _get_client()[db_name]
    if ensure_indexes and not _indexes_ensured:
        with _indexes_lock:
            if not _indexes_ensured:
                _indexes_ensured = True
                _create_indexes(db)
    return db


def _utcnow():
    return datetime.now(UTC)


def _bson_safe(value):
    """Convert numpy / dict / list values into types MongoDB accepts."""
    try:
        import numpy as np
        if isinstance(value, np.integer): return int(value)
        if isinstance(value, np.floating): return float(value)
        if isinstance(value, np.ndarray): return [_bson_safe(i) for i in value.tolist()]
    except Exception:
        pass
    if isinstance(value, dict):  return {str(k): _bson_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)): return [_bson_safe(i) for i in value]
    return value


# ─── Index setup ──────────────────────────────────────────────────────────────

def _create_indexes(db):
    """Create required indexes — called once at startup."""
    try:
        col = db[INCIDENTS_COLLECTION]

        # PRD indexes
        try:
            col.create_index("event_uuid", unique=True, sparse=True)
        except Exception:
            pass  # a non-unique event_uuid index may already exist; inserts are idempotent anyway
        col.create_index([("zone", 1), ("detectionType", 1), ("timestamp", 1)])
        col.create_index([("state", 1), ("createdAt", -1)])
        col.create_index([("severity", 1), ("state", 1)])
        col.create_index([("createdAt", -1)])
        col.create_index([("escalationLevel", 1)])
        # Retention: only incidents that are finished expire. A TTL on
        # createdAt deleted open / escalated / in-progress incidents after 30
        # days too. Documents without these fields (still open) never expire.
        # NOTE: an existing `createdAt_1` TTL index keeps deleting everything
        # until it is dropped: scripts/migrate_incident_ttl.py --apply
        retention_s = int(float(os.getenv("INCIDENT_RETENTION_DAYS", "30")) * 86400)
        for field in ("resolvedAt", "closedAt"):
            try:
                col.create_index([(field, 1)], expireAfterSeconds=retention_s, name=f"{field}_retention_ttl")
            except Exception as e:
                logger.warning(f"TTL index on {field} not created: {e}")

        # Other collections
        db.object_events.create_index([("created_at", -1)])
        db.object_events.create_index([("source_id", 1), ("created_at", -1)])
        db.help_requests.create_index("event_uuid")
        db.help_requests.create_index([("status", 1), ("sent_at", -1)])
        db[SOURCE_EVENTS_COLLECTION].create_index([("created_at", -1)])
        db[SOURCE_EVENTS_COLLECTION].create_index([("source_id", 1), ("created_at", -1)])
        logger.info("MongoDB indexes verified (PRD schema)")
    except Exception as e:
        logger.warning(f"Index creation warning: {e}")


_LOCAL_PATH_META_KEYS = (
    "imagePath",
    "image_path",
    "snapshot_file",
    "recoveryImagePath",
    "lastSeenImagePath",
)

def insert_incident(
    event_uuid:     str,
    detection_type: str,
    zone:           str,
    confidence:     float,
    timestamp:      str,
    severity:       str,
    metadata:       Optional[Dict] = None,
) -> str:
    """
    Save an incident in the PRD schema → incidents collection

    Document structure matches PRD Section 10.1:
    {
        "event_uuid":         "uuid-v4",
        "detectionType":      "Fall | Inactivity | Gesture | ObjectMissing",
        "zone":               "Hallway-B2",
        "state":              "Open | InReview | InProgress | Recovered | Resolved | Unknown | Closed | Archived",
        "severity":           "High | Medium | Low",
        "confidence":         0.95,
        "duplicateCount":     1,
        "lastSeenAt":         datetime,
        "escalationLevel":    0,
        "escalationHistory":  [],
        "reviewedBy":         null,
        "reviewedAt":         null,
        "resolvedBy":         null,
        "resolvedAt":         null,
        "resolutionNotes":    "",
        "timestamp":          datetime,
        "createdAt":          datetime,
        "createdBy":          "system",
        "closedAt":           null,
        "archivedAt":         null,
        "metadata":           { "cameraId": "cam-001", ... }
    }
    """
    db  = _get_db(ensure_indexes=True)
    now = _utcnow()

    # Parse timestamp string → datetime
    try:
        ts = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
    except (ValueError, AttributeError):
        ts = now

    meta = dict(metadata or {})
    # Sanitize any stream URL credentials in metadata
    if "source_id" in meta and isinstance(meta["source_id"], str):
        meta["source_id"] = mask_url(meta["source_id"])
    if "source" in meta and isinstance(meta["source"], str):
        meta["source"] = mask_url(meta["source"])

    img_p = meta.pop("image_path", None) or meta.pop("imagePath", None) or meta.pop("snapshot_file", None)
    for _k in _LOCAL_PATH_META_KEYS:
        meta.pop(_k, None)
    s_url = meta.pop("snapshotUrl", None)
    raw_b64_in = meta.pop("snapshot_base64", None)
    if not s_url and raw_b64_in:
        s_url = raw_b64_in if str(raw_b64_in).startswith("data:image") else f"data:image/jpeg;base64,{raw_b64_in}"
    if not s_url and img_p:
        if str(img_p).startswith(("data:image", "http://", "https://")):
            s_url = str(img_p)
        else:
            s_url = path_to_snapshot_url(img_p)

    # Harmonize metadata fields to match frontend expectation
    if "source_id" in meta and "cameraId" not in meta:
        meta["cameraId"] = meta["source_id"]
    elif "cameraId" in meta and isinstance(meta["cameraId"], str):
        meta["cameraId"] = mask_url(meta["cameraId"])

    store_raw_b64 = os.getenv("STORE_RAW_BASE64", "false").strip().lower() in ("1", "true", "yes")
    raw_b64 = None
    if store_raw_b64:
        raw_b64 = raw_b64_in
        if not raw_b64 and s_url and str(s_url).startswith("data:image"):
            raw_b64 = str(s_url).split(",", 1)[1] if "," in str(s_url) else str(s_url)

    doc = {
        # ─── ID ───────────────────────────────────────
        "event_uuid":         event_uuid,

        # ─── Detection ────────────────────────────────
        "detectionType":      detection_type,
        "zone":               zone,
        "confidence":         float(confidence),
        "timestamp":          ts,

        # ─── Snapshot Image URL / Base64 ──────────────
        "snapshotUrl":        s_url,
        "snapshot_base64":    raw_b64,

        # ─── State Machine (PRD Section 6) ────────────
        "state":              "Open",
        "severity":           severity,

        # ─── Deduplication (PRD FR-NEW-004) ───────────
        "duplicateCount":     1,
        "lastSeenAt":         ts,

        # ─── Escalation (PRD FR-NEW-003) ──────────────
        "escalationLevel":    0,
        "escalationHistory":  [],

        # ─── Operator Workflow ────────────────────────
        "reviewedBy":         None,
        "reviewedAt":         None,
        "resolvedBy":         None,
        "resolvedAt":         None,
        "resolutionNotes":    "",

        # ─── Timestamps & Audit ───────────────────────
        "createdAt":          now,
        "createdBy":          "system",
        "closedAt":           None,
        "archivedAt":         None,
        "created":            {"by": None, "at": ts},
        "updated":            {"by": None, "at": now},
        "createdAt_sys":      now,
        "updatedAt_sys":      now,

        # ─── Metadata ────────────────────────────────
        "metadata":           _bson_safe(meta),
    }

    try:
        # Idempotent: the outbox may retry an insert whose acknowledgement was
        # lost, and the live event_uuid index is not unique.
        db[INCIDENTS_COLLECTION].update_one(
            {"event_uuid": event_uuid}, {"$setOnInsert": doc}, upsert=True
        )
        logger.info(
            f"Incident inserted: {event_uuid} | "
            f"{detection_type} | {zone} | {severity}"
        )
        return event_uuid
    except DuplicateKeyError:
        logger.warning(f"Duplicate event_uuid skipped: {event_uuid}")
        return event_uuid
    except Exception as e:
        logger.error(f"Failed to insert incident: {e}")
        raise


# ─── Write: Object Event ──────────────────────────────────────────────────────

def insert_object_event(
    event_type:          str,
    track_id:            Optional[int]   = None,
    person_track_id:     Optional[int]   = None,
    source_id:           Optional[str]   = None,
    location:            Optional[str]   = None,
    class_name:          str             = "",
    confidence:          float           = 0.0,
    bbox:                Optional[list]  = None,
    image_path:          Optional[str]   = None,
    seconds_unattended:  float           = 0.0,
    meta:                Optional[Dict]  = None,
    alert_raised:        bool            = False,
) -> str:
    """Save an Object Guardian event → object_events. Returns inserted_id."""
    db  = _get_db(ensure_indexes=True)
    now = _utcnow()
    safe_meta = dict(meta or {})
    if "source_id" in safe_meta and isinstance(safe_meta["source_id"], str):
        safe_meta["source_id"] = mask_url(safe_meta["source_id"])

    doc = {
        "created_at":         now,
        "event_type":         event_type,
        "track_id":           track_id,
        "person_track_id":    person_track_id,
        "source_id":          mask_url(source_id) if source_id else source_id,
        "location":           location,
        "class_name":         class_name,
        "confidence":         confidence,
        "bbox":               bbox or [],
        "image_path":         image_path,
        "seconds_unattended": seconds_unattended,
        "meta":               _bson_safe(safe_meta),
        "alert_raised":       alert_raised,
    }

    try:
        result = db.object_events.insert_one(doc)
        logger.info(f"Object event inserted: {event_type} | {class_name}")
        return str(result.inserted_id)
    except Exception as e:
        logger.error(f"Failed to insert object event: {e}")
        raise


# ─── Write: Help Request ──────────────────────────────────────────────────────

def insert_help_request(
    event_uuid:       str,
    webhook_url:      str,
    status:           str            = "SENT",
    response_code:    Optional[int]  = None,
    response_time_ms: Optional[float]= None,
    error:            Optional[str]  = None,
) -> bool:
    """Record webhook delivery status → help_requests."""
    db = _get_db()
    try:
        db.help_requests.insert_one({
            "event_uuid":       event_uuid,
            "webhook_url":      webhook_url,
            "status":           status,
            "sent_at":          _utcnow(),
            "response_code":    response_code,
            "response_time_ms": response_time_ms,
            "error":            error,
        })
        logger.info(f"Help request logged: {event_uuid} → {status}")
        return True
    except Exception as e:
        logger.error(f"Failed to log help request: {e}")
        return False


# ─── Write: Source Status ────────────────────────────────────────────────────

def insert_source_status(
    source_id: str,
    source_path: str,
    location: Optional[str] = None,
    zone_id: Optional[str] = None,
    status: str = "connected",
    port: Optional[int] = None,
    error: Optional[str] = None,
) -> bool:
    """Record source connection status in a separate collection so it does not mix with FRD incidents."""
    try:
        db = _get_db()
        safe_id = mask_url(source_id)
        safe_path = mask_url(source_path)
        db[SOURCE_EVENTS_COLLECTION].insert_one({
            "created_at": _utcnow(),
            "source_id": safe_id,
            "source_path": safe_path,
            "location": location,
            "zone_id": zone_id,
            "status": status,
            "port": port,
            "error": error,
        })
        logger.info(f"Source status logged in {SOURCE_EVENTS_COLLECTION}: {safe_id} | {status}")
        print(f"[DB] Source status inserted into {SOURCE_EVENTS_COLLECTION}: {safe_id} | {status}")
        return True
    except Exception as e:
        logger.error(f"Failed to log source status: {e}")
        print(f"[DB] Source status insert failed: {source_id} | {e}")
        return False


# ─── Read helpers ─────────────────────────────────────────────────────────────

def get_event_by_uuid(event_uuid: str) -> Optional[Dict]:
    """Fetch an incident by UUID."""
    db = _get_db()
    try:
        doc = db[INCIDENTS_COLLECTION].find_one({"event_uuid": event_uuid})
        if doc:
            doc["_id"] = str(doc["_id"])
        return doc
    except Exception as e:
        logger.error(f"get_event_by_uuid error: {e}")
        return None


VALID_STATES = (
    "Open",
    "Escalated",
    "InReview",
    "InProgress",
    "Recovered",
    "Resolved",
    "Unknown",
    "Closed",
    "Archived",
)
_AUTO_UPDATABLE_STATES = ["Open", "InReview", "Escalated"]


def acknowledge_event(event_id: str, notes: str = "") -> bool:
    """Transition: state -> InReview (PRD FR-NEW-002)"""
    db = _get_db()
    try:
        result = db[INCIDENTS_COLLECTION].update_one(
            {"event_uuid": event_id},
            {"$set": {
                "state":        "InReview",
                "reviewedAt":   _utcnow(),
                "resolutionNotes": notes,
                "updatedAt_sys": _utcnow(),
            }}
        )
        return result.modified_count > 0
    except Exception as e:
        logger.error(f"acknowledge_event error: {e}")
        return False


def set_incident_in_progress(event_uuid: str, notes: str = "") -> bool:
    """Transition: state -> InProgress (replaces legacy Escalated state)"""
    db = _get_db()
    try:
        update_doc: Dict[str, Any] = {
            "state": "InProgress",
            "updatedAt_sys": _utcnow(),
        }
        if notes:
            update_doc["resolutionNotes"] = notes
        result = db[INCIDENTS_COLLECTION].update_one(
            {"event_uuid": event_uuid},
            {"$set": update_doc},
        )
        return result.modified_count > 0
    except Exception as e:
        logger.error(f"set_incident_in_progress error for {event_uuid}: {e}")
        return False


def resolve_incident(
    event_uuid: str,
    resolved_by: str = "auto_recovery",
    notes: str = "",
    post_event_status: Optional[str] = None,
    recovery_snapshot_url: Optional[str] = None,
    recovery_image_path: Optional[str] = None,
    extra_meta: Optional[Dict] = None,
    target_state: Optional[str] = None,
    raise_on_error: bool = False,
) -> bool:
    """Transition: state -> Recovered (for auto_recovery) or Resolved (for operator resolution)"""
    db = _get_db()
    try:
        final_state = target_state or ("Recovered" if resolved_by == "auto_recovery" else "Resolved")
        update_doc: Dict[str, Any] = {
            "state": final_state,
            "resolvedBy": resolved_by,
            "resolvedAt": _utcnow(),
            "resolutionNotes": notes,
            "updatedAt_sys": _utcnow(),
        }
        if post_event_status:
            update_doc["post_event_status"] = post_event_status
            update_doc["metadata.post_event_status"] = post_event_status
        rec_url = recovery_snapshot_url
        if not rec_url and recovery_image_path:
            if str(recovery_image_path).startswith(("data:image", "http://", "https://")):
                rec_url = str(recovery_image_path)
            else:
                rec_url = path_to_snapshot_url(recovery_image_path)
        if rec_url:
            update_doc["recoverySnapshotUrl"] = rec_url
            if os.getenv("STORE_RAW_BASE64", "false").strip().lower() in ("1", "true", "yes"):
                raw_rec_b64 = rec_url.split(",", 1)[1] if "," in str(rec_url) else str(rec_url)
                update_doc["recovery_snapshot_base64"] = raw_rec_b64
        if extra_meta:
            for k, v in extra_meta.items():
                if k in _LOCAL_PATH_META_KEYS:
                    continue
                update_doc[f"metadata.{k}"] = _bson_safe(v)

        # [PROD] Guard: AI auto_recovery must NOT overwrite incidents already claimed
        # or closed by a human operator (InProgress, Resolved, Closed, Archived),
        # while still resolving unclaimed auto-escalated incidents (Escalated).
        query_filter: Dict[str, Any] = {"event_uuid": event_uuid}
        if resolved_by == "auto_recovery":
            query_filter["state"] = {"$in": list(_AUTO_UPDATABLE_STATES)}

        result = db[INCIDENTS_COLLECTION].update_one(
            query_filter,
            {"$set": update_doc}
        )
        logger.info(f"Incident {event_uuid} -> {final_state} ({resolved_by}): {notes}")
        return result.modified_count > 0
    except Exception as e:
        logger.error(f"resolve_incident error for {event_uuid}: {e}")
        if raise_on_error:
            raise
        return False


def mark_incident_unknown(
    event_uuid: str,
    reason: str = "UNKNOWN_SUBJECT_LOST",
    notes: str = "",
    last_seen_snapshot_url: Optional[str] = None,
    last_seen_image_path: Optional[str] = None,
    extra_meta: Optional[Dict] = None,
    raise_on_error: bool = False,
) -> bool:
    """Transition: state -> Unknown when subject disappears without confirmed recovery or stream degrades."""
    db = _get_db()
    try:
        update_doc: Dict[str, Any] = {
            "state": "Unknown",
            "post_event_status": reason,
            "metadata.post_event_status": reason,
            "resolutionNotes": notes,
            "updatedAt_sys": _utcnow(),
        }
        last_url = last_seen_snapshot_url
        if not last_url and last_seen_image_path:
            if str(last_seen_image_path).startswith(("data:image", "http://", "https://")):
                last_url = str(last_seen_image_path)
            else:
                last_url = path_to_snapshot_url(last_seen_image_path)
        if last_url:
            update_doc["lastSeenSnapshotUrl"] = last_url
            if os.getenv("STORE_RAW_BASE64", "false").strip().lower() in ("1", "true", "yes"):
                raw_last_b64 = (
                    last_url.split(",", 1)[1]
                    if "," in str(last_url)
                    else str(last_url)
                )
                update_doc["last_seen_snapshot_base64"] = raw_last_b64
        if extra_meta:
            for k, v in extra_meta.items():
                if k in _LOCAL_PATH_META_KEYS:
                    continue
                update_doc[f"metadata.{k}"] = _bson_safe(v)

        # [PROD] Guard: only mark Unknown if incident is still unclaimed
        result = db[INCIDENTS_COLLECTION].update_one(
            {"event_uuid": event_uuid, "state": {"$in": list(_AUTO_UPDATABLE_STATES)}},
            {"$set": update_doc},
        )
        logger.warning(f"Incident {event_uuid} marked Unknown ({reason}): {notes}")
        return result.modified_count > 0
    except Exception as e:
        logger.error(f"mark_incident_unknown error for {event_uuid}: {e}")
        if raise_on_error:
            raise
        return False


def update_incident_notes(
    event_uuid: str, notes: str, extra_meta: Optional[Dict] = None, raise_on_error: bool = False,
) -> bool:
    """Append or update incident notes / metadata (e.g. subject left frame)"""
    db = _get_db()
    try:
        update_set: Dict[str, Any] = {
            "resolutionNotes": notes,
            "updatedAt_sys": _utcnow(),
        }
        if extra_meta:
            for k, v in extra_meta.items():
                if k in _LOCAL_PATH_META_KEYS:
                    continue
                update_set[f"metadata.{k}"] = _bson_safe(v)

        result = db[INCIDENTS_COLLECTION].update_one(
            {"event_uuid": event_uuid},
            {"$set": update_set}
        )
        return result.modified_count > 0
    except Exception as e:
        logger.error(f"update_incident_notes error for {event_uuid}: {e}")
        if raise_on_error:
            raise
        return False


def recent_events(limit: int = 50, unacked_only: bool = False, hours: int = 24) -> List[Dict]:
    """Fetch the latest incidents — used by the dashboard."""
    db = _get_db()
    try:
        query: Dict[str, Any] = {"createdAt": {"$gte": _utcnow() - timedelta(hours=hours)}}
        if unacked_only:
            query["state"] = {"$in": ["Open", "Unknown"]}
        docs = list(
            db[INCIDENTS_COLLECTION]
            .find(query)
            .sort("createdAt", -1)
            .limit(limit)
        )
        for d in docs:
            d["_id"] = str(d["_id"])
        return docs
    except Exception as e:
        logger.error(f"recent_events error: {e}")
        return []


def events_summary() -> Dict:
    """Count incidents by type — used for dashboard KPIs."""
    db = _get_db()
    try:
        pipeline = [
            {"$group": {"_id": "$detectionType", "count": {"$sum": 1}}},
            {"$sort": {"_id": 1}}
        ]
        type_counts = {r["_id"]: r["count"] for r in db[INCIDENTS_COLLECTION].aggregate(pipeline)}
        open_count        = db[INCIDENTS_COLLECTION].count_documents({"state": "Open"})
        in_progress_count = db[INCIDENTS_COLLECTION].count_documents({"state": "InProgress"})
        recovered_count   = db[INCIDENTS_COLLECTION].count_documents({"state": "Recovered"})
        unknown_count     = db[INCIDENTS_COLLECTION].count_documents({"state": "Unknown"})
        obj_count         = db.object_events.count_documents({})
        return {
            "by_type":               type_counts,
            "open_incidents":        open_count,
            "in_progress_incidents": in_progress_count,
            "recovered_incidents":   recovered_count,
            "unknown_incidents":     unknown_count,
            "objects_unattended":    obj_count,
        }
    except Exception as e:
        logger.error(f"events_summary error: {e}")
        return {
            "by_type": {},
            "open_incidents": 0,
            "in_progress_incidents": 0,
            "recovered_incidents": 0,
            "unknown_incidents": 0,
            "objects_unattended": 0,
        }


# ─── Camera Zones Management ──────────────────────────────────────────────────

DEFAULT_SIGNAL_CONFIG: Dict[str, bool] = {
    "fall": True,
    "hand_sos": True,
    "pose_sos": True,
    "gesture": True,
    "object": True,
    "inactivity": False,
}


def _camera_match_query(cam_id: str) -> Dict[str, Any]:
    """Build a MongoDB filter matching a camera by code, id, name, position_note, or ObjectId."""
    cid = str(cam_id).strip()
    clauses: List[Dict[str, Any]] = [
        {"code": cid},
        {"id": cid},
        {"name": cid},
        {"position_note": cid},
    ]
    try:
        from bson import ObjectId
        if ObjectId.is_valid(cid):
            clauses.append({"_id": ObjectId(cid)})
    except Exception:
        pass
    return {"$or": clauses}


def _json_safe(value: Any) -> Any:
    """Recursively convert ObjectId, datetime, and numpy values into JSON-serializable primitives."""
    try:
        from bson import ObjectId
        if isinstance(value, ObjectId):
            return str(value)
    except Exception:
        pass
    if isinstance(value, datetime):
        return value.isoformat()
    try:
        import numpy as np
        if isinstance(value, np.integer):
            return int(value)
        if isinstance(value, np.floating):
            return float(value)
        if isinstance(value, np.ndarray):
            return [_json_safe(i) for i in value.tolist()]
    except Exception:
        pass
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(i) for i in value]
    return value


def _merge_signal_config(raw_cfg: Optional[Dict[str, Any]]) -> Dict[str, bool]:
    """Merge partial signal_config dict onto DEFAULT_SIGNAL_CONFIG."""
    res = dict(DEFAULT_SIGNAL_CONFIG)
    if not isinstance(raw_cfg, dict):
        return res
    for k, v in raw_cfg.items():
        if v is not None:
            res[k] = bool(v)
    if "hand_sos" in raw_cfg and raw_cfg["hand_sos"] is not None:
        res["hand_sos"] = bool(raw_cfg["hand_sos"])
        if "pose_sos" not in raw_cfg or raw_cfg["pose_sos"] is None:
            res["pose_sos"] = bool(raw_cfg["hand_sos"])
        if "gesture" not in raw_cfg or raw_cfg["gesture"] is None:
            res["gesture"] = bool(raw_cfg["hand_sos"])
    return res


def _resolve_camera_signal_config(db: Any, cam: Optional[Dict[str, Any]]) -> Dict[str, bool]:
    """Resolve effective signal_config for a camera document, falling back to cctv_buildings."""
    if not isinstance(cam, dict):
        return dict(DEFAULT_SIGNAL_CONFIG)

    cam_sig = cam.get("signal_config")
    if isinstance(cam_sig, dict) and len(cam_sig) > 0:
        return _merge_signal_config(cam_sig)

    building_id = cam.get("building_id")
    if building_id is not None:
        try:
            bldg_clauses: List[Dict[str, Any]] = [{"_id": building_id}, {"code": str(building_id)}]
            try:
                from bson import ObjectId
                if isinstance(building_id, str) and ObjectId.is_valid(building_id):
                    bldg_clauses.append({"_id": ObjectId(building_id)})
            except Exception:
                pass
            bldg_col = db["cctv_buildings"]
            bldg = bldg_col.find_one({"$or": bldg_clauses})
            if isinstance(bldg, dict):
                bldg_sig = bldg.get("signal_config")
                if isinstance(bldg_sig, dict) and len(bldg_sig) > 0:
                    return _merge_signal_config(bldg_sig)
        except Exception as e:
            logger.debug(f"Building signal_config fallback error for building_id={building_id}: {e}")

    return dict(DEFAULT_SIGNAL_CONFIG)


def update_camera_zones(cam_id: str, zones: list) -> bool:
    """Save or update active zones for a camera in MongoDB cctv_cameras."""
    try:
        db = _get_db()
        col = db["cctv_cameras"]
        existing = col.find_one(_camera_match_query(cam_id))
        if existing:
            res = col.update_one(
                {"_id": existing["_id"]},
                {"$set": {
                    "zones": _bson_safe(zones),
                    "updated_at": _utcnow()
                }}
            )
        else:
            res = col.update_one(
                {"code": cam_id},
                {"$set": {
                    "code": cam_id,
                    "name": cam_id,
                    "zones": _bson_safe(zones),
                    "status": "Active",
                    "created_at": _utcnow(),
                    "updated_at": _utcnow()
                }},
                upsert=True
            )
        logger.info(f"Updated zones for camera {cam_id}: {len(zones)} zones")
        return bool(res.acknowledged)
    except Exception as e:
        logger.error(f"Failed to update camera zones for {cam_id}: {e}")
        return False


def find_camera_zones(cam_id: str) -> Optional[List[Dict[str, Any]]]:
    """Return JSON-safe zones list if camera exists in MongoDB (including []), or None if not found."""
    if not cam_id:
        return None
    try:
        db = _get_db()
        col = db["cctv_cameras"]
        cam = col.find_one(_camera_match_query(cam_id))
        if not cam:
            return None
        zones = cam.get("zones")
        if isinstance(zones, list):
            return _json_safe(zones)
        return []
    except Exception as e:
        logger.debug(f"find_camera_zones error for {cam_id}: {e}")
        return None


def get_camera_zones(cam_id: str) -> list:
    """Retrieve saved zones (JSON-safe) for a camera from MongoDB cctv_cameras."""
    found = find_camera_zones(cam_id)
    return found if found is not None else []


def get_camera_signal_config(cam_id: str) -> Dict[str, bool]:
    """Retrieve signal_config (enabled/disabled incidents) for a camera from MongoDB cctv_cameras,
    falling back to its parent building in cctv_buildings when camera signal_config is null/unset.

    Defaults if neither camera nor building has signal_config configured:
      fall: True, hand_sos: True, pose_sos: True, gesture: True, object: True, inactivity: False
    """
    if not cam_id:
        return dict(DEFAULT_SIGNAL_CONFIG)
    try:
        db = _get_db()
        col = db["cctv_cameras"]
        cam = col.find_one(_camera_match_query(cam_id))
        if cam:
            return _resolve_camera_signal_config(db, cam)
    except Exception as e:
        logger.debug(f"get_camera_signal_config error for {cam_id}: {e}")
    return dict(DEFAULT_SIGNAL_CONFIG)


# ─── RTSP Crypto & Active Cameras Management ─────────────────────────────────

def encrypt_rtsp_url(plain_url: str, secret_hex: Optional[str] = None) -> Tuple[str, str]:
    """Encrypt a plain RTSP URL using AES-256-GCM for MongoDB.
    Returns (encrypted_b64, iv_b64).
    """
    if not plain_url:
        return "", ""
    secret = secret_hex or os.getenv("RTSP_SECRET", "")
    if not secret:
        raise ValueError("RTSP_SECRET is not configured in environment")
    if not is_valid_rtsp_secret_hex(secret):
        raise ValueError("RTSP_SECRET must be a 64-character hex string (32 bytes for AES-256-GCM)")
    if AESGCM is None:
        raise RuntimeError("cryptography package is required for AES-256-GCM encryption")
    key = bytes.fromhex(secret.strip())
    iv = os.urandom(12)  # Standard 96-bit nonce for AES-GCM
    aesgcm = AESGCM(key)
    ciphertext_with_tag = aesgcm.encrypt(iv, plain_url.encode("utf-8"), None)
    return base64.b64encode(ciphertext_with_tag).decode("utf-8"), base64.b64encode(iv).decode("utf-8")


def decrypt_rtsp_url(encrypted_b64: str, iv_b64: str, secret_hex: Optional[str] = None) -> str:
    """Decrypt an AES-256-GCM encrypted RTSP URL from MongoDB."""
    if not encrypted_b64 or not iv_b64:
        return ""
    try:
        secret = secret_hex or os.getenv("RTSP_SECRET", "")
        if not secret:
            logger.error("[decrypt_rtsp_url] RTSP_SECRET is not configured in environment")
            return ""
        key = bytes.fromhex(secret.strip())
        iv = base64.b64decode(iv_b64.strip())
        ciphertext_with_tag = base64.b64decode(encrypted_b64.strip())
        aesgcm = AESGCM(key)
        decrypted = aesgcm.decrypt(iv, ciphertext_with_tag, None)
        return decrypted.decode("utf-8")
    except Exception as e:
        logger.error(f"[decrypt_rtsp_url] Decryption failed: {e}")
        return ""


def get_active_cameras(cam_id: Optional[str] = None) -> List[Dict[str, Any]]:
    """Retrieve cameras configured to be active from MongoDB cctv_cameras.

    If cam_id is provided, retrieves that specific camera even if currently inactive (for testing).
    Decrypts their RTSP URL in-memory and returns a list of source dicts ready for pipeline.
    """
    cameras = []
    try:
        db = _get_db()
        col = db["cctv_cameras"]
        if cam_id:
            query = _camera_match_query(cam_id)
        else:
            # Active cameras only
            query = {"active": True}

        for doc in col.find(query):
            cam_code = doc.get("code") or str(doc.get("_id"))
            name = doc.get("name") or cam_code
            location = str(doc.get("position_note") or "").strip() or str(name).strip() or cam_code

            rtsp_url = ""
            if doc.get("rtsp_url_encrypted") and doc.get("rtsp_iv"):
                rtsp_url = decrypt_rtsp_url(doc["rtsp_url_encrypted"], doc["rtsp_iv"])
            elif doc.get("rtsp_url"):
                rtsp_url = doc.get("rtsp_url")

            # Only include cameras with a valid stream path
            if not rtsp_url:
                logger.debug(f"[get_active_cameras] Skipped {cam_code}: no valid RTSP URL")
                continue

            raw_zones = doc.get("zones")
            zones = _json_safe(raw_zones) if isinstance(raw_zones, list) else []
            signal_config = _resolve_camera_signal_config(db, doc)
            cameras.append({
                "id": cam_code,
                "code": cam_code,
                "name": name,
                "location": location,
                "path": rtsp_url,
                "rtsp_url": rtsp_url,
                "zones": zones,
                "signal_config": signal_config,
                "enabled": True,
            })
        logger.info(f"Loaded {len(cameras)} camera(s) from MongoDB cctv_cameras (filter={cam_id!r})")
    except Exception as e:
        logger.error(f"Failed to fetch cameras from DB: {e}")
    return cameras



_CACHE_URL_FIELDS = ("path", "rtsp_url")


def save_camera_cache(cameras: List[Dict[str, Any]], path: Path) -> bool:
    """Persist the last good camera list so workers can start during a DB outage.

    Stream URLs carry camera credentials, so they are stored AES-GCM encrypted
    with RTSP_SECRET (never in plain text). Without a valid secret nothing is
    written.
    """
    import json as _json
    entries = []
    try:
        for cam in cameras:
            entry = {k: v for k, v in cam.items() if k not in _CACHE_URL_FIELDS}
            enc, iv = encrypt_rtsp_url(cam.get("path") or cam.get("rtsp_url") or "")
            entry["rtsp_url_encrypted"], entry["rtsp_iv"] = enc, iv
            entries.append(_json_safe(entry))
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(_json.dumps({"saved_at": _utcnow().isoformat(), "cameras": entries}), encoding="utf-8")
        os.chmod(tmp, 0o600)
        tmp.replace(path)
        return True
    except Exception as e:
        logger.warning(f"Camera cache not saved: {e}")
        return False


def load_camera_cache(path: Path, cam_id: Optional[str] = None) -> List[Dict[str, Any]]:
    """Load cameras saved by `save_camera_cache` (decrypting their URLs)."""
    import json as _json
    try:
        data = _json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return []
    cameras = []
    for entry in data.get("cameras", []):
        if cam_id and cam_id not in (entry.get("code"), entry.get("id")):
            continue
        try:
            url = decrypt_rtsp_url(entry["rtsp_url_encrypted"], entry["rtsp_iv"])
        except Exception as e:
            logger.warning(f"Cached camera {entry.get('code')} could not be decrypted: {e}")
            continue
        cam = {k: v for k, v in entry.items() if k not in ("rtsp_url_encrypted", "rtsp_iv")}
        cam["path"] = cam["rtsp_url"] = url
        cameras.append(cam)
    return cameras


def update_camera_status(cam_id: str, status: str, error_msg: Optional[str] = None) -> bool:
    """Update camera running status in MongoDB cctv_cameras (e.g. 'online', 'offline', 'error')."""
    try:
        db = _get_db()
        col = db["cctv_cameras"]
        update_data: Dict[str, Any] = {
            "status": status,
            "updated_at": _utcnow()
        }
        if status == "online":
            update_data["rtsp_verified_at"] = _utcnow()
        if error_msg:
            update_data["retry_state.closed_reason"] = error_msg
            update_data["retry_state.last_attempt_at"] = _utcnow()

        res = col.update_one(
            _camera_match_query(cam_id),
            {"$set": update_data}
        )
        return bool(res.matched_count > 0)
    except Exception as e:
        logger.error(f"Failed to update camera status for {cam_id}: {e}")
        return False



def update_camera_ai_heartbeat(cam_id: str, status: str, info: Optional[Dict[str, Any]] = None) -> bool:
    """[PROD] Record AI-worker liveness on cctv_cameras without touching the
    backend-owned `status` field.

    Fields: ai_status ('online' | 'degraded' | 'offline'), ai_heartbeat_at, ai_info.
    A dashboard / alert job should flag cameras whose ai_heartbeat_at is stale
    (e.g. > 2 min) or ai_status != 'online'.
    """
    try:
        col = _get_db()["cctv_cameras"]
        update_data: Dict[str, Any] = {"ai_status": status, "ai_heartbeat_at": _utcnow()}
        if info is not None:
            update_data["ai_info"] = _bson_safe(info)
        res = col.update_one(
            _camera_match_query(cam_id),
            {"$set": update_data},
        )
        return bool(res.matched_count > 0)
    except Exception as e:
        logger.warning(f"Failed to update AI heartbeat for {cam_id}: {e}")
        return False


# ─── Health check ─────────────────────────────────────────────────────────────

def ping() -> bool:
    """Quiet connectivity probe used by db_outbox (no log line on success)."""
    try:
        _get_client().admin.command("ping")
        return True
    except Exception:
        return False


def health_check() -> bool:
    try:
        _get_client().admin.command("ping")
        logger.info("MongoDB connection healthy")
        return True
    except Exception as e:
        logger.error(f"MongoDB health check failed: {e}")
        return False


# ─── Startup ──────────────────────────────────────────────────────────────────
# [PROD] Indexes are ensured lazily on first write via `_get_db(ensure_indexes=True)`
# so importing `database` never blocks or opens network connections at import time.


def register_or_update_camera(
    code: str,
    rtsp_url: str,
    name: Optional[str] = None,
    position_note: Optional[str] = None,
    encrypt: bool = True,
    active: bool = True
) -> bool:
    """Insert or update camera in cctv_cameras collection."""
    try:
        db = _get_db()
        col = db["cctv_cameras"]
        doc: Dict[str, Any] = {
            "code": code,
            "name": name or code,
            "position_note": position_note or (name or code),
            "active": active,
            "updated_at": _utcnow()
        }
        if encrypt:
            enc, iv = encrypt_rtsp_url(rtsp_url)
            doc["rtsp_url_encrypted"] = enc
            doc["rtsp_iv"] = iv
            doc["rtsp_url"] = None
        else:
            doc["rtsp_url"] = rtsp_url
            doc["rtsp_url_encrypted"] = None
            doc["rtsp_iv"] = None

        col.update_one({"code": code}, {"$set": doc}, upsert=True)
        return True
    except Exception as e:
        logger.error(f"Failed to register camera {code}: {e}")
        return False


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Database & RTSP Security CLI Utilities")
    parser.add_argument("--encrypt", type=str, help="Encrypt a plain RTSP URL using RTSP_SECRET")
    parser.add_argument("--decrypt", nargs=2, metavar=("ENC_B64", "IV_B64"), help="Decrypt an RTSP URL using ENC_B64 and IV_B64")
    parser.add_argument("--list-cams", action="store_true", help="List active cameras from MongoDB")
    parser.add_argument("--add-cam", action="store_true", help="Register/Update a camera in MongoDB cctv_cameras")
    parser.add_argument("--code", type=str, help="Camera code (e.g. CAM_01)")
    parser.add_argument("--url", type=str, help="RTSP URL")
    parser.add_argument("--name", type=str, default="", help="Camera display name")
    parser.add_argument("--plain", action="store_true", help="Store RTSP URL as plaintext without AES encryption")

    args = parser.parse_args()

    if args.encrypt:
        enc, iv = encrypt_rtsp_url(args.encrypt)
        print("\n[OK] [AES-256-GCM Encrypted Successfully]")
        print(f"rtsp_url_encrypted : \"{enc}\"")
        print(f"rtsp_iv            : \"{iv}\"")
        print("\nExample MongoDB update/insert snippet:")
        print(f'{{"$set": {{"rtsp_url_encrypted": "{enc}", "rtsp_iv": "{iv}"}}}}')

    elif args.decrypt:
        dec = decrypt_rtsp_url(args.decrypt[0], args.decrypt[1])
        print(f"\nDecrypted RTSP URL: {dec}")

    elif args.list_cams:
        cams = get_active_cameras()
        print(f"\nFound {len(cams)} active camera(s) in MongoDB:")
        for c in cams:
            print(f" - [{c.get('code')}] {c.get('name')} | Path: {mask_url(c.get('path'))} | Active: {c.get('active', True)}")

    elif args.add_cam:
        if not args.code or not args.url:
            print("[ERROR] --code and --url are required when using --add-cam")
            sys.exit(1)
        ok = register_or_update_camera(
            code=args.code,
            rtsp_url=args.url,
            name=args.name or args.code,
            encrypt=not args.plain,
            active=True
        )
        if ok:
            mode_str = "plaintext" if args.plain else "AES-256-GCM encrypted"
            print(f"[OK] Camera '{args.code}' saved to MongoDB successfully ({mode_str}).")
        else:
            print(f"[ERROR] Failed to save camera '{args.code}'. Check log for details.")
    else:
        parser.print_help()