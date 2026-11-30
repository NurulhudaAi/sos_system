"""
security.py — dependency-free helpers for API auth, SSRF protection,
snapshot URL signing, and secret/path validation.

Kept separate from model_server.py so they can be unit-tested without
loading YOLO / MediaPipe models.
"""
import hashlib
import hmac
import ipaddress
import os
import re
import socket
from pathlib import Path
from typing import List, Optional
from urllib.parse import urlparse, urlencode, parse_qsl, urlunparse

API_KEY_HEADER = "X-API-Key"
STREAM_SCHEMES = ("rtsp", "rtsps", "http", "https")
PLACEHOLDER_SECRETS = {
    "",
    "your_service_auth_token_here",
    "your_32_character_hex_or_secret_here",
    "sos-system-secret-key",
}
BLOCKED_METADATA_HOSTS = {
    "metadata.google.internal",
    "metadata",
    "169.254.169.254",
    "100.100.100.200",
    "fd00:ec2::254",
}
_HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")


def is_production() -> bool:
    return os.getenv("APP_ENV", "development").strip().lower() == "production"


def is_valid_rtsp_secret_hex(secret: Optional[str]) -> bool:
    """AES-256-GCM requires a 32-byte key (64 hexadecimal characters)."""
    if not secret or not isinstance(secret, str):
        return False
    return bool(_HEX64_RE.match(secret.strip()))


def expected_api_key() -> str:
    """Shared secret for model-server API calls (empty = not configured)."""
    key = os.getenv("AI_SERVICE_KEY", "").strip()
    if key in PLACEHOLDER_SECRETS:
        return ""
    return key


def check_api_key(
    provided: Optional[str],
    expected: Optional[str] = None,
    production: Optional[bool] = None,
) -> bool:
    """Constant-time API key comparison.

    - In production: fails CLOSED if AI_SERVICE_KEY is missing/placeholder.
    - In development: allows unauthenticated local calls only when AI_SERVICE_KEY is unset.
    """
    expected = expected_api_key() if expected is None else expected
    production = is_production() if production is None else production
    if not expected:
        return not production
    if not provided:
        return False
    return hmac.compare_digest(str(provided).encode(), str(expected).encode())


def auth_headers() -> dict:
    """Headers a client (pipeline worker) must send to the model server."""
    key = expected_api_key()
    return {API_KEY_HEADER: key} if key else {}


def _is_blocked_ip(ip_str: str, allow_private_lan: bool = True) -> bool:
    """Check whether a literal or resolved IP is dangerous (SSRF guard).

    Blocks loopback (127.0.0.0/8, ::1), link-local / cloud metadata (169.254.0.0/16,
    fe80::/10), unspecified (0.0.0.0), multicast, and reserved ranges.
    Private RFC1918 LAN IPs (10/8, 172.16/12, 192.168/16) are allowed ONLY when
    `allow_private_lan=True` (e.g. trusted camera records from MongoDB, since
    physical CCTV cameras usually sit on private VLANs).
    """
    try:
        ip = ipaddress.ip_address(ip_str)
    except ValueError:
        return True
    if (
        ip.is_loopback
        or ip.is_link_local
        or ip.is_unspecified
        or ip.is_multicast
        or ip.is_reserved
    ):
        return True
    if ip.is_private and not allow_private_lan:
        return True
    return False


def is_allowed_frame_source(
    src: Optional[str],
    production: Optional[bool] = None,
    from_query_param: bool = False,
    allow_private_lan: bool = True,
    resolve_dns: bool = False,
) -> bool:
    """Validate a video source before passing it to OpenCV.

    - Blocks local file reads in production (`file://` or bare paths).
    - Blocks arbitrary `?source=` query overrides in production unless
      `ALLOW_CUSTOM_FRAME_SOURCE=true` is explicitly set.
    - Blocks cloud metadata endpoints (169.254.169.254, metadata.google.internal),
      loopback (127.0.0.1, localhost), and link-local addresses in production.
    """
    if not src or not isinstance(src, str):
        return False
    src = src.strip()
    if not src or src.startswith("-"):
        return False
    production = is_production() if production is None else production

    if from_query_param and production:
        allow_override = os.getenv("ALLOW_CUSTOM_FRAME_SOURCE", "false").strip().lower() in ("1", "true", "yes")
        if not allow_override:
            return False

    parsed = urlparse(src)
    scheme = parsed.scheme.lower()

    if scheme in ("", "file"):
        return not production

    if scheme not in STREAM_SCHEMES:
        return False

    host = (parsed.hostname or "").strip().lower()
    if not host:
        return False

    if host in BLOCKED_METADATA_HOSTS:
        return False

    if production and host in ("localhost", "localhost.localdomain"):
        return False

    # Literal IP check
    try:
        ipaddress.ip_address(host)
        if production and _is_blocked_ip(host, allow_private_lan=allow_private_lan and not from_query_param):
            return False
        if not production and host == "169.254.169.254":
            return False
        return True
    except ValueError:
        pass

    # Optional DNS resolution check against DNS-rebinding / internal hostnames
    if resolve_dns and production:
        try:
            infos = socket.getaddrinfo(host, parsed.port or 80, proto=socket.IPPROTO_TCP)
            if not infos:
                return False
            for info in infos:
                addr = info[4][0]
                if _is_blocked_ip(addr, allow_private_lan=allow_private_lan and not from_query_param):
                    return False
        except Exception:
            return False

    return True


def sign_snapshot_filename(filename: str, secret: Optional[str] = None) -> str:
    """Generate deterministic HMAC-SHA256 hex tag (32 chars) for a snapshot filename."""
    key = expected_api_key() if secret is None else secret
    if not key or not filename:
        return ""
    return hmac.new(key.encode("utf-8"), filename.encode("utf-8"), hashlib.sha256).hexdigest()[:32]


def verify_snapshot_access(
    filename: str,
    sig: Optional[str] = None,
    api_key: Optional[str] = None,
    protect: Optional[bool] = None,
) -> bool:
    """Verify access to `/snapshot/{filename}`.

    When `PROTECT_SNAPSHOTS=true` (and `AI_SERVICE_KEY` is configured), requires either
    a valid `?sig=<hmac>` query token or a valid `X-API-Key` header.
    """
    if protect is None:
        protect = os.getenv("PROTECT_SNAPSHOTS", "false").strip().lower() in ("1", "true", "yes")
    if not protect:
        return True
    key = expected_api_key()
    if not key:
        return not is_production()
    if api_key and hmac.compare_digest(str(api_key).encode(), key.encode()):
        return True
    expected_sig = sign_snapshot_filename(filename, secret=key)
    if sig and expected_sig and hmac.compare_digest(str(sig).encode(), expected_sig.encode()):
        return True
    return False


def append_snapshot_sig(url: str, filename: str, secret: Optional[str] = None) -> str:
    """Append `?sig=<hmac>` to a snapshot URL when AI_SERVICE_KEY is set."""
    sig = sign_snapshot_filename(filename, secret=secret)
    if not sig or not url:
        return url
    parsed = urlparse(url)
    q = dict(parse_qsl(parsed.query, keep_blank_values=True))
    q["sig"] = sig
    return urlunparse(parsed._replace(query=urlencode(q)))


def cors_origins() -> List[str]:
    raw = os.getenv("CORS_ORIGINS", "*").strip()
    origins = [o.strip() for o in raw.split(",") if o.strip()]
    return origins or ["*"]


def safe_child_path(root: Path, filename: str) -> Optional[Path]:
    """Resolve root/filename and make sure it stays inside root (no '..')."""
    if not filename or "/" in filename or "\\" in filename or "\x00" in filename:
        return None
    try:
        root_r = root.resolve()
        p = (root_r / filename).resolve()
        if p == root_r or not p.is_relative_to(root_r):
            return None
        return p
    except Exception:
        return None


def mask_url(url: Optional[str]) -> str:
    """Hide credentials in stream/webhook URLs before logging, storing, or returning."""
    if not url:
        return ""
    s = str(url).strip()
    try:
        u = urlparse(s)
        if u.username or u.password:
            host = u.hostname or ""
            if u.port:
                host += f":{u.port}"
            q = f"?{u.query}" if u.query else ""
            return f"{u.scheme}://***@{host}{u.path}{q}"
    except Exception:
        pass
    # Fallback regex in case of malformed URL characters in password
    return re.sub(r"([a-zA-Z][a-zA-Z0-9+.-]*://)([^/@\s]+@)", r"\1***@", s)
