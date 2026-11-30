#!/usr/bin/env python3
"""
vlc_stream.py
VLCStreamManager — converts an RTSP stream / video file into an HTTP stream
that OpenCV can read via localhost (127.0.0.1).
"""
import os
import subprocess
import time
import logging
import socket
import shutil
from pathlib import Path
from typing import Optional
from security import mask_url

ROOT = Path(__file__).resolve().parent
logger = logging.getLogger(__name__)


def _free_port(default: int, host: str = "127.0.0.1") -> int:
    """Find a free port on the given interface."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind((host, default))
            return default
        except OSError:
            s.bind((host, 0))
            return s.getsockname()[1]


class VLCStreamManager:
    """
    Launch VLC in the background to transcode:
    - RTSP camera  → HTTP MJPEG stream (bound to 127.0.0.1 by default)
    - video file  → HTTP MJPEG stream
    and return the URL for OpenCV to open.
    """

    def __init__(
        self,
        src:       str,
        width:     int = 1280,
        height:    int = 720,
        fps:       int = 10,
        port:      int = 8081,
        bind_host: Optional[str] = None,
    ):
        self.src       = str(src).strip()
        self.width     = int(width)
        self.height    = int(height)
        self.fps       = int(fps)
        # [SECURITY] Bind loopback only unless explicitly overridden via VLC_BIND_HOST
        self.bind_host = bind_host or os.getenv("VLC_BIND_HOST", "127.0.0.1")
        self.port      = _free_port(port, host=self.bind_host)
        self._proc: Optional[subprocess.Popen] = None
        self._log_fh = None
        self._log_path = ROOT / "logs" / f"vlc_{self.port}.log"

    # ─── Build VLC command ────────────────────────────────────────────────────

    def _build_cmd(self) -> list:
        if not self.src or self.src.startswith("-"):
            raise ValueError("Invalid VLC input source (cannot be empty or start with '-')")

        sout = (
            f"#transcode{{vcodec=MJPG,vb=4000,scale=1,"
            f"width={self.width},height={self.height},fps={self.fps},"
            f"acodec=none}}"
            f":std{{access=http,mux=mpjpeg,dst={self.bind_host}:{self.port}/}}"
        )

        src_path = Path(self.src)
        input_src = str(src_path.resolve()) if src_path.exists() else self.src

        vlc_bin = "/Applications/VLC.app/Contents/MacOS/VLC"
        if not Path(vlc_bin).exists():
            vlc_bin = shutil.which("cvlc") or shutil.which("vlc") or "vlc"

        cmd = [
            vlc_bin, "-I", "dummy",
            "--no-audio",
            "--repeat",
            "--input-repeat=65535",
            "--no-video-title-show",
            f"--sout={sout}",
            "--sout-keep",
            "--",
            input_src,
        ]
        return cmd

    # ─── Start / Stop ─────────────────────────────────────────────────────────

    def start(self, wait: float = 3.0) -> str:
        """Start VLC and return the URL for OpenCV."""
        cmd = self._build_cmd()
        safe_cmd_str = " ".join(mask_url(part) for part in cmd)
        logger.info(f"[VLC] Starting: {safe_cmd_str}")

        # [FIX] Write stderr to a truncated file instead of an unread PIPE so
        # VLC never deadlocks once 64 KB of decoder warnings accumulate.
        self._log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_fh = open(self._log_path, "wb")

        try:
            self._proc = subprocess.Popen(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=self._log_fh,
            )
        except FileNotFoundError:
            self._close_log()
            raise RuntimeError(
                "VLC is not installed — install it with: brew install vlc (macOS) or apt install vlc-bin (Linux)"
            )

        time.sleep(wait)

        if self._proc.poll() is not None:
            self._close_log()
            error_msg = "unknown error"
            try:
                if self._log_path.exists():
                    error_msg = mask_url(self._log_path.read_text(encoding="utf-8", errors="ignore")) or error_msg
            except Exception:
                pass
            raise RuntimeError(
                f"VLC exited early (exit code {self._proc.returncode})\n"
                f"Error: {error_msg[:500]}"
            )

        url = f"http://127.0.0.1:{self.port}/"
        logger.info(f"[VLC] Stream ready: {url}")
        return url

    def _close_log(self):
        if self._log_fh is not None:
            try:
                self._log_fh.close()
            except Exception:
                pass
            self._log_fh = None

    def stop(self):
        """Stop VLC."""
        if self._proc and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.kill()
            logger.info("[VLC] Stopped")
        self._proc = None
        self._close_log()

    def is_alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def restart(self) -> str:
        """Restart VLC and return the new URL."""
        logger.warning("[VLC] Restarting...")
        self.stop()
        return self.start()

    # ─── Health check ─────────────────────────────────────────────────────────

    def health_check(self) -> bool:
        """Check whether the stream is still responding."""
        import urllib.request
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/", timeout=3):
                return True
        except Exception:
            return False

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *_):
        self.stop()
