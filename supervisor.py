"""
supervisor.py — keeps one worker process per camera alive.

Before: main.py started one multiprocessing.Process per camera and only
waited for ALL of them to die. A single camera worker exiting (e.g. after
~55 s of RTSP stall) was never restarted, so that camera silently stopped
being monitored while Docker's `restart: unless-stopped` never triggered.

Now: live sources (RTSP / HTTP / VLC, or looping files) are restarted with
exponential backoff. Finite video files are run once.
A heartbeat file is written every loop so Docker can health-check the
pipeline container.
"""
import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger("supervisor")


def is_restartable(source: Dict[str, Any]) -> bool:
    """Live streams and looping files should run forever; plain files run once."""
    path = str(source.get("path", ""))
    if source.get("loop"):
        return True
    try:
        if Path(path).is_file():
            return False
    except Exception:
        pass
    return True


def source_cam_id(source: Dict[str, Any]) -> str:
    """Camera id a worker runs with (main.run_source passes this as cam_id)."""
    if "cam_id" in source:
        return source.get("cam_id") or ""
    return source.get("code") or source.get("id") or ""


def worker_key(source: Dict[str, Any]) -> str:
    """Name a worker uses for its heartbeat file and outbox.

    The worker and the supervisor must derive it the same way. They used to
    differ (worker: cam_id or location; supervisor: id or code or location),
    so with --dir sources (id="cam_N", cam_id="") the supervisor never saw a
    heartbeat and killed a healthy worker every hang timeout.
    """
    return source_cam_id(source) or source.get("location", "") or "default"


def write_heartbeat(path: Path, payload: Dict[str, Any]) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, default=str))
        os.replace(tmp, path)
    except Exception as e:  # never let heartbeat IO kill the supervisor
        logger.debug(f"heartbeat write failed: {e}")


class _Worker:
    def __init__(self, source: Dict[str, Any]):
        self.source = source
        self.proc = None
        self.started_at = 0.0
        self.restarts = 0
        self.next_start_at = 0.0
        self.backoff = 0.0
        self.finished = False


class WorkerSupervisor:
    """
    spawn_fn(source) -> process-like object with start(), is_alive(), terminate(),
    join(timeout), exitcode. Injected so this class can be unit-tested.
    """

    def __init__(
        self,
        sources: List[Dict[str, Any]],
        spawn_fn: Callable[[Dict[str, Any]], Any],
        heartbeat_path: Optional[Path] = None,
        min_backoff: float = 5.0,
        max_backoff: float = 300.0,
        stable_after: float = 600.0,
        on_worker_exit: Optional[Callable[[Dict[str, Any], Optional[int], bool], None]] = None,
        clock: Callable[[], float] = time.time,
        worker_heartbeat_fn: Optional[Callable[[Dict[str, Any]], Optional[Path]]] = None,
        hang_after: float = 180.0,
    ):
        self.workers = [_Worker(s) for s in sources]
        self.spawn_fn = spawn_fn
        self.heartbeat_path = heartbeat_path
        self.min_backoff = min_backoff
        self.max_backoff = max_backoff
        self.stable_after = stable_after
        self.on_worker_exit = on_worker_exit
        self.clock = clock
        self.worker_heartbeat_fn = worker_heartbeat_fn
        self.hang_after = hang_after
        self._stopping = False

    def _is_hung(self, w: "_Worker", now: float) -> bool:
        """Watchdog: alive process whose heartbeat file hasn't moved for hang_after s.
        (A stalled stream makes the worker exit by itself after ~55 s, so a much
        older heartbeat means the process is genuinely stuck.)"""
        if not self.worker_heartbeat_fn or now - w.started_at < self.hang_after:
            return False
        try:
            hb = self.worker_heartbeat_fn(w.source)
            if hb is None:
                return False
            last = hb.stat().st_mtime if hb.exists() else w.started_at
            return now - max(last, w.started_at) > self.hang_after
        except Exception:
            return False

    # ── lifecycle ───────────────────────────────────────────────────────
    def _start(self, w: _Worker) -> None:
        w.proc = self.spawn_fn(w.source)
        w.proc.start()
        w.started_at = self.clock()

    def start_all(self) -> None:
        for w in self.workers:
            self._start(w)

    def poll_once(self) -> bool:
        """Check all workers once. Returns True while there is still work to supervise."""
        now = self.clock()
        for w in self.workers:
            if w.finished:
                continue
            if w.proc is not None and w.proc.is_alive():
                if not self._is_hung(w, now):
                    continue
                print(f"[supervisor] [ERROR] {w.source.get('id', '?')} heartbeat stale > {self.hang_after:.0f}s "
                      f"— killing hung worker")
                try:
                    w.proc.terminate()
                    w.proc.join(5)
                    if w.proc.is_alive() and hasattr(w.proc, "kill"):
                        w.proc.kill()
                        w.proc.join(2)
                except Exception:
                    pass
                if w.proc.is_alive():
                    continue

            if w.proc is not None:
                # Worker just exited
                exitcode = getattr(w.proc, "exitcode", None)
                restartable = is_restartable(w.source) and not self._stopping
                sid = w.source.get("id", "?")
                if self.on_worker_exit:
                    try:
                        self.on_worker_exit(w.source, exitcode, restartable)
                    except Exception as e:
                        logger.warning(f"on_worker_exit hook failed: {e}")
                w.proc = None
                if not restartable:
                    w.finished = True
                    print(f"[supervisor] {sid} finished (exit={exitcode})")
                    continue
                ran_for = now - w.started_at
                if ran_for >= self.stable_after:
                    w.backoff = self.min_backoff  # it was healthy for a while → reset
                else:
                    w.backoff = min(self.max_backoff, max(self.min_backoff, w.backoff * 2 or self.min_backoff))
                w.next_start_at = now + w.backoff
                print(f"[supervisor] [WARN] {sid} exited (exit={exitcode}, ran {ran_for:.0f}s) "
                      f"— restarting in {w.backoff:.0f}s")

            if now >= w.next_start_at:
                w.restarts += 1
                print(f"[supervisor] restarting {w.source.get('id', '?')} (restart #{w.restarts})")
                try:
                    self._start(w)
                except Exception as e:
                    w.backoff = min(self.max_backoff, max(self.min_backoff, w.backoff * 2))
                    w.next_start_at = now + w.backoff
                    print(f"[supervisor] [ERROR] failed to start {w.source.get('id', '?')}: {e}")
        self.heartbeat()
        return any(not w.finished for w in self.workers)

    def heartbeat(self) -> None:
        if not self.heartbeat_path:
            return
        write_heartbeat(self.heartbeat_path, {
            "ts": self.clock(),
            "workers": [
                {
                    "id": w.source.get("id"),
                    "alive": bool(w.proc is not None and w.proc.is_alive()),
                    "restarts": w.restarts,
                    "finished": w.finished,
                }
                for w in self.workers
            ],
        })

    def stop(self, timeout: float = 10.0) -> None:
        self._stopping = True
        for w in self.workers:
            if w.proc is not None and w.proc.is_alive():
                w.proc.terminate()
        deadline = self.clock() + timeout
        for w in self.workers:
            if w.proc is not None:
                try:
                    w.proc.join(max(0.0, deadline - self.clock()))
                except Exception:
                    pass

    def run(self, interval: float = 5.0) -> None:
        self.start_all()
        while self.poll_once():
            time.sleep(interval)
        print("[supervisor] All workers finished")
