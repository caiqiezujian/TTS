"""Small stderr progress reporter, including heartbeats during blocking work."""
from __future__ import annotations

import math
import sys
import threading
import time


class Progress:
    """Keep the most recent phase visible without adding audio dependencies.

    Updates are throttled unless the phase changes or ``force=True``. A single
    daemon thread also repeats the current state while a file read, checksum,
    import or worker takes longer than the configured interval. A heartbeat
    indicates that the parent is alive, not that a worker made new progress.
    """

    def __init__(self, interval_seconds=5.0):
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread = None
        self._started = time.monotonic()
        self._last_print = self._started
        self._stage = None
        self._message = ""
        self.set_interval(interval_seconds)

    def set_interval(self, seconds):
        if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("runtime.progress_interval_seconds must be a positive finite number")
        with self._lock:
            self._interval = float(seconds)
        self._wake.set()

    def __enter__(self):
        self._thread = threading.Thread(target=self._heartbeat, name="add-back-progress", daemon=True)
        self._thread.start()
        return self

    def _print(self, now):
        # Called under the lock so updates and heartbeat lines cannot interleave.
        print(f"[{self._stage}] {self._message}; elapsed={now - self._started:.1f}s",
              file=sys.stderr, flush=True)
        self._last_print = now

    def __call__(self, stage, message, *, force=False):
        with self._lock:
            now = time.monotonic()
            changed = stage != self._stage
            self._stage, self._message = stage, message
            if force or changed or now - self._last_print >= self._interval:
                self._print(now)

    def _heartbeat(self):
        while not self._stop.is_set():
            with self._lock:
                delay = (self._interval if self._stage is None else
                         max(0.001, self._interval - (time.monotonic() - self._last_print)))
            self._wake.wait(delay)
            self._wake.clear()
            if self._stop.is_set():
                break
            with self._lock:
                now = time.monotonic()
                if self._stage is not None and now - self._last_print >= self._interval:
                    self._print(now)

    def __exit__(self, *args):
        self._stop.set()
        self._wake.set()
        self._thread.join(timeout=1.0)
