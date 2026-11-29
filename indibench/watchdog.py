"""Know what a long run is doing, and where it is stuck.

Three mechanisms, all on by default:

* **Heartbeat.** Every ``run.heartbeat`` seconds (default 60) of a step that is still running,
  one log line says what is happening: which task, which batch, how many prompts, the token
  budget, tokens generated so far (hf backend), which sample is being scored, and for how long.
* **Stall dump.** If nothing has progressed for ``run.stall_timeout`` seconds (default 600), the
  Python stack of every thread is written to ``run.log``. This uses :mod:`faulthandler`, which
  runs in C and works even when the main thread is stuck inside C code that holds the GIL
  (CUDA kernels, huge-integer arithmetic). The heartbeat then points to the dump.
* **On demand.** ``kill -USR1 <pid>`` writes the stacks of all threads to ``run.log`` at any time
  (the PID is printed when the run starts).

Code reports progress through the module-level :data:`activity` object, e.g.::

    with activity.step("generate", "batch 3: 64 prompts, max_new_tokens 2048"):
        ...                      # activity.tokens(n) / activity.touch() as work progresses
"""
from __future__ import annotations

import contextlib
import faulthandler
import logging
import os
import signal
import sys
import threading
import time
import traceback
from typing import Iterator, Optional

from indibench.utils import fmt_duration

log = logging.getLogger("indibench")


class Activity:
    """What the run is doing right now. Cheap to update from any thread."""

    def __init__(self):
        self.task: str = ""
        self.stage: str = "idle"
        self.detail: str = ""
        self.started: float = time.time()
        self.last_progress: float = time.time()
        self.done: int = 0
        self.total: int = 0
        self.tok: int = 0
        self.tok_budget: int = 0
        self._arm = None              # callback that re-arms the stall timer
        self._last_arm = 0.0

    # ------------------------------------------------------------------ updates
    def set_task(self, name: str, total: int = 0) -> None:
        self.task, self.total, self.done = name, total, 0
        self.touch()

    def progress(self, done: int) -> None:
        self.done = done
        self.touch()

    def tokens(self, n: int, budget: Optional[int] = None) -> None:
        self.tok = n
        if budget:
            self.tok_budget = budget
        self.touch()

    def touch(self) -> None:
        now = time.time()
        if self._arm and now - self._last_arm > 2:     # re-arm the stall timer at most every 2 s
            self._last_arm = now
            self._arm()
        self.last_progress = now

    @contextlib.contextmanager
    def step(self, stage: str, detail: str = "") -> Iterator["Activity"]:
        prev = (self.stage, self.detail, self.started, self.tok, self.tok_budget)
        self.stage, self.detail, self.started = stage, detail, time.time()
        self.tok, self.tok_budget = 0, 0
        log.debug("[%s] %s started: %s", self.task, stage, detail)
        self.touch()
        try:
            yield self
        finally:
            took = time.time() - self.started
            log.debug("[%s] %s finished in %s", self.task, stage, fmt_duration(took))
            self.stage, self.detail, self.started, self.tok, self.tok_budget = prev
            self.touch()

    # ------------------------------------------------------------------ reporting
    def describe(self) -> str:
        now = time.time()
        s = f"[{self.task or '-'}] {self.stage}"
        if self.detail:
            s += f": {self.detail}"
        if self.tok_budget:
            s += f" — {self.tok}/{self.tok_budget} tokens generated"
        s += f" — {fmt_duration(now - self.started)} in this step"
        if self.total:
            s += f"; {self.done}/{self.total} samples done"
        idle = now - self.last_progress
        if idle > 30:
            s += f"; no progress for {fmt_duration(idle)}"
        return s


activity = Activity()


def thread_stacks() -> str:
    """Python stack of every thread, most recent call last."""
    names = {t.ident: t.name for t in threading.enumerate()}
    out = []
    for tid, frame in sys._current_frames().items():
        out.append(f"--- thread {names.get(tid, tid)} ---\n" + "".join(traceback.format_stack(frame)))
    return "\n".join(out)


class Watchdog:
    """Heartbeat thread + faulthandler-based stall dump + SIGUSR1 handler."""

    def __init__(self, log_path: Optional[str], heartbeat: float = 60, stall_timeout: float = 600):
        self.log_path, self.heartbeat, self.stall_timeout = log_path, heartbeat, stall_timeout
        self._stop = threading.Event()
        self._fh = None
        self._dumped_for: Optional[float] = None
        self._thread: Optional[threading.Thread] = None

    def start(self) -> "Watchdog":
        if self.log_path:
            try:
                self._fh = open(self.log_path, "a", buffering=1, encoding="utf-8")
            except OSError:
                self._fh = None
        out = self._fh or sys.stderr
        if hasattr(signal, "SIGUSR1"):
            try:
                faulthandler.register(signal.SIGUSR1, file=out, all_threads=True, chain=False)
            except (RuntimeError, ValueError, AttributeError):  # not main thread / unsupported
                pass
        if self.stall_timeout and self.stall_timeout > 0:
            activity._arm = self._arm
            self._arm()
        if self.heartbeat and self.heartbeat > 0:
            self._thread = threading.Thread(target=self._loop, name="indibench-heartbeat", daemon=True)
            self._thread.start()
        return self

    def _arm(self) -> None:
        """(Re)start the C-level timer: if not re-armed within stall_timeout, dump all stacks."""
        try:
            faulthandler.dump_traceback_later(self.stall_timeout, repeat=False, file=self._fh or sys.stderr)
        except Exception:
            pass

    def _loop(self) -> None:
        last_beat = 0.0
        tick = min(5.0, max(0.1, min(self.heartbeat or 5, self.stall_timeout or 5) / 4))
        while not self._stop.wait(tick):
            now = time.time()
            busy = activity.stage not in ("idle",) and now - activity.started >= self.heartbeat
            if busy and now - last_beat >= self.heartbeat:
                log.info("still working %s", activity.describe())
                last_beat = now
            idle = now - activity.last_progress
            if self.stall_timeout and idle >= self.stall_timeout and self._dumped_for != activity.last_progress:
                self._dumped_for = activity.last_progress
                where = self.log_path or "stderr"
                log.warning("No progress for %s — %s. Stack traces of all threads were written to %s; the "
                            "innermost indibench/transformers/sympy frames show where it is stuck.",
                            fmt_duration(idle), activity.describe(), where)
                if self._fh is not None:     # also a Python-level dump with thread names
                    self._fh.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} no progress for "
                                   f"{fmt_duration(idle)}: {activity.describe()} ===\n{thread_stacks()}\n")

    def stop(self) -> None:
        self._stop.set()
        try:
            faulthandler.cancel_dump_traceback_later()
        except Exception:
            pass
        if hasattr(signal, "SIGUSR1"):
            try:
                faulthandler.unregister(signal.SIGUSR1)
            except Exception:
                pass
        activity._arm = None
        if self._fh is not None:
            try:
                self._fh.flush()
                self._fh.close()
            except Exception:
                pass


def add_file_logging(path: str) -> logging.Handler:
    """Mirror all log records (DEBUG and up, with timestamps) into ``run.log``."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    h = logging.FileHandler(path, encoding="utf-8")
    h.setLevel(logging.DEBUG)
    h.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(threadName)s %(name)s: %(message)s"))
    root = logging.getLogger()
    root.addHandler(h)
    if root.level > logging.DEBUG:
        # keep the console at its level, let the file see DEBUG from indibench
        for hd in root.handlers:
            if hd is not h and hd.level == logging.NOTSET:
                hd.setLevel(root.level)
        root.setLevel(logging.DEBUG)
        for noisy in ("urllib3", "httpx", "filelock", "fsspec", "datasets", "huggingface_hub", "PIL",
                      "matplotlib", "asyncio", "weasyprint", "fontTools"):
            logging.getLogger(noisy).setLevel(logging.WARNING)
    return h
