"""The ``solarian_base`` tracking backend: runs, history and console output in Solarian Base.

Selected like any backend (``logging.backend: solarian_base``, or
``SOLARIAN_TRACKING=solarian_base``). Calls on the training thread only queue;
a background thread posts everything queued every couple of seconds, so a slow
or unreachable Base costs the training loop nothing. A batch that fails stays
queued and goes again, and the server ignores rows it already has, so a retry
never duplicates. A Base that is unreachable at start delays the run too: it
opens with the first flush that gets through.
"""

from __future__ import annotations

import math
import os
import secrets
import string
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

from solarian.tracking.tracker import RunSpec, Tracker

from solarian_base.client import BaseClient, BaseError, linked_project_id, load_credentials
from solarian_base.system_metrics import SystemMonitor

#: Seconds between posts.
FLUSH_INTERVAL_S = 2.0
#: Most rows and lines one post carries; the server accepts up to 10k.
BATCH_SIZE = 2000
#: Lines kept while Base is unreachable. Past this the oldest go, so a long
#: outage costs log lines rather than the training process's memory.
MAX_PENDING_LOGS = 100_000
#: Seconds ``finish`` keeps retrying the last batch before giving up on it.
FINISH_TIMEOUT_S = 30.0
#: How often a progress bar that has not finished its line is still shown.
PARTIAL_LINE_EVERY_S = 10.0
#: Seconds between machine samples (GPU, CPU, memory, disk, network); wandb's is 15.
SYSTEM_INTERVAL_S = 15.0


_NOT_A_NUMBER = object()
_RUN_ID_ALPHABET = string.ascii_lowercase + string.digits


def _new_run_id() -> str:
    return "".join(secrets.choice(_RUN_ID_ALPHABET) for _ in range(8))


def _scalar(value: Any) -> Any:
    """A Python number for numbers, tensors and numpy scalars; ``_NOT_A_NUMBER`` otherwise."""
    if hasattr(value, "item"):
        try:
            value = value.item()
        except (ValueError, RuntimeError):  # more than one element
            return _NOT_A_NUMBER
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)):
        return value
    return _NOT_A_NUMBER


def _finite(value: float | int) -> float | int | None:
    return value if math.isfinite(value) else None


def flatten_values(values: dict, prefix: str = "") -> dict[str, float | int | None]:
    """Nested dicts become ``a/b`` keys, NaN and inf become gaps, non-numbers are dropped."""
    out: dict[str, float | int | None] = {}
    for key, value in values.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            out.update(flatten_values(value, f"{name}/"))
            continue
        scalar = _scalar(value)
        if scalar is not _NOT_A_NUMBER:
            out[name] = _finite(scalar)
    return out


def jsonable(value: Any) -> Any:
    """Config, summary and system info as plain JSON, with non-finite floats nulled."""
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [jsonable(v) for v in value]
    if value is None or isinstance(value, str):
        return value
    scalar = _scalar(value)
    return str(value) if scalar is _NOT_A_NUMBER else _finite(scalar)


class LineCollector:
    """Turns raw stream writes into lines, collapsing carriage-return redraws.

    tqdm redraws a bar in place with ``\\r`` and only ends the line when it
    closes. Each finished line is kept once, as it looked last; an unfinished
    one is also emitted every ``PARTIAL_LINE_EVERY_S`` so a long bar shows
    progress.
    """

    def __init__(self, stream: str, sink):
        self.stream = stream
        self.sink = sink
        self.partial = ""
        self.partial_emitted = ""
        self.partial_emitted_at = 0.0

    @staticmethod
    def _visible(line: str) -> str:
        """What a terminal shows for ``line``: the last redraw that wrote anything."""
        return next((part for part in reversed(line.split("\r")) if part), "")

    def write(self, text: str) -> None:
        *lines, self.partial = (self.partial + text).split("\n")
        for line in lines:
            self.sink(self.stream, self._visible(line))
            self.partial_emitted = ""

    def tick(self, now: float) -> None:
        current = self._visible(self.partial)
        if current and current != self.partial_emitted and now - self.partial_emitted_at >= PARTIAL_LINE_EVERY_S:
            self.sink(self.stream, current)
            self.partial_emitted = current
            self.partial_emitted_at = now

    def close(self) -> None:
        current = self._visible(self.partial)
        if current and current != self.partial_emitted:
            self.sink(self.stream, current)
        self.partial = ""


class _Tee:
    """A ``sys.stdout`` or ``sys.stderr`` stand-in that also feeds a ``LineCollector``.

    Only the process that opened the run collects: dataloader workers forked
    later inherit the tee but not the thread that would ever send their lines.
    """

    def __init__(self, original, collector: LineCollector, lock: threading.RLock):
        self._original = original
        self._collector = collector
        self._lock = lock
        self._pid = os.getpid()

    def write(self, text):
        written = self._original.write(text)
        if isinstance(text, str) and text and os.getpid() == self._pid:
            with self._lock:
                self._collector.write(text)
        return written

    def __getattr__(self, name):
        return getattr(self._original, name)


class SolarianBaseTracker(Tracker):
    name = "solarian_base"

    def __init__(self, spec: RunSpec):
        super().__init__(spec)
        self.client = BaseClient()
        self.client.require_token()
        # Chosen here rather than by Base so the run can open late, after an outage.
        self.run_id: str = os.environ.get("SOLARIAN_RUN_ID") or spec.id or _new_run_id()
        body = {
            "id": self.run_id,
            "project": linked_project_id(Path(spec.dir) if spec.dir else None),
            "name": spec.name,
            "group": spec.group,
            "job_type": spec.job_type,
            "tags": spec.tags,
            "notes": spec.notes,
            "config": jsonable(spec.config or {}),
            "system": jsonable(spec.system or {}),
        }
        self._open_body = {k: v for k, v in body.items() if v not in (None, "", [])}
        self._url: str | None = None
        self._warned = False
        self._originals = (sys.stdout, sys.stderr)
        try:
            self._open()
        except BaseError as exc:
            # A bad token or project fails at start, before a GPU is spent; an
            # unreachable Base only delays the run, which opens on a later flush.
            if exc.status is not None:
                raise
            self._warn(exc)

        self._lock = threading.RLock()
        self._history: deque[dict] = deque()
        self._logs: deque[dict] = deque(maxlen=MAX_PENDING_LOGS)
        self._summary: dict[str, Any] = {}
        self._history_seq = 0
        self._log_seq = 0
        self._last_step = -1

        self._collectors = [LineCollector("stdout", self._add_line), LineCollector("stderr", self._add_line)]
        sys.stdout = _Tee(sys.stdout, self._collectors[0], self._lock)
        sys.stderr = _Tee(sys.stderr, self._collectors[1], self._lock)

        self._monitor = SystemMonitor()
        self._system_due = 0.0
        self._system_failed = False
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="solarian-base-tracker", daemon=True)
        self._thread.start()

    @property
    def url(self) -> str | None:
        return self._url

    def _open(self) -> None:
        run = self.client.post("runs/", self._open_body, timeout=20)
        self._url = run["url"]

    def _warn(self, exc: BaseError) -> None:
        if not self._warned:
            self._warned = True
            self._originals[1].write(f"solarian_base: cannot reach Base, will retry ({exc})\n")

    @classmethod
    def forward_env(cls) -> dict[str, str]:
        creds = load_credentials()
        if not creds.token:
            raise ValueError("Tracking to Solarian Base needs a login: run `solarian base login`, or set SOLARIAN_TOKEN.")
        project = linked_project_id()
        if not project:
            raise ValueError("Tracking to Solarian Base needs a project: run `solarian base link`, or set SOLARIAN_PROJECT_ID.")
        env = {"SOLARIAN_BASE_URL": creds.url, "SOLARIAN_TOKEN": creds.token, "SOLARIAN_PROJECT_ID": project}
        if os.environ.get("SOLARIAN_RUN_ID"):
            env["SOLARIAN_RUN_ID"] = os.environ["SOLARIAN_RUN_ID"]
        return env

    def _add_line(self, stream: str, text: str) -> None:
        self._logs.append({"seq": self._log_seq, "ts": time.time(), "stream": stream, "text": text})
        self._log_seq += 1

    def log(self, values: dict, step: int | None) -> None:
        flat = flatten_values(values)
        if not flat:
            return
        with self._lock:
            step = self._last_step + 1 if step is None else int(step)
            self._last_step = max(self._last_step, step)
            self._append_row(step, flat)

    def _append_row(self, step: int, values: dict) -> None:
        """Queue one history row; the caller holds ``self._lock``."""
        self._history.append({"seq": self._history_seq, "step": step, "ts": time.time(), "values": values})
        self._history_seq += 1

    def _sample_system(self) -> None:
        """Queue a machine sample at the latest step, so it sorts among the training rows."""
        try:
            values = self._monitor.sample()
        except Exception as exc:  # noqa: BLE001 - a failed sample must not stop the flush thread
            if not self._system_failed:
                self._system_failed = True
                self._originals[1].write(f"solarian_base: system metrics failed, continuing: {exc}\n")
            return
        if not values:
            return
        with self._lock:
            self._append_row(max(self._last_step, 0), values)

    def update_summary(self, values: dict) -> None:
        with self._lock:
            self._summary.update(jsonable(values))

    def _take(self) -> dict:
        with self._lock:
            now = time.time()
            for collector in self._collectors:
                collector.tick(now)
            history = [self._history[i] for i in range(min(BATCH_SIZE, len(self._history)))]
            logs = [self._logs[i] for i in range(min(BATCH_SIZE, len(self._logs)))]
            summary = dict(self._summary)
        return {"history": history, "logs": logs, "summary": summary}

    def _sent(self, batch: dict) -> None:
        with self._lock:
            for _ in batch["history"]:
                self._history.popleft()
            # The log deque may have dropped from the left meanwhile; remove by seq.
            sent = {line["seq"] for line in batch["logs"]}
            while self._logs and self._logs[0]["seq"] in sent:
                self._logs.popleft()
            for key, value in batch["summary"].items():
                if self._summary.get(key) == value:
                    del self._summary[key]

    def _flush(self) -> bool:
        """Post one batch, which doubles as the heartbeat; False when Base was unreachable."""
        batch = self._take()
        try:
            if self._url is None:
                self._open()
            self.client.post(f"runs/{self.run_id}/stream/", batch, timeout=20)
        except BaseError as exc:
            self._warn(exc)
            return False
        self._sent(batch)
        return True

    def _backlog(self) -> tuple[int, int, int]:
        with self._lock:
            return len(self._history), len(self._logs), len(self._summary)

    def _loop(self) -> None:
        while not self._stop.wait(FLUSH_INTERVAL_S):
            if time.monotonic() >= self._system_due:
                self._system_due = time.monotonic() + SYSTEM_INTERVAL_S
                self._sample_system()
            while self._flush() and max(self._backlog()[:2]) >= BATCH_SIZE:
                pass

    def finish(self, exit_code: int) -> None:
        sys.stdout, sys.stderr = self._originals
        self._stop.set()
        self._thread.join(timeout=FLUSH_INTERVAL_S * 2)
        with self._lock:
            for collector in self._collectors:
                collector.close()
        deadline = time.monotonic() + FINISH_TIMEOUT_S
        while True:
            sent = self._flush()
            if sent and not any(self._backlog()):
                break
            if time.monotonic() > deadline:
                self._originals[1].write("solarian_base: gave up sending the last metrics and logs\n")
                break
            if not sent:
                time.sleep(1.0)
        try:
            self.client.post(f"runs/{self.run_id}/finish/", {"exit_code": exit_code}, timeout=20)
        except BaseError as exc:
            self._originals[1].write(f"solarian_base: could not close the run: {exc}\n")
