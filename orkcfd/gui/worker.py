"""Background analysis runs: a QThread worker with cooperative cancel and a controller that owns run ids.

`RunController` guarantees one worker at a time, queues a follow-up run until the current worker has finished,
and discards progress/results whose run id is stale, so the GUI never shows the output of a superseded run.
"""

from __future__ import annotations

import itertools
import logging
import threading
from dataclasses import dataclass
from typing import Callable, Hashable

from PySide6.QtCore import QEventLoop, QObject, Qt, QThread, Signal, Slot

from orkcfd.model import AnalysisCancelled

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[float, str], None]
CancelFlag = Callable[[], bool]


@dataclass(frozen=True)
class RunJob:
    """One unit of background work: `work(progress, cancel)` returns the result stored under `key`."""

    key: Hashable
    work: Callable[[ProgressCallback, CancelFlag], object]
    description: str = "analysis"


class AnalysisWorker(QObject):
    """Runs one `RunJob` in a worker thread; every signal carries the run id."""

    progress = Signal(int, float, str)
    finished = Signal(int, object)
    failed = Signal(int, str)
    cancelled = Signal(int)
    done = Signal()  # emitted last, from the worker thread; used to stop the thread's event loop

    def __init__(self, run_id: int, job: RunJob) -> None:
        super().__init__()
        self.run_id = run_id
        self.job = job
        self._cancel_event = threading.Event()

    def request_cancel(self) -> None:
        """Thread-safe: the job's cancel check returns True from now on."""
        self._cancel_event.set()

    def is_cancel_requested(self) -> bool:
        return self._cancel_event.is_set()

    def _report_progress(self, fraction: float, text: str) -> None:
        self.progress.emit(self.run_id, float(fraction), str(text))

    @Slot()
    def run(self) -> None:
        """Execute the job and emit exactly one of finished / failed / cancelled, then `done`."""
        try:
            result = self.job.work(self._report_progress, self.is_cancel_requested)
        except AnalysisCancelled:
            self.cancelled.emit(self.run_id)
        except Exception as error:  # noqa: BLE001 - any failure is reported to the GUI, never crashes it
            logger.exception("%s run %d failed", self.job.description, self.run_id)
            self.failed.emit(self.run_id, f"{type(error).__name__}: {error}")
        else:
            if self.is_cancel_requested():
                self.cancelled.emit(self.run_id)
            else:
                self.finished.emit(self.run_id, result)
        finally:
            self.done.emit()


def start_worker_thread(worker: AnalysisWorker) -> QThread:
    """Move `worker` to a new QThread, start it and stop the thread as soon as the worker is done."""
    thread = QThread()
    worker.moveToThread(thread)
    thread.started.connect(worker.run)
    worker.done.connect(thread.quit, Qt.ConnectionType.DirectConnection)
    thread.start()
    return thread


class RunController(QObject):
    """Owns the single analysis worker: run ids, queueing, cancel, stale-result discard and shutdown."""

    progress = Signal(float, str)
    succeeded = Signal(object, object)  # (job key, result)
    failed = Signal(str)
    cancelled = Signal()
    busy_changed = Signal(bool)
    idle = Signal()

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._run_ids = itertools.count(1)
        self._thread: QThread | None = None
        self._worker: AnalysisWorker | None = None
        self._accepted_run_id: int | None = None
        self._pending_job_factory: Callable[[], RunJob | None] | None = None

    def is_busy(self) -> bool:
        """True while a worker thread exists or a run is queued behind it."""
        return self._thread is not None or self._pending_job_factory is not None

    def request_run(self, job_factory: Callable[[], RunJob | None]) -> None:
        """Start a run now, or cancel the current one and start this one after it has finished.

        `job_factory` is called when the run actually starts, so it snapshots the GUI state at that moment.
        """
        if self._thread is None:
            self._start(job_factory)
            return
        self._pending_job_factory = job_factory
        self._cancel_current()

    def cancel(self) -> None:
        """Cancel the current run and drop any queued run."""
        self._pending_job_factory = None
        self._cancel_current()

    def shutdown(self, timeout_ms: int) -> bool:
        """Cancel everything and wait up to `timeout_ms` for the worker thread; True if no thread is left running."""
        self.cancel()
        if self._thread is None:
            return True
        return self._thread.wait(timeout_ms)

    def wait_until_idle(self) -> None:
        """Process events until no run is active or queued (used by blocking runs)."""
        if not self.is_busy():
            return
        loop = QEventLoop()
        self.idle.connect(loop.quit)
        try:
            loop.exec()
        finally:
            self.idle.disconnect(loop.quit)

    def _cancel_current(self) -> None:
        self._accepted_run_id = None
        if self._worker is not None:
            self._worker.request_cancel()

    def _start(self, job_factory: Callable[[], RunJob | None]) -> None:
        job = job_factory()
        if job is None:
            self._emit_idle()
            return
        run_id = next(self._run_ids)
        worker = AnalysisWorker(run_id, job)
        worker.progress.connect(self._on_progress)
        worker.finished.connect(self._on_finished)
        worker.failed.connect(self._on_failed)
        worker.cancelled.connect(self._on_cancelled)
        self._worker, self._accepted_run_id = worker, run_id
        self._thread = start_worker_thread(worker)
        self._thread.finished.connect(self._on_thread_finished)
        logger.info("started %s run %d", job.description, run_id)
        self.busy_changed.emit(True)

    def _is_current(self, run_id: int) -> bool:
        if run_id != self._accepted_run_id:
            logger.info("discarding output of stale run %d", run_id)
            return False
        return True

    @Slot(int, float, str)
    def _on_progress(self, run_id: int, fraction: float, text: str) -> None:
        if self._is_current(run_id):
            self.progress.emit(fraction, text)

    @Slot(int, object)
    def _on_finished(self, run_id: int, result: object) -> None:
        if self._is_current(run_id) and self._worker is not None:
            self.succeeded.emit(self._worker.job.key, result)

    @Slot(int, str)
    def _on_failed(self, run_id: int, message: str) -> None:
        if self._is_current(run_id):
            self.failed.emit(message)

    @Slot(int)
    def _on_cancelled(self, run_id: int) -> None:
        if self._pending_job_factory is None:
            self.cancelled.emit()

    @Slot()
    def _on_thread_finished(self) -> None:
        """Release the finished thread, then start the queued run (if any) or report idle."""
        thread, worker = self._thread, self._worker
        self._thread = self._worker = None
        self._accepted_run_id = None
        if worker is not None:
            worker.deleteLater()
        if thread is not None:
            thread.deleteLater()
        pending, self._pending_job_factory = self._pending_job_factory, None
        if pending is not None:
            self._start(pending)
        else:
            self._emit_idle()

    def _emit_idle(self) -> None:
        self.busy_changed.emit(False)
        self.idle.emit()
