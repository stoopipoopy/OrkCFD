"""Pre-rendered flow-field frames for smooth scrubbing and playback.

Redrawing a field with matplotlib takes about a second, far too slow for playback. So after an analysis every frame
of the simulated ascent is rendered once, in background worker processes, and kept as PNG bytes; scrubbing and Play
then only show images. The frames belong to one analysis and one `FrameStyle` (quantity, zoom, colour scale, size);
asking for anything else starts a new build.
"""

from __future__ import annotations

import logging
import os
from concurrent.futures import CancelledError, Executor, Future, ProcessPoolExecutor, ThreadPoolExecutor
from typing import Callable

import numpy as np
from PySide6.QtCore import QObject, QTimer, Signal
from PySide6.QtGui import QImage

from orkcfd.model import FlightAnalysis
from orkcfd.viz import FrameStyle, frame_times, render_png

logger = logging.getLogger(__name__)

FRAME_COUNT = 200                  # frames over the ascent (matches the timeline's Play steps)
MAX_WORKERS = 8
POLL_INTERVAL_MS = 50

ExecutorFactory = Callable[[FlightAnalysis], Executor]

# --- worker side: each worker receives the analysis once, then renders frames by time -------------------------

_worker_analysis: FlightAnalysis | None = None


def _init_worker(analysis: FlightAnalysis) -> None:
    global _worker_analysis  # noqa: PLW0603 - one analysis per worker, set once by the pool initializer
    _worker_analysis = analysis


def _render_in_worker(t: float, style: FrameStyle) -> bytes:
    return render_png(_worker_analysis, t, style)


def process_pool(analysis: FlightAnalysis) -> Executor:
    """Default: render on several CPU cores in separate processes (matplotlib is not thread-parallel)."""
    workers = max(1, min(MAX_WORKERS, (os.cpu_count() or 2) - 1))
    return ProcessPoolExecutor(workers, initializer=_init_worker, initargs=(analysis,))


def thread_pool(analysis: FlightAnalysis) -> Executor:
    """One background thread in this process (tests; no process start-up cost)."""
    return ThreadPoolExecutor(1, initializer=_init_worker, initargs=(analysis,))


# --- GUI side ---------------------------------------------------------------------------------------------------

class FrameCache(QObject):
    """Builds and holds the frames of one (analysis, style); `progress(done, total)` reports the build."""

    progress = Signal(int, int)

    def __init__(self, executor_factory: ExecutorFactory = process_pool, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._executor_factory = executor_factory
        self._executor: Executor | None = None
        self._analysis: FlightAnalysis | None = None
        self._style: FrameStyle | None = None
        self._times = np.empty(0)
        self._pending: dict[Future, int] = {}
        self._frames: dict[int, bytes] = {}
        self._poll = QTimer(self)
        self._poll.setInterval(POLL_INTERVAL_MS)
        self._poll.timeout.connect(self._collect)

    def build(self, analysis: FlightAnalysis, style: FrameStyle) -> None:
        """Render every frame of `analysis` in `style` in the background (no-op if that is what is cached)."""
        if analysis is self._analysis and style == self._style:
            return
        self.clear()
        times = frame_times(analysis, FRAME_COUNT)
        if len(times) == 0:
            return
        self._analysis, self._style, self._times = analysis, style, times
        try:
            self._executor = self._executor_factory(analysis)
            self._pending = {self._executor.submit(_render_in_worker, float(t), style): i for i, t in enumerate(times)}
        except Exception:  # noqa: BLE001 - no frames just means live drawing
            logger.exception("could not start pre-rendering frames")
            self.clear()
            return
        self._poll.start()
        self.progress.emit(0, len(times))

    def clear(self) -> None:
        """Drop all frames and stop a running build."""
        self._stop_build()
        self._analysis, self._style = None, None
        self._times, self._frames = np.empty(0), {}

    def total(self) -> int:
        return len(self._times)

    def done(self) -> int:
        return len(self._frames)

    def has_frame(self, t: float) -> bool:
        index = self._index(t)
        return index is not None and index in self._frames

    def frame_at(self, t: float) -> QImage | None:
        """The ready frame nearest to t, or None (outside the ascent, not rendered yet or nothing built)."""
        index = self._index(t)
        data = self._frames.get(index) if index is not None else None
        if data is None:
            return None
        image = QImage.fromData(data, "PNG")
        image.setDevicePixelRatio(self._style.pixel_ratio)
        return image

    def _index(self, t: float) -> int | None:
        if len(self._times) < 2:
            return None
        half_step = (self._times[1] - self._times[0]) / 2
        if not self._times[0] - half_step <= t <= self._times[-1] + half_step:
            return None
        return int(np.argmin(np.abs(self._times - t)))

    def _collect(self) -> None:
        for future in [future for future in self._pending if future.done()]:
            index = self._pending.pop(future)
            try:
                self._frames[index] = future.result()
            except CancelledError:
                continue
            except Exception:  # noqa: BLE001 - e.g. a crashed worker; keep the frames we have, draw the rest live
                logger.exception("pre-rendering frame %d failed; stopping the build", index)
                self._stop_build()
                break
        self.progress.emit(self.done(), self.total())
        if not self._pending:
            self._stop_build()

    def _stop_build(self) -> None:
        self._poll.stop()
        if self._executor is not None:
            self._executor.shutdown(wait=False, cancel_futures=True)
        self._executor, self._pending = None, {}
