"""Flight timeline widget: slider over the whole flight with event ticks, play/pause and a state readout."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QSlider, QVBoxLayout, QWidget

from orkcfd.model import COL_ALTITUDE, COL_MACH, COL_VELOCITY, FlightAnalysis, FlightEvent

SLIDER_STEPS = 2000
PLAY_INTERVAL_MS = 40
PLAY_STEPS_PER_FLIGHT = 200          # Play ticks over the ascent; matches frame_cache.FRAME_COUNT
EVENT_LABELS = {"liftoff": "liftoff", "launchrod": "rod", "burnout": "burnout", "apogee": "apogee",
                "ejectioncharge": "ejection", "recoverydevicedeployment": "deploy", "groundhit": "ground"}
LABEL_PRIORITY = ("burnout", "apogee", "liftoff", "launchrod", "ejectioncharge", "recoverydevicedeployment",
                  "groundhit")
LABEL_GAP_PX = 6.0


def place_labels(items: list[tuple[str, float, float]], gap: float = LABEL_GAP_PX) -> list[int]:
    """Choose which tick labels to draw so none overlap.

    `items` are (event kind, centre x, text width). Labels are accepted in LABEL_PRIORITY order (burnout and
    apogee first) and skipped when they would come within `gap` px of an accepted one. Returns the accepted
    indices in input order; ticks themselves are always drawn.
    """
    rank = {kind: i for i, kind in enumerate(LABEL_PRIORITY)}
    order = sorted(range(len(items)), key=lambda i: (rank.get(items[i][0], len(rank)), items[i][1]))
    spans: list[tuple[float, float]] = []
    accepted: list[int] = []
    for i in order:
        _, x, width = items[i]
        left, right = x - width / 2 - gap / 2, x + width / 2 + gap / 2
        if all(right <= a or left >= b for a, b in spans):
            spans.append((left, right))
            accepted.append(i)
    return sorted(accepted)


def format_readout(analysis: FlightAnalysis, t: float) -> str:
    """One-line flight state at time t: altitude, speed, Mach, mass and phase."""
    flight = analysis.flight
    parts = [f"t = {t:6.2f} s"]
    if flight is not None:
        parts.append(f"alt {float(flight.at(COL_ALTITUDE, t)):7.1f} m")
        parts.append(f"V {float(flight.at(COL_VELOCITY, t)):6.1f} m/s")
        if flight.has(COL_MACH):
            parts.append(f"M {float(flight.at(COL_MACH, t)):.3f}")
    if analysis.mass is not None:
        parts.append(f"mass {float(np.interp(t, analysis.mass.time, analysis.mass.mass)):.4f} kg")
    parts.append(f"phase: {analysis.phase_at(t)}")
    return "   ".join(parts)


class EventTicks(QWidget):
    """Thin strip under the slider marking flight events (liftoff, burnout, apogee, ...)."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedHeight(16)
        self._events: tuple[FlightEvent, ...] = ()
        self._t_end = 1.0

    def set_events(self, events: tuple[FlightEvent, ...], t_end: float) -> None:
        self._events = tuple(e for e in events if e.kind in EVENT_LABELS and 0.0 <= e.time <= t_end)
        self._t_end = max(t_end, 1e-9)
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802 (Qt override)
        painter = QPainter(self)
        painter.setPen(QPen(QColor("#666666")))
        font = painter.font()
        font.setPointSizeF(max(font.pointSizeF() - 2.0, 6.0))
        painter.setFont(font)
        margin = 8.0  # roughly the slider handle half-width, so ticks line up with slider positions
        usable = max(self.width() - 2 * margin, 1.0)
        metrics = painter.fontMetrics()
        items = []
        for flight_event in self._events:
            x = margin + usable * flight_event.time / self._t_end
            painter.drawLine(int(x), 0, int(x), 5)
            label = EVENT_LABELS[flight_event.kind]
            width = float(metrics.horizontalAdvance(label))
            centre = min(max(x, width / 2), self.width() - width / 2)  # keep edge labels inside the widget
            items.append((flight_event.kind, centre, width))
        for i in place_labels(items):
            kind, x, width = items[i]
            painter.drawText(QRectF(x - width / 2 - 2, 4, width + 4, 12), Qt.AlignmentFlag.AlignHCenter,
                             EVENT_LABELS[kind])
        painter.end()


class TimelineWidget(QWidget):
    """Slider over 0…t_end with play/pause; emits `time_changed(t)` for user moves and playback only."""

    time_changed = Signal(float)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._t_end = 1.0
        self._play_steps = (0, SLIDER_STEPS)
        self._slider = QSlider(Qt.Orientation.Horizontal)
        self._slider.setRange(0, SLIDER_STEPS)
        self._play_button = QPushButton("Play")
        self._play_button.setCheckable(True)
        self._readout = QLabel("")
        self._readout.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self._ticks = EventTicks()
        self._play_timer = QTimer(self)
        self._play_timer.setInterval(PLAY_INTERVAL_MS)
        self._build_layout()
        self._slider.valueChanged.connect(self._on_slider_moved)
        self._play_button.toggled.connect(self._on_play_toggled)
        self._play_timer.timeout.connect(self._advance)

    def _build_layout(self) -> None:
        slider_column = QVBoxLayout()
        slider_column.setSpacing(0)
        slider_column.addWidget(self._slider)
        slider_column.addWidget(self._ticks)
        row = QHBoxLayout()
        row.addWidget(self._play_button)
        row.addLayout(slider_column, stretch=1)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 2, 4, 2)
        layout.addLayout(row)
        layout.addWidget(self._readout)

    def set_flight(self, t_end: float, events: tuple[FlightEvent, ...],
                   play_window: tuple[float, float] | None = None) -> None:
        """Configure the slider range (whole flight), event ticks and the span Play runs over.

        `play_window` is the simulated part of the flight (launch to apogee); Play loops inside it so playback
        is not spent on the greyed descent. The slider itself still reaches the whole flight.
        """
        self.stop()
        self._t_end = max(float(t_end), 1e-6)
        self._ticks.set_events(events, self._t_end)
        start, end = play_window if play_window is not None else (0.0, self._t_end)
        if not (np.isfinite(start) and np.isfinite(end)) or end <= start:
            start, end = 0.0, self._t_end
        self._play_steps = (self._time_to_step(start), max(self._time_to_step(end), self._time_to_step(start) + 1))

    def play_window(self) -> tuple[float, float]:
        """(start, end) flight times that Play runs over."""
        return self._step_to_time(self._play_steps[0]), self._step_to_time(self._play_steps[1])

    def set_time(self, t: float) -> None:
        """Move the slider without emitting `time_changed` (non-finite times are ignored)."""
        if not np.isfinite(t):
            return
        self._slider.blockSignals(True)
        self._slider.setValue(self._time_to_step(t))
        self._slider.blockSignals(False)

    def time(self) -> float:
        return self._step_to_time(self._slider.value())

    def set_readout(self, text: str) -> None:
        self._readout.setText(text)

    def readout(self) -> str:
        return self._readout.text()

    def stop(self) -> None:
        """Stop playback."""
        self._play_button.setChecked(False)

    def _time_to_step(self, t: float) -> int:
        return int(round(np.clip(t / self._t_end, 0.0, 1.0) * SLIDER_STEPS))

    def _step_to_time(self, step: int) -> float:
        return self._t_end * step / SLIDER_STEPS

    def _on_slider_moved(self, step: int) -> None:
        self.time_changed.emit(self._step_to_time(step))

    def _on_play_toggled(self, playing: bool) -> None:
        self._play_button.setText("Pause" if playing else "Play")
        if playing:
            start, end = self._play_steps
            if not start <= self._slider.value() < end:
                self._slider.setValue(start)
            self._play_timer.start()
        else:
            self._play_timer.stop()

    def _advance(self) -> None:
        start, end = self._play_steps
        next_step = self._slider.value() + max((end - start) // PLAY_STEPS_PER_FLIGHT, 1)
        self._slider.setValue(min(next_step, end))
        if next_step >= end:
            self.stop()
