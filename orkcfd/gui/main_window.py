"""OrkCFD main window: file/simulation/mode controls, flow view, timeline, analysis tabs and run bookkeeping.

The public methods (load_file, select_simulation, set_mode, set_field_quantity, set_steady_condition,
run_analysis, cancel_analysis, set_time, current_analysis, is_running, save_screenshot, ...) are the seams used by
tests and the headless exporter; the widgets call the same methods.
"""

from __future__ import annotations

import itertools
import logging
import math
import os
import sys
from collections import OrderedDict
from pathlib import Path
from typing import Callable, Hashable

from PySide6.QtCore import QSize, Qt, QTimer
from PySide6.QtGui import QAction, QGuiApplication, QIcon, QImage, QKeySequence
from PySide6.QtWidgets import (
    QApplication, QButtonGroup, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QFrame, QGroupBox,
    QHBoxLayout, QLabel, QMainWindow, QMessageBox, QProgressBar, QPushButton, QRadioButton, QScrollArea, QSplitter,
    QTabWidget, QVBoxLayout, QWidget,
)

from orkcfd.gui.flow_view import FlowView
from orkcfd.gui.frame_cache import ExecutorFactory, FrameCache, process_pool
from orkcfd.gui.panels import PANEL_CLASSES, AnalysisPanel
from orkcfd.gui.timeline import TimelineWidget, format_readout
from orkcfd.gui.worker import RunController, RunJob
from orkcfd.model import AnalysisSettings, FlightAnalysis, OrkDocument
from orkcfd.viz import QUANTITIES, ColourScale, FieldRequest, field_request, flight_scale

logger = logging.getLogger(__name__)

ICON_PATH = Path(__file__).resolve().parents[2] / "assets" / "icon.svg"
MODES = {"2d": "2D axisymmetric", "3d": "3D"}
MAX_STORED_RESULTS = 16
SLIDER_REDRAW_DELAY_MS = 30        # live drawing: wait for the slider to settle before redrawing
PANEL_SETTLE_MS = 250              # smooth playback: the analysis tabs (slow to redraw) catch up when motion pauses
RESIZE_SETTLE_MS = 400             # frames are re-rendered for a new view size once resizing pauses
ABOUT_TEXT = (
    "<b>OrkCFD</b><br>Airflow over OpenRocket designs during the ascent.<br><br>"
    "Method: <b>panel-method CFD with boundary-layer coupling</b> (compressibility-corrected potential-flow panel "
    "method + integral boundary layer + geometry-dependent base-wake model). Base wake modelled, not resolved.<br><br>"
    "Limitations: angle of attack ignored; compressibility clamped at M 0.8; flow simulated from launch to apogee "
    "only; CFD vs OpenRocket Cd compares two reduced-order models."
)


def default_analyze(*args, **kwargs) -> FlightAnalysis:
    """Run the real analysis pipeline (imported lazily so the window opens fast)."""
    from orkcfd.pipeline.analysis import analyze  # noqa: PLC0415

    return analyze(*args, **kwargs)


def default_loader(path: str | Path) -> OrkDocument:
    """Load an .ork file with the real parser (imported lazily)."""
    from orkcfd.io import load_ork  # noqa: PLC0415

    return load_ork(path)


def ensure_offscreen_fonts() -> None:
    """Point Qt's offscreen platform at the system fonts on Windows.

    The offscreen plugin (headless tests, screenshot export) ships no font database on Windows and renders
    every glyph as a box unless QT_QPA_FONTDIR is set; it is read lazily, so setting it before the first
    widget is created is enough.
    """
    if sys.platform != "win32" or os.environ.get("QT_QPA_FONTDIR"):
        return
    if QGuiApplication.platformName() != "offscreen" and os.environ.get("QT_QPA_PLATFORM") != "offscreen":
        return
    fonts = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    if fonts.is_dir():
        os.environ["QT_QPA_FONTDIR"] = str(fonts)


def _new_solution_cache():
    from orkcfd.pipeline.solution_cache import SolutionCache  # noqa: PLC0415

    return SolutionCache()


def _motor_label(document: OrkDocument, config_id: str | None) -> str:
    motors = document.rocket.motors.get(config_id, ()) if config_id else ()
    return ", ".join(motor.designation for motor in motors) or "no motor"


class MainWindow(QMainWindow):
    """The application window; `analyze` and `loader` can be replaced (tests) without touching the UI code.

    `frame_renderer` creates the executor that pre-renders playback frames (None: always draw live).
    """

    CLOSE_WAIT_MS = 10_000

    def __init__(self, analyze: Callable[..., FlightAnalysis] | None = None,
                 loader: Callable[[str | Path], OrkDocument] | None = None, parent: QWidget | None = None,
                 frame_renderer: ExecutorFactory | None = process_pool) -> None:
        ensure_offscreen_fonts()
        super().__init__(parent)
        self._analyze = analyze or default_analyze
        self._loader = loader or default_loader
        self._frame_renderer = frame_renderer
        self._frames = FrameCache(frame_renderer or process_pool, self)
        self._load_serials = itertools.count(1)
        self._document: OrkDocument | None = None
        self._document_key: tuple | None = None
        self._solution_cache = None
        self._results: OrderedDict[Hashable, FlightAnalysis] = OrderedDict()
        self._displayed: FlightAnalysis | None = None
        self._scale_cache_owner: FlightAnalysis | None = None
        self._scale_cache: dict[str, ColourScale | None] = {}
        self._time = 0.0
        self._last_error: str | None = None
        self._close_when_idle = False
        self._runs = RunController(self)
        self._build_ui()
        self._connect_signals()
        self._show_no_analysis("Open an .ork file (File > Open) to begin.")

    # ------------------------------------------------------------------ construction

    def _build_ui(self) -> None:
        self.setWindowTitle("OrkCFD")
        if ICON_PATH.is_file():
            self.setWindowIcon(QIcon(str(ICON_PATH)))
        self._build_menu()
        self.flow_view = FlowView()
        self.timeline = TimelineWidget()
        self.panels: list[AnalysisPanel] = [panel_class() for panel_class in PANEL_CLASSES]
        self._tabs = QTabWidget()
        self._tabs.setElideMode(Qt.TextElideMode.ElideNone)  # scroll arrows instead of clipped titles
        self._tabs.setUsesScrollButtons(True)
        for panel in self.panels:
            self._tabs.addTab(panel, panel.title)
        center = QWidget()
        center_layout = QVBoxLayout(center)
        center_layout.setContentsMargins(0, 0, 0, 0)
        center_layout.addWidget(self.flow_view, stretch=1)
        center_layout.addWidget(self.timeline)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        for widget, stretch in ((self._scrollable(self._build_controls()), 0), (center, 3), (self._tabs, 2)):
            widget.setMinimumWidth(120)
            splitter.addWidget(widget)
            splitter.setStretchFactor(splitter.count() - 1, stretch)
        self.setCentralWidget(splitter)
        self.resize(1400, 900)
        splitter.setSizes([260, 640, 500])  # wide enough right column for all tab titles at the default size

    def _build_menu(self) -> None:
        file_menu = self.menuBar().addMenu("&File")
        self._add_action(file_menu, "&Open .ork…", self._open_dialog, QKeySequence.StandardKey.Open)
        self._add_action(file_menu, "&Export screenshots…", self._export_dialog)
        file_menu.addSeparator()
        self._add_action(file_menu, "&Quit", self.close, QKeySequence.StandardKey.Quit)
        help_menu = self.menuBar().addMenu("&Help")
        self._add_action(help_menu, "&About OrkCFD", self._show_about)

    def _add_action(self, menu, text: str, slot, shortcut=None) -> QAction:
        action = QAction(text, self)
        if shortcut is not None:
            action.setShortcut(shortcut)
        action.triggered.connect(slot)
        menu.addAction(action)
        return action

    @staticmethod
    def _scrollable(widget: QWidget) -> QScrollArea:
        """Wrap the controls column so its height never sets the window's minimum height (fonts vary)."""
        area = QScrollArea()
        area.setWidget(widget)
        area.setWidgetResizable(True)
        area.setFrameShape(QFrame.Shape.NoFrame)
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        area.setMaximumWidth(widget.maximumWidth())
        return area

    def _build_controls(self) -> QWidget:
        controls = QWidget()
        layout = QVBoxLayout(controls)
        self._document_label = QLabel("No file loaded")
        self._document_label.setWordWrap(True)
        layout.addWidget(self._document_label)
        layout.addWidget(self._build_simulation_box())
        layout.addWidget(self._build_mode_box())
        layout.addWidget(self._build_quantity_box())
        layout.addWidget(self._build_steady_box())
        layout.addLayout(self._build_run_row())
        self._progress = QProgressBar()
        self._progress.setRange(0, 100)
        self._status = QLabel("Ready")
        self._status.setWordWrap(True)
        self._frames_status = QLabel("")
        self._frames_status.setWordWrap(True)
        layout.addWidget(self._progress)
        layout.addWidget(self._status)
        layout.addWidget(self._frames_status)
        layout.addStretch(1)
        controls.setMaximumWidth(320)
        return controls

    def _build_simulation_box(self) -> QGroupBox:
        box = QGroupBox("Simulation")
        layout = QVBoxLayout(box)
        self._sim_combo = QComboBox()
        self._sim_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self._sim_combo.setMinimumContentsLength(12)
        self._source_label = QLabel("")
        self._source_label.setWordWrap(True)
        layout.addWidget(self._sim_combo)
        layout.addWidget(self._source_label)
        return box

    def _build_mode_box(self) -> QGroupBox:
        box = QGroupBox("CFD mode")
        layout = QVBoxLayout(box)
        self._mode_group = QButtonGroup(self)
        self._mode_buttons: dict[str, QRadioButton] = {}
        for mode, label in MODES.items():
            button = QRadioButton(label)
            self._mode_buttons[mode] = button
            self._mode_group.addButton(button)
            layout.addWidget(button)
        self._mode_buttons["2d"].setChecked(True)
        return box

    def _build_quantity_box(self) -> QGroupBox:
        box = QGroupBox("Field quantity")
        layout = QVBoxLayout(box)
        self._quantity_combo = QComboBox()
        for name, quantity in QUANTITIES.items():
            self._quantity_combo.addItem(quantity.display_name, name)
        layout.addWidget(self._quantity_combo)
        self._lock_scale_box = QCheckBox("Lock colour scale to whole flight")
        self._lock_scale_box.setToolTip("On: one colour scale for the whole ascent, so colours compare across time.\n"
                                        "Off: the colours stretch to fit each moment.")
        self._lock_scale_box.setChecked(True)
        layout.addWidget(self._lock_scale_box)
        self._smooth_box = QCheckBox("Smooth playback (pre-render frames)")
        self._smooth_box.setToolTip("On: every frame of the ascent is rendered once in the background, then scrubbing\n"
                                    "and Play just show the images. Off: each moment is drawn live (pan/zoom tools).")
        self._smooth_box.setChecked(self._frame_renderer is not None)
        self._smooth_box.setEnabled(self._frame_renderer is not None)
        layout.addWidget(self._smooth_box)
        return box

    def _build_steady_box(self) -> QGroupBox:
        box = self._steady_box = QGroupBox("Steady condition (no flight data)")
        form = QFormLayout(box)
        defaults = AnalysisSettings()
        self._steady_velocity = self._spin_box(5.0, 2000.0, defaults.steady_velocity, " m/s")
        self._steady_altitude = self._spin_box(0.0, 30000.0, defaults.steady_altitude, " m")
        form.addRow("Speed", self._steady_velocity)
        form.addRow("Altitude", self._steady_altitude)
        return box

    @staticmethod
    def _spin_box(minimum: float, maximum: float, value: float, suffix: str) -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setRange(minimum, maximum)
        spin.setDecimals(1)
        spin.setValue(value)
        spin.setSuffix(suffix)
        return spin

    def _build_run_row(self) -> QHBoxLayout:
        row = QHBoxLayout()
        self._run_button = QPushButton("Run")
        self._cancel_button = QPushButton("Cancel")
        self._cancel_button.setEnabled(False)
        row.addWidget(self._run_button)
        row.addWidget(self._cancel_button)
        return row

    def _connect_signals(self) -> None:
        self._sim_combo.currentIndexChanged.connect(self._on_selection_changed)
        self._mode_group.buttonToggled.connect(self._on_mode_toggled)
        self._quantity_combo.currentIndexChanged.connect(self._render_field)
        self._lock_scale_box.toggled.connect(self._render_field)
        self._smooth_box.toggled.connect(self._render_field)
        self._steady_velocity.editingFinished.connect(self._on_selection_changed)
        self._steady_altitude.editingFinished.connect(self._on_selection_changed)
        self._run_button.clicked.connect(lambda: self.run_analysis())
        self._cancel_button.clicked.connect(self.cancel_analysis)
        self._slider_timer = self._single_shot(SLIDER_REDRAW_DELAY_MS, lambda: self.set_time(self.timeline.time()))
        self._panel_timer = self._single_shot(PANEL_SETTLE_MS, self._update_panels)
        self._resize_timer = self._single_shot(RESIZE_SETTLE_MS, self._render_field)
        self.timeline.time_changed.connect(self._on_timeline_moved)
        self.flow_view.zoom_changed.connect(self._render_field)
        self.flow_view.resized.connect(self._resize_timer.start)
        self._frames.progress.connect(self._on_frames_progress)
        for panel in self.panels:
            if hasattr(panel, "time_requested"):
                panel.time_requested.connect(self.set_time)
        self._runs.progress.connect(self._on_progress)
        self._runs.succeeded.connect(self._on_run_succeeded)
        self._runs.failed.connect(self._on_run_failed)
        self._runs.cancelled.connect(self._on_run_cancelled)
        self._runs.busy_changed.connect(self._on_busy_changed)
        self._runs.idle.connect(self._on_idle)

    def _single_shot(self, interval_ms: int, slot) -> QTimer:
        timer = QTimer(self)
        timer.setSingleShot(True)
        timer.setInterval(interval_ms)
        timer.timeout.connect(slot)
        return timer

    def minimumSizeHint(self) -> QSize:  # noqa: N802 (Qt override)
        """Keep the window resizable down to 800x500 so exported screenshots get the exact requested size."""
        return QSize(640, 400)

    # ------------------------------------------------------------------ public seams

    def load_file(self, path: str | Path) -> bool:
        """Load an .ork file (cancelling any running analysis); False and an error box on failure."""
        if self._runs.is_busy():
            self._runs.cancel()
        try:
            document = self._loader(path)
        except Exception as error:  # noqa: BLE001 - any loader failure (bad zip, encrypted, parse bug) is reported
            logger.debug("loading %s failed", path, exc_info=True)
            self._report_error(f"Could not open {path}:\n{type(error).__name__}: {error}")
            return False
        self._set_document(document)
        return True

    def select_simulation(self, index: int | None) -> None:
        """Select a simulation by index; no-op for a file without simulations (steady mode)."""
        if self._document is None or not self._document.simulations:
            return
        if index is None or not 0 <= index < len(self._document.simulations):
            raise IndexError(f"simulation index {index} out of range")
        self._sim_combo.setCurrentIndex(index)

    def set_mode(self, mode: str) -> None:
        """Select "2d" (axisymmetric) or "3d"."""
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r}; expected one of {sorted(MODES)}")
        self._mode_buttons[mode].setChecked(True)

    def set_field_quantity(self, name: str) -> None:
        """Select the displayed field quantity by its viz key ("speed", "cp", "pressure", "mach")."""
        index = self._quantity_combo.findData(name)
        if index < 0:
            raise ValueError(f"unknown field quantity {name!r}; expected one of {list(QUANTITIES)}")
        self._quantity_combo.blockSignals(True)
        self._quantity_combo.setCurrentIndex(index)
        self._quantity_combo.blockSignals(False)
        self._render_field()

    def set_steady_condition(self, velocity: float, altitude: float) -> None:
        """Speed and altitude used when no flight data is available."""
        for spin, value in ((self._steady_velocity, velocity), (self._steady_altitude, altitude)):
            spin.blockSignals(True)
            spin.setValue(float(value))
            spin.blockSignals(False)
        self._on_selection_changed()

    def run_analysis(self, blocking: bool = False) -> None:
        """Analyze the current selection (reusing a stored result); `blocking` waits until all runs are done."""
        if self._document is None:
            self._report_error("Open an .ork file first.")
            return
        cached = self._results.get(self._selection_key())
        if cached is not None:
            self._display(cached)  # never cancel a running job just to recompute a stored result
            if blocking:
                self._runs.wait_until_idle()
            return
        self._last_error = None
        self._runs.request_run(self._make_job)
        if blocking:
            self._runs.wait_until_idle()

    def cancel_analysis(self) -> None:
        """Cooperatively cancel the running analysis (and any queued one)."""
        self._runs.cancel()

    def set_time(self, t: float) -> None:
        """Move the timeline to flight time t and redraw the field and panels (never triggers a solve).

        Non-finite times (NaN, ±inf) are ignored.
        """
        if self._move_to(t):
            self._update_panels()
            self._render_field()

    def current_analysis(self) -> FlightAnalysis | None:
        """Result for the current (document, simulation, mode, steady condition), or None if not computed."""
        return self._results.get(self._selection_key())

    def current_document(self) -> OrkDocument | None:
        return self._document

    def current_time(self) -> float:
        return self._time

    def last_error(self) -> str | None:
        """Text of the last load/analysis failure (None after a successful run start)."""
        return self._last_error

    def is_running(self) -> bool:
        return self._runs.is_busy()

    def save_screenshot(self, path: str | Path) -> bool:
        """Save a grab of the whole window at its logical size."""
        pixmap = self.grab()
        if pixmap.size() != self.size():
            pixmap = pixmap.scaled(self.size(), Qt.AspectRatioMode.IgnoreAspectRatio,
                                   Qt.TransformationMode.SmoothTransformation)
        return pixmap.save(str(path))

    # ------------------------------------------------------------------ selection and runs

    def _mode(self) -> str:
        return next(mode for mode, button in self._mode_buttons.items() if button.isChecked())

    def _quantity(self) -> str:
        return self._quantity_combo.currentData()

    def _sim_index(self) -> int | None:
        return self._sim_combo.currentData()

    def _settings(self) -> AnalysisSettings:
        return AnalysisSettings(mode=self._mode(), steady_velocity=self._steady_velocity.value(),
                                steady_altitude=self._steady_altitude.value())

    def _selection_key(self) -> Hashable:
        return (self._document_key, self._sim_index(), self._mode(),
                self._steady_velocity.value(), self._steady_altitude.value())

    def _make_job(self) -> RunJob | None:
        """Snapshot the current selection into a background job (called when the run actually starts)."""
        if self._document is None or self._selection_key() in self._results:
            return None  # nothing to do (a queued run whose selection already has a stored result)
        document, sim_index, settings, cache = self._document, self._sim_index(), self._settings(), self._solution_cache
        analyze = self._analyze

        def work(progress, cancel) -> FlightAnalysis:
            return analyze(document, sim_index, settings, progress=progress, cancel=cancel, cache=cache)

        self._status.setText(f"Running {MODES[settings.mode]} analysis…")
        return RunJob(key=self._selection_key(), work=work, description=f"{settings.mode} analysis")

    def _set_document(self, document: OrkDocument) -> None:
        self._document = document
        self._document_key = (str(Path(document.path).resolve()), document.sha256, next(self._load_serials))
        self._solution_cache = _new_solution_cache()
        self._results.clear()
        self._populate_simulations(document)
        self.setWindowTitle(f"OrkCFD — {Path(document.path).name}")
        self._document_label.setText(f"<b>{document.rocket.name}</b><br>{Path(document.path).name}")
        self._on_selection_changed()

    def _populate_simulations(self, document: OrkDocument) -> None:
        self._sim_combo.blockSignals(True)
        self._sim_combo.clear()
        for index, sim in enumerate(document.simulations):
            source = "flight data in file" if sim.flight is not None else "no flight data in file"
            label = f"{sim.name} — {_motor_label(document, sim.config_id)}"  # source shown in the label below
            self._sim_combo.addItem(label, index)
            self._sim_combo.setItemData(index, f"{label} ({source})", Qt.ItemDataRole.ToolTipRole)
        if not document.simulations:
            self._sim_combo.addItem("(no simulations — steady CFD)", None)
        self._sim_combo.blockSignals(False)
        self._fit_simulation_popup()

    def _fit_simulation_popup(self) -> None:
        """Let the drop-down list show full simulation names even though the combo itself is narrow."""
        metrics = self._sim_combo.fontMetrics()
        texts = [self._sim_combo.itemText(i) for i in range(self._sim_combo.count())]
        widest = max((metrics.horizontalAdvance(text) for text in texts), default=0)
        self._sim_combo.view().setMinimumWidth(widest + 40)
        self._sim_combo.setToolTip(self._sim_combo.currentText())

    def _on_mode_toggled(self, _button, checked: bool) -> None:
        if checked:
            self._on_selection_changed()

    def _on_selection_changed(self, *_args) -> None:
        """Simulation/mode/steady change: show the stored result if there is one, else re-run if busy."""
        if self._document is None:
            return
        self._update_source_label()
        stored = self._results.get(self._selection_key())
        if stored is not None:
            self._display(stored)  # a running job keeps going; its result is stored for its own selection
        elif self._runs.is_busy():
            self._runs.request_run(self._make_job)
        else:
            self._show_no_analysis(f"Press Run to compute the {MODES[self._mode()]} flow field.")

    def _update_source_label(self) -> None:
        self._sim_combo.setToolTip(self._sim_combo.currentText())
        index = self._sim_index()
        if index is None:
            text = "No simulations: steady CFD at the speed below."
        elif self._document.simulations[index].flight is not None:
            text = "Flight data: stored in the file."
        else:
            text = "Flight data: not in the file — re-simulated by OpenRocket if installed, else steady CFD."
        self._source_label.setText(text)

    def _store_result(self, key: Hashable, analysis: FlightAnalysis) -> None:
        self._results[key] = analysis
        self._results.move_to_end(key)
        while len(self._results) > MAX_STORED_RESULTS:
            self._results.popitem(last=False)

    def _on_run_succeeded(self, key: Hashable, analysis: FlightAnalysis) -> None:
        self._store_result(key, analysis)
        if key == self._selection_key():
            self._display(analysis)
        errors = sum(1 for finding in analysis.findings if finding.severity.value == "error")
        self._progress.setValue(100)
        self._status.setText(f"Done ({analysis.flight_source_note}); findings: {len(analysis.findings)}, "
                             f"errors: {errors}.")

    def _on_run_failed(self, message: str) -> None:
        self._report_error(f"Analysis failed:\n{message}")
        self.flow_view.show_message("Analysis failed — see the message for details.")

    def _on_run_cancelled(self) -> None:
        self._status.setText("Analysis cancelled.")

    def _on_progress(self, fraction: float, text: str) -> None:
        self._progress.setValue(int(round(100 * min(max(fraction, 0.0), 1.0))))
        self._status.setText(text)

    def _on_busy_changed(self, busy: bool) -> None:
        self._run_button.setEnabled(not busy)
        self._cancel_button.setEnabled(busy)
        if busy:
            self._progress.setValue(0)

    def _on_idle(self) -> None:
        if self._close_when_idle:
            self.close()

    def _report_error(self, message: str) -> None:
        """Record and show an error without blocking (the window stays usable; headless runs never hang)."""
        logger.error(message)
        self._last_error = message
        self._status.setText(message.splitlines()[0])
        box = QMessageBox(QMessageBox.Icon.Critical, "OrkCFD", message, QMessageBox.StandardButton.Ok, self)
        box.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        box.open()

    # ------------------------------------------------------------------ display

    def _display(self, analysis: FlightAnalysis) -> None:
        previous = self._displayed
        self._displayed = analysis
        self._source_label.setText(f"Flight data: {analysis.flight_source_note}")
        for panel in self.panels:
            panel.show_analysis(analysis)
        self._steady_box.setEnabled(analysis.steady)
        if analysis.steady or analysis.flight is None:
            self.timeline.hide()
            self.set_time(0.0)
            return
        flight = analysis.flight
        end = float(flight.time[-1])
        self.timeline.set_flight(end, flight.events, analysis.ascent_window)
        self.timeline.show()
        keep_time = previous is not None and not previous.steady and 0.0 < self._time <= end
        start = analysis.keyframes[0].condition.time if analysis.keyframes else 0.0
        self.set_time(self._time if keep_time else start)  # mode/sim switches keep the user's moment

    def _show_no_analysis(self, message: str) -> None:
        self._displayed = None
        self._frames.clear()
        self._frames_status.setText("")
        for panel in self.panels:
            panel.show_analysis(None)
        self.timeline.hide()
        self._steady_box.setEnabled(self._document is None or self._sim_index() is None)
        self.flow_view.show_message(message)

    def _move_to(self, t: float) -> bool:
        """Set the current time, slider and readout (False for a non-finite time, which is ignored)."""
        if not math.isfinite(t):
            logger.warning("ignoring non-finite timeline time %r", t)
            return False
        self._time = float(t)
        self.timeline.set_time(self._time)
        if self._displayed is not None:
            self.timeline.set_readout(format_readout(self._displayed, self._time))
        return True

    def _update_panels(self) -> None:
        for panel in self.panels:
            panel.set_time(self._time)

    def _on_timeline_moved(self, t: float) -> None:
        """Slider drag or Play tick: a ready frame is shown at once and the tabs catch up when the motion pauses;
        without a ready frame the field is drawn live once the slider settles."""
        if not self._frames.has_frame(t):
            self._slider_timer.start()
            return
        self._move_to(t)
        self._render_field()
        self._panel_timer.start()

    def _render_field(self, *_args) -> None:
        """Show the field at the current time: the pre-rendered frame when it is ready, else a live drawing."""
        analysis = self._displayed
        if analysis is None or not analysis.keyframes:
            return
        try:
            quantity = self._quantity()
            scale = self._flight_scale(analysis, quantity) if self._lock_scale_box.isChecked() else None
            request = field_request(analysis, self._time, quantity, scale)
            image = self._frame_for(analysis, request)
            if image is not None:
                self.flow_view.show_frame(image, request)
            else:
                self.flow_view.show_field(request)
        except Exception as error:  # noqa: BLE001 - a drawing bug must not take the window down
            logger.exception("could not draw the flow field")
            self.flow_view.show_message(f"Could not draw the flow field: {error}")

    def _frame_for(self, analysis: FlightAnalysis, request: FieldRequest) -> QImage | None:
        """The cached frame for the current time, (re)starting the frame build when the look has changed."""
        if self._smooth_box.isChecked() and self.flow_view.isVisible():
            self._frames.build(analysis, self.flow_view.frame_style(request.quantity, request.scale))
        else:
            self._frames.clear()
        if self._frames.total() == 0:
            self._frames_status.setText("")
        return self._frames.frame_at(self._time)

    def _on_frames_progress(self, done: int, total: int) -> None:
        if done < total:
            self._frames_status.setText(f"Pre-rendering frames for smooth playback: {done}/{total}…")
        else:
            self._frames_status.setText(f"All {total} frames ready: scrubbing and Play are smooth.")

    def _flight_scale(self, analysis: FlightAnalysis, quantity: str) -> ColourScale | None:
        """Flight-wide colour limits of the displayed analysis, computed once per quantity and remembered."""
        if self._scale_cache_owner is not analysis:
            self._scale_cache_owner, self._scale_cache = analysis, {}
        if quantity not in self._scale_cache:
            self._scale_cache[quantity] = flight_scale(analysis, quantity)
        return self._scale_cache[quantity]

    # ------------------------------------------------------------------ menu actions

    def _open_dialog(self) -> None:
        path, _filter = QFileDialog.getOpenFileName(self, "Open OpenRocket file", "", "OpenRocket files (*.ork);;All files (*)")
        if path and self.load_file(path):
            self.run_analysis()

    def _export_dialog(self) -> None:
        if self._document is None or self.current_analysis() is None:
            self._report_error("Run an analysis before exporting screenshots.")
            return
        out_dir = QFileDialog.getExistingDirectory(self, "Export screenshots to")
        if out_dir:
            self._export_to(Path(out_dir))

    def _export_to(self, out_dir: Path) -> None:
        from orkcfd.export import ExportOptions, export_screenshots  # noqa: PLC0415 (M5d, optional at import time)

        options = ExportOptions(ork=Path(self._document.path), sim_index=self._sim_index(), modes=(self._mode(),),
                                times=None, quantities=("speed", "pressure"), out=out_dir, size=None)
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            report = export_screenshots(self, options)
        finally:
            QApplication.restoreOverrideCursor()
        images = sum(len(mode_report.images) for mode_report in report.modes)
        self._status.setText(f"Exported {images} screenshots to {out_dir}")

    def _show_about(self) -> None:
        QMessageBox.about(self, "About OrkCFD", ABOUT_TEXT)

    # ------------------------------------------------------------------ shutdown

    def closeEvent(self, event) -> None:  # noqa: N802 (Qt override)
        """Cancel the run and wait for the worker; if it is still busy, hide now and close when it finishes."""
        self.timeline.stop()
        self._frames.clear()
        if self._runs.shutdown(self.CLOSE_WAIT_MS):
            event.accept()
            return
        logger.warning("analysis still running at close; closing when the worker finishes")
        self._close_when_idle = True
        self.hide()
        event.ignore()
