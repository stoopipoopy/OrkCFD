"""Right-hand analysis tabs (drag, surface, mass, diagnostics, rocket info) and the PANEL_CLASSES tab registry.

Each panel renders a `FlightAnalysis` (or an empty state for `None`) and follows the timeline via `set_time`.
A new tab = one new `AnalysisPanel` subclass + one entry in `PANEL_CLASSES`.
"""

from __future__ import annotations

import logging

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (
    QAbstractItemView, QHeaderView, QLabel, QListWidget, QListWidgetItem, QTableWidget, QTableWidgetItem,
    QVBoxLayout, QWidget,
)

from orkcfd.info_items import INFO_ITEMS
from orkcfd.model import FlightAnalysis, Finding, FlowResult, Severity
from orkcfd.viz import draw_cd, draw_mass, draw_surface

logger = logging.getLogger(__name__)

NO_ANALYSIS_TEXT = "No analysis yet: open an .ork file and press Run."
OUTSIDE_ASCENT_TEXT = "flow simulated from launch to apogee only"
NOT_APPLICABLE = "—"

SEVERITY_ORDER = {Severity.ERROR: 0, Severity.WARNING: 1, Severity.INFO: 2}
SEVERITY_COLORS = {Severity.ERROR: "#c62828", Severity.WARNING: "#b26a00", Severity.INFO: "#1565c0"}
MASS_SOURCE_CODES = ("MOTOR_CURVE_MISSING", "NO_MOTOR", "NO_SIMULATIONS", "OPENROCKET_FAILED")


class AnalysisPanel(QWidget):
    """Base class of every analysis tab: receives the current analysis and the timeline time."""

    title: str = "Analysis"

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.analysis: FlightAnalysis | None = None
        self.time: float = 0.0

    def show_analysis(self, analysis: FlightAnalysis | None) -> None:
        """Display a new analysis (None clears the panel)."""
        self.analysis = analysis
        self.refresh()

    def set_time(self, t: float) -> None:
        """Follow the timeline; panels that do not depend on time ignore it."""
        self.time = float(t)

    def refresh(self) -> None:
        """Re-render from `self.analysis`; overridden by subclasses."""


class FigurePanel(AnalysisPanel):
    """Panel holding one matplotlib figure; redraws lazily (hidden tabs redraw when shown)."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.figure = Figure(figsize=(5.0, 4.0), layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.figure)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.canvas)
        self._dirty = True

    def refresh(self) -> None:
        self._dirty = True
        if self.isVisible():
            self.redraw()

    def showEvent(self, event) -> None:  # noqa: N802 (Qt override)
        super().showEvent(event)
        if self._dirty:
            self.redraw()

    def redraw(self) -> None:
        """Clear the figure, draw the current state and repaint the canvas."""
        self.figure.clear()
        if self.analysis is None:
            self.show_message(NO_ANALYSIS_TEXT)
        else:
            self.draw_analysis(self.analysis)
        self.canvas.draw_idle()
        self._dirty = False

    def show_message(self, text: str) -> None:
        """Replace the figure content with a centred explanatory message."""
        self.figure.clear()
        self.figure.text(0.5, 0.5, text, ha="center", va="center", wrap=True, color="#555555")

    def draw_analysis(self, analysis: FlightAnalysis) -> None:
        raise NotImplementedError

    def time_marker(self) -> float | None:
        """Timeline marker for time plots (None in steady mode)."""
        if self.analysis is None or self.analysis.steady:
            return None
        return self.time


class TimeMarkerPanel(FigurePanel):
    """Figure panel whose plot shows a marker at the timeline time, so every time change redraws."""

    def set_time(self, t: float) -> None:
        super().set_time(t)
        if self.analysis is not None and not self.analysis.steady:
            self.refresh()


class DragPanel(TimeMarkerPanel):
    """Cd and drag force over the flight: CFD next to OpenRocket with their difference."""

    title = "Drag (Cd)"

    def draw_analysis(self, analysis: FlightAnalysis) -> None:
        draw_cd(self.figure, analysis.cd, self.time_marker())


class MassPanel(TimeMarkerPanel):
    """Rocket mass and CG over time (motor mass loss) with the burnout marker."""

    title = "Mass"

    def draw_analysis(self, analysis: FlightAnalysis) -> None:
        if analysis.mass is None:
            self.show_message(f"mass model unavailable: {mass_unavailable_reason(analysis)}")
            return
        draw_mass(self.figure, analysis.mass, self.time_marker())


def mass_unavailable_reason(analysis: FlightAnalysis) -> str:
    """Explain a missing mass series from the source findings (motor/curve/simulation problems)."""
    for finding in analysis.findings:
        if finding.code in MASS_SOURCE_CODES:
            return finding.title
    return "no motor thrust curve or flight mass data"


class SurfacePanel(FigurePanel):
    """Pressure and velocity distribution on the body for the keyframe nearest the timeline time."""

    title = "Surface"

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._shown_keyframe: FlowResult | None = None

    def show_analysis(self, analysis: FlightAnalysis | None) -> None:
        self._shown_keyframe = None
        super().show_analysis(analysis)

    def set_time(self, t: float) -> None:
        super().set_time(t)
        if self.analysis is not None and self.analysis.keyframe_at(self.time) is not self._shown_keyframe:
            self.refresh()

    def draw_analysis(self, analysis: FlightAnalysis) -> None:
        keyframe = analysis.keyframe_at(self.time)
        self._shown_keyframe = keyframe
        if keyframe is None:
            self.show_message(OUTSIDE_ASCENT_TEXT)
            return
        draw_surface(self.figure, keyframe)


class DiagnosticsPanel(AnalysisPanel):
    """Design findings sorted by severity; clicking a timed finding requests that timeline time."""

    title = "Diagnostics"
    time_requested = Signal(float)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.list_widget = QListWidget()
        self.list_widget.setWordWrap(True)
        self.list_widget.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.list_widget.itemClicked.connect(self._on_item_clicked)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.list_widget)
        self.refresh()

    def refresh(self) -> None:
        self.list_widget.clear()
        if self.analysis is None:
            self._add_placeholder(NO_ANALYSIS_TEXT)
            return
        findings = sorted_findings(self.analysis.findings)
        if not findings:
            self._add_placeholder("No design problems found.")
        for finding in findings:
            self.list_widget.addItem(finding_item(finding))

    def _add_placeholder(self, text: str) -> None:
        item = QListWidgetItem(text)
        item.setFlags(Qt.ItemFlag.NoItemFlags)
        self.list_widget.addItem(item)

    def _on_item_clicked(self, item: QListWidgetItem) -> None:
        finding = item.data(Qt.ItemDataRole.UserRole)
        if isinstance(finding, Finding) and finding.time is not None:
            self.time_requested.emit(float(finding.time))


def sorted_findings(findings: list[Finding]) -> list[Finding]:
    """Findings ordered error → warning → info (stable within a severity)."""
    return sorted(findings, key=lambda finding: SEVERITY_ORDER.get(Severity(finding.severity), len(SEVERITY_ORDER)))


def finding_item(finding: Finding) -> QListWidgetItem:
    """List entry for one finding: severity tag, title, detail and optional time/position, coloured by severity."""
    severity = Severity(finding.severity)
    location = []
    if finding.time is not None:
        location.append(f"t = {finding.time:.2f} s")
    if finding.x is not None:
        location.append(f"x = {finding.x:.3f} m")
    suffix = f"  ({', '.join(location)})" if location else ""
    item = QListWidgetItem(f"[{severity.value.upper()}] {finding.title}{suffix}\n{finding.detail}")
    item.setForeground(QBrush(QColor(SEVERITY_COLORS[severity])))
    item.setToolTip(f"{finding.code}: {finding.detail}" + ("\nClick to jump to this time." if finding.time is not None else ""))
    item.setData(Qt.ItemDataRole.UserRole, finding)
    return item


class InfoPanel(AnalysisPanel):
    """Rocket information table: one row per `INFO_ITEMS` entry."""

    title = "Rocket info"

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.note_label = QLabel()
        self.note_label.setWordWrap(True)
        self.table = QTableWidget(len(INFO_ITEMS), 2)
        self.table.setHorizontalHeaderLabels(["Quantity", "Value"])
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.note_label)
        layout.addWidget(self.table)
        self.refresh()

    def refresh(self) -> None:
        self.note_label.setText(NO_ANALYSIS_TEXT if self.analysis is None else self.analysis.flight_source_note)
        self.table.setRowCount(len(INFO_ITEMS))
        for row, item in enumerate(INFO_ITEMS):
            self.table.setItem(row, 0, QTableWidgetItem(item.label))
            self.table.setItem(row, 1, QTableWidgetItem(self._value_text(item)))

    def _value_text(self, item) -> str:
        if self.analysis is None:
            return NOT_APPLICABLE
        try:
            return item.compute(self.analysis)
        except Exception:  # one faulty item must not hide the others
            logger.exception("info item %r failed", item.label)
            return NOT_APPLICABLE


PANEL_CLASSES: list[type[AnalysisPanel]] = [DragPanel, SurfacePanel, MassPanel, DiagnosticsPanel, InfoPanel]
