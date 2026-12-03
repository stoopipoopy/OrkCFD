"""Central flow-field view: matplotlib canvas with navigation toolbar and 2D zoom presets."""

from __future__ import annotations

from dataclasses import dataclass

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PySide6.QtCore import Signal
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from orkcfd.model import FlowCondition, FlowResult
from orkcfd.viz import ZOOM_PRESETS, draw_field_2d, draw_field_3d

ZOOM_LABELS = {"full": "Full rocket", "nose": "Nose", "fins_base": "Fins + base"}
PLACEHOLDER_TEXT = "Open an .ork file (File > Open) and press Run to compute the flow field."


@dataclass(frozen=True)
class FieldRequest:
    """What to draw: a keyframe result, the quantity and the freestream at the displayed time (None = as solved)."""

    result: FlowResult
    quantity: str
    display: FlowCondition | None


class FlowView(QWidget):
    """Draws the current flow field; the zoom preset applies to the 2D view only."""

    zoom_changed = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.figure = Figure(figsize=(8.0, 5.0), layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.canvas.setMinimumSize(200, 150)
        self._toolbar = NavigationToolbar2QT(self.canvas, self)
        self._zoom_combo = QComboBox()
        for preset in ZOOM_PRESETS:
            self._zoom_combo.addItem(ZOOM_LABELS.get(preset, preset), preset)
        self._request: FieldRequest | None = None
        self._build_layout()
        self._zoom_combo.currentIndexChanged.connect(self._on_zoom_changed)
        self.show_message(PLACEHOLDER_TEXT)

    def _build_layout(self) -> None:
        bar = QHBoxLayout()
        bar.addWidget(self._toolbar, stretch=1)
        bar.addWidget(QLabel("Zoom:"))
        bar.addWidget(self._zoom_combo)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(bar)
        layout.addWidget(self.canvas, stretch=1)

    def zoom(self) -> str:
        return self._zoom_combo.currentData()

    def shown_request(self) -> FieldRequest | None:
        """The field currently drawn (None while a message is shown)."""
        return self._request

    def show_field(self, request: FieldRequest) -> None:
        """Draw a flow field synchronously (so a screenshot taken right after shows it)."""
        self._request = request
        self._zoom_combo.setEnabled(request.result.mode == "2d")
        self.figure.clear()
        if request.result.mode == "3d":
            draw_field_3d(self.figure, request.result, request.quantity, request.display)
        else:
            draw_field_2d(self.figure, request.result, request.quantity, request.display, self.zoom())
        self.canvas.draw()

    def show_message(self, text: str) -> None:
        """Replace the field with a centred message (no analysis, failed or pending run)."""
        self._request = None
        self.figure.clear()
        self.figure.text(0.5, 0.5, text, ha="center", va="center", wrap=True, color="#555555")
        self.canvas.draw()

    def _on_zoom_changed(self) -> None:
        if self._request is not None:
            self.show_field(self._request)
        self.zoom_changed.emit(self.zoom())
