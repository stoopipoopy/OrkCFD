"""Central flow-field view: matplotlib canvas with navigation toolbar and 2D zoom presets.

The view either draws a field live on its canvas (`show_field`) or shows a pre-rendered frame image of the same size
(`show_frame`, used for smooth scrubbing and playback).
"""

from __future__ import annotations

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QStackedWidget, QVBoxLayout, QWidget

from orkcfd.viz import ZOOM_PRESETS, ColourScale, FieldRequest, FrameStyle, draw_request

ZOOM_LABELS = {"full": "Full rocket", "nose": "Nose", "fins_base": "Fins + base"}
PLACEHOLDER_TEXT = "Open an .ork file (File > Open) and press Run to compute the flow field."

__all__ = ["FieldRequest", "FlowView"]


class FlowView(QWidget):
    """Draws the current flow field; the zoom preset applies to the 2D view only."""

    zoom_changed = Signal(str)
    resized = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.figure = Figure(figsize=(8.0, 5.0), layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.canvas.setMinimumSize(200, 150)
        self._frame_label = QLabel()
        self._frame_label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        self._frame_label.setMinimumSize(200, 150)
        self._stack = QStackedWidget()
        self._stack.addWidget(self.canvas)
        self._stack.addWidget(self._frame_label)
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
        layout.addWidget(self._stack, stretch=1)

    def zoom(self) -> str:
        return self._zoom_combo.currentData()

    def shown_request(self) -> FieldRequest | None:
        """The field currently shown, live or as a frame (None while a message is shown)."""
        return self._request

    def showing_frame(self) -> bool:
        """True while a pre-rendered frame image is shown instead of the live canvas."""
        return self._stack.currentWidget() is self._frame_label

    def frame_style(self, quantity: str, scale: ColourScale | None) -> FrameStyle:
        """How a pre-rendered frame must be drawn to look exactly like the live canvas at the view's current size.

        Uses the stack's size, not the figure's: a hidden canvas only learns about resizes when shown again.
        """
        ratio = float(self.canvas.device_pixel_ratio)
        dpi = float(self.figure.dpi)  # matplotlib already multiplies the canvas dpi by the pixel ratio
        size = (self._stack.width() * ratio / dpi, self._stack.height() * ratio / dpi)
        return FrameStyle(quantity=quantity, zoom=self.zoom(), scale=scale, size_inches=size, dpi=dpi,
                          pixel_ratio=ratio)

    def show_field(self, request: FieldRequest) -> None:
        """Draw a flow field synchronously on the canvas (so a screenshot taken right after shows it)."""
        self._show_canvas(request)
        draw_request(self.figure, request, self.zoom())
        self.canvas.draw()

    def show_frame(self, image: QImage, request: FieldRequest) -> None:
        """Show a pre-rendered frame of `request` (instant; the toolbar's pan/zoom needs the live canvas)."""
        self._request = request
        self._zoom_combo.setEnabled(request.result.mode == "2d")
        self._toolbar.setEnabled(False)
        self._frame_label.setPixmap(QPixmap.fromImage(image))
        self._stack.setCurrentWidget(self._frame_label)

    def show_message(self, text: str) -> None:
        """Replace the field with a centred message (no analysis, failed or pending run)."""
        self._show_canvas(None)
        self.figure.clear()
        self.figure.text(0.5, 0.5, text, ha="center", va="center", wrap=True, color="#555555")
        self.canvas.draw()

    def _show_canvas(self, request: FieldRequest | None) -> None:
        self._request = request
        if request is not None:
            self._zoom_combo.setEnabled(request.result.mode == "2d")
        self._toolbar.setEnabled(True)
        self._stack.setCurrentWidget(self.canvas)

    def resizeEvent(self, event) -> None:  # noqa: N802 (Qt override)
        super().resizeEvent(event)
        self.resized.emit()

    def _on_zoom_changed(self) -> None:
        self.zoom_changed.emit(self.zoom())  # the owner redraws (it knows whether a cached frame can be shown)
