"""What the flow view shows at a flight time, and drawing it on any matplotlib figure.

Qt-free on purpose: the same functions draw the live view and pre-render playback frames in worker processes,
so a cached frame looks exactly like a live redraw.
"""

from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from orkcfd.model import FlightAnalysis, FlowCondition, FlowResult
from orkcfd.viz.field_2d import draw_field_2d
from orkcfd.viz.field_3d import draw_field_3d
from orkcfd.viz.field_common import rescaled_view
from orkcfd.viz.flight_scale import ColourScale, flight_colour_scale

SCALE_SAMPLES = 60                 # flight times sampled to find the locked colour scale


@dataclass(frozen=True)
class FieldRequest:
    """What to draw: a keyframe result, the quantity, the freestream at the displayed time (None = as solved) and
    locked colour limits (None = fit the colours to this frame)."""

    result: FlowResult
    quantity: str
    display: FlowCondition | None
    scale: ColourScale | None = None


@dataclass(frozen=True)
class FrameStyle:
    """Everything besides the time that changes how a frame looks; a different style means new frames."""

    quantity: str
    zoom: str                      # 2D zoom preset
    scale: ColourScale | None      # locked colour limits, or None
    size_inches: tuple[float, float]
    dpi: float                     # includes the screen's pixel ratio
    pixel_ratio: float = 1.0


def field_request(analysis: FlightAnalysis, t: float, quantity: str,
                  scale: ColourScale | None = None) -> FieldRequest:
    """Keyframe and display condition for time t (steady and outside-ascent times show the result as solved)."""
    if analysis.steady or analysis.flight is None:
        return FieldRequest(analysis.keyframes[0], quantity, None, scale)
    keyframe = analysis.keyframe_at(t)
    if keyframe is None:
        nearest = min(analysis.keyframes, key=lambda result: abs(result.condition.time - t))
        return FieldRequest(nearest, quantity, None, scale)
    from orkcfd.pipeline.sampling import flow_condition_at  # noqa: PLC0415

    display = flow_condition_at(analysis.flight, t, analysis.flight.burnout_time)
    return FieldRequest(keyframe, quantity, display, scale)


def flight_scale(analysis: FlightAnalysis, quantity: str) -> ColourScale | None:
    """Colour limits locked to the whole simulated ascent: the field is sampled at SCALE_SAMPLES evenly spaced times
    plus every keyframe, exactly as the timeline would show it. None in steady mode (a single frame)."""
    if analysis.steady or analysis.flight is None or analysis.ascent_window is None:
        return None
    start, end = analysis.ascent_window
    times = [start + (end - start) * i / (SCALE_SAMPLES - 1) for i in range(SCALE_SAMPLES)]
    times += [result.condition.time for result in analysis.keyframes]
    requests = [field_request(analysis, t, quantity) for t in times]
    views = [rescaled_view(request.result, request.display) for request in requests if request.display is not None]
    return flight_colour_scale(views, analysis.keyframes, quantity)


def draw_request(figure: Figure, request: FieldRequest, zoom: str) -> None:
    """Clear `figure` and draw the requested field (the zoom preset applies to 2D only)."""
    figure.clear()
    if request.result.mode == "3d":
        draw_field_3d(figure, request.result, request.quantity, request.display, request.scale)
    else:
        draw_field_2d(figure, request.result, request.quantity, request.display, zoom, request.scale)


def frame_times(analysis: FlightAnalysis, count: int) -> np.ndarray:
    """`count` evenly spaced playback times over the simulated ascent (empty for a steady result)."""
    if analysis.steady or analysis.flight is None or analysis.ascent_window is None or not analysis.keyframes:
        return np.empty(0)
    start, end = analysis.ascent_window
    return np.linspace(start, end, count)


def render_png(analysis: FlightAnalysis, t: float, style: FrameStyle) -> bytes:
    """Draw the frame at time t off-screen and return it as PNG bytes."""
    figure = Figure(figsize=style.size_inches, dpi=style.dpi, layout="constrained")
    FigureCanvasAgg(figure)
    draw_request(figure, field_request(analysis, t, style.quantity, style.scale), style.zoom)
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=style.dpi)
    return buffer.getvalue()

