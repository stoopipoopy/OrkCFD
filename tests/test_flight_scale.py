"""Flight-wide (locked) colour scale for the flow field."""

from __future__ import annotations

import time

import numpy as np
import pytest
from matplotlib.figure import Figure

from orkcfd.gui.main_window import field_request, flight_scale
from orkcfd.viz import draw_field_2d, draw_field_3d, rescaled_view
from orkcfd.viz.field_2d import make_colouring
from orkcfd.viz.style import get_quantity


@pytest.mark.parametrize("quantity", ["speed", "pressure", "cp", "mach"])
def test_locked_scale_covers_every_frame(synthetic_analysis, quantity):
    scale = flight_scale(synthetic_analysis, quantity)
    assert scale is not None
    start, end = synthetic_analysis.ascent_window
    for t in np.linspace(start, end, 9):
        request = field_request(synthetic_analysis, float(t), quantity)
        view = rescaled_view(request.result, request.display)
        frame = make_colouring(get_quantity(quantity), view.slices, view.condition, False).norm
        assert scale.field.vmin <= frame.vmin + 1e-9
        assert scale.field.vmax >= frame.vmax - 1e-9


def test_locked_pressure_colours_fade_as_the_rocket_slows(synthetic_analysis):
    """Same colour = same Δp: a slow moment uses only part of the locked range, not all of it."""
    scale = flight_scale(synthetic_analysis, "pressure")
    frames = []
    for result in synthetic_analysis.keyframes:
        request = field_request(synthetic_analysis, result.condition.time, "pressure")
        view = rescaled_view(request.result, request.display)
        frames.append(make_colouring(get_quantity("pressure"), view.slices, view.condition, False).norm)
    widest = max(frame.vmax for frame in frames)
    assert scale.field.vmax >= widest - 1e-9        # max-q can fall between keyframes, so it may be wider still
    assert min(frame.vmax for frame in frames) < 0.9 * scale.field.vmax


def test_steady_mode_has_no_locked_scale(steady_analysis):
    assert flight_scale(steady_analysis, "pressure") is None


@pytest.mark.parametrize("mode", ["2d", "3d"])
def test_drawing_with_locked_scale_uses_its_limits(make_analysis, mode):
    analysis = make_analysis(mode=mode)
    scale = flight_scale(analysis, "pressure")
    request = field_request(analysis, analysis.keyframes[-1].condition.time, "pressure")
    fig = Figure()
    if mode == "3d":
        draw_field_3d(fig, request.result, "pressure", request.display, scale)
    else:
        draw_field_2d(fig, request.result, "pressure", request.display, "full", scale)
    limits = [image.norm for ax in fig.axes for image in ax.collections if getattr(image, "norm", None)]
    assert any(norm.vmin == scale.field.vmin and norm.vmax == scale.field.vmax for norm in limits)


def test_locked_scale_survives_repeated_redraws(make_analysis):
    """Redrawing with one ColourScale must not reuse a norm that stale colorbars are still listening to."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    analysis = make_analysis(mode="3d")
    scale = flight_scale(analysis, "pressure")
    fig = Figure()
    canvas = FigureCanvasAgg(fig)
    for result in analysis.keyframes:
        request = field_request(analysis, result.condition.time, "pressure")
        draw_field_3d(fig, request.result, "pressure", request.display, scale)
        canvas.draw()
    assert scale.field.vmax > scale.field.vmin


def test_locked_scale_is_quick(synthetic_analysis):
    started = time.perf_counter()
    flight_scale(synthetic_analysis, "speed")
    assert time.perf_counter() - started < 5.0
