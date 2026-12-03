"""Pure-matplotlib rendering of OrkCFD results (no Qt): flow fields, drag, surface distributions, mass."""

from orkcfd.viz.field_2d import draw_field_2d
from orkcfd.viz.field_3d import draw_field_3d
from orkcfd.viz.field_common import ZOOM_PRESETS, rescaled_view
from orkcfd.viz.flight_scale import ColourScale, flight_colour_scale
from orkcfd.viz.frames import (
    FieldRequest, FrameStyle, draw_request, field_request, flight_scale, frame_times, render_png,
)
from orkcfd.viz.plots import draw_cd, draw_mass, draw_surface
from orkcfd.viz.style import QUANTITIES, Quantity, get_quantity

__all__ = ["QUANTITIES", "ZOOM_PRESETS", "ColourScale", "FieldRequest", "FrameStyle", "Quantity", "draw_cd",
           "draw_field_2d", "draw_field_3d", "draw_mass", "draw_request", "draw_surface", "field_request",
           "flight_colour_scale", "flight_scale", "frame_times", "get_quantity", "render_png", "rescaled_view"]
