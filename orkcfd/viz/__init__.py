"""Pure-matplotlib rendering of OrkCFD results (no Qt): flow fields, drag, surface distributions, mass."""

from orkcfd.viz.field_2d import draw_field_2d
from orkcfd.viz.field_3d import draw_field_3d
from orkcfd.viz.field_common import ZOOM_PRESETS, rescaled_view
from orkcfd.viz.plots import draw_cd, draw_mass, draw_surface
from orkcfd.viz.style import QUANTITIES, Quantity, get_quantity

__all__ = ["QUANTITIES", "ZOOM_PRESETS", "Quantity", "draw_cd", "draw_field_2d", "draw_field_3d", "draw_mass",
           "draw_surface", "get_quantity", "rescaled_view"]
