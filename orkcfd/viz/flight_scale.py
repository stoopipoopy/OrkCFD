"""Flight-wide colour scale: fixed colour limits for the whole ascent, so a colour means the same value at every
time (e.g. the reddest pressure at max-q, paler as the rocket slows) instead of each frame stretching its own range."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from matplotlib.colors import Normalize, TwoSlopeNorm

from orkcfd.model.flow import FlowResult
from orkcfd.viz import style
from orkcfd.viz.field_common import FieldView, field_values


@dataclass(frozen=True)
class ColourScale:
    """Locked colour limits: `field` for the chosen quantity's slices, `surface_cp` for the 3D body surface.

    Use field_norm()/surface_cp_norm() when drawing: each call returns a fresh norm, because matplotlib colorbars
    attach callbacks to the norm they are given and a norm shared between redraws would notify stale colorbars."""

    field: Normalize
    surface_cp: TwoSlopeNorm | None = None

    def field_norm(self) -> Normalize:
        return Normalize(self.field.vmin, self.field.vmax)

    def surface_cp_norm(self) -> TwoSlopeNorm | None:
        if self.surface_cp is None:
            return None
        return TwoSlopeNorm(self.surface_cp.vcenter, self.surface_cp.vmin, self.surface_cp.vmax)


def flight_colour_scale(views: Iterable[FieldView], keyframes: Iterable[FlowResult],
                        quantity: str) -> ColourScale | None:
    """Widest per-frame colour limits over every view (one view per sampled flight time).

    Each frame's limits are the usual robust 1–99 percentile range, so a single near-singular cell cannot wash out
    the whole flight; the locked range spans the most extreme of those frames. None when there is nothing to scale.
    """
    quantity_style = style.get_quantity(quantity)
    frame_norms = [_frame_norm(view, quantity_style) for view in views]
    frame_norms = [norm for norm in frame_norms if norm is not None]
    if not frame_norms:
        return None
    field = Normalize(min(norm.vmin for norm in frame_norms), max(norm.vmax for norm in frame_norms))
    return ColourScale(field, _surface_cp_norm(keyframes))


def _frame_norm(view: FieldView, quantity: style.Quantity) -> Normalize | None:
    offset = quantity.offset(view.condition)
    value_sets = [field_values(s, quantity.field_attr, offset).compressed() for s in view.slices]
    if not any(values.size for values in value_sets):
        return None
    return style.colour_norm(value_sets, quantity.display_centre(view.condition))


def _surface_cp_norm(keyframes: Iterable[FlowResult]) -> TwoSlopeNorm | None:
    """Widest surface-Cp limits over the keyframes (Cp does not change between keyframes' display times)."""
    norms = [style.surface_cp_norm(result.surface_mesh.cp) for result in keyframes
             if result.surface_mesh is not None and len(result.surface_mesh.cp)]
    if not norms:
        return None
    return TwoSlopeNorm(0.0, min(norm.vmin for norm in norms), max(norm.vmax for norm in norms))
