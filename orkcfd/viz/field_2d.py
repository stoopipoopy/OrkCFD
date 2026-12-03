"""Draw a meridional (axisymmetric) flow field on a matplotlib Figure; also hosts the shared planar-slice painters."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon
from matplotlib.ticker import MaxNLocator, ScalarFormatter

from orkcfd.model.flow import FieldSlice, FlowCondition, FlowResult, WakeRegion
from orkcfd.viz import style
from orkcfd.viz.field_common import (
    FieldView, crop_slice, field_values, mirror_half_plane, rescaled_view, zoom_limits,
)
from orkcfd.viz.flight_scale import ColourScale

logger = logging.getLogger(__name__)


def draw_field_2d(fig, result: FlowResult, quantity: str, display: FlowCondition | None = None,
                  zoom: str = "full", scale: ColourScale | None = None) -> None:
    """Filled contours mirrored to ±r, streamlines, grey body, hatched modelled wake and dashed fin outlines.
    `scale` locks the colour limits (e.g. to the whole flight); None fits them to this frame."""
    quantity_style = style.get_quantity(quantity)
    fig.clear()
    fig.set_facecolor(style.FIGURE_FACE)
    fig.set_layout_engine("constrained")
    ax = fig.add_subplot(1, 1, 1)
    view = rescaled_view(result, display)
    meridional = view.slice("meridional")
    if meridional is None:
        _draw_missing_field(ax, view.title)
        return
    field = mirror_half_plane(meridional)
    xlim, ylim = zoom_limits(field, result.wake, zoom)
    field = crop_slice(field, xlim, ylim)
    colouring = make_colouring(quantity_style, [field], view.condition, view.greyed, scale)
    mappable = draw_scalar(ax, field, colouring, view.greyed)
    draw_streamlines(ax, field, quantity_style.streamline_colour, view.greyed)
    draw_solids(ax, field, fins_in_flow=False)
    draw_wake(ax, result.wake)
    _finish_axes(ax, field, xlim, ylim, zoom)
    _add_legend(ax, result.wake, has_fins=len(field.outlines) > 1)
    _add_info_box(ax, result, view)
    add_colorbar(fig, mappable, ax, colouring)
    ax.set_title(view.title, fontsize=10, loc="left")
    if view.greyed:
        draw_greyed_overlay(ax)
    style.figure_note(fig, field_note(quantity_style, scale))


def field_note(quantity: style.Quantity, scale: ColourScale | None = None) -> str:
    """Method caption, plus a note on how the colours scale: locked to the flight, or per frame (then compare the
    normalised colorbar axis across times)."""
    if scale is not None:
        return f"{style.METHOD_NOTE}\n{style.LOCKED_SCALE_NOTE}"
    return f"{style.METHOD_NOTE}\n{style.SCALING_NOTE}" if quantity.reference else style.METHOD_NOTE


# ---------------------------------------------------------------------------------------------- shared painters
@dataclass(frozen=True)
class Colouring:
    """How planar slices are coloured: quantity, colour limits, colormap, display offset (gauge) and the data range
    actually present (to flag values clipped by the robust limits)."""
    quantity: style.Quantity
    norm: Normalize
    cmap: str
    offset: float
    condition: FlowCondition
    data_range: tuple[float, float]


def make_colouring(quantity: style.Quantity, slices, condition: FlowCondition, greyed: bool,
                   scale: ColourScale | None = None) -> Colouring:
    offset = quantity.offset(condition)
    value_sets = [field_values(s, quantity.field_attr, offset).compressed() for s in slices]
    if scale is not None:
        norm = scale.field_norm()
    else:
        norm = style.colour_norm(value_sets, quantity.display_centre(condition))
    values = np.concatenate(value_sets) if value_sets else np.zeros(0)
    data_range = (float(values.min()), float(values.max())) if values.size else (np.nan, np.nan)
    return Colouring(quantity, norm, style.GREYED_CMAP if greyed else quantity.cmap, offset, condition, data_range)


def draw_scalar(ax, field: FieldSlice, colouring: Colouring, greyed: bool):
    """Filled contours of the quantity (solid cells masked); greyscale when outside the simulated window."""
    values = field_values(field, colouring.quantity.field_attr, colouring.offset)
    return ax.contourf(field.coord1, field.coord2, values, levels=style.contour_levels(colouring.norm),
                       norm=colouring.norm, cmap=colouring.cmap, extend="both", alpha=0.45 if greyed else 1.0,
                       zorder=1)


def draw_streamlines(ax, field: FieldSlice, colour: str, greyed: bool, *, density=(2.6, 1.4),
                     in_plane_weighted: bool = False, arrows: bool = False) -> None:
    """Streamlines of the in-plane velocity; skipped (logged) when the grid is not uniform."""
    fluid = ~field.solid
    u1 = np.ma.masked_where(~fluid, field.u1)
    u2 = np.ma.masked_where(~fluid, field.u2)
    in_plane = np.hypot(field.u1, field.u2)
    if not np.any(in_plane[fluid] > 0):
        return
    linewidth = 0.6
    if in_plane_weighted:
        peak = float(np.max(in_plane[fluid]))
        linewidth = 0.4 + 1.6 * np.clip(in_plane / peak, 0.0, 1.0)
    try:
        streams = ax.streamplot(field.coord1, field.coord2, u1, u2, density=density,
                                color=style.STREAMLINE_GREYED if greyed else colour, linewidth=linewidth,
                                arrowsize=0.7 if arrows else 0.0, arrowstyle="-|>" if arrows else "-", zorder=2)
    except ValueError as error:
        logger.info("streamlines skipped: %s", error)
        return
    streams.lines.set_alpha(0.3 if greyed else 0.65)
    streams.lines.set_gid("streamlines")
    streams.arrows.set_alpha(0.3 if greyed else 0.65)


def draw_solids(ax, field: FieldSlice, fins_in_flow: bool) -> None:
    """Grey body (mask + outline); fins dashed when not part of the flow (2D) or filled obstacles (3D)."""
    if field.solid.any():
        ax.contourf(field.coord1, field.coord2, field.solid.astype(float), levels=[0.5, 1.5],
                    colors=[style.BODY_FACE], zorder=3)
    if not field.outlines:
        return
    ax.add_patch(Polygon(field.outlines[0], closed=True, facecolor=style.BODY_FACE, edgecolor=style.BODY_EDGE,
                         linewidth=1.0, zorder=4, gid="body"))
    for fin in field.outlines[1:]:
        if fins_in_flow:
            ax.add_patch(Polygon(fin, closed=True, facecolor=style.FIN_FACE, edgecolor=style.FIN_EDGE,
                                 linewidth=1.0, zorder=4, gid="fin-outline"))
        else:
            closed = np.vstack([fin, fin[:1]])
            ax.plot(closed[:, 0], closed[:, 1], linestyle="--", color=style.FIN_OUTLINE_2D, linewidth=1.5,
                    zorder=5, gid="fin-outline")


def draw_wake(ax, wake: WakeRegion) -> None:
    """Hatched closure polygon of the modelled base wake, mirrored about the axis."""
    if wake.length <= 0 or len(wake.x) < 2:
        return
    upper = np.column_stack([wake.x, wake.r])
    lower = np.column_stack([wake.x, -wake.r])[::-1]
    ax.add_patch(Polygon(np.vstack([upper, lower]), closed=True, facecolor=style.WAKE_FACE,
                         edgecolor=style.WAKE_EDGE, hatch="////", linewidth=0.8, zorder=3.5, gid="wake-hatch",
                         label=style.WAKE_LABEL))


def add_colorbar(fig, mappable, ax, colouring: Colouring, **kwargs):
    """Vertical colorbar in physical units, a normalised scale on its left (V/V∞, Cp, M/M∞) and notes when the
    robust colour limits clip the data (e.g. the stagnation point's V → 0)."""
    quantity, condition, norm = colouring.quantity, colouring.condition, colouring.norm
    reference = quantity.reference_value(condition)
    colorbar = fig.colorbar(mappable, ax=ax, pad=0.05 if reference else 0.015, fraction=0.04, **kwargs)
    colorbar.set_label(quantity.colorbar_text(condition), fontsize=9)
    colorbar.ax.tick_params(labelsize=8)
    ticks = MaxNLocator(nbins=8).tick_values(norm.vmin, norm.vmax)
    span = 1e-9 * max(abs(norm.vmax - norm.vmin), 1.0)
    colorbar.set_ticks(ticks[(ticks >= norm.vmin - span) & (ticks <= norm.vmax + span)])
    colorbar.formatter = ScalarFormatter(useOffset=False)
    colorbar.update_ticks()
    if reference:
        secondary = colorbar.ax.secondary_yaxis("left", functions=(lambda v: v / reference, lambda w: w * reference))
        secondary.set_ylabel(quantity.reference_label, fontsize=8, labelpad=1)
        secondary.tick_params(labelsize=7)
    _note_clipping(colorbar, colouring)
    return colorbar


def _note_clipping(colorbar, colouring: Colouring) -> None:
    low, high = colouring.data_range
    unit = f" {colouring.quantity.unit}" if colouring.quantity.unit else ""
    tolerance = 1e-6 * max(abs(colouring.norm.vmax - colouring.norm.vmin), 1e-12)
    if np.isfinite(low) and low < colouring.norm.vmin - tolerance:
        colorbar.ax.text(0.5, -0.07, f"min {style.format_sig(low)}{unit}", transform=colorbar.ax.transAxes,
                         ha="center", va="top", fontsize=7, color="#3c4043", gid="clip-note")
    if np.isfinite(high) and high > colouring.norm.vmax + tolerance:
        colorbar.ax.text(0.5, 1.07, f"max {style.format_sig(high)}{unit}", transform=colorbar.ax.transAxes,
                         ha="center", va="bottom", fontsize=7, color="#3c4043", gid="clip-note")


def draw_greyed_overlay(ax) -> None:
    ax.text(0.5, 0.5, style.OUT_OF_WINDOW_NOTE, transform=ax.transAxes, ha="center", va="center", fontsize=13,
            color="#202124", zorder=10, gid="greyed-overlay",
            bbox={"boxstyle": "round,pad=0.6", "facecolor": "white", "edgecolor": "#9aa0a6", "alpha": 0.92})


# ---------------------------------------------------------------------------------------------- private layout
def _draw_missing_field(ax, title: str) -> None:
    ax.set_axis_off()
    ax.set_title(title, fontsize=10, loc="left")
    ax.text(0.5, 0.5, style.NO_FIELD_NOTE, transform=ax.transAxes, ha="center", va="center", fontsize=12,
            color="#5f6368")


def _finish_axes(ax, field: FieldSlice, xlim, ylim, zoom: str) -> None:
    ax.set_facecolor(style.FIELD_BACKGROUND)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    if zoom == "full":
        ax.set_aspect("auto")
        ax.set_ylabel(f"{field.axis_labels[1]} — radial scale exaggerated", fontsize=9)
    else:
        ax.set_aspect("equal", adjustable="box")
        ax.set_ylabel(field.axis_labels[1], fontsize=9)
    ax.set_xlabel(field.axis_labels[0], fontsize=9)
    ax.tick_params(labelsize=8)


def _add_legend(ax, wake: WakeRegion, has_fins: bool) -> None:
    handles = [Patch(facecolor=style.BODY_FACE, edgecolor=style.BODY_EDGE, label="body")]
    if wake.length > 0:
        handles.append(Patch(facecolor=style.WAKE_FACE, edgecolor=style.WAKE_EDGE, hatch="////",
                             label=style.WAKE_LABEL))
    if has_fins:
        handles.append(Line2D([], [], color=style.FIN_OUTLINE_2D, linestyle="--", label=style.FIN_NOTE_2D))
    legend = ax.legend(handles=handles, loc="upper right", fontsize=7.5, framealpha=0.85)
    legend.set_zorder(9)


def _add_info_box(ax, result: FlowResult, view: FieldView) -> None:
    drag = result.drag
    lines = [f"Cd = {drag.cd_total:.3f}  (friction {drag.cd_friction_body:.3f} · pressure "
             f"{drag.cd_pressure_body:.3f} · base {drag.cd_base:.3f} · fins {drag.cd_fins:.3f})",
             f"drag = {style.format_sig(drag.drag_force(view.condition.dynamic_pressure))} N · q = "
             f"{style.format_sig(view.condition.dynamic_pressure)} Pa · {result.panel_count} panels"]
    ax.text(0.01, 0.02, "\n".join(lines), transform=ax.transAxes, fontsize=7.5, va="bottom", ha="left",
            color="#202124", zorder=9,
            bbox={"boxstyle": "round,pad=0.4", "facecolor": "white", "edgecolor": "none", "alpha": 0.8})
