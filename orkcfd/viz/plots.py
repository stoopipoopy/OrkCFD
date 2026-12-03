"""Line plots: Cd and drag force over the flight (CFD vs OpenRocket), body surface distributions, mass and CG."""

from __future__ import annotations

import numpy as np

from orkcfd.model.analysis import CdSeries, MassSeries
from orkcfd.model.flow import FlowResult, SurfaceDistribution
from orkcfd.viz import style

COMPONENTS = ("friction", "pressure", "base", "fins")


# ---------------------------------------------------------------------------------------------- drag
def draw_cd(fig, cd: CdSeries, t_now: float | None) -> None:
    """Cd CFD vs OpenRocket with a Δ subplot and drag force; steady results as a single breakdown bar."""
    fig.clear()
    fig.set_facecolor(style.FIGURE_FACE)
    if len(cd.time) <= 1:
        _draw_cd_steady(fig, cd)
    else:
        grid = fig.add_gridspec(3, 1, height_ratios=(3.0, 1.3, 2.0), hspace=0.12)
        ax_cd = fig.add_subplot(grid[0])
        ax_delta = fig.add_subplot(grid[1], sharex=ax_cd)
        ax_force = fig.add_subplot(grid[2], sharex=ax_cd)
        _plot_cd(ax_cd, cd, t_now)
        _plot_delta(ax_delta, cd)
        _plot_force(ax_force, cd)
        ax_cd.set_xlim(cd.time[0], cd.time[-1])          # pinned: scrubbing past the data must not rescale
        for ax in (ax_cd, ax_delta, ax_force):
            style.mark_time(ax, t_now)
        for ax in (ax_cd, ax_delta):
            ax.tick_params(labelbottom=False)
        ax_force.set_xlabel("time (s)", fontsize=9)
    style.figure_note(fig, style.CD_CAPTION)


def _components(cd: CdSeries) -> list[np.ndarray]:
    return [cd.cd_friction, cd.cd_pressure, cd.cd_base, cd.cd_fins]


def _plot_cd(ax, cd: CdSeries, t_now: float | None) -> None:
    style.style_axes(ax)
    ax.stackplot(cd.time, *_components(cd), colors=[style.COMPONENT_COLOURS[c] for c in COMPONENTS], alpha=0.45,
                 labels=[f"CFD {name}" for name in COMPONENTS])
    ax.plot(cd.time, cd.cd_cfd, color=style.CFD_COLOUR, linewidth=2.2,
            label=f"OrkCFD Cd (mean {np.nanmean(cd.cd_cfd):.3f})")
    if cd.cd_openrocket is not None:
        ax.plot(cd.time, cd.cd_openrocket, color=style.OPENROCKET_COLOUR, linewidth=2.0, linestyle="--",
                label=f"OpenRocket Cd (mean {np.nanmean(cd.cd_openrocket):.3f})")
    ax.set_ylabel("drag coefficient Cd", fontsize=9)
    ax.set_ylim(bottom=0.0)
    ax.legend(fontsize=7, ncol=3, loc="lower center", framealpha=0.9)
    ax.set_title("Drag coefficient over the ascent", fontsize=10, loc="left")
    if t_now is not None and cd.time[0] <= t_now <= cd.time[-1]:
        _annotate_now(ax, cd, t_now)


def _annotate_now(ax, cd: CdSeries, t_now: float) -> None:
    text = f"t = {t_now:.2f} s\nCFD {np.interp(t_now, cd.time, cd.cd_cfd):.3f}"
    if cd.cd_openrocket is not None:
        text += f"\nOR  {np.interp(t_now, cd.time, cd.cd_openrocket):.3f}"
    ax.text(0.99, 0.97, text, transform=ax.transAxes, ha="right", va="top", fontsize=8, family="monospace",
            bbox={"boxstyle": "round,pad=0.4", "facecolor": "white", "edgecolor": style.NOW_COLOUR, "alpha": 0.9})


def _plot_delta(ax, cd: CdSeries) -> None:
    style.style_axes(ax)
    ax.set_ylabel("Δ CFD−OR (%)", fontsize=9)
    percent = cd.difference_percent
    if percent is None:
        ax.text(0.5, 0.5, "OpenRocket Cd not available", transform=ax.transAxes, ha="center", va="center",
                fontsize=8, color="#5f6368")
        return
    ax.axhline(0.0, color="#5f6368", linewidth=0.8)
    ax.plot(cd.time, percent, color=style.DELTA_COLOUR, linewidth=1.6)
    ax.fill_between(cd.time, 0.0, percent, color=style.DELTA_COLOUR, alpha=0.15)


def _plot_force(ax, cd: CdSeries) -> None:
    style.style_axes(ax)
    ax.plot(cd.time, cd.drag_force_cfd, color=style.CFD_COLOUR, linewidth=1.8, label="OrkCFD")
    if cd.drag_force_openrocket is not None:
        ax.plot(cd.time, cd.drag_force_openrocket, color=style.OPENROCKET_COLOUR, linewidth=1.6, linestyle="--",
                label="OpenRocket")
    ax.set_ylabel("drag force (N)", fontsize=9)
    ax.legend(fontsize=7, loc="upper right")


def _draw_cd_steady(fig, cd: CdSeries) -> None:
    ax = fig.add_subplot(1, 1, 1)
    style.style_axes(ax)
    left = 0.0
    for name, values in zip(COMPONENTS, _components(cd)):
        ax.barh(["OrkCFD"], [values[0]], left=left, color=style.COMPONENT_COLOURS[name], edgecolor="white",
                label=f"{name} {values[0]:.3f}")
        left += values[0]
    if cd.cd_openrocket is not None and np.isfinite(cd.cd_openrocket[0]):
        ax.barh(["OpenRocket"], [cd.cd_openrocket[0]], color=style.OPENROCKET_COLOUR, label="OpenRocket")
    ax.set_xlabel("drag coefficient Cd", fontsize=9)
    ax.set_title(f"Steady CFD: Cd = {cd.cd_cfd[0]:.3f} · drag {style.format_sig(cd.drag_force_cfd[0])} N · "
                 f"M = {cd.mach[0]:.2f}", fontsize=10, loc="left")
    ax.legend(fontsize=7, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.18))


# ---------------------------------------------------------------------------------------------- surface
def draw_surface(fig, result: FlowResult) -> None:
    """Cp(x), V/V∞(x) and local Mach, cf and δ*(x) per meridian, separation shaded, body silhouette below."""
    fig.clear()
    fig.set_facecolor(style.FIGURE_FACE)
    grid = fig.add_gridspec(4, 1, height_ratios=(2.2, 1.8, 1.6, 0.55), hspace=0.1)
    axes = [fig.add_subplot(grid[0])]
    axes += [fig.add_subplot(grid[k], sharex=axes[0]) for k in (1, 2, 3)]
    ax_cp, ax_velocity, ax_layer, ax_body = axes
    for ax in axes[:3]:
        style.style_axes(ax)
        ax.tick_params(labelbottom=False)
    ax_mach, ax_delta = ax_velocity.twinx(), ax_layer.twinx()
    for index, surface in enumerate(result.surfaces):
        linestyle = style.SURFACE_LINESTYLES[index % len(style.SURFACE_LINESTYLES)]
        _plot_surface_lines(ax_cp, ax_velocity, ax_mach, ax_layer, ax_delta, surface, linestyle)
        for ax in (ax_cp, ax_velocity, ax_layer):
            _shade_separation(ax, surface)
    _label_surface_axes(ax_cp, ax_velocity, ax_mach, ax_layer, ax_delta, len(result.surfaces) > 1)
    _draw_silhouette(ax_body, result)
    condition = result.condition
    ax_cp.set_title(f"{result.mode.upper()} surface distributions · V = {condition.velocity:.0f} m/s · "
                    f"M = {condition.mach:.2f} · t = {condition.time:.2f} s", fontsize=10, loc="left")


def _plot_surface_lines(ax_cp, ax_velocity, ax_mach, ax_layer, ax_delta, surface: SurfaceDistribution,
                        linestyle: str) -> None:
    ax_cp.plot(surface.x, surface.cp, color=style.CFD_COLOUR, linestyle=linestyle, linewidth=1.6,
               label=f"Cp ({surface.label})")
    ax_velocity.plot(surface.x, surface.velocity_ratio, color="#188038", linestyle=linestyle, linewidth=1.5,
                     label=f"V/V∞ ({surface.label})")
    ax_mach.plot(surface.x, surface.local_mach, color="#e37400", linestyle=linestyle, linewidth=1.0, alpha=0.8,
                 label=f"local Mach ({surface.label})")
    ax_layer.plot(surface.x, surface.cf * 1e3, color="#a142f4", linestyle=linestyle, linewidth=1.4,
                  label=f"cf ({surface.label})")
    ax_delta.plot(surface.x, surface.displacement_thickness * 1e3, color="#5f6368", linestyle=linestyle,
                  linewidth=1.0, label=f"δ* ({surface.label})")


def _shade_separation(ax, surface: SurfaceDistribution) -> None:
    separated = np.asarray(surface.separated, dtype=bool)
    if not separated.any():
        return
    edges = np.diff(np.concatenate(([0], separated.astype(int), [0])))
    for start, stop in zip(np.nonzero(edges == 1)[0], np.nonzero(edges == -1)[0]):
        ax.axvspan(surface.x[start], surface.x[stop - 1], color=style.SEPARATION_COLOUR, alpha=0.12,
                   gid="separation")


def _label_surface_axes(ax_cp, ax_velocity, ax_mach, ax_layer, ax_delta, several: bool) -> None:
    ax_cp.invert_yaxis()
    ax_cp.axhline(0.0, color="#9aa0a6", linewidth=0.8)
    ax_cp.set_ylabel("Cp (inverted)", fontsize=9)
    ax_velocity.axhline(1.0, color="#9aa0a6", linewidth=0.8)
    ax_velocity.set_ylabel("V/V∞", fontsize=9, color="#188038")
    ax_mach.set_ylabel("local Mach", fontsize=9, color="#e37400")
    ax_layer.set_ylabel("cf ×10³", fontsize=9, color="#a142f4")
    ax_delta.set_ylabel("δ* (mm)", fontsize=9, color="#5f6368")
    for ax in (ax_mach, ax_delta):
        ax.tick_params(labelsize=8)
        ax.spines["top"].set_visible(False)
    if several:
        ax_cp.legend(fontsize=7, loc="lower right")


def _draw_silhouette(ax, result: FlowResult) -> None:
    surface = result.surfaces[0] if result.surfaces else None
    ax.set_yticks([])
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.set_xlabel("x from nose tip (m)", fontsize=9)
    ax.tick_params(labelsize=8)
    if surface is None:
        return
    ax.fill_between(surface.x, -surface.r, surface.r, color=style.BODY_FACE, edgecolor=style.BODY_EDGE,
                    linewidth=0.8)
    wake = result.wake
    if wake.length > 0:
        ax.fill_between(wake.x, -wake.r, wake.r, facecolor="none", edgecolor="#5f6368", hatch="////",
                        linewidth=0.5, gid="wake-hatch")
    ax.set_aspect("equal", adjustable="datalim")


# ---------------------------------------------------------------------------------------------- mass
def draw_mass(fig, mass: MassSeries, t_now: float | None) -> None:
    """Total and motor mass with CG location over time; burnout marked, boost phase shaded."""
    fig.clear()
    fig.set_facecolor(style.FIGURE_FACE)
    ax = fig.add_subplot(1, 1, 1)
    style.style_axes(ax)
    ax_cg = ax.twinx()
    burnout_index = _burnout_index(mass.mass)
    if burnout_index is not None:
        ax.axvspan(mass.time[0], mass.time[burnout_index], color=style.BOOST_SHADE, alpha=0.12, label="motor burning")
    ax.plot(mass.time, mass.mass, color=style.MASS_COLOUR, linewidth=2.0, label="total mass")
    ax.plot(mass.time, mass.motor_mass, color=style.MOTOR_MASS_COLOUR, linewidth=1.4, linestyle="--",
            label="motor mass")
    ax_cg.plot(mass.time, mass.cg, color=style.CG_COLOUR, linewidth=1.4, label="CG (from nose tip)")
    _mark_mass_events(ax, mass, burnout_index)
    if len(mass.time) > 1:
        ax.set_xlim(mass.time[0], mass.time[-1])     # pinned: scrubbing past the data must not rescale
    style.mark_time(ax, t_now)
    ax.set_xlabel("time (s)", fontsize=9)
    ax.set_ylabel("mass (kg)", fontsize=9)
    ax_cg.set_ylabel("CG location (m from nose tip)", fontsize=9, color=style.CG_COLOUR)
    ax_cg.tick_params(labelsize=8)
    ax_cg.spines["top"].set_visible(False)
    handles = ax.get_legend_handles_labels()[0] + ax_cg.get_legend_handles_labels()[0]
    ax.legend(handles=handles, fontsize=7.5, loc="center right")
    source = "mass model" if mass.source == "model" else "file flight data (mass model unavailable)"
    ax.set_title(f"Mass and CG over the flight — source: {source}", fontsize=10, loc="left")


def _burnout_index(mass: np.ndarray) -> int | None:
    """First sample at which the mass reaches its final (burnt-out) value; None if mass is constant."""
    span = float(np.nanmax(mass) - np.nanmin(mass))
    if span <= 0 or not np.isfinite(span):
        return None
    return int(np.argmax(mass <= np.nanmin(mass) + 1e-4 * span))


def _mark_mass_events(ax, mass: MassSeries, burnout_index: int | None) -> None:
    ax.annotate(f"launch {mass.mass[0]:.3f} kg", (mass.time[0], mass.mass[0]), xytext=(8, 6),
                textcoords="offset points", fontsize=8, color=style.MASS_COLOUR)
    if burnout_index is None:
        return
    t_burnout, m_burnout = mass.time[burnout_index], mass.mass[burnout_index]
    ax.plot([t_burnout], [m_burnout], marker="o", color=style.NOW_COLOUR, markersize=6, zorder=6, gid="burnout")
    ax.annotate(f"burnout t = {t_burnout:.2f} s, {m_burnout:.3f} kg", (t_burnout, m_burnout), xytext=(10, 10),
                textcoords="offset points", fontsize=8, color=style.NOW_COLOUR)
