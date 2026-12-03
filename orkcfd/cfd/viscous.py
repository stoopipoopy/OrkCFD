"""Shared viscous evaluation for both solvers: rescale an InviscidSolution to a flight condition, then boundary
layer, surface Cp / local Mach and drag ("evaluate without fields"), plus fin strips derived from body velocity.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from orkcfd.cfd import compressibility, empirical, profile
from orkcfd.cfd.boundary_layer import BoundaryLayerResult, solve_boundary_layer
from orkcfd.cfd.drag import assemble_drag, body_cp
from orkcfd.model.flow import (
    DragBreakdown, FinStripVelocity, FlowCondition, InviscidSolution, MeridianVelocity, SolverSettings,
    SurfaceDistribution,
)
from orkcfd.model.geometry import FinSet, Rocket

FIN_STRIPS_PER_FIN = 6      # spanwise strips per fin when strips are derived from the body velocity (2D)


# ---------------------------------------------------------------------------------------------------------------
# Fin strips from body velocity (axisymmetric mode)
# ---------------------------------------------------------------------------------------------------------------

def _root_velocity_ratio(fin_set: FinSet, meridian: MeridianVelocity) -> float:
    """Mean body edge-velocity ratio over the fin root chord."""
    x_root = fin_set.x_root_le + np.linspace(0.0, fin_set.root_chord, 9)
    return float(np.mean(np.interp(x_root, meridian.x, meridian.velocity_ratio)))


def _fin_set_strips(index: int, fin_set: FinSet, meridian: MeridianVelocity) -> list[FinStripVelocity]:
    """Spanwise strips of one fin; the body perturbation decays like (R / (R + y))^2 away from the body."""
    root_ratio = _root_velocity_ratio(fin_set, meridian)
    width = fin_set.span / FIN_STRIPS_PER_FIN
    strips = []
    for k in range(FIN_STRIPS_PER_FIN):
        span_y = (k + 0.5) * width
        decay = (fin_set.body_radius / (fin_set.body_radius + span_y)) ** 2 if fin_set.body_radius > 0 else 0.0
        strips.append(FinStripVelocity(fin_set_index=index, span_y=span_y, chord=profile.fin_chord_at(fin_set, span_y),
                                       width=width, velocity_ratio=1.0 + (root_ratio - 1.0) * decay))
    return strips


def fin_strips_from_body(rocket: Rocket, meridian: MeridianVelocity) -> tuple[FinStripVelocity, ...]:
    """Fin strips (one representative fin per set) with edge velocity taken from the body meridian at the root."""
    strips: list[FinStripVelocity] = []
    for index, fin_set in enumerate(rocket.fin_sets):
        if fin_set.span > 0.0:
            strips += _fin_set_strips(index, fin_set, meridian)
    return tuple(strips)


# ---------------------------------------------------------------------------------------------------------------
# Surface distributions and drag
# ---------------------------------------------------------------------------------------------------------------

def body_roughness(rocket: Rocket) -> float:
    """Roughness height of the body, taken from the finish of its longest section."""
    longest = max(rocket.sections, key=lambda section: section.length)
    return empirical.roughness_height(longest.finish)


def _surface(rocket: Rocket, meridian: MeridianVelocity, layer: BoundaryLayerResult,
             mach_used: float) -> SurfaceDistribution:
    cp = body_cp(rocket, meridian, layer, mach_used)
    return SurfaceDistribution(x=meridian.x, r=meridian.r, cp=cp, velocity_ratio=meridian.velocity_ratio,
                               local_mach=compressibility.local_mach(cp, mach_used), cf=layer.cf,
                               displacement_thickness=layer.delta_star, separated=layer.separated,
                               label=meridian.label)


def _rescaled_strips(strips: tuple[FinStripVelocity, ...], mach_from: float, mach_to: float,
                     settings: SolverSettings) -> tuple[FinStripVelocity, ...]:
    return tuple(replace(strip, velocity_ratio=float(compressibility.rescale_velocity_ratio(
        strip.velocity_ratio, mach_from, mach_to, settings))) for strip in strips)


def _separation_warnings(surfaces: tuple[SurfaceDistribution, ...]) -> tuple[str, ...]:
    warnings = []
    for surface in surfaces:
        hits = np.flatnonzero(surface.separated)
        if hits.size:
            warnings.append(f"boundary layer separates on the {surface.label} at x = {surface.x[hits[0]]:.3f} m")
    return tuple(warnings)


def surface_and_drag(rocket: Rocket, inviscid: InviscidSolution, condition: FlowCondition,
                     settings: SolverSettings) -> tuple[tuple[SurfaceDistribution, ...], DragBreakdown, tuple[str, ...]]:
    """Surfaces (one per meridian), drag and new warnings at `condition`, rescaled from the inviscid Mach.

    Pressure, base and fin drag come from the first meridian; body friction is averaged over all meridians
    (circumferential average in 3D).
    """
    mach_used, _ = compressibility.clamp_mach(condition.mach, settings)
    roughness = body_roughness(rocket)
    corners = profile.sharp_corners(rocket)
    strips = _rescaled_strips(inviscid.fin_strips, inviscid.mach_used, condition.mach, settings)
    surfaces, drags = [], []
    for meridian in inviscid.meridians:
        rescaled = compressibility.rescale_meridian(meridian, inviscid.mach_used, condition.mach, settings)
        layer = solve_boundary_layer(rescaled, condition, roughness, settings, corners)
        surfaces.append(_surface(rocket, rescaled, layer, mach_used))
        drags.append(assemble_drag(rocket, rescaled, layer, strips, condition, inviscid.wake, settings))
    friction = float(np.mean([drag.cd_friction_body for drag in drags]))
    drag = replace(drags[0], cd_friction_body=friction)
    surfaces = tuple(surfaces)
    warnings = compressibility.mach_warnings(condition.mach, settings) + _separation_warnings(surfaces)
    return surfaces, drag, warnings
