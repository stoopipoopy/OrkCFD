"""Drag assembly shared by both CFD modes: body friction, forebody pressure, base and fin drag -> DragBreakdown.

The only home of drag integration (SPEC §5.3a.4). All coefficients use `rocket.reference_area`.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from orkcfd.cfd import compressibility, empirical, profile
from orkcfd.cfd.boundary_layer import BoundaryLayerResult, mean_flat_plate_cf
from orkcfd.model.flow import DragBreakdown, FinStripVelocity, FlowCondition, MeridianVelocity, SolverSettings, WakeRegion
from orkcfd.model.geometry import FinSet, Rocket

_FACE_TOLERANCE_FRACTION = 1e-6     # axial tolerance (fraction of rocket length) for stations on a radial face


def separated_cp(cp: np.ndarray, separated: np.ndarray) -> np.ndarray:
    """Cp frozen at its separation-point value over each separated run (until the layer reattaches)."""
    cp = np.asarray(cp, dtype=float).copy()
    flags = np.asarray(separated, dtype=bool)
    starts = np.flatnonzero(flags & ~np.concatenate(([False], flags[:-1])))
    for start in starts:
        stop = start + int(np.argmin(flags[start:])) if not flags[start:].all() else len(flags)
        cp[start:stop] = cp[start]
    return cp


def face_cp(rocket: Rocket, meridian: MeridianVelocity, mach: float) -> np.ndarray:
    """Empirical Cp at meridian stations on radial faces (NaN elsewhere): the blunt-face pressure on forward-facing
    faces (flat nose, diameter increase) and the base pressure on backward-facing steps. Both faces meet a sharp
    convex corner that separates the flow, so the singular potential-flow corner suction never acts on them."""
    x, r = np.asarray(meridian.x, dtype=float), np.asarray(meridian.r, dtype=float)
    tolerance = _FACE_TOLERANCE_FRACTION * max(rocket.length, 1e-3)
    cp = np.full(len(x), np.nan)
    for x_face, r_fore, r_aft in profile.radial_faces(rocket):
        low, high = min(r_fore, r_aft), max(r_fore, r_aft)
        on_face = (np.abs(x - x_face) <= tolerance) & (r >= low - tolerance) & (r <= high + tolerance)
        cp[on_face] = (empirical.blunt_face_cp(mach) if r_aft > r_fore
                       else empirical.base_pressure_coefficient(mach, thrusting=False))
    return cp


def _corner_limited_cp(meridian: MeridianVelocity, cp: np.ndarray, corners: Sequence[profile.SharpCorner],
                      mach: float) -> np.ndarray:
    """Potential Cp limited from below by the bubble Cp within `CORNER_LIMIT_HEIGHTS` corner heights of each sharp
    corner (removes the singular, panel-count-dependent corner suction on the attached side)."""
    x, r = np.asarray(meridian.x, dtype=float), np.asarray(meridian.r, dtype=float)
    cp = cp.copy()
    for corner in corners:
        near = np.hypot(x - corner.x, r - corner.r) <= empirical.CORNER_LIMIT_HEIGHTS * corner.height
        cp[near] = np.maximum(cp[near], empirical.bubble_cp(mach, corner.forward))
    return cp


def _bubble_cp(meridian: MeridianVelocity, cp: np.ndarray, corners: Sequence[profile.SharpCorner],
               mach: float) -> np.ndarray:
    """Cp set to the empirical bubble pressure from each sharp corner to its reattachment station."""
    cp = cp.copy()
    for corner in corners:
        span = profile.corner_bubble(meridian.x, meridian.r, corner)
        if span is not None:
            _, after, reattach = span
            cp[after:reattach] = empirical.bubble_cp(mach, corner.forward)
    return cp


def _rounded_corner_cp(meridian: MeridianVelocity, cp: np.ndarray, layer: BoundaryLayerResult,
                       corners: Sequence[tuple[float, float, bool]]) -> np.ndarray:
    """Boundary-layer-rounded corners: within one boundary-layer thickness (`CORNER_ROUNDING_DISPLACEMENT_THICKNESSES`
    delta*) of the corner, Cp is limited by the potential Cp of the nearest stations just outside -- from below at
    a convex corner (suction peak), from above at a concave one (stagnation-like peak)."""
    x, r = np.asarray(meridian.x, dtype=float), np.asarray(meridian.r, dtype=float)
    cp = cp.copy()
    for x_corner, r_corner, convex in corners:
        distance = np.hypot(x - x_corner, r - r_corner)
        radius = empirical.CORNER_ROUNDING_DISPLACEMENT_THICKNESSES * layer.delta_star[int(np.argmin(distance))]
        inside = np.flatnonzero(distance < radius)
        outside = [cp[i] for i in (inside[0] - 1, inside[-1] + 1) if 0 <= i < len(cp)] if inside.size else []
        if outside:
            cp[inside] = np.maximum(cp[inside], min(outside)) if convex else np.minimum(cp[inside], max(outside))
    return cp


def body_cp(rocket: Rocket, meridian: MeridianVelocity, layer: BoundaryLayerResult, mach: float,
            faces: np.ndarray | None = None) -> np.ndarray:
    """Surface Cp used for display and drag: potential Cp (at `mach`) limited near sharp and boundary-layer-rounded
    corners, frozen over separated runs, set to the empirical bubble Cp inside sharp-corner bubbles and to `face_cp`
    on radial faces (`faces` may pass a precomputed `face_cp`)."""
    corners = profile.sharp_corners(rocket)
    cp = _corner_limited_cp(meridian, compressibility.meridian_cp(meridian, mach), corners, mach)
    cp = _rounded_corner_cp(meridian, cp, layer, profile.rounded_corners(rocket))
    cp = _bubble_cp(meridian, separated_cp(cp, layer.separated), corners, mach)
    faces = face_cp(rocket, meridian, mach) if faces is None else faces
    return np.where(np.isfinite(faces), faces, cp)


def _segment_midpoints(values: np.ndarray) -> np.ndarray:
    return 0.5 * (values[1:] + values[:-1])


def body_friction_cd(meridian: MeridianVelocity, layer: BoundaryLayerResult, reference_area: float) -> float:
    """Axial friction force coefficient: sum of cf (Ue/V)^2 cos(slope) 2 pi r ds over the body meridian."""
    x, r = np.asarray(meridian.x, dtype=float), np.asarray(meridian.r, dtype=float)
    if len(x) < 2:
        return 0.0
    shear = layer.cf * np.asarray(meridian.velocity_ratio, dtype=float) ** 2
    axial_step = np.abs(np.diff(x))                       # cos(slope) * ds along each segment
    force = np.sum(_segment_midpoints(shear) * 2.0 * np.pi * _segment_midpoints(r) * axial_step)
    return float(force / reference_area)


def body_pressure_cd(meridian: MeridianVelocity, cp: np.ndarray, reference_area: float,
                     on_face: np.ndarray | None = None) -> float:
    """Forebody pressure drag: integral of Cp over the axially projected area 2 pi r dr (body up to the wake).

    Segments touching a face station (`on_face`) take the face Cp, so a face extends right up to its corner.
    """
    r = np.asarray(meridian.r, dtype=float)
    if len(r) < 2:
        return 0.0
    cp = np.asarray(cp, dtype=float)
    segment_cp = _segment_midpoints(cp)
    if on_face is not None:
        face = np.asarray(on_face, dtype=bool)
        segment_cp = np.where(face[:-1] & ~face[1:], cp[:-1], segment_cp)
        segment_cp = np.where(face[1:] & ~face[:-1], cp[1:], segment_cp)
    projected = np.pi * np.diff(r**2)
    return float(np.sum(segment_cp * projected) / reference_area)


def base_cd(wake: WakeRegion, condition: FlowCondition, reference_area: float) -> float:
    """Base drag of the modelled wake: -Cp_base * pi r_start^2 / A_ref (zero for a closed tail)."""
    if wake.length <= 0.0 or wake.r_start <= 0.0:
        return 0.0
    cp_base = empirical.base_pressure_coefficient(condition.mach, condition.thrusting)
    return float(-cp_base * np.pi * wake.r_start**2 / reference_area)


def _fin_set_drag_area(fin_set: FinSet, strips: list[FinStripVelocity], condition: FlowCondition,
                       settings: SolverSettings) -> float:
    """Drag area (m^2, per unit q_inf) of one fin: two-face strip friction + leading- and trailing-edge drag."""
    nu = condition.dynamic_viscosity / condition.density
    roughness = empirical.roughness_height(fin_set.finish)
    friction = 0.0
    for strip in strips:
        reynolds = condition.velocity * strip.velocity_ratio * strip.chord / nu
        cf = mean_flat_plate_cf(reynolds, condition.mach, settings.transition_reynolds,
                                roughness / max(strip.chord, 1e-9))
        friction += 2.0 * cf * strip.velocity_ratio**2 * strip.chord * strip.width
    edge_area = fin_set.thickness * fin_set.span
    sweep_factor = np.cos(profile.fin_leading_edge_sweep(fin_set)) ** 2
    edges = (empirical.fin_leading_edge_cd(fin_set.cross_section, condition.mach) * sweep_factor
             + empirical.fin_trailing_edge_cd(fin_set.cross_section, condition.mach)) * edge_area
    return friction + edges


def fins_cd(rocket: Rocket, fin_strips: tuple[FinStripVelocity, ...], condition: FlowCondition,
            settings: SolverSettings, reference_area: float) -> float:
    """Drag of all fin sets; `fin_strips` describe ONE representative fin per set (multiplied by count)."""
    total = 0.0
    for index, fin_set in enumerate(rocket.fin_sets):
        strips = [strip for strip in fin_strips if strip.fin_set_index == index]
        total += fin_set.count * _fin_set_drag_area(fin_set, strips, condition, settings)
    return float(total / reference_area)


def assemble_drag(rocket: Rocket, meridian: MeridianVelocity, layer: BoundaryLayerResult,
                  fin_strips: tuple[FinStripVelocity, ...], condition: FlowCondition, wake: WakeRegion,
                  settings: SolverSettings | None = None) -> DragBreakdown:
    """DragBreakdown from a body meridian (velocity ratio at the condition's Mach), its boundary layer, fin strips
    and the wake. Pressure drag uses `body_cp` (separated-run freezing and blunt-face pressure)."""
    settings = settings or SolverSettings()
    reference_area = rocket.reference_area
    mach_used, _ = compressibility.clamp_mach(condition.mach, settings)
    faces = face_cp(rocket, meridian, mach_used)
    cp = body_cp(rocket, meridian, layer, mach_used, faces)
    return DragBreakdown(cd_friction_body=body_friction_cd(meridian, layer, reference_area),
                         cd_pressure_body=body_pressure_cd(meridian, cp, reference_area, np.isfinite(faces)),
                         cd_base=base_cd(wake, condition, reference_area),
                         cd_fins=fins_cd(rocket, fin_strips, condition, settings, reference_area),
                         reference_area=reference_area)
