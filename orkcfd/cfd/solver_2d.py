"""2D axisymmetric panel-method solver (mode "2d"): ring-source inviscid solve, BL/drag evaluation via the shared
viscous module and the meridional flow field (velocity, pressure, local Mach) on a uniform grid.
"""

from __future__ import annotations

import logging
import time

import numpy as np

from orkcfd.cfd import axisym_panel, compressibility, empirical, profile, viscous
from orkcfd.model import (
    AnalysisCancelled, CancelCheck, FieldSlice, FlowCondition, FlowResult, InviscidSolution, MeridianVelocity, Rocket,
    SolverSettings, WakeRegion,
)

logger = logging.getLogger(__name__)

MODE = "2d"
FIELD_MARGIN_LENGTHS = 0.25      # field extends this many rocket lengths ahead of the nose and behind the wake


def _check_cancel(cancel: CancelCheck | None) -> None:
    if cancel is not None and cancel():
        raise AnalysisCancelled("2D solve cancelled")


def _panels_from_payload(payload) -> axisym_panel.PanelGeometry:
    """Rebuild the beta-scaled panel geometry stored in an InviscidSolution payload."""
    return axisym_panel.PanelGeometry(x0=payload["panel_x0"], r0=payload["panel_r0"],
                                      x1=payload["panel_x1"], r1=payload["panel_r1"])


def _wake_panel_mask(node_x: np.ndarray, node_r: np.ndarray, is_wake_node: np.ndarray,
                     wake: WakeRegion) -> np.ndarray:
    """Closure panels: touching a wake node and lying aft of the wake start (independent of junction flagging)."""
    keep = axisym_panel.valid_panel_mask(node_x, node_r)
    if wake.length <= 0.0:
        return np.zeros(int(np.count_nonzero(keep)), dtype=bool)
    flags = np.asarray(is_wake_node, dtype=bool)
    mid_x = 0.5 * (node_x[:-1] + node_x[1:])
    return ((flags[:-1] | flags[1:]) & (mid_x > wake.x_start))[keep]


def _physical_perturbation(u_inc: np.ndarray, v_inc: np.ndarray, mach: float,
                           settings: SolverSettings) -> tuple[np.ndarray, np.ndarray]:
    """Göthert map from the incompressible beta-scaled solution to physical perturbations at `mach`."""
    return (compressibility.rescale_axial(u_inc, 0.0, mach, settings),
            compressibility.rescale_lateral(v_inc, 0.0, mach, settings))


def _body_meridian(panels: axisym_panel.PanelGeometry, sigma: np.ndarray, body: np.ndarray, beta: float,
                   mach_used: float, settings: SolverSettings) -> MeridianVelocity:
    """Edge velocity ratio at the control points of the body (non-wake) panels."""
    u_inc, v_inc = axisym_panel.surface_perturbation(panels, sigma)
    u_phys, v_phys = _physical_perturbation(u_inc, v_inc, mach_used, settings)
    mid_x, mid_r = panels.midpoint
    physical_length = np.hypot(panels.x1 - panels.x0, (panels.r1 - panels.r0) / beta)
    s_mid = np.cumsum(physical_length) - 0.5 * physical_length
    ratio = np.hypot(1.0 + u_phys, v_phys)
    return MeridianVelocity(label="meridian", x=mid_x[body], r=mid_r[body] / beta, s=s_mid[body],
                            velocity_ratio=ratio[body])


class AxisymmetricSolver:
    """FlowSolver for axisymmetric (fin-less) potential flow with boundary-layer coupling."""

    mode = MODE

    def solve_inviscid(self, rocket: Rocket, mach: float, settings: SolverSettings,
                       cancel: CancelCheck | None = None) -> InviscidSolution:
        """Ring-source panel solve for unit axial freestream at the clamped Mach number (Göthert-scaled body)."""
        started = time.perf_counter()
        mach_used, beta = compressibility.clamp_mach(mach, settings)
        wake = profile.wake_region(rocket, settings)
        node_x, node_r, is_wake_node = profile.meridian_nodes(rocket, wake, settings.axisym_panels)
        node_x, node_r = np.asarray(node_x, dtype=float), np.asarray(node_r, dtype=float)
        panels = axisym_panel.panels_from_nodes(node_x, beta * node_r)
        _check_cancel(cancel)
        sigma = axisym_panel.solve_source_strengths(panels)
        _check_cancel(cancel)
        wake_panels = _wake_panel_mask(node_x, node_r, is_wake_node, wake)
        meridian = _body_meridian(panels, sigma, ~wake_panels, beta, mach_used, settings)
        payload = {"panel_x0": panels.x0, "panel_r0": panels.r0, "panel_x1": panels.x1, "panel_r1": panels.r1,
                   "sigma": sigma, "wake_panel": wake_panels, "beta": np.array([beta])}
        elapsed = time.perf_counter() - started
        logger.debug("2D inviscid solve: %d panels, M=%.3f, %.3f s", panels.count, mach_used, elapsed)
        return InviscidSolution(mode=MODE, geometry_key=rocket.geometry_key(), settings_key=settings.key(),
                                mach_used=mach_used, meridians=(meridian,),
                                fin_strips=viscous.fin_strips_from_body(rocket, meridian), wake=wake,
                                payload=payload, panel_count=panels.count, solve_seconds=elapsed,
                                warnings=compressibility.mach_warnings(mach, settings))

    def evaluate(self, rocket: Rocket, inviscid: InviscidSolution, condition: FlowCondition,
                 settings: SolverSettings, with_fields: bool, cancel: CancelCheck | None = None) -> FlowResult:
        """Boundary layer + drag at `condition` (shared viscous module), plus the meridional field if requested."""
        started = time.perf_counter()
        surfaces, drag, viscous_warnings = viscous.surface_and_drag(rocket, inviscid, condition, settings)
        fields = (meridional_field(rocket, inviscid, condition, settings, cancel),) if with_fields else ()
        mach_used, _ = compressibility.clamp_mach(condition.mach, settings)
        warnings = tuple(dict.fromkeys(inviscid.warnings + tuple(viscous_warnings)))
        return FlowResult(mode=MODE, condition=condition, surfaces=surfaces, fields=fields, drag=drag,
                          mach_used=mach_used, inviscid_mach=inviscid.mach_used, wake=inviscid.wake,
                          panel_count=inviscid.panel_count,
                          solve_seconds=inviscid.solve_seconds + time.perf_counter() - started,
                          warnings=warnings, surface_mesh=None)

    def solve(self, rocket: Rocket, condition: FlowCondition, settings: SolverSettings,
              cancel: CancelCheck | None = None) -> FlowResult:
        inviscid = self.solve_inviscid(rocket, condition.mach, settings, cancel)
        return self.evaluate(rocket, inviscid, condition, settings, True, cancel)


# ---------------------------------------------------------------------------------------------------------------
# Meridional field
# ---------------------------------------------------------------------------------------------------------------

def field_grid(rocket: Rocket, wake: WakeRegion, settings: SolverSettings) -> tuple[np.ndarray, np.ndarray]:
    """Uniform 1-D grids: x from 0.25 L ahead of the nose to 0.25 L behind the wake; r from 0 to extent radii."""
    length = rocket.length
    aft_end = max(rocket.x_start + length, wake.x_start + wake.length)
    coord_x = np.linspace(rocket.x_start - FIELD_MARGIN_LENGTHS * length, aft_end + FIELD_MARGIN_LENGTHS * length,
                          settings.field_nx)
    coord_r = np.linspace(0.0, settings.field_extent_radii * rocket.max_radius, settings.field_nr)
    return coord_x, coord_r


def wake_mask(wake: WakeRegion, grid_x: np.ndarray, grid_r: np.ndarray) -> np.ndarray:
    """True inside the modelled wake closure outline."""
    if wake.length <= 0.0:
        return np.zeros(grid_x.shape, dtype=bool)
    inside_x = (grid_x >= wake.x_start) & (grid_x <= wake.x_start + wake.length)
    order = np.argsort(wake.x)
    closure_r = np.interp(grid_x, np.asarray(wake.x)[order], np.asarray(wake.r)[order], left=0.0, right=0.0)
    return inside_x & (grid_r < closure_r)


def field_outlines(rocket: Rocket) -> tuple[np.ndarray, ...]:
    """Body profile polyline first, then each fin set's planform polygon in (x, r) (fins not in the 2D flow)."""
    outline_x, outline_r = rocket.outline()
    outlines = [np.column_stack([outline_x, outline_r])]
    for fin_set in rocket.fin_sets:
        points = np.array(fin_set.points + fin_set.points[:1], dtype=float)
        outlines.append(np.column_stack([fin_set.x_root_le + points[:, 0], fin_set.body_radius + points[:, 1]]))
    return tuple(outlines)


def _fluid_velocity(inviscid: InviscidSolution, condition: FlowCondition, settings: SolverSettings,
                    points_x: np.ndarray, points_r: np.ndarray,
                    cancel: CancelCheck | None) -> tuple[np.ndarray, np.ndarray]:
    """Physical perturbation (u', v') per unit V∞ at `condition`, rescaled from the inviscid solve's Mach (§4.3)."""
    payload = inviscid.payload
    beta_inviscid = float(payload["beta"][0])
    u_inc, v_inc = axisym_panel.induced_velocity(_panels_from_payload(payload), payload["sigma"], points_x,
                                                 beta_inviscid * points_r, cancel)
    u_solve, v_solve = _physical_perturbation(u_inc, v_inc, inviscid.mach_used, settings)
    return (compressibility.rescale_axial(u_solve, inviscid.mach_used, condition.mach, settings),
            compressibility.rescale_lateral(v_solve, inviscid.mach_used, condition.mach, settings))


def _quiescent_cp(condition: FlowCondition, solid: np.ndarray, wake: np.ndarray) -> np.ndarray:
    """Cp of stagnant regions: stagnation (1) inside the body, empirical base pressure in the dead-air wake."""
    base_cp = empirical.base_pressure_coefficient(condition.mach, condition.thrusting)
    return np.where(wake, base_cp, 1.0)[solid | wake]


def meridional_field(rocket: Rocket, inviscid: InviscidSolution, condition: FlowCondition,
                     settings: SolverSettings, cancel: CancelCheck | None = None) -> FieldSlice:
    """Velocity, Cp, static pressure and local Mach on the uniform meridional grid (r >= 0)."""
    coord_x, coord_r = field_grid(rocket, inviscid.wake, settings)
    grid_x, grid_r = np.meshgrid(coord_x, coord_r)
    solid = grid_r < rocket.radius_at(grid_x)
    wake = wake_mask(inviscid.wake, grid_x, grid_r) & ~solid
    fluid = ~(solid | wake)
    u_pert, v_pert = np.zeros(grid_x.shape), np.zeros(grid_x.shape)
    u_pert[fluid], v_pert[fluid] = _fluid_velocity(inviscid, condition, settings, grid_x[fluid], grid_r[fluid],
                                                   cancel)
    v_inf = condition.velocity
    mach_used, _ = compressibility.clamp_mach(condition.mach, settings)
    u1 = np.where(fluid, v_inf * (1.0 + u_pert), 0.0)
    u2 = np.where(fluid, v_inf * v_pert, 0.0)
    cp = np.empty(grid_x.shape)
    cp[fluid] = compressibility.cp_from_perturbation(v_inf * u_pert[fluid], (v_inf * v_pert[fluid]) ** 2, v_inf,
                                                     mach_used)
    cp[~fluid] = _quiescent_cp(condition, solid, wake)
    local_mach = np.where(fluid, compressibility.local_mach(cp, mach_used), 0.0)
    return FieldSlice(plane="meridional", axis_labels=("x (m)", "r (m)"), coord1=coord_x, coord2=coord_r,
                      u1=u1, u2=u2, speed=np.hypot(u1, u2), cp=cp,
                      pressure=condition.pressure + condition.dynamic_pressure * cp, local_mach=local_mach,
                      solid=solid, wake=wake, outlines=field_outlines(rocket))
