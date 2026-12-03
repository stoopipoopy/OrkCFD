"""3D panel-method solver (mode "3d"): source-panel solve on the body + fin mesh, BL/drag via the shared viscous
module, meridional (through fin 0) and cross-flow (fin mid-root-chord) field slices and the Cp surface mesh.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import numpy as np

from orkcfd.cfd import compressibility, empirical, panel3d, profile, surface_mesh, viscous
from orkcfd.model import (
    CancelCheck, FieldSlice, FinStripVelocity, FlowCondition, FlowResult, InviscidSolution, MeridianVelocity, Rocket,
    SolverSettings, SurfaceMesh, WakeRegion,
)

logger = logging.getLogger(__name__)

MODE = "3d"
MERIDIAN_LABELS = ("through fin", "between fins")
FIELD_MARGIN_LENGTHS = 0.25     # meridional slice extends this many rocket lengths ahead of the nose / behind the wake
FIN_FIELD_MARGIN = 1.25         # slices reach at least this factor beyond the fin tips
OUTLINE_POINTS = 400            # body outline samples
CIRCLE_POINTS = 97              # body circle samples in the cross-flow slice
CANT_WARNING = "fin cant is not modelled in the 3D mesh (fins placed at zero cant)"
_LATERAL = np.array([1.0, 0.0, 0.0])


# ---------------------------------------------------------------------------------------------------------------
# Inviscid surface quantities
# ---------------------------------------------------------------------------------------------------------------

def _physical_perturbation(pert_inc: np.ndarray, mach_inviscid: float, mach: float,
                           settings: SolverSettings) -> tuple[np.ndarray, np.ndarray]:
    """(axial, lateral (..., 2)) physical perturbations at `mach` from the incompressible beta-scaled solution."""
    def to_mach(rescale, values):
        return rescale(rescale(values, 0.0, mach_inviscid, settings), mach_inviscid, mach, settings)
    return (to_mach(compressibility.rescale_axial, pert_inc[..., 0]),
            to_mach(compressibility.rescale_lateral, pert_inc[..., 1:]))


def _speed_ratio(axial: np.ndarray, lateral: np.ndarray) -> np.ndarray:
    return np.sqrt((1.0 + axial) ** 2 + np.sum(lateral**2, axis=-1))


def _meridian_angles(rocket: Rocket) -> tuple[float, float]:
    """Roll angles of the 'through fin' (fin 0 root) and 'between fins' meridians."""
    if not rocket.fin_sets:
        return 0.0, np.pi / 4.0
    fin_set = rocket.fin_sets[0]
    return float(fin_set.base_angle), float(fin_set.base_angle + np.pi / max(fin_set.count, 1))


def _column_speed(mesh: surface_mesh.RocketMesh, speed: np.ndarray, angle: float) -> np.ndarray:
    """Body speed per axial row, linearly interpolated in roll angle between the two nearest panel columns."""
    n_circ = mesh.n_circumferential
    body = ~mesh.is_fin
    grid = np.full((len(mesh.node_x) - 1, n_circ), np.nan)
    grid[mesh.body_row[body], mesh.body_column[body]] = speed[body]
    position = (angle - mesh.phase) / (2.0 * np.pi / n_circ) - 0.5
    first, weight = int(np.floor(position)), position - np.floor(position)
    return (1.0 - weight) * grid[:, first % n_circ] + weight * grid[:, (first + 1) % n_circ]


def _midpoints(values: np.ndarray) -> np.ndarray:
    return 0.5 * (values[:-1] + values[1:])


def _meridians(rocket: Rocket, mesh: surface_mesh.RocketMesh, speed: np.ndarray) -> tuple[MeridianVelocity, ...]:
    """'through fin' and 'between fins' body meridians at the body (non-wake) panel rows."""
    s_nodes = np.concatenate(([0.0], np.cumsum(np.hypot(np.diff(mesh.node_x), np.diff(mesh.node_r)))))
    x, r, s = _midpoints(mesh.node_x), _midpoints(mesh.node_r), _midpoints(s_nodes)
    meridians = []
    for label, angle in zip(MERIDIAN_LABELS, _meridian_angles(rocket)):
        ratio = _column_speed(mesh, speed, angle)
        keep = ~mesh.row_is_wake & np.isfinite(ratio)
        meridians.append(MeridianVelocity(label=label, x=x[keep], r=r[keep], s=s[keep], velocity_ratio=ratio[keep]))
    return tuple(meridians)


def _fin_strip_velocities(mesh: surface_mesh.RocketMesh, speed: np.ndarray,
                          area: np.ndarray) -> tuple[FinStripVelocity, ...]:
    """Area-weighted mean speed ratio over both faces of each spanwise strip of fin 0 of every set."""
    selected = (mesh.fin_number == 0) & (mesh.fin_strip >= 0)
    count = len(mesh.strips)
    weighted = np.bincount(mesh.fin_strip[selected], weights=(area * speed)[selected], minlength=count)
    total = np.bincount(mesh.fin_strip[selected], weights=area[selected], minlength=count)
    ratio = weighted / np.maximum(total, 1e-300)
    return tuple(FinStripVelocity(fin_set_index=strip.fin_set_index, span_y=strip.span_y, chord=strip.chord,
                                  width=strip.width, velocity_ratio=float(value))
                 for strip, value in zip(mesh.strips, ratio))


def _solver_warnings(rocket: Rocket, mach: float, settings: SolverSettings) -> tuple[str, ...]:
    cant = (CANT_WARNING,) if any(abs(fin_set.cant) > 1e-9 for fin_set in rocket.fin_sets) else ()
    return compressibility.mach_warnings(mach, settings) + cant


# ---------------------------------------------------------------------------------------------------------------
# Field slices
# ---------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True, eq=False)
class _Plane:
    """Uniform slice grid: physical points (n2, n1, 3) and the in-plane unit vectors of coord1 / coord2."""

    plane: str
    axis_labels: tuple[str, str]
    coord1: np.ndarray
    coord2: np.ndarray
    points: np.ndarray
    unit1: np.ndarray
    unit2: np.ndarray

    @property
    def cell_size(self) -> float:
        return float(max(np.ptp(self.coord1) / max(len(self.coord1) - 1, 1),
                         np.ptp(self.coord2) / max(len(self.coord2) - 1, 1)))


@dataclass(frozen=True, eq=False)
class _FieldContext:
    """Everything needed to evaluate the flow at field points for one evaluation."""

    panels: panel3d.PanelSet
    sigma: np.ndarray
    beta: float
    mach_inviscid: float
    mach: float
    condition: FlowCondition
    settings: SolverSettings
    cancel: CancelCheck | None


def _lateral_extent(rocket: Rocket, settings: SolverSettings) -> float:
    fin_reach = [surface_mesh.fin_root_radius(rocket, fs) + fs.span for fs in rocket.fin_sets]
    return float(max([settings.field_extent_radii * rocket.max_radius] + [FIN_FIELD_MARGIN * r for r in fin_reach]))


def _cross_station(rocket: Rocket) -> float:
    """Axial station of the cross-flow slice: mid root chord of the first fin set (else 3/4 body length)."""
    if rocket.fin_sets:
        return float(rocket.fin_sets[0].x_root_le + 0.5 * rocket.fin_sets[0].root_chord)
    return float(rocket.x_start + 0.75 * rocket.length)


def _meridional_plane(rocket: Rocket, wake: WakeRegion, settings: SolverSettings) -> _Plane:
    """Plane through the axis and fin 0; coord2 is signed (+ towards fin 0)."""
    margin = FIELD_MARGIN_LENGTHS * rocket.length
    coord1 = np.linspace(rocket.x_start - margin, rocket.x_start + rocket.length + wake.length + margin,
                         settings.slice_nx)
    extent = _lateral_extent(rocket, settings)
    coord2 = np.linspace(-extent, extent, settings.slice_ny)
    radial, _ = surface_mesh.radial_frame(_meridian_angles(rocket)[0])
    grid1, grid2 = np.meshgrid(coord1, coord2)
    points = grid1[..., None] * _LATERAL + grid2[..., None] * radial
    return _Plane("meridional", ("x (m)", "r (m)"), coord1, coord2, points, _LATERAL, radial)


def _cross_plane(rocket: Rocket, settings: SolverSettings) -> _Plane:
    """y-z plane at the fin mid-root-chord station."""
    extent = _lateral_extent(rocket, settings)
    coord1 = np.linspace(-extent, extent, settings.slice_nx)
    coord2 = np.linspace(-extent, extent, settings.slice_ny)
    grid1, grid2 = np.meshgrid(coord1, coord2)
    points = np.stack([np.full_like(grid1, _cross_station(rocket)), grid1, grid2], axis=-1)
    return _Plane("cross", ("y (m)", "z (m)"), coord1, coord2, points, np.array([0.0, 1.0, 0.0]),
                  np.array([0.0, 0.0, 1.0]))


def _solid_mask(rocket: Rocket, plane: _Plane) -> np.ndarray:
    """Inside the body or a fin (fins at least half a cell thick so thin fins stay visible)."""
    radial = np.hypot(plane.points[..., 1], plane.points[..., 2])
    body = radial < rocket.radius_at(plane.points[..., 0])
    return body | surface_mesh.fin_solid_mask(rocket, plane.points, 0.5 * plane.cell_size)


def _wake_mask(wake: WakeRegion, points: np.ndarray) -> np.ndarray:
    """Inside the modelled dead-air closure."""
    if wake.length <= 0.0:
        return np.zeros(points.shape[:-1], dtype=bool)
    x = points[..., 0]
    radial = np.hypot(points[..., 1], points[..., 2])
    inside_x = (x >= wake.x_start) & (x <= wake.x_start + wake.length)
    return inside_x & (radial < np.interp(x, wake.x, wake.r))


def _meridional_outlines(rocket: Rocket, plane: _Plane) -> tuple[np.ndarray, ...]:
    """Closed body profile (both sides) plus the planforms of fins lying in the plane."""
    x, r = rocket.outline(OUTLINE_POINTS)
    outlines = [np.column_stack([np.concatenate([x, x[::-1]]), np.concatenate([r, -r[::-1]])])]
    phase = _meridian_angles(rocket)[0]
    for fin_set in rocket.fin_sets:
        for angle in surface_mesh.fin_angles(fin_set):
            if abs(np.sin(angle - phase)) < 1e-6:
                polygon = surface_mesh.fin_planform_polygon(rocket, fin_set, angle)
                outlines.append(np.column_stack([polygon[:, 0], polygon @ plane.unit2]))
    return tuple(outlines)


def _cross_outlines(rocket: Rocket, x_station: float) -> tuple[np.ndarray, ...]:
    """Body circle plus every fin section cut by the cross-flow plane."""
    angles = np.linspace(0.0, 2.0 * np.pi, CIRCLE_POINTS)
    radius = float(rocket.radius_at(x_station))
    outlines = [np.column_stack([radius * np.cos(angles), radius * np.sin(angles)])]
    for fin_set in rocket.fin_sets:
        for angle in surface_mesh.fin_angles(fin_set):
            section = surface_mesh.fin_cross_section(rocket, fin_set, angle, x_station)
            if section is not None:
                outlines.append(section)
    return tuple(outlines)


def _flow_at(points: np.ndarray, fluid: np.ndarray, ctx: _FieldContext) -> tuple[np.ndarray, np.ndarray]:
    """(velocity (..., 3) in m/s, cp) at fluid points; non-fluid entries are left at freestream."""
    pert = np.zeros(points.shape)
    scaled = points[fluid] * np.array([1.0, ctx.beta, ctx.beta])
    pert[fluid] = panel3d.induced_velocity(scaled, ctx.panels, ctx.sigma, ctx.cancel)
    axial, lateral = _physical_perturbation(pert, ctx.mach_inviscid, ctx.mach, ctx.settings)
    velocity = ctx.condition.velocity * np.concatenate([1.0 + axial[..., None], lateral], axis=-1)
    cp = compressibility.cp_from_perturbation(axial, np.sum(lateral**2, axis=-1), 1.0, ctx.mach)
    return velocity, cp


def _compute_slice(plane: _Plane, solid: np.ndarray, wake: np.ndarray, outlines: tuple[np.ndarray, ...],
                   ctx: _FieldContext) -> FieldSlice:
    """Velocity, pressure and local Mach on a slice; solid cells at stagnation, wake cells at dead-air base Cp."""
    velocity, cp = _flow_at(plane.points, ~(solid | wake), ctx)
    velocity[solid | wake] = 0.0
    cp[solid] = empirical.stagnation_pressure_factor(ctx.mach)
    cp[wake] = empirical.base_pressure_coefficient(ctx.mach, ctx.condition.thrusting)
    condition = ctx.condition
    return FieldSlice(plane=plane.plane, axis_labels=plane.axis_labels, coord1=plane.coord1, coord2=plane.coord2,
                      u1=velocity @ plane.unit1, u2=velocity @ plane.unit2, speed=np.linalg.norm(velocity, axis=-1),
                      cp=cp, pressure=condition.pressure + condition.dynamic_pressure * cp,
                      local_mach=compressibility.local_mach(cp, ctx.mach), solid=solid, wake=wake,
                      outlines=outlines)


# ---------------------------------------------------------------------------------------------------------------
# Payload helpers
# ---------------------------------------------------------------------------------------------------------------

def _panels_from_payload(payload) -> tuple[panel3d.PanelSet, float]:
    beta = float(payload["beta"])
    return panel3d.panel_set(payload["vertices"] * np.array([1.0, beta, beta]), payload["quads"]), beta


def _surface_mesh(inviscid: InviscidSolution, mach: float, settings: SolverSettings) -> SurfaceMesh:
    """Body (without wake closure) + fin quads coloured by Cp at `mach`."""
    payload = inviscid.payload
    axial, lateral = _physical_perturbation(payload["surface_perturbation"], inviscid.mach_used, mach, settings)
    cp = compressibility.cp_from_perturbation(axial, np.sum(lateral**2, axis=-1), 1.0, mach)
    keep = ~payload["is_wake"]
    return SurfaceMesh(vertices=payload["vertices"], quads=payload["quads"][keep], cp=cp[keep],
                       is_fin=payload["is_fin"][keep])


# ---------------------------------------------------------------------------------------------------------------
# Solver
# ---------------------------------------------------------------------------------------------------------------

class Panel3DSolver:
    """FlowSolver for the full 3D body + fins with boundary-layer coupling (constant-source panels)."""

    mode = MODE

    def solve_inviscid(self, rocket: Rocket, mach: float, settings: SolverSettings,
                       cancel: CancelCheck | None = None) -> InviscidSolution:
        """Source-panel solve for unit axial freestream about the Göthert-scaled body + fins."""
        started = time.perf_counter()
        mach_used, beta = compressibility.clamp_mach(mach, settings)
        wake = profile.wake_region(rocket, settings)
        mesh = surface_mesh.build_rocket_mesh(rocket, wake, settings)
        panels = panel3d.panel_set(mesh.scaled_vertices(beta), mesh.quads)
        sigma = panel3d.solve_source_strengths(panels, cancel=cancel)
        pert_inc = panel3d.induced_velocity(panels.collocation_points(), panels, sigma, cancel)
        axial, lateral = _physical_perturbation(pert_inc, mach_used, mach_used, settings)
        speed = _speed_ratio(axial, lateral)
        physical_area = panel3d.panel_set(mesh.vertices, mesh.quads).area
        payload = {"vertices": mesh.vertices, "quads": mesh.quads, "beta": np.array(beta), "sigma": sigma,
                   "surface_perturbation": pert_inc, "is_fin": mesh.is_fin, "is_wake": mesh.is_wake}
        elapsed = time.perf_counter() - started
        logger.debug("3D inviscid solve: %d panels, M=%.3f, %.2f s", len(panels), mach_used, elapsed)
        return InviscidSolution(mode=MODE, geometry_key=rocket.geometry_key(), settings_key=settings.key(),
                                mach_used=mach_used, meridians=_meridians(rocket, mesh, speed),
                                fin_strips=_fin_strip_velocities(mesh, speed, physical_area), wake=wake,
                                payload=payload, panel_count=len(panels), solve_seconds=elapsed,
                                warnings=_solver_warnings(rocket, mach, settings))

    def evaluate(self, rocket: Rocket, inviscid: InviscidSolution, condition: FlowCondition,
                 settings: SolverSettings, with_fields: bool, cancel: CancelCheck | None = None) -> FlowResult:
        """BL + drag at `condition` (Prandtl–Glauert rescaled), plus field slices and Cp mesh when requested."""
        started = time.perf_counter()
        surfaces, drag, viscous_warnings = viscous.surface_and_drag(rocket, inviscid, condition, settings)
        mach_used = compressibility.clamp_mach(condition.mach, settings)[0]
        fields, mesh = (), None
        if with_fields:
            fields = self._fields(rocket, inviscid, condition, settings, cancel)
            mesh = _surface_mesh(inviscid, mach_used, settings)
        warnings = tuple(dict.fromkeys(inviscid.warnings + tuple(viscous_warnings)))
        return FlowResult(mode=MODE, condition=condition, surfaces=surfaces, fields=fields, drag=drag,
                          mach_used=mach_used, inviscid_mach=inviscid.mach_used, wake=inviscid.wake,
                          panel_count=inviscid.panel_count,
                          solve_seconds=inviscid.solve_seconds + time.perf_counter() - started,
                          warnings=warnings, surface_mesh=mesh)

    def solve(self, rocket: Rocket, condition: FlowCondition, settings: SolverSettings,
              cancel: CancelCheck | None = None) -> FlowResult:
        inviscid = self.solve_inviscid(rocket, condition.mach, settings, cancel)
        return self.evaluate(rocket, inviscid, condition, settings, True, cancel)

    @staticmethod
    def _fields(rocket: Rocket, inviscid: InviscidSolution, condition: FlowCondition, settings: SolverSettings,
                cancel: CancelCheck | None) -> tuple[FieldSlice, FieldSlice]:
        """Meridional slice through fin 0 and cross-flow slice at the fin mid-root-chord."""
        panels, beta = _panels_from_payload(inviscid.payload)
        ctx = _FieldContext(panels=panels, sigma=inviscid.payload["sigma"], beta=beta,
                            mach_inviscid=inviscid.mach_used,
                            mach=compressibility.clamp_mach(condition.mach, settings)[0], condition=condition,
                            settings=settings, cancel=cancel)
        meridional = _meridional_plane(rocket, inviscid.wake, settings)
        cross = _cross_plane(rocket, settings)
        meridional_outlines = _meridional_outlines(rocket, meridional)
        cross_outlines = _cross_outlines(rocket, _cross_station(rocket))
        return (_compute_slice(meridional, _solid_mask(rocket, meridional),
                               _wake_mask(inviscid.wake, meridional.points), meridional_outlines, ctx),
                _compute_slice(cross, _solid_mask(rocket, cross), _wake_mask(inviscid.wake, cross.points),
                               cross_outlines, ctx))
