"""M3b tests: axisymmetric ring-source panel kernels and the 2D solver (Lamb spheroid Cp, fields, budgets, cancel)."""

from __future__ import annotations

import pickle
import time

import numpy as np
import pytest

from orkcfd.atmosphere import isa
from orkcfd.cfd import axisym_panel
from orkcfd.cfd.solver_2d import AxisymmetricSolver
from orkcfd.model import (
    AnalysisCancelled, BodySection, FlowCondition, FlowSolver, NoseShape, Rocket, SolverSettings,
)

SPHEROID_FINENESS = 6.0


def _ellipsoid_section(name, x_start, length, r_fore, r_aft) -> BodySection:
    return BodySection(kind="nosecone" if r_fore == 0.0 else "transition", name=name, x_start=x_start,
                       length=length, r_fore=r_fore, r_aft=r_aft, shape=NoseShape.ELLIPSOID, shape_param=0.0,
                       thickness=0.0, filled=True, material=None, mass_override=None,
                       override_includes_children=False, fore_shoulder=None, aft_shoulder=None, finish="polished")


def make_spheroid(length=4.29, fineness=SPHEROID_FINENESS) -> Rocket:
    """Prolate spheroid as two ellipsoid sections back to back (closed tail => no wake)."""
    half, radius = length / 2.0, length / fineness / 2.0
    sections = (_ellipsoid_section("Fore half", 0.0, half, 0.0, radius),
                _ellipsoid_section("Aft half", half, half, radius, 0.0))
    return Rocket(name="Spheroid", sections=sections, fin_sets=(), internals=(), motors={}, default_config_id=None,
                  unsupported=())


def lamb_velocity_ratio(x, length, fineness):
    """Exact surface speed on a prolate spheroid in axial flow (Lamb, Hydrodynamics §104/§373)."""
    a, b = length / 2.0, length / fineness / 2.0
    e = np.sqrt(1.0 - (b / a) ** 2)
    alpha0 = (2.0 * (1.0 - e**2) / e**3) * (0.5 * np.log((1.0 + e) / (1.0 - e)) - e)
    k1 = alpha0 / (2.0 - alpha0)
    x_hat = (x - a) / a
    return (1.0 + k1) * np.sqrt((1.0 - x_hat**2) / (1.0 - e**2 * x_hat**2))


def sea_level_condition(velocity=34.03, thrusting=False) -> FlowCondition:
    air = isa(0.0)
    return FlowCondition(time=0.0, velocity=velocity, mach=velocity / air.speed_of_sound, altitude=0.0,
                         density=air.density, pressure=air.pressure, temperature=air.temperature,
                         speed_of_sound=air.speed_of_sound, dynamic_viscosity=air.dynamic_viscosity,
                         thrusting=thrusting)


@pytest.fixture(scope="module")
def solver() -> AxisymmetricSolver:
    return AxisymmetricSolver()


@pytest.fixture(scope="module")
def whitetail_like():
    from conftest import make_rocket
    return make_rocket()


@pytest.fixture(scope="module")
def whitetail_inviscid(solver, whitetail_like):
    return solver.solve_inviscid(whitetail_like, 0.3, SolverSettings())


# ---------------------------------------------------------------------------------------------------------------
# Kernels
# ---------------------------------------------------------------------------------------------------------------

def test_small_ring_matches_point_source_far_field():
    ring_radius, line_density = 1e-3, 1.0
    dx, r = np.array([0.7]), np.array([0.4])
    u, v = axisym_panel.ring_source_velocity(dx, r, np.array([ring_radius]))
    strength = 2.0 * np.pi * ring_radius * line_density
    distance = np.hypot(dx, r)
    assert u[0] == pytest.approx(strength * dx[0] / (4 * np.pi * distance[0] ** 3), rel=1e-4)
    assert v[0] == pytest.approx(strength * r[0] / (4 * np.pi * distance[0] ** 3), rel=1e-4)


def test_ring_velocity_on_axis_is_axial():
    u, v = axisym_panel.ring_source_velocity(np.array([0.3, -0.3]), np.array([0.0, 0.0]), np.array([0.2, 0.2]))
    assert np.all(v == 0.0)
    assert u[0] > 0.0 > u[1]


def test_sphere_surface_speed_matches_potential_theory():
    theta = np.linspace(np.pi, 0.0, 121)
    panels = axisym_panel.panels_from_nodes(np.cos(theta), np.sin(theta))
    sigma = axisym_panel.solve_source_strengths(panels)
    u, v = axisym_panel.surface_perturbation(panels, sigma)
    mid_x, mid_r = panels.midpoint
    exact = 1.5 * mid_r / np.hypot(mid_x, mid_r)
    error = np.abs(np.hypot(1.0 + u, v) - exact)
    assert np.max(error[3:-3]) < 0.01            # away from the two on-axis stagnation panels
    assert np.max(error) < 0.03


def test_induced_velocity_far_field_matches_gauss_quadrature():
    theta = np.linspace(np.pi, 0.0, 81)
    panels = axisym_panel.panels_from_nodes(3.0 + 3.0 * np.cos(theta), 0.5 * np.sin(theta))
    sigma = axisym_panel.solve_source_strengths(panels)
    xs, rs = np.meshgrid(np.linspace(-1.0, 7.0, 30), np.linspace(0.6, 2.0, 10))
    u, v = axisym_panel.induced_velocity(panels, sigma, xs.ravel(), rs.ravel())
    u_ref, v_ref = axisym_panel._panel_influence(xs.ravel(), rs.ravel(), panels)
    assert np.max(np.abs(u - u_ref @ sigma)) < 1e-3
    assert np.max(np.abs(v - v_ref @ sigma)) < 1e-3


# ---------------------------------------------------------------------------------------------------------------
# Solver: reference accuracy
# ---------------------------------------------------------------------------------------------------------------

def test_spheroid_cp_matches_lamb(solver):
    rocket = make_spheroid()
    inviscid = solver.solve_inviscid(rocket, 0.0, SolverSettings())
    meridian = inviscid.meridians[0]
    cp = 1.0 - meridian.velocity_ratio**2
    cp_exact = 1.0 - lamb_velocity_ratio(meridian.x, rocket.length, SPHEROID_FINENESS) ** 2
    window = (meridian.x / rocket.length > 0.05) & (meridian.x / rocket.length < 0.95)
    assert window.sum() > 50
    assert np.max(np.abs(cp - cp_exact)[window]) <= 0.03
    assert inviscid.wake.length == 0.0


def test_gothert_increases_suction_with_mach(solver, whitetail_like):
    low = solver.solve_inviscid(whitetail_like, 0.1, SolverSettings()).meridians[0]
    high = solver.solve_inviscid(whitetail_like, 0.6, SolverSettings()).meridians[0]
    assert high.velocity_ratio.max() > low.velocity_ratio.max()


# ---------------------------------------------------------------------------------------------------------------
# Solver: contract
# ---------------------------------------------------------------------------------------------------------------

def test_solver_satisfies_protocol_and_registry(solver):
    from orkcfd.cfd import get_solver
    assert isinstance(solver, FlowSolver)
    assert solver.mode == "2d"
    assert isinstance(get_solver("2d"), AxisymmetricSolver)


def test_inviscid_solution_contract(whitetail_inviscid, whitetail_like):
    inviscid = whitetail_inviscid
    assert inviscid.mode == "2d" and inviscid.mach_used == pytest.approx(0.3)
    assert inviscid.geometry_key == whitetail_like.geometry_key()
    assert len(inviscid.meridians) == 1 and inviscid.meridians[0].label == "meridian"
    meridian = inviscid.meridians[0]
    assert np.all(np.diff(meridian.s) > 0.0)
    assert meridian.x.max() <= inviscid.wake.x_start + 1e-9          # closure excluded
    assert inviscid.wake.separated_from == "base" and inviscid.wake.length > 0.0
    assert len(inviscid.fin_strips) > 0
    assert inviscid.panel_count == len(inviscid.payload["sigma"])
    restored = pickle.loads(pickle.dumps(inviscid))
    np.testing.assert_array_equal(restored.payload["sigma"], inviscid.payload["sigma"])


def test_evaluate_rescales_to_condition_mach(solver, whitetail_like, whitetail_inviscid):
    condition = sea_level_condition(velocity=150.0)
    result = solver.evaluate(whitetail_like, whitetail_inviscid, condition, SolverSettings(), with_fields=False)
    assert result.mode == "2d" and result.fields == () and result.surface_mesh is None
    assert result.mach_used == pytest.approx(condition.mach)
    assert result.inviscid_mach == pytest.approx(0.3)
    assert len(result.surfaces) == 1
    assert result.drag.cd_total > 0.0
    assert result.drag.reference_area == pytest.approx(whitetail_like.reference_area)


def test_solve_equals_evaluate_of_solve_inviscid(solver):
    rocket, settings = make_spheroid(length=1.0), SolverSettings(axisym_panels=120, field_nx=60, field_nr=20)
    condition = sea_level_condition(velocity=60.0)
    direct = solver.solve(rocket, condition, settings)
    staged = solver.evaluate(rocket, solver.solve_inviscid(rocket, condition.mach, settings), condition, settings,
                             True)
    assert direct.drag.cd_total == pytest.approx(staged.drag.cd_total)
    np.testing.assert_allclose(direct.fields[0].speed, staged.fields[0].speed)


# ---------------------------------------------------------------------------------------------------------------
# Fields
# ---------------------------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def whitetail_field(solver, whitetail_like, whitetail_inviscid):
    condition = sea_level_condition(velocity=100.0)
    result = solver.evaluate(whitetail_like, whitetail_inviscid, condition, SolverSettings(), with_fields=True)
    return result, condition


def test_field_grid_is_uniform_and_shaped(whitetail_field, whitetail_like):
    result, _ = whitetail_field
    settings = SolverSettings()
    (field,) = result.fields
    assert field.plane == "meridional"
    assert field.coord1.shape == (settings.field_nx,) and field.coord2.shape == (settings.field_nr,)
    for coord in (field.coord1, field.coord2):
        np.testing.assert_allclose(np.diff(coord), np.diff(coord)[0], rtol=1e-9)
    shape = (settings.field_nr, settings.field_nx)
    for array in (field.u1, field.u2, field.speed, field.cp, field.pressure, field.local_mach, field.solid,
                  field.wake):
        assert array.shape == shape
        assert np.all(np.isfinite(array.astype(float)))
    length = whitetail_like.length
    assert field.coord1[0] == pytest.approx(whitetail_like.x_start - 0.25 * length)
    assert field.coord1[-1] == pytest.approx(result.wake.x_start + result.wake.length + 0.25 * length)
    assert field.coord2[-1] == pytest.approx(settings.field_extent_radii * whitetail_like.max_radius)


def test_field_masks_and_outlines(whitetail_field, whitetail_like):
    result, _ = whitetail_field
    (field,) = result.fields
    grid_x, grid_r = np.meshgrid(field.coord1, field.coord2)
    np.testing.assert_array_equal(field.solid, grid_r < whitetail_like.radius_at(grid_x))
    assert field.wake.any() and not np.any(field.wake & field.solid)
    assert np.all(grid_x[field.wake] >= result.wake.x_start - 1e-12)
    assert len(field.outlines) == 1 + len(whitetail_like.fin_sets)
    assert all(outline.ndim == 2 and outline.shape[1] == 2 for outline in field.outlines)


def test_field_velocity_and_pressure_are_physical(whitetail_field):
    result, condition = whitetail_field
    (field,) = result.fields
    fluid = ~(field.solid | field.wake)
    far = fluid & (field.coord2[:, None] > 0.9 * field.coord2[-1])
    assert np.median(field.speed[far]) == pytest.approx(condition.velocity, rel=0.02)
    np.testing.assert_allclose(field.pressure, condition.pressure + condition.dynamic_pressure * field.cp)
    nose_zone = fluid & (np.abs(field.coord1[None, :]) < 0.02) & (field.coord2[:, None] < 0.01)
    assert field.cp[nose_zone].max() > 0.3                            # stagnation ahead of the nose
    assert np.all(field.u1[field.solid] == 0.0)
    assert np.all(field.local_mach[fluid] > 0.0)


# ---------------------------------------------------------------------------------------------------------------
# Budgets and cancel
# ---------------------------------------------------------------------------------------------------------------

def test_budgets(solver, whitetail_like):
    settings, condition = SolverSettings(), sea_level_condition(velocity=100.0)
    started = time.perf_counter()
    inviscid = solver.solve_inviscid(whitetail_like, condition.mach, settings)
    assert time.perf_counter() - started <= 3.0
    started = time.perf_counter()
    solver.evaluate(whitetail_like, inviscid, condition, settings, with_fields=True)
    assert time.perf_counter() - started <= 1.5


def test_evaluate_without_fields_within_50_ms(solver, whitetail_like, whitetail_inviscid):
    settings, condition = SolverSettings(), sea_level_condition(velocity=100.0)
    solver.evaluate(whitetail_like, whitetail_inviscid, condition, settings, with_fields=False)   # warm-up
    durations = []
    for _ in range(5):
        started = time.perf_counter()
        solver.evaluate(whitetail_like, whitetail_inviscid, condition, settings, with_fields=False)
        durations.append(time.perf_counter() - started)
    assert np.median(durations) <= 0.050


def test_cancel_raises_within_one_chunk(solver, whitetail_like, whitetail_inviscid):
    polls = []

    def cancel():
        polls.append(True)
        return True

    with pytest.raises(AnalysisCancelled):
        solver.evaluate(whitetail_like, whitetail_inviscid, sea_level_condition(100.0), SolverSettings(),
                        with_fields=True, cancel=cancel)
    assert len(polls) == 1
    with pytest.raises(AnalysisCancelled):
        solver.solve_inviscid(whitetail_like, 0.3, SolverSettings(), cancel=lambda: True)
