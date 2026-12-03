"""M3c tests: 3D source-quad kernels, body + fin surface mesh and the 3D panel solver (Lamb spheroid Cp, fins in the
field slices, disturbance near the fins, budgets, cooperative cancel).
"""

from __future__ import annotations

import pickle
import time
from dataclasses import replace

import numpy as np
import pytest

from orkcfd.cfd import get_solver, panel3d, profile, reference_bodies, solver_3d, surface_mesh
from orkcfd.cfd.solver_3d import MERIDIAN_LABELS, Panel3DSolver
from orkcfd.model import AnalysisCancelled, FlowSolver, SolverSettings

SPHEROID_LENGTH = 1.0
SPHEROID_FINENESS = 6.0
SOLVE_BUDGET_S = 20.0
FIELDS_BUDGET_S = 10.0
NO_FIELDS_BUDGET_S = 0.2


# ---------------------------------------------------------------------------------------------------------------
# Kernel helpers
# ---------------------------------------------------------------------------------------------------------------

def _single_quad(corners) -> panel3d.PanelSet:
    return panel3d.panel_set(np.asarray(corners, dtype=float), np.array([[0, 1, 2, 3]]))


def _quadrature_velocity(points: np.ndarray, corners: np.ndarray, n: int = 200) -> np.ndarray:
    """Brute-force midpoint quadrature of the unit source quad (bilinear map) velocity at points."""
    s, t = np.meshgrid((np.arange(n) + 0.5) / n, (np.arange(n) + 0.5) / n)
    s, t = s.ravel(), t.ravel()
    c0, c1, c2, c3 = corners
    surface = (np.outer((1 - s) * (1 - t), c0) + np.outer(s * (1 - t), c1) + np.outer(s * t, c2)
               + np.outer((1 - s) * t, c3))
    d_ds = np.outer(1 - t, c1 - c0) + np.outer(t, c2 - c3)
    d_dt = np.outer(1 - s, c3 - c0) + np.outer(s, c2 - c1)
    jacobian = np.linalg.norm(np.cross(d_ds, d_dt), axis=1) / n**2
    offset = points[:, None, :] - surface[None]
    distance = np.linalg.norm(offset, axis=2)
    return np.einsum("pqi,q->pi", offset / distance[..., None] ** 3, jacobian) / (4 * np.pi)


SKEW_QUAD = np.array([[0.0, 0.0, 0.0], [1.0, 0.1, 0.0], [1.2, 0.9, 0.0], [-0.1, 1.0, 0.0]])


def test_exact_kernel_matches_quadrature():
    panels = _single_quad(SKEW_QUAD)
    points = np.array([[0.5, 0.5, 0.3], [2.0, -1.0, 0.5], [-0.4, 1.3, -0.2], [0.6, 0.4, -1.5]])
    exact = panel3d.exact_quad_velocity(points, panels, np.zeros(len(points), dtype=int))
    np.testing.assert_allclose(exact, _quadrature_velocity(points, SKEW_QUAD), atol=2e-4)


def test_self_influence_is_one_half_on_the_normal_side():
    panels = _single_quad(SKEW_QUAD)
    velocity = panel3d.exact_quad_velocity(panels.collocation_points(), panels, np.array([0]))
    assert velocity[0] @ panels.normal[0] == pytest.approx(0.5, abs=1e-4)
    assert panels.normal[0] @ np.array([0.0, 0.0, 1.0]) == pytest.approx(1.0)


def test_kernel_hand_overs_are_smooth_and_accurate():
    """Exact -> Gauss -> point-source hand-overs must not leave seams (visible rings) in the field slices."""
    panels = _single_quad(SKEW_QUAD)
    direction = np.array([0.3, 0.5, 0.8]) / np.linalg.norm([0.3, 0.5, 0.8])
    stand_off = np.linspace(1.5, 1.2 * panel3d.QUADRATURE_FIELD_DIAMETERS, 1500) * panels.diameter[0]
    points = panels.centroid + stand_off[:, None] * direction
    blended = panel3d.induced_velocity(points, panels, np.ones(1))
    exact = panel3d.exact_quad_velocity(points, panels, np.zeros(len(points), dtype=int))
    speed_error = np.linalg.norm(blended - exact, axis=1) / np.linalg.norm(exact, axis=1)
    assert speed_error.max() < 0.005
    seam = np.abs(np.diff(blended - exact, 2, axis=0)).max()     # a hard switch shows up as a spike here
    smooth = np.abs(np.diff(exact, 2, axis=0)).max()
    assert seam < 0.05 * smooth


def _sphere_panels(n_theta: int = 16, n_phi: int = 32) -> panel3d.PanelSet:
    theta = np.linspace(np.pi, 0.0, n_theta + 1)    # x increasing along rows, like the rocket mesh => outward
    phi = np.linspace(0.0, 2.0 * np.pi, n_phi, endpoint=False)
    vertices = np.array([(np.cos(t), np.sin(t) * np.cos(p), np.sin(t) * np.sin(p)) for t in theta for p in phi])
    quads = np.array([(i * n_phi + j, i * n_phi + (j + 1) % n_phi, (i + 1) * n_phi + (j + 1) % n_phi,
                       (i + 1) * n_phi + j) for i in range(n_theta) for j in range(n_phi)])
    areas = panel3d.panel_set(vertices, quads).area
    return panel3d.panel_set(vertices, quads[areas > 1e-12])


def test_sphere_surface_speed_matches_potential_flow():
    """Sphere in uniform flow: |V|/V_inf = 1.5 sin(theta) on the surface."""
    panels = _sphere_panels()
    sigma = panel3d.solve_source_strengths(panels)
    perturbation = panel3d.induced_velocity(panels.collocation_points(), panels, sigma)
    speed = np.linalg.norm(perturbation + np.array([1.0, 0.0, 0.0]), axis=1)
    sin_theta = np.linalg.norm(panels.centroid[:, 1:], axis=1) / np.linalg.norm(panels.centroid, axis=1)
    assert np.max(np.abs(speed - 1.5 * sin_theta)) < 0.05
    assert abs(np.sum(sigma * panels.area)) < 1e-3 * np.sum(np.abs(sigma) * panels.area)


def test_cancel_during_matrix_assembly_raises():
    with pytest.raises(AnalysisCancelled):
        panel3d.solve_source_strengths(_sphere_panels(), cancel=lambda: True)


# ---------------------------------------------------------------------------------------------------------------
# Surface mesh
# ---------------------------------------------------------------------------------------------------------------

@pytest.fixture(name="rocket_mesh")
def rocket_mesh_fixture(make_rocket):
    rocket, settings = make_rocket(), SolverSettings()
    return rocket, surface_mesh.build_rocket_mesh(rocket, profile.wake_region(rocket, settings), settings)


def test_mesh_is_closed_and_outward(rocket_mesh):
    rocket, mesh = rocket_mesh
    panels = panel3d.panel_set(mesh.vertices, mesh.quads)
    assert np.linalg.norm(np.sum(panels.normal * panels.area[:, None], axis=0)) < 1e-9 * panels.area.sum()
    volume = np.sum(np.einsum("ij,ij->i", panels.centroid, panels.normal) * panels.area) / 3.0
    cylinder = np.pi * rocket.max_radius**2 * rocket.length
    assert 0.8 * cylinder < volume < 1.3 * cylinder


def test_mesh_contains_every_fin_aligned_with_mesh_lines(rocket_mesh):
    rocket, mesh = rocket_mesh
    fin_set = rocket.fin_sets[0]
    assert mesh.is_fin.any() and (~mesh.is_fin).any()
    assert set(np.unique(mesh.fin_number[mesh.is_fin])) == set(range(fin_set.count))
    assert mesh.n_circumferential % fin_set.count == 0
    assert mesh.phase == pytest.approx(fin_set.base_angle)
    fin_points = mesh.vertices[np.unique(mesh.quads[mesh.is_fin])]
    radial = np.hypot(fin_points[:, 1], fin_points[:, 2])
    assert radial.max() == pytest.approx(surface_mesh.fin_root_radius(rocket, fin_set) + fin_set.span, rel=0.02)
    assert not mesh.is_wake[mesh.is_fin].any()


def test_fin_strips_cover_the_span(rocket_mesh):
    rocket, mesh = rocket_mesh
    widths = sum(strip.width for strip in mesh.strips if strip.fin_set_index == 0)
    assert widths == pytest.approx(rocket.fin_sets[0].span, rel=1e-6)
    assert all(strip.chord > 0.0 for strip in mesh.strips)


def test_fin_solid_mask_marks_fins_only(make_rocket):
    rocket = make_rocket()
    fin_set = rocket.fin_sets[0]
    root = surface_mesh.fin_root_radius(rocket, fin_set)
    x_mid = fin_set.x_root_le + 0.5 * fin_set.root_chord
    e_fin, _ = surface_mesh.radial_frame(fin_set.base_angle)
    e_between, _ = surface_mesh.radial_frame(fin_set.base_angle + np.pi / fin_set.count)
    on_fin = np.array([x_mid, 0.0, 0.0]) + (root + 0.3 * fin_set.span) * e_fin
    between = np.array([x_mid, 0.0, 0.0]) + (root + 0.3 * fin_set.span) * e_between
    beyond_tip = np.array([x_mid, 0.0, 0.0]) + (root + 1.5 * fin_set.span) * e_fin
    mask = surface_mesh.fin_solid_mask(rocket, np.array([on_fin, between, beyond_tip]))
    assert mask.tolist() == [True, False, False]


def test_finless_rocket_meshes_body_only(make_rocket):
    rocket, settings = make_rocket(fins=False), SolverSettings()
    mesh = surface_mesh.build_rocket_mesh(rocket, profile.wake_region(rocket, settings), settings)
    assert not mesh.is_fin.any() and mesh.strips == ()


def test_solve_inviscid_cancel_raises(make_rocket):
    with pytest.raises(AnalysisCancelled):
        Panel3DSolver().solve_inviscid(make_rocket(), 0.3, SolverSettings(), cancel=lambda: True)


# ---------------------------------------------------------------------------------------------------------------
# Solver (slow)
# ---------------------------------------------------------------------------------------------------------------

_SOLVED: dict = {}      # one shared solve per test session (the factories are function-scoped fixtures)


def _solve_synthetic_whitetail(make_rocket, make_condition) -> dict:
    """One synthetic-Whitetail solve with timings for the budget tests."""
    rocket, settings, condition = make_rocket(), SolverSettings(), make_condition(velocity=100.0)
    solver = get_solver("3d")
    started = time.perf_counter()
    inviscid = solver.solve_inviscid(rocket, condition.mach, settings)
    solve_seconds = time.perf_counter() - started
    started = time.perf_counter()
    with_fields = solver.evaluate(rocket, inviscid, condition, settings, True)
    fields_seconds = time.perf_counter() - started
    started = time.perf_counter()
    without_fields = solver.evaluate(rocket, inviscid, condition, settings, False)
    no_fields_seconds = time.perf_counter() - started
    return dict(rocket=rocket, settings=settings, condition=condition, solver=solver, inviscid=inviscid,
                result=with_fields, bare=without_fields, solve_seconds=solve_seconds,
                fields_seconds=fields_seconds, no_fields_seconds=no_fields_seconds)


@pytest.fixture(name="solved")
def solved_fixture(make_rocket, make_condition):
    if not _SOLVED:
        _SOLVED.update(_solve_synthetic_whitetail(make_rocket, make_condition))
    return _SOLVED


@pytest.mark.slow
def test_registered_solver_satisfies_protocol(solved):
    assert isinstance(solved["solver"], FlowSolver) and solved["solver"].mode == "3d"
    assert solved["inviscid"].mode == "3d" and solved["result"].mode == "3d"
    assert solved["inviscid"].panel_count > 1000


@pytest.mark.slow
def test_budgets(solved):
    assert solved["solve_seconds"] <= SOLVE_BUDGET_S
    assert solved["fields_seconds"] <= FIELDS_BUDGET_S
    assert solved["no_fields_seconds"] <= NO_FIELDS_BUDGET_S


@pytest.mark.slow
def test_inviscid_meridians_and_fin_strips(solved):
    inviscid, rocket = solved["inviscid"], solved["rocket"]
    assert tuple(m.label for m in inviscid.meridians) == MERIDIAN_LABELS
    for meridian in inviscid.meridians:
        assert np.all(np.diff(meridian.s) > 0) and np.all(np.isfinite(meridian.velocity_ratio))
        assert meridian.x.max() <= rocket.x_start + rocket.length + 1e-9
    through_fin, between = inviscid.meridians
    near_fin = through_fin.x > rocket.fin_sets[0].x_root_le
    assert through_fin.velocity_ratio[near_fin].max() > between.velocity_ratio[near_fin].max()
    assert sum(s.width for s in inviscid.fin_strips) == pytest.approx(rocket.fin_sets[0].span, rel=1e-6)
    assert all(1.0 < s.velocity_ratio < 1.3 for s in inviscid.fin_strips)
    restored = pickle.loads(pickle.dumps(inviscid))
    np.testing.assert_array_equal(restored.payload["sigma"], inviscid.payload["sigma"])


@pytest.mark.slow
def test_result_surfaces_drag_and_mesh(solved):
    result, bare = solved["result"], solved["bare"]
    assert len(result.surfaces) >= 2 and result.drag.cd_total > 0.0
    assert bare.fields == () and bare.surface_mesh is None
    assert bare.drag.cd_total == pytest.approx(result.drag.cd_total)
    mesh = result.surface_mesh
    assert mesh.is_fin.any() and len(mesh.cp) == len(mesh.quads) == len(mesh.is_fin)
    assert np.all(np.isfinite(mesh.cp)) and mesh.quads.max() < len(mesh.vertices)


def _fin_solid_cells(field, radius: float) -> int:
    grid1, grid2 = np.meshgrid(field.coord1, field.coord2)
    radial = np.abs(grid2) if field.plane == "meridional" else np.hypot(grid1, grid2)
    return int(np.count_nonzero(field.solid & (radial > 1.1 * radius)))


@pytest.mark.slow
def test_fields_have_velocity_pressure_and_fins(solved):
    result, rocket, condition = solved["result"], solved["rocket"], solved["condition"]
    assert tuple(f.plane for f in result.fields) == ("meridional", "cross")
    for field in result.fields:
        fluid = ~(field.solid | field.wake)
        assert field.speed.shape == (len(field.coord2), len(field.coord1)) == field.cp.shape
        assert np.all(np.isfinite(field.speed[fluid])) and np.all(np.isfinite(field.pressure))
        np.testing.assert_allclose(field.pressure, condition.pressure + condition.dynamic_pressure * field.cp)
        assert _fin_solid_cells(field, rocket.max_radius) > 0
        assert len(field.outlines) >= 2
    meridional, cross = result.fields
    assert meridional.wake.any()
    assert len(cross.outlines) == 1 + rocket.fin_sets[0].count


@pytest.mark.slow
def test_cross_slice_disturbance_near_fins(solved):
    cross, rocket = solved["result"].fields[1], solved["rocket"]
    fin_set = rocket.fin_sets[0]
    grid1, grid2 = np.meshgrid(cross.coord1, cross.coord2)
    radial, angle = np.hypot(grid1, grid2), np.arctan2(grid2, grid1)
    fluid = ~(cross.solid | cross.wake)
    reach = surface_mesh.fin_root_radius(rocket, fin_set) + fin_set.span
    near = fluid & (radial > rocket.max_radius) & (radial < reach)
    far = fluid & (radial > 0.9 * np.max(cross.coord1))
    assert np.var(cross.speed[near]) > 10.0 * np.var(cross.speed[far])
    fin_offset = np.abs(np.angle(np.exp(1j * (angle - fin_set.base_angle) * fin_set.count)))
    beside_fin = near & (fin_offset < 0.5)
    between_fins = near & (fin_offset > np.pi - 0.5)
    assert cross.speed[beside_fin].mean() != pytest.approx(cross.speed[between_fins].mean(), rel=1e-3)


@pytest.mark.slow
def test_cross_slice_field_has_no_kernel_seams(solved):
    """No ring in the cross slice: the speed along a radial line between the fins varies smoothly with radius.

    Body panels share one size, so a hard kernel switch would put all their seams at the same radius and the
    second difference of the speed would spike there far above its smooth neighbourhood.
    """
    rocket, inviscid = solved["rocket"], solved["inviscid"]
    fin_set = rocket.fin_sets[0]
    panels, beta = solver_3d._panels_from_payload(inviscid.payload)
    radius = np.linspace(1.5, 8.0, 1500) * rocket.max_radius
    angle = fin_set.base_angle + np.pi / fin_set.count
    x = np.full_like(radius, fin_set.x_root_le + 0.5 * fin_set.root_chord)
    points = np.column_stack([x, beta * radius * np.cos(angle), beta * radius * np.sin(angle)])
    perturbation = panel3d.induced_velocity(points, panels, inviscid.payload["sigma"])
    curvature = np.abs(np.diff(np.linalg.norm(perturbation + [1.0, 0.0, 0.0], axis=1), 2))
    window = 25
    padded = np.pad(curvature, window, mode="edge")
    neighbourhood = np.array([np.median(padded[i:i + 2 * window + 1]) for i in range(len(curvature))])
    assert np.max(curvature / neighbourhood) < 10.0


@pytest.mark.slow
def test_prandtl_glauert_rescaling_increases_suction(solved, make_condition):
    solver, rocket, settings, inviscid = solved["solver"], solved["rocket"], solved["settings"], solved["inviscid"]
    slow = solver.evaluate(rocket, inviscid, make_condition(velocity=50.0), settings, False)
    fast = solver.evaluate(rocket, inviscid, make_condition(velocity=200.0), settings, False)
    assert fast.surfaces[0].cp.min() < slow.surfaces[0].cp.min()


@pytest.mark.slow
def test_evaluate_fields_cancel_raises(solved):
    with pytest.raises(AnalysisCancelled):
        solved["solver"].evaluate(solved["rocket"], solved["inviscid"], solved["condition"], solved["settings"],
                                  True, cancel=lambda: True)


@pytest.mark.slow
def test_cancel_mid_solve_raises(make_rocket):
    calls = []

    def cancel_after_three_checks() -> bool:
        calls.append(None)
        return len(calls) > 3

    with pytest.raises(AnalysisCancelled):
        Panel3DSolver().solve_inviscid(make_rocket(), 0.3, SolverSettings(), cancel=cancel_after_three_checks)
    assert len(calls) == 4


@pytest.mark.slow
def test_pointed_fin_tip_gives_bounded_surface_cp(make_rocket, make_condition):
    """Zero tip chord must not create sliver panels (singular Cp of O(100) at the tip)."""
    rocket, settings, condition = make_rocket(fin_kwargs={"tip": 0.0}), SolverSettings(), make_condition()
    solver = Panel3DSolver()
    inviscid = solver.solve_inviscid(rocket, condition.mach, settings)
    mesh = solver.evaluate(rocket, inviscid, condition, settings, True).surface_mesh
    assert np.all(np.isfinite(mesh.cp)) and np.max(np.abs(mesh.cp)) < 5.0


@pytest.fixture(scope="module", name="spheroid")
def spheroid_fixture():
    return reference_bodies.prolate_spheroid(SPHEROID_LENGTH, SPHEROID_FINENESS)


@pytest.mark.slow
def test_spheroid_cp_matches_lamb(spheroid, make_condition):
    settings, solver = SolverSettings(), Panel3DSolver()
    condition = replace(make_condition(), velocity=17.0, mach=0.05)
    inviscid = solver.solve_inviscid(spheroid, condition.mach, settings)
    result = solver.evaluate(spheroid, inviscid, condition, settings, False)
    error = reference_bodies.max_cp_error(result, SPHEROID_LENGTH, SPHEROID_FINENESS)
    assert error <= reference_bodies.CP_TOLERANCE["3d"]


@pytest.mark.slow
def test_goethert_scaling_raises_spheroid_peak_speed(spheroid):
    settings, solver = SolverSettings(), Panel3DSolver()
    incompressible = solver.solve_inviscid(spheroid, 0.0, settings)
    compressible = solver.solve_inviscid(spheroid, 0.6, settings)
    assert compressible.mach_used == pytest.approx(0.6)
    peak_inc = incompressible.meridians[0].velocity_ratio.max() - 1.0
    peak_comp = compressible.meridians[0].velocity_ratio.max() - 1.0
    assert peak_comp > 1.1 * peak_inc

