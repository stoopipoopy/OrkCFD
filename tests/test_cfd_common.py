"""Tests for the shared CFD pieces (M3a): registry, wake geometry, meridian nodes, compressibility, boundary layer,
drag assembly and the shared viscous evaluation, using stub inviscid solutions (no panel solver needed)."""

from __future__ import annotations

import time
import zipfile
import xml.etree.ElementTree as ET
from dataclasses import replace

import numpy as np
import pytest

from conftest import BALSA, POLYSTYRENE, WHITETAIL_OPENROCKET_ORK, make_condition, make_rocket
from orkcfd.atmosphere import isa
from orkcfd.cfd import SOLVERS, boundary_layer, compressibility, drag, empirical, get_solver, profile, viscous
from orkcfd.model import (
    BodySection, FlowCondition, InviscidSolution, MeridianVelocity, NoseShape, Rocket, SolverSettings,
)

SETTINGS = SolverSettings()


# ---------------------------------------------------------------------------------------------------------------
# Helpers: spheroid rocket + analytic (Lamb) inviscid stub
# ---------------------------------------------------------------------------------------------------------------

def _ellipsoid_section(kind, x_start, length, r_fore, r_aft, finish="polished"):
    return BodySection(kind=kind, name=kind, x_start=x_start, length=length, r_fore=r_fore, r_aft=r_aft,
                       shape=NoseShape.ELLIPSOID, shape_param=0.0, thickness=0.002, filled=False,
                       material=POLYSTYRENE, mass_override=None, override_includes_children=False,
                       fore_shoulder=None, aft_shoulder=None, finish=finish)


def spheroid_rocket(length: float, fineness: float = 6.0) -> Rocket:
    """Prolate spheroid as two back-to-back ellipsoid sections (closed tail)."""
    half, radius = length / 2.0, length / fineness / 2.0
    sections = (_ellipsoid_section("nosecone", 0.0, half, 0.0, radius),
                _ellipsoid_section("transition", half, half, radius, 0.0))
    return Rocket(name="spheroid", sections=sections, fin_sets=(), internals=(), motors={},
                  default_config_id=None, unsupported=())


def lamb_velocity_ratio(x: np.ndarray, length: float, fineness: float) -> np.ndarray:
    """Exact potential-flow surface speed on a prolate spheroid (Lamb, Hydrodynamics §104/§373)."""
    a, b = length / 2.0, length / fineness / 2.0
    e = np.sqrt(1.0 - (b / a) ** 2)
    alpha0 = 2.0 * (1.0 - e**2) / e**3 * (0.5 * np.log((1.0 + e) / (1.0 - e)) - e)
    k1 = alpha0 / (2.0 - alpha0)
    xh = np.clip((x - a) / a, -1.0, 1.0)
    return (1.0 + k1) * np.sqrt((1.0 - xh**2) / (1.0 - e**2 * xh**2))


def body_meridian(rocket: Rocket, wake, ratio_fn, label="meridian", n_panels=240) -> MeridianVelocity:
    """Meridian at panel control points of the body (wake panels excluded) with a given velocity function."""
    x, r, is_wake = profile.meridian_nodes(rocket, wake, n_panels)
    body = ~(is_wake[1:])
    xm, rm = 0.5 * (x[1:] + x[:-1])[body], 0.5 * (r[1:] + r[:-1])[body]
    s_nodes = np.concatenate(([0.0], np.cumsum(np.hypot(np.diff(x), np.diff(r)))))
    sm = 0.5 * (s_nodes[1:] + s_nodes[:-1])[body]
    return MeridianVelocity(label=label, x=xm, r=rm, s=sm, velocity_ratio=ratio_fn(xm))


def stub_inviscid(rocket: Rocket, meridians, mach=0.0, settings=SETTINGS) -> InviscidSolution:
    wake = profile.wake_region(rocket, settings)
    strips = viscous.fin_strips_from_body(rocket, meridians[0])
    return InviscidSolution(mode="2d", geometry_key=rocket.geometry_key(), settings_key=settings.key(),
                            mach_used=mach, meridians=tuple(meridians), fin_strips=strips, wake=wake, payload={},
                            panel_count=len(meridians[0].x), solve_seconds=0.0, warnings=())


def sea_level_condition(velocity: float, thrusting=False) -> FlowCondition:
    air = isa(0.0)
    return FlowCondition(time=0.0, velocity=velocity, mach=velocity / air.speed_of_sound, altitude=0.0,
                         density=air.density, pressure=air.pressure, temperature=air.temperature,
                         speed_of_sound=air.speed_of_sound, dynamic_viscosity=air.dynamic_viscosity,
                         thrusting=thrusting)


def whitetail_like_stub(rocket=None, mach=0.3):
    """Whitetail-like rocket with a smooth analytic stand-in velocity (nose overspeed, recovery on the tube)."""
    rocket = rocket or make_rocket()
    wake = profile.wake_region(rocket, SETTINGS)
    nose_end = rocket.sections[0].x_end
    meridian = body_meridian(rocket, wake, lambda x: np.clip(
        np.sqrt(np.clip(x / 0.01, 0, 1)) * (1.0 + 0.05 * np.exp(-((x - nose_end) / 0.05) ** 2)), 0, None))
    return rocket, stub_inviscid(rocket, [meridian], mach)


# ---------------------------------------------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------------------------------------------

def test_registry_lists_both_modes_and_rejects_unknown():
    assert set(SOLVERS) == {"2d", "3d"}
    with pytest.raises(ValueError, match="unknown CFD mode"):
        get_solver("rans")


@pytest.mark.parametrize("mode", ["2d", "3d"])
def test_registry_imports_solver_lazily(mode):
    module_name = SOLVERS[mode].split(":")[0]
    pytest.importorskip(module_name)
    solver = get_solver(mode)
    assert solver.mode == mode


# ---------------------------------------------------------------------------------------------------------------
# Wake geometry
# ---------------------------------------------------------------------------------------------------------------

def test_closed_tail_has_no_wake():
    wake = profile.wake_region(spheroid_rocket(1.0), SETTINGS)
    assert wake.length == 0.0 and wake.separated_from == "none"


def test_blunt_base_wake_starts_at_base():
    rocket = make_rocket()
    wake = profile.wake_region(rocket, SETTINGS)
    assert wake.separated_from == "base"
    assert wake.x_start == pytest.approx(rocket.x_start + rocket.length)
    assert wake.r_start == pytest.approx(0.028702)
    assert wake.length == pytest.approx(SETTINGS.wake_length_diameters * 2 * 0.028702)
    assert wake.r[0] == pytest.approx(wake.r_start) and wake.r[-1] == 0.0
    assert np.all(np.diff(wake.r) <= 1e-12) and np.all(np.diff(wake.x) >= 0.0)


def test_steep_boattail_wake_starts_at_boattail():
    rocket = make_rocket(boattail=(0.015, 0.016))            # half-angle ~ 40 deg (flawed rocket, §5.1c)
    wake = profile.wake_region(rocket, SETTINGS)
    assert wake.separated_from == "boattail"
    assert wake.x_start == pytest.approx(rocket.sections[-1].x_start)
    assert wake.r_start == pytest.approx(0.028702)


def test_gentle_boattail_wake_starts_at_base_with_smaller_radius():
    aft_radius = 0.022
    length = (0.028702 - aft_radius) / np.tan(np.radians(5.0))
    rocket = make_rocket(boattail=(length, aft_radius))
    wake = profile.wake_region(rocket, SETTINGS)
    blunt = profile.wake_region(make_rocket(), SETTINGS)
    assert wake.separated_from == "base"
    assert wake.r_start == pytest.approx(aft_radius)
    assert wake.r_start < blunt.r_start and wake.length < blunt.length
    # closure starts tangent to the converging boattail
    assert (wake.r[1] - wake.r[0]) / (wake.x[1] - wake.x[0]) < 0.0


# ---------------------------------------------------------------------------------------------------------------
# Meridian nodes
# ---------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("boattail", [None, (0.015, 0.016)])
def test_meridian_nodes_shape_and_flags(boattail):
    rocket = make_rocket(boattail=boattail)
    wake = profile.wake_region(rocket, SETTINGS)
    x, r, is_wake = profile.meridian_nodes(rocket, wake, 240)
    assert len(x) == len(r) == len(is_wake) == 241
    assert (x[0], r[0]) == (pytest.approx(0.0), pytest.approx(0.0))
    assert r[-1] == pytest.approx(0.0) and x[-1] == pytest.approx(wake.x_start + wake.length)
    assert is_wake.any() and not is_wake[: np.searchsorted(x, wake.x_start - 1e-9)].any()
    assert np.all(x[is_wake] > wake.x_start - 1e-12)
    assert np.all(np.diff(x) >= -1e-12)
    segment = np.hypot(np.diff(x), np.diff(r))
    assert segment[0] < 0.25 * np.median(segment)            # cosine clustering at the nose tip


def test_meridian_nodes_closed_body_has_no_wake_nodes():
    rocket = spheroid_rocket(1.0)
    x, r, is_wake = profile.meridian_nodes(rocket, profile.wake_region(rocket, SETTINGS), 100)
    assert len(x) == 101 and not is_wake.any() and r[-1] == pytest.approx(0.0) and x[-1] == pytest.approx(1.0)


def test_fin_chord_helpers():
    fin = make_rocket().fin_sets[0]
    assert profile.fin_chord_at(fin, 0.0) == pytest.approx(fin.root_chord)
    assert profile.fin_chord_at(fin, fin.span * 0.999) == pytest.approx(0.06, abs=2e-3)
    assert profile.fin_leading_edge_sweep(fin) == pytest.approx(np.arctan2(0.15, 0.07066), abs=1e-3)


# ---------------------------------------------------------------------------------------------------------------
# Compressibility
# ---------------------------------------------------------------------------------------------------------------

def test_clamp_mach_and_warning():
    assert compressibility.clamp_mach(0.6, SETTINGS) == pytest.approx((0.6, 0.8))
    assert compressibility.clamp_mach(1.3, SETTINGS)[0] == pytest.approx(0.8)
    assert compressibility.mach_warnings(0.5, SETTINGS) == ()
    assert "transonic" in compressibility.mach_warnings(0.9, SETTINGS)[0]


def test_prandtl_glauert_rescale_round_trip():
    u = np.linspace(-0.1, 0.1, 7)
    there = compressibility.rescale_axial(u, 0.2, 0.7, SETTINGS)
    np.testing.assert_allclose(compressibility.rescale_axial(there, 0.7, 0.2, SETTINGS), u)
    v = compressibility.rescale_lateral(u, 0.2, 0.7, SETTINGS)
    np.testing.assert_allclose(compressibility.rescale_lateral(v, 0.7, 0.2, SETTINGS), u)
    beta_ratio = np.sqrt(1 - 0.2**2) / np.sqrt(1 - 0.7**2)
    np.testing.assert_allclose(there, u * beta_ratio**2)
    np.testing.assert_allclose(v, u * beta_ratio)


def test_gothert_trend_cp_scales_with_inverse_beta_squared():
    u_inc = -0.01
    cp_inc = compressibility.cp_from_perturbation(u_inc, 0.0, 1.0)
    u_06 = compressibility.rescale_axial(u_inc, 0.0, 0.6, SETTINGS)
    cp_06 = compressibility.cp_from_perturbation(u_06, 0.0, 1.0, mach=0.6)
    assert cp_06 == pytest.approx(cp_inc / (1 - 0.6**2), rel=0.03)


def test_cp_is_exact_bernoulli_at_low_mach():
    assert compressibility.cp_from_perturbation(-1.0, 0.0, 1.0) == pytest.approx(1.0)   # stagnation point
    u, v = 0.3, 0.2
    assert compressibility.cp_from_perturbation(u * 10, (v * 10) ** 2, 10.0) == pytest.approx(
        1 - ((1 + u) ** 2 + v**2))


def test_local_mach_isentropic():
    assert compressibility.local_mach(0.0, 0.5) == pytest.approx(0.5)
    assert compressibility.local_mach(-0.5, 0.5) > 0.5 > compressibility.local_mach(0.5, 0.5)
    stagnation_cp = 1.0 + 0.3**2 / 4 + 0.3**4 / 40               # isentropic stagnation Cp at M = 0.3
    assert compressibility.local_mach(stagnation_cp, 0.3) == pytest.approx(0.0, abs=0.01)


def test_meridian_rescale_round_trip_and_trend():
    rocket, inviscid = whitetail_like_stub(mach=0.3)
    meridian = inviscid.meridians[0]
    up = compressibility.rescale_meridian(meridian, 0.3, 0.7, SETTINGS)
    back = compressibility.rescale_meridian(up, 0.7, 0.3, SETTINGS)
    # linearized theory is clamped (|V| >= 0) in the stagnation region at the very tip; compare elsewhere.
    away_from_tip = meridian.x > 0.02
    np.testing.assert_allclose(back.velocity_ratio[away_from_tip], meridian.velocity_ratio[away_from_tip],
                               atol=1e-9)
    on_tube = (meridian.x > 0.12) & (meridian.x < 0.2)
    excess = meridian.velocity_ratio[on_tube] - 1.0
    assert np.all(np.abs(up.velocity_ratio[on_tube] - 1.0) >= np.abs(excess) - 1e-12)


# ---------------------------------------------------------------------------------------------------------------
# Boundary layer
# ---------------------------------------------------------------------------------------------------------------

def _flat_plate(length=3.0, velocity=50.0, n=400):
    s = np.linspace(0.0, length, n)
    return MeridianVelocity(label="plate", x=s, r=np.full(n, 0.5), s=s, velocity_ratio=np.ones(n)), \
        sea_level_condition(velocity)


def test_flat_plate_turbulent_limit():
    meridian, condition = _flat_plate()
    layer = boundary_layer.solve_boundary_layer(meridian, condition, 0.0, SolverSettings(transition_reynolds=1e4))
    re_x = condition.reynolds_per_m * meridian.s
    window = (re_x > 1e6) & (re_x < 1e7)
    expected = 0.0592 * re_x[window] ** -0.2 * boundary_layer.compressibility_factor(condition.mach)
    np.testing.assert_allclose(layer.cf[window], expected, rtol=0.10)
    assert layer.x_transition is not None and not layer.separated.any()


def test_flat_plate_laminar_blasius_limit():
    meridian, condition = _flat_plate(length=0.1, velocity=20.0)
    layer = boundary_layer.solve_boundary_layer(meridian, condition, 0.0, SolverSettings(transition_reynolds=1e7))
    re_x = condition.reynolds_per_m * meridian.s[10:]
    np.testing.assert_allclose(layer.cf[10:], 0.664 / np.sqrt(re_x), rtol=0.05)
    np.testing.assert_allclose(layer.delta_star[10:] / layer.theta[10:], 2.61, rtol=0.02)
    assert layer.x_transition is None


def test_roughness_floor_applies():
    meridian, condition = _flat_plate()
    smooth = boundary_layer.solve_boundary_layer(meridian, condition, 0.0, SETTINGS)
    rough = boundary_layer.solve_boundary_layer(meridian, condition, empirical.roughness_height("rough"), SETTINGS)
    floor = boundary_layer.roughness_cf(empirical.roughness_height("rough"), meridian.s[-1])
    assert np.all(rough.cf >= floor - 1e-15) and rough.cf.mean() > smooth.cf.mean()


def test_separation_flagged_on_steep_deceleration():
    n = 300
    s = np.linspace(0.0, 1.0, n)
    ratio = np.where(s < 0.5, 1.0, np.maximum(1.0 - 1.6 * (s - 0.5), 0.3))   # strong adverse gradient
    meridian = MeridianVelocity(label="boattail", x=s, r=np.full(n, 0.05), s=s, velocity_ratio=ratio)
    layer = boundary_layer.solve_boundary_layer(meridian, sea_level_condition(80.0), 0.0, SETTINGS)
    assert layer.separated.any()
    first = np.flatnonzero(layer.separated)[0]
    decelerating = s < 0.5 + 0.7 / 1.6
    assert s[first] > 0.5 and layer.separated[first:][decelerating[first:]].all()
    assert np.all(layer.cf[layer.separated] == 0.0)


def test_separated_layer_reattaches_on_constant_velocity_run():
    """After the adverse gradient ends the separated shear layer reattaches (Gate 2 reattachment)."""
    n = 300
    s = np.linspace(0.0, 1.0, n)
    ratio = np.where(s < 0.5, 1.0, np.maximum(1.0 - 1.6 * (s - 0.5), 0.3))
    meridian = MeridianVelocity(label="reducer", x=s, r=np.full(n, 0.05), s=s, velocity_ratio=ratio)
    layer = boundary_layer.solve_boundary_layer(meridian, sea_level_condition(80.0), 0.0, SETTINGS)
    assert layer.separated.any()
    assert not layer.separated[-1] and layer.cf[-1] > 0.0


def test_no_separation_on_attached_spheroid():
    rocket = spheroid_rocket(1.0)
    meridian = body_meridian(rocket, profile.wake_region(rocket, SETTINGS), lambda x: lamb_velocity_ratio(x, 1.0, 6))
    layer = boundary_layer.solve_boundary_layer(meridian, sea_level_condition(30.0), 0.0, SETTINGS)
    inside = meridian.x < 0.9
    assert not layer.separated[inside].any()
    assert np.all(np.isfinite(layer.cf)) and np.all(layer.theta >= 0.0)


def test_mean_flat_plate_cf_limits():
    assert boundary_layer.mean_flat_plate_cf(1e4, 0.0, 5e5, 0.0) == pytest.approx(1.328 / 100.0)
    turbulent = boundary_layer.mean_flat_plate_cf(1e8, 0.0, 5e5, 0.0)
    assert turbulent == pytest.approx(0.074 * 1e8 ** -0.2, rel=0.02)


@pytest.mark.parametrize("shape", [1.2, 1.3, 1.4, 1.5, 1.6, 1.8, 2.0, 2.2, 2.4])
def test_head_shape_inverts_head_h1(shape):
    assert boundary_layer.head_shape(boundary_layer.head_h1(shape)) == pytest.approx(shape, rel=0.01)


def test_turbulent_flat_plate_shape_factor_is_physical():
    meridian, condition = _flat_plate()
    layer = boundary_layer.solve_boundary_layer(meridian, condition, 0.0, SolverSettings(transition_reynolds=1e4))
    shape = layer.delta_star[-50:] / layer.theta[-50:]
    assert np.all((shape > 1.2) & (shape < 1.6))              # zero-gradient turbulent H ~ 1.3-1.4


def test_stagnation_noise_does_not_trigger_laminar_separation():
    """A finite-difference dip in Ue right at the stagnation point must not start the turbulent march there."""
    n = 200
    s = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, n)))
    ratio = np.minimum(1.0, 0.05 + 4.0 * s)
    ratio[0] = 0.3                                           # noisy stagnation value -> bogus dUe/ds < 0 at station 1
    meridian = MeridianVelocity(label="nose", x=s, r=np.full(n, 0.05), s=s, velocity_ratio=ratio)
    condition = sea_level_condition(30.0)
    layer = boundary_layer.solve_boundary_layer(meridian, condition, 0.0, SolverSettings(transition_reynolds=1e5))
    reynolds_s = condition.reynolds_per_m * ratio * s
    assert layer.x_transition == pytest.approx(s[np.flatnonzero(reynolds_s > 1e5)[0]])


# ---------------------------------------------------------------------------------------------------------------
# Drag assembly and viscous evaluation (stub inviscid)
# ---------------------------------------------------------------------------------------------------------------

def test_spheroid_drag_vs_hoerner_streamlined_body():
    """Analytic spheroid velocity + our BL/drag: within 20 % of Hoerner's correlation (SPEC §5.3d Check B)."""
    air = isa(0.0)
    velocity = 0.1 * air.speed_of_sound
    length = 1e7 * air.dynamic_viscosity / (air.density * velocity)
    rocket = spheroid_rocket(length)
    wake = profile.wake_region(rocket, SETTINGS)
    meridian = body_meridian(rocket, wake, lambda x: lamb_velocity_ratio(x, length, 6.0))
    settings = SolverSettings(transition_reynolds=1e5)
    surfaces, breakdown, _ = viscous.surface_and_drag(rocket, stub_inviscid(rocket, [meridian], 0.1, settings),
                                                     sea_level_condition(velocity), settings)
    cf = 0.455 / np.log10(1e7) ** 2.58
    hoerner = cf * (3 * 6 + 4.5 * (1 / 6) ** 0.5 + 21 * (1 / 6) ** 2)
    assert breakdown.cd_base == 0.0 and breakdown.cd_fins == 0.0
    assert abs(breakdown.cd_pressure_body) < 0.2 * hoerner           # d'Alembert: closed potential body
    assert breakdown.cd_total == pytest.approx(hoerner, rel=0.20)
    assert len(surfaces) == 1 and surfaces[0].label == "meridian"


def test_drag_assembly_components_whitetail_like():
    rocket, inviscid = whitetail_like_stub()
    condition = make_condition(velocity=100.0, altitude=0.0)
    surfaces, breakdown, warnings = viscous.surface_and_drag(rocket, inviscid, condition, SETTINGS)
    expected_base = (0.12 + 0.13 * condition.mach**2) * (np.pi * 0.028702**2) / rocket.reference_area
    assert breakdown.cd_base == pytest.approx(expected_base)
    assert breakdown.reference_area == pytest.approx(rocket.reference_area)
    assert 0.1 < breakdown.cd_friction_body < 0.6
    assert 0.02 < breakdown.cd_fins < 0.6
    assert breakdown.drag_force(condition.dynamic_pressure) == pytest.approx(
        breakdown.cd_total * condition.dynamic_pressure * rocket.reference_area)
    surface = surfaces[0]
    for name in ("cp", "velocity_ratio", "local_mach", "cf", "displacement_thickness", "separated"):
        assert getattr(surface, name).shape == surface.x.shape
    assert warnings == ()


def test_steep_boattail_increases_base_area():
    _, blunt = whitetail_like_stub()
    steep_rocket, steep = whitetail_like_stub(make_rocket(boattail=(0.015, 0.016)))
    condition = make_condition()
    _, blunt_drag, _ = viscous.surface_and_drag(make_rocket(), blunt, condition, SETTINGS)
    _, steep_drag, _ = viscous.surface_and_drag(steep_rocket, steep, condition, SETTINGS)
    assert steep_drag.cd_base == pytest.approx(blunt_drag.cd_base)          # wake from the boattail start radius
    gentle_rocket, gentle = whitetail_like_stub(make_rocket(boattail=(0.0766, 0.022)))
    _, gentle_drag, _ = viscous.surface_and_drag(gentle_rocket, gentle, condition, SETTINGS)
    assert gentle_drag.cd_base < blunt_drag.cd_base


def test_separated_cp_frozen_downstream():
    cp = np.array([0.5, 0.1, -0.2, -0.1, 0.05])
    frozen = drag.separated_cp(cp, np.array([False, False, True, True, True]))
    np.testing.assert_allclose(frozen, [0.5, 0.1, -0.2, -0.2, -0.2])


def test_fin_strips_from_body_cover_span():
    rocket, inviscid = whitetail_like_stub()
    fin = rocket.fin_sets[0]
    strips = viscous.fin_strips_from_body(rocket, inviscid.meridians[0])
    assert len(strips) == viscous.FIN_STRIPS_PER_FIN
    assert sum(strip.width for strip in strips) == pytest.approx(fin.span)
    assert all(0.0 < strip.chord <= fin.root_chord + 1e-12 for strip in strips)
    assert strips[0].chord > strips[-1].chord
    assert viscous.fin_strips_from_body(make_rocket(fins=False), inviscid.meridians[0]) == ()


def test_fins_drag_scales_with_count():
    rocket4, inviscid = whitetail_like_stub()
    rocket3, _ = whitetail_like_stub(make_rocket(fin_kwargs={"count": 3}))
    condition = make_condition()
    cd4 = drag.fins_cd(rocket4, inviscid.fin_strips, condition, SETTINGS, rocket4.reference_area)
    cd3 = drag.fins_cd(rocket3, inviscid.fin_strips, condition, SETTINGS, rocket3.reference_area)
    assert cd3 == pytest.approx(0.75 * cd4)


def test_three_d_body_friction_is_meridian_average():
    rocket, inviscid = whitetail_like_stub()
    meridian = inviscid.meridians[0]
    faster = MeridianVelocity(label="between fins", x=meridian.x, r=meridian.r, s=meridian.s,
                              velocity_ratio=meridian.velocity_ratio * 1.05)
    two = stub_inviscid(rocket, [MeridianVelocity("through fin", meridian.x, meridian.r, meridian.s,
                                                  meridian.velocity_ratio), faster], inviscid.mach_used)
    condition = make_condition()
    surfaces, breakdown, _ = viscous.surface_and_drag(rocket, two, condition, SETTINGS)
    singles = [viscous.surface_and_drag(rocket, stub_inviscid(rocket, [m], inviscid.mach_used), condition, SETTINGS)[1]
               for m in two.meridians]
    assert [s.label for s in surfaces] == ["through fin", "between fins"]
    assert breakdown.cd_friction_body == pytest.approx(np.mean([d.cd_friction_body for d in singles]))
    assert breakdown.cd_pressure_body == pytest.approx(singles[0].cd_pressure_body)


def test_supersonic_condition_warns_and_clamps():
    rocket, inviscid = whitetail_like_stub()
    surfaces, breakdown, warnings = viscous.surface_and_drag(rocket, inviscid, make_condition(velocity=330.0,
                                                                                           altitude=0.0), SETTINGS)
    assert any("transonic" in w for w in warnings)
    assert np.isfinite(breakdown.cd_total) and np.all(np.isfinite(surfaces[0].local_mach))


def test_evaluate_without_fields_budget():
    rocket, inviscid = whitetail_like_stub()
    condition = make_condition()
    viscous.surface_and_drag(rocket, inviscid, condition, SETTINGS)
    start = time.perf_counter()
    for _ in range(5):
        viscous.surface_and_drag(rocket, inviscid, condition, SETTINGS)
    assert (time.perf_counter() - start) / 5 < 0.05


def test_finish_roughness_table():
    assert empirical.roughness_height("normal") == pytest.approx(60e-6)
    assert empirical.roughness_height("POLISHED") == pytest.approx(2e-6)
    assert empirical.roughness_height("no-such-finish") == pytest.approx(60e-6)
    assert BALSA.density > 0          # fixture material import sanity (fin fillet material)


# ---------------------------------------------------------------------------------------------------------------
# Base drag while thrusting (L2): OpenRocket 24.12 rule
# ---------------------------------------------------------------------------------------------------------------

# OpenRocket 24.12 "Base drag coefficient" of whitetail Sim 1 (HP-H135W), recorded by running the simulation
# headlessly through JPype (SPEC §1.3 recipe): (time s, Mach, thrusting, OR base Cd). Base area == reference area.
OPENROCKET_BASE_SAMPLES = (
    (0.343, 0.176, True, 0.1240), (0.890, 0.460, True, 0.1475), (1.387, 0.638, True, 0.1729),
    (1.947, 0.643, True, 0.1738), (2.317, 0.560, False, 0.1608), (3.117, 0.433, False, 0.1444),
    (4.317, 0.314, False, 0.1328), (7.117, 0.158, False, 0.1233),
)


@pytest.mark.parametrize("sample", OPENROCKET_BASE_SAMPLES)
def test_base_drag_rule_matches_openrocket_samples(sample):
    _, mach, thrusting, or_base = sample
    assert -empirical.base_pressure_coefficient(mach, thrusting) == pytest.approx(or_base, abs=0.02)


def _reference_base_columns():
    """(time, mach, thrust, base Cd) arrays from the committed OpenRocket reference file (first databranch)."""
    with zipfile.ZipFile(WHITETAIL_OPENROCKET_ORK) as archive:
        name = next(n for n in archive.namelist() if n.endswith(".ork"))
        root = ET.fromstring(archive.read(name))
    branch = root.find(".//databranch")
    types = [t.strip() for t in branch.get("types").split(",")]
    rows = np.array([[float(v) for v in point.text.split(",")] for point in branch.findall("datapoint")])
    column = {name: rows[:, i] for i, name in enumerate(types)}
    return (column["Time"], column["Mach number"], column["Thrust"], column["Base drag coefficient"])


def test_base_drag_rule_reproduces_reference_burn_and_coast():
    if not WHITETAIL_OPENROCKET_ORK.exists():
        pytest.skip("tests/data/whitetail_openrocket.ork not generated yet (M1b)")
    t, mach, thrust, or_base = _reference_base_columns()
    rocket = make_rocket()
    wake = profile.wake_region(rocket, SETTINGS)
    ascent = (mach > 0.05) & (t < t[np.argmax(mach)] + 6.0) & np.isfinite(or_base)
    for thrusting in (True, False):
        phase = ascent & ((thrust > 0) == thrusting)
        ours = [drag.base_cd(wake, replace(make_condition(), mach=m, thrusting=thrusting), rocket.reference_area)
                for m in mach[phase]]
        np.testing.assert_allclose(ours, or_base[phase], atol=0.02)


# ---------------------------------------------------------------------------------------------------------------
# Gate 2 (C-PHYSICS): blunt faces, steps, reattachment and closed-tail displacement thickness
# ---------------------------------------------------------------------------------------------------------------

def _plain_section(kind, x_start, length, r_fore, r_aft, shape=NoseShape.CYLINDER, param=0.0):
    return replace(_ellipsoid_section(kind, x_start, length, r_fore, r_aft, finish="normal"), shape=shape,
                   shape_param=param)


def _plain_rocket(*sections):
    return Rocket(name="plain", sections=tuple(sections), fin_sets=(), internals=(), motors={},
                  default_config_id=None, unsupported=())


def _flat_cylinder():
    return _plain_rocket(_plain_section("bodytube", 0.0, 1.0, 0.05, 0.05))


def _stepped_body(r_aft_tube):
    return _plain_rocket(_plain_section("nosecone", 0.0, 0.25, 0.0, 0.05, NoseShape.OGIVE, 1.0),
                         _plain_section("bodytube", 0.25, 0.5, 0.05, 0.05),
                         _plain_section("bodytube", 0.75, 0.5, r_aft_tube, r_aft_tube))


def test_radial_faces_and_sharp_corners():
    assert profile.radial_faces(_flat_cylinder()) == [(0.0, 0.0, 0.05)]
    assert profile.radial_faces(_stepped_body(0.035)) == [(0.75, 0.05, 0.035)]
    assert profile.radial_faces(make_rocket()) == []          # base plane is not a body face
    face, = profile.sharp_corners(_flat_cylinder())
    assert (face.x, face.r, face.forward, face.x_upstream) == (0.0, 0.05, True, None)
    assert face.height == pytest.approx(0.05)
    assert face.length == pytest.approx(empirical.FACE_REATTACHMENT_HEIGHTS * 0.05)
    step, = profile.sharp_corners(_stepped_body(0.035))
    assert step.x == pytest.approx(0.75) and step.r == pytest.approx(0.05) and not step.forward
    assert step.height == pytest.approx(0.015)
    assert step.length == pytest.approx(empirical.STEP_REATTACHMENT_HEIGHTS * 0.015)
    rise, = profile.sharp_corners(_forward_step_body())
    assert rise.forward and rise.x == pytest.approx(0.75) and rise.height == pytest.approx(0.01)
    assert rise.x_upstream == pytest.approx(0.75 - empirical.FORWARD_STEP_UPSTREAM_HEIGHTS * 0.01)
    assert profile.sharp_corners(make_rocket()) == ()


def _forward_step_body():
    return _plain_rocket(_plain_section("nosecone", 0.0, 0.25, 0.0, 0.04, NoseShape.OGIVE, 1.0),
                         _plain_section("bodytube", 0.25, 0.5, 0.04, 0.04),
                         _plain_section("bodytube", 0.75, 0.5, 0.05, 0.05))


def _blunt_cone(half_angle_deg, radius=0.05):
    length = radius / np.tan(np.radians(half_angle_deg))
    return _plain_rocket(_plain_section("nosecone", 0.0, length, 0.0, radius, NoseShape.CONICAL),
                         _plain_section("bodytube", length, 0.8, radius, radius))


@pytest.mark.parametrize("half_angle, sharp", [(15.0, False), (45.0, True), (80.0, True)])
def test_cone_shoulder_turn_threshold(half_angle, sharp):
    corners = profile.sharp_corners(_blunt_cone(half_angle))
    assert bool(corners) == sharp
    if sharp:
        assert corners[0].forward and corners[0].r == pytest.approx(0.05)
    else:
        assert any(convex for _, _, convex in profile.rounded_corners(_blunt_cone(half_angle)))


@pytest.mark.parametrize("mach", [0.1, 0.5])
def test_face_cp_forward_stagnation_backward_base(mach):
    forward = _flat_cylinder()
    meridian = body_meridian(forward, profile.wake_region(forward, SETTINGS), np.ones_like)
    cp = drag.face_cp(forward, meridian, mach)
    on_face = np.isclose(meridian.x, 0.0)
    assert on_face.any() and np.all(np.isnan(cp[~on_face]))
    np.testing.assert_allclose(cp[on_face], empirical.BLUNT_FACE_CP * empirical.stagnation_pressure_factor(mach))
    backward = _stepped_body(0.035)
    meridian = body_meridian(backward, profile.wake_region(backward, SETTINGS), np.ones_like)
    cp = drag.face_cp(backward, meridian, mach)
    on_step = np.isclose(meridian.x, 0.75)
    np.testing.assert_allclose(cp[on_step], empirical.base_pressure_coefficient(mach, False))


def _evaluate_2d(rocket, panels, velocity=100.0):
    solver = get_solver("2d")
    condition = sea_level_condition(velocity)
    settings = SolverSettings(axisym_panels=panels)
    inviscid = solver.solve_inviscid(rocket, condition.mach, settings)
    return solver.evaluate(rocket, inviscid, condition, settings, with_fields=False)


def test_flat_face_pressure_drag_is_panel_converged_and_hoerner_like():
    pytest.importorskip(SOLVERS["2d"].split(":")[0])
    rocket = _flat_cylinder()
    values = [_evaluate_2d(rocket, panels).drag.cd_pressure_body for panels in (120, 240, 480)]
    expected = empirical.blunt_face_cp(sea_level_condition(100.0).mach)
    np.testing.assert_allclose(values, expected, rtol=0.05)
    assert max(values) - min(values) < 0.01


def test_closed_tail_displacement_thickness_bounded():
    pytest.importorskip(SOLVERS["2d"].split(":")[0])
    result = _evaluate_2d(spheroid_rocket(1.0), 240)
    radius = 1.0 / 6.0 / 2.0
    assert np.all(np.isfinite(result.surfaces[0].displacement_thickness))
    assert np.max(result.surfaces[0].displacement_thickness) < radius


# Gate 2 (B1/N1/N2/N3): bounded surface Cp and displacement thickness at sharp corners
# ---------------------------------------------------------------------------------------------------------------

_CORNER_BODIES = {"flat_cylinder": _flat_cylinder, "forward_step": _forward_step_body,
                  "backward_step": lambda: _stepped_body(0.035)}


@pytest.mark.parametrize("name", sorted(_CORNER_BODIES))
def test_corner_surface_cp_bounded_and_panel_independent(name):
    pytest.importorskip(SOLVERS["2d"].split(":")[0])
    rocket = _CORNER_BODIES[name]()
    surfaces = [_evaluate_2d(rocket, panels).surfaces[0] for panels in (120, 240, 480)]
    minima = [float(np.min(surface.cp)) for surface in surfaces]
    assert min(minima) >= -1.0                                  # singular corner values were -15 .. -83
    assert max(minima) - min(minima) < 0.15
    for surface in surfaces:
        assert np.all(np.isfinite(surface.cp)) and np.max(surface.local_mach) < 1.0


def test_bubble_cp_is_empirical_inside_forced_bubble():
    pytest.importorskip(SOLVERS["2d"].split(":")[0])
    rocket = _flat_cylinder()
    condition = sea_level_condition(100.0)
    surface = _evaluate_2d(rocket, 240).surfaces[0]
    corner, = profile.sharp_corners(rocket)
    inside = (surface.x > corner.x + 0.2 * corner.length) & (surface.x < corner.x + 0.8 * corner.length)
    assert inside.any()
    np.testing.assert_allclose(surface.cp[inside], empirical.bubble_cp(condition.mach, True))


def _steep_reducer_body(angle_deg=80.0):
    length = 0.015 / np.tan(np.radians(angle_deg))
    return _plain_rocket(_plain_section("nosecone", 0.0, 0.25, 0.0, 0.05, NoseShape.OGIVE, 1.0),
                         _plain_section("bodytube", 0.25, 0.5, 0.05, 0.05),
                         _plain_section("transition", 0.75, length, 0.05, 0.035, NoseShape.CONICAL),
                         _plain_section("bodytube", 0.75 + length, 0.5, 0.035, 0.035))


@pytest.mark.parametrize("build", [_forward_step_body, _steep_reducer_body])
def test_displacement_thickness_bounded_through_forced_bubbles(build):
    pytest.importorskip(SOLVERS["2d"].split(":")[0])
    for panels in (120, 240, 480):
        thickness = _evaluate_2d(build(), panels).surfaces[0].displacement_thickness
        assert np.all(np.isfinite(thickness)) and np.max(thickness) < 0.035


def test_blunt_cone_pressure_drag_positive_and_rises_with_angle():
    pytest.importorskip(SOLVERS["2d"].split(":")[0])
    totals = []
    for half_angle in (30.0, 60.0, 80.0):
        result = _evaluate_2d(_blunt_cone(half_angle), 240)
        assert result.drag.cd_pressure_body > 0.0
        totals.append(result.drag.cd_total)
    assert totals == sorted(totals)
    assert totals[-1] > 0.5 * _evaluate_2d(_flat_cylinder(), 240).drag.cd_total
