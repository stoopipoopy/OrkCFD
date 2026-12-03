"""Unit tests for the design diagnostics (each check on a minimal synthetic context) and the INFO_ITEMS registry."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from orkcfd.diagnostics import CHECKS, DiagnosticContext, fin_flutter, run_diagnostics
from orkcfd.diagnostics.context import ambient_air_at, max_ascent_velocity
from orkcfd.diagnostics.fin_flutter import check_fin_flutter, flutter_velocity, shear_modulus
from orkcfd.diagnostics.flow_checks import check_bluff_base, check_drag_plausible, check_flow_separation
from orkcfd.diagnostics.geometry_checks import check_diameter_steps, check_geometry_valid, check_unsupported
from orkcfd.diagnostics.mach_checks import check_critical_mach, check_flight_mach
from orkcfd.diagnostics.motor_checks import check_rail_exit, check_thrust_to_weight
from orkcfd.diagnostics.stability_check import check_stability
from orkcfd.diagnostics.summary_check import check_summary
from orkcfd.info_items import INFO_ITEMS, NOT_APPLICABLE, InfoItem
from orkcfd.model import (
    COL_ALTITUDE, COL_STABILITY, COL_VELOCITY, DragBreakdown, FlightSeries, Material, Severity, SimulationSummary,
)


def codes(findings):
    return [finding.code for finding in findings]


@pytest.fixture
def make_ctx(make_document):
    """Context factory: synthetic document + flight, any field overridable."""
    def factory(rocket=None, flight="default", **overrides):
        document = make_document(rocket, flight=flight)
        simulation = document.simulations[0]
        fields = dict(rocket=document.rocket, simulation=simulation, flight=simulation.flight,
                      flight_source="file data")
        fields.update(overrides)
        return DiagnosticContext(**fields)
    return factory


def margin_series(values, times=None):
    times = np.linspace(0.0, 14.0, len(values)) if times is None else np.asarray(times, dtype=float)
    return times, np.asarray(values, dtype=float)


# ------------------------------------------------------------------------------------------------- stability

@pytest.mark.parametrize("margin, expected, severity", [
    (0.5, ["STABILITY_LOW"], Severity.ERROR),
    (1.2, ["STABILITY_MARGINAL"], Severity.WARNING),
    (4.0, ["STABILITY_HIGH"], Severity.WARNING),
    (2.0, [], None),
])
def test_stability_thresholds(make_ctx, margin, expected, severity):
    findings = check_stability(make_ctx(stability_margin=margin_series([2.0, margin, 2.0])))
    assert codes(findings) == expected
    if severity is not None:
        assert findings[0].severity is severity


def test_stability_ignores_samples_before_rod_exit_and_after_apogee(make_ctx):
    times = [0.05, 0.5, 5.0, 30.0]   # rod exit at 0.12 s, apogee ~14 s
    ctx = make_ctx(stability_margin=margin_series([0.2, 1.9, 2.0, 0.1], times))
    assert check_stability(ctx) == []


def test_stability_reports_time_of_minimum(make_ctx):
    ctx = make_ctx(stability_margin=margin_series([1.9, 0.6, 1.9], [1.0, 3.0, 5.0]))
    assert check_stability(ctx)[0].time == pytest.approx(3.0)


def test_stability_falls_back_to_flight_column(make_ctx, make_flight):
    flight = make_flight()
    flight.columns[COL_STABILITY] = np.full_like(flight.time, 0.7)
    assert codes(check_stability(make_ctx(flight=flight))) == ["STABILITY_LOW"]


def test_stability_steady_mode_uses_launch_value(make_ctx):
    ctx = make_ctx(flight=None, stability_margin=(np.array([0.0]), np.array([0.8])))
    findings = check_stability(ctx)
    assert codes(findings) == ["STABILITY_LOW"] and findings[0].time is None


# ------------------------------------------------------------------------------------------------- motor checks

def test_rail_exit_slow_from_launchrod_event(make_ctx, make_flight):
    assert codes(check_rail_exit(make_ctx(flight=make_flight(boost_accel=100.0)))) == ["RAIL_EXIT_SLOW"]
    assert check_rail_exit(make_ctx(flight=make_flight(boost_accel=200.0))) == []


def test_rail_exit_uses_rod_length_without_event(make_ctx, make_flight):
    flight = make_flight(boost_accel=20.0)   # 1 m rod reached at ~0.32 s, 6.3 m/s
    no_event = FlightSeries(columns=flight.columns, source="file",
                            events=tuple(e for e in flight.events if e.kind != "launchrod"))
    findings = check_rail_exit(make_ctx(flight=no_event))
    assert codes(findings) == ["RAIL_EXIT_SLOW"]
    assert findings[0].time == pytest.approx(np.sqrt(2.0 / 20.0), abs=0.06)


def test_rail_exit_skips_in_steady_mode(make_ctx):
    assert check_rail_exit(make_ctx(flight=None)) == []


def test_thrust_to_weight_from_curves_and_mass_model(make_ctx, make_rocket):
    rocket = make_rocket()
    designation = rocket.motors[rocket.default_config_id][0].designation
    weak = {designation: SimpleNamespace(total_impulse=40.0, burn_time=2.0)}     # 20 N average
    strong = {designation: SimpleNamespace(total_impulse=228.0, burn_time=2.07)}  # 110 N average
    mass_model = SimpleNamespace(mass_at=lambda t: 0.74)
    assert codes(check_thrust_to_weight(make_ctx(rocket, motor_curves=weak, mass_model=mass_model))) == [
        "THRUST_TO_WEIGHT_LOW"]
    assert check_thrust_to_weight(make_ctx(rocket, motor_curves=strong, mass_model=mass_model)) == []


def test_thrust_to_weight_falls_back_to_flight_columns(make_ctx, make_flight):
    assert check_thrust_to_weight(make_ctx(flight=make_flight())) == []          # 140 N / 7.3 N
    heavy = make_flight(launch_mass=4.0, burnout_mass=3.9)                       # 140 N / 39 N
    assert codes(check_thrust_to_weight(make_ctx(flight=heavy))) == ["THRUST_TO_WEIGHT_LOW"]


# ------------------------------------------------------------------------------------------------- Mach checks

@pytest.mark.parametrize("boost_accel, expected", [(110.0, []), (150.0, ["TRANSONIC"]), (300.0, ["SUPERSONIC"])])
def test_flight_mach_regimes(make_ctx, make_flight, boost_accel, expected):
    assert codes(check_flight_mach(make_ctx(flight=make_flight(boost_accel=boost_accel)))) == expected


def test_flight_mach_steady_uses_keyframe(make_ctx, make_flow_result, make_condition):
    fast = make_flow_result(condition=make_condition(time=0.0, velocity=300.0))
    assert codes(check_flight_mach(make_ctx(flight=None, keyframes=[fast]))) == ["TRANSONIC"]


def test_critical_mach_reports_location(make_ctx, make_flow_result):
    result = make_flow_result()
    surface = result.surfaces[0]
    local = surface.local_mach.copy()
    local[10] = 1.1
    critical = replace(result, surfaces=(replace(surface, local_mach=local),))
    findings = check_critical_mach(make_ctx(keyframes=[make_flow_result(), critical]))
    assert codes(findings) == ["CRITICAL_MACH"]
    assert findings[0].x == pytest.approx(surface.x[10])
    assert check_critical_mach(make_ctx(keyframes=[make_flow_result()])) == []


# ------------------------------------------------------------------------------------------------- flow checks

def _with_separation(result, index):
    surface = result.surfaces[0]
    separated = np.zeros_like(surface.separated)
    separated[index:] = True
    return replace(result, surfaces=(replace(surface, separated=separated),))


def test_flow_separation_upstream_of_wake(make_ctx, make_flow_result):
    result = make_flow_result()
    findings = check_flow_separation(make_ctx(keyframes=[_with_separation(result, 60)]))
    assert codes(findings) == ["FLOW_SEPARATION"]
    assert findings[0].x == pytest.approx(result.surfaces[0].x[60])


def test_flow_separation_ignores_base_corner_and_clean_flow(make_ctx, make_flow_result):
    result = make_flow_result()
    last = len(result.surfaces[0].x) - 1    # the station at the wake start
    assert check_flow_separation(make_ctx(keyframes=[_with_separation(result, last)])) == []
    assert check_flow_separation(make_ctx(keyframes=[result])) == []


def test_flow_separation_when_wake_starts_at_boattail(make_ctx, make_flow_result):
    result = make_flow_result()
    boattail = replace(result, wake=replace(result.wake, separated_from="boattail"))
    findings = check_flow_separation(make_ctx(keyframes=[boattail]))
    assert codes(findings) == ["FLOW_SEPARATION"]
    assert findings[0].x == pytest.approx(result.wake.x_start)


def test_bluff_base_at_max_q_keyframe(make_ctx, make_flow_result, make_condition):
    slow = make_flow_result(condition=make_condition(velocity=50.0))
    fast = make_flow_result(condition=make_condition(time=2.0, velocity=200.0))
    bluff = DragBreakdown(cd_friction_body=0.2, cd_pressure_body=0.02, cd_base=0.3, cd_fins=0.05,
                          reference_area=fast.drag.reference_area)
    findings = check_bluff_base(make_ctx(keyframes=[slow, replace(fast, drag=bluff)]))
    assert codes(findings) == ["BLUFF_BASE"] and findings[0].time == pytest.approx(2.0)
    assert check_bluff_base(make_ctx(keyframes=[replace(slow, drag=bluff), fast])) == []


def test_non_positive_cfd_drag_is_reported(make_ctx, make_flow_result):
    result = make_flow_result()
    negative = replace(result, drag=replace(result.drag, cd_pressure_body=-1.0))
    findings = check_drag_plausible(make_ctx(keyframes=[result, negative]))
    assert codes(findings) == ["CFD_DRAG_IMPLAUSIBLE"] and findings[0].severity is Severity.WARNING
    assert check_bluff_base(make_ctx(keyframes=[negative])) == []
    assert check_drag_plausible(make_ctx(keyframes=[result])) == []


# ------------------------------------------------------------------------------------------------- fin flutter

def test_shear_modulus_keywords():
    assert shear_modulus("Plywood (birch)") == pytest.approx(0.62e9)
    assert shear_modulus("Balsa") == pytest.approx(0.03e9)
    assert shear_modulus("Fiberglass") == pytest.approx(4.0e9)
    assert shear_modulus("Carbon fiber") == pytest.approx(5.0e9)
    assert shear_modulus("Unobtainium") is None


def test_flutter_velocity_matches_hand_calculation(make_rocket):
    fins = make_rocket().fin_sets[0]
    aspect, taper = fins.span**2 / fins.planform_area, fins.tip_chord_equivalent / fins.root_chord
    ratio = fins.thickness / fins.root_chord
    expected = 340.0 * np.sqrt(0.62e9 / (1.337 * aspect**3 * 1e5 * (taper + 1) / (2 * (aspect + 2) * ratio**3)))
    assert flutter_velocity(fins, 0.62e9, 1e5, 340.0) == pytest.approx(expected)


def test_fin_flutter_thin_balsa_is_warning(make_ctx, make_rocket):
    thin = make_rocket(fin_kwargs=dict(thickness=0.001, material=Material("Balsa", "bulk", 170.0)))
    findings = check_fin_flutter(make_ctx(thin))
    assert codes(findings) == ["FIN_FLUTTER"] and findings[0].severity is Severity.WARNING
    assert "estimate" in findings[0].detail


def test_fin_flutter_plywood_is_fine(make_ctx):
    assert check_fin_flutter(make_ctx()) == []


@pytest.mark.parametrize("flutter_over_vmax, expected", [(1.1, Severity.WARNING), (0.9, Severity.WARNING),
                                                          (1.3, None)])
def test_fin_flutter_severity_bands(make_ctx, monkeypatch, flutter_over_vmax, expected):
    ctx = make_ctx()
    fins = ctx.rocket.fin_sets[0]
    t_max, v_max = max_ascent_velocity(ctx)
    pressure, sound = ambient_air_at(ctx, t_max)
    reference = flutter_velocity(fins, 1e9, pressure, sound)
    shear = 1e9 * (flutter_over_vmax * v_max / reference) ** 2      # V_f scales with sqrt(G)
    monkeypatch.setattr(fin_flutter, "SHEAR_MODULUS_BY_KEYWORD", ((("plywood",), shear),))
    findings = check_fin_flutter(ctx)
    assert [f.severity for f in findings] == ([] if expected is None else [expected])


def test_fin_flutter_unknown_material_is_info(make_ctx, make_rocket):
    odd = make_rocket(fin_kwargs=dict(material=Material("Unobtainium", "bulk", 900.0)))
    findings = check_fin_flutter(make_ctx(odd))
    assert codes(findings) == ["FLUTTER_NOT_EVALUATED"] and findings[0].severity is Severity.INFO


def test_fin_flutter_skips_in_steady_mode(make_ctx, make_rocket):
    thin = make_rocket(fin_kwargs=dict(thickness=0.001, material=Material("Balsa", "bulk", 170.0)))
    assert check_fin_flutter(make_ctx(thin, flight=None)) == []


# ------------------------------------------------------------------------------------------------- geometry

def test_diameter_step(make_ctx, make_rocket):
    rocket = make_rocket()
    nose, tube = rocket.sections
    stepped = replace(rocket, sections=(replace(nose, r_aft=0.025), tube))
    findings = check_diameter_steps(make_ctx(stepped))
    assert codes(findings) == ["DIAMETER_STEP"] and findings[0].x == pytest.approx(tube.x_start)
    assert check_diameter_steps(make_ctx(rocket)) == []
    shrinking = replace(rocket, sections=(nose, replace(tube, r_fore=0.025, r_aft=0.025)))
    assert check_diameter_steps(make_ctx(shrinking)) == []    # aft-facing step is not flagged


def test_geometry_invalid(make_ctx, make_rocket):
    rocket = make_rocket()
    nose, tube = rocket.sections
    fins = rocket.fin_sets[0]
    broken = replace(rocket, sections=(nose, replace(tube, length=0.0)),
                     fin_sets=(replace(fins, points=((0.0, 0.0), (0.1, 0.0))),))
    findings = check_geometry_valid(make_ctx(broken))
    assert codes(findings) == ["GEOMETRY_INVALID", "GEOMETRY_INVALID"]
    assert all(f.severity is Severity.ERROR for f in findings)
    assert check_geometry_valid(make_ctx(rocket)) == []


def test_unsupported_components(make_ctx, make_rocket):
    rocket = replace(make_rocket(), unsupported=("Pod 1", "Tube fins"))
    findings = check_unsupported(make_ctx(rocket))
    assert codes(findings) == ["UNSUPPORTED_COMPONENT"] * 2
    assert all(f.severity is Severity.INFO for f in findings)


# ------------------------------------------------------------------------------------------------- summary

def _summary_of(flight, scale_velocity=1.0):
    return SimulationSummary(max_altitude=float(np.max(flight.column(COL_ALTITUDE))),
                             max_velocity=scale_velocity * float(np.max(flight.column(COL_VELOCITY))),
                             max_mach=None, time_to_apogee=flight.apogee_time, flight_time=None)


def test_summary_mismatch_fires_above_tolerance(make_ctx, make_flight):
    flight = make_flight()
    base = make_ctx(flight=flight)
    stale = replace(base, simulation=replace(base.simulation, summary=_summary_of(flight, 0.9)))
    findings = check_summary(stale)
    assert codes(findings) == ["SUMMARY_MISMATCH"] and "max velocity" in findings[0].detail
    fresh = replace(base, simulation=replace(base.simulation, summary=_summary_of(flight, 0.97)))
    assert check_summary(fresh) == []


def test_summary_skips_without_summary_or_flight(make_ctx):
    base = make_ctx()
    assert check_summary(replace(base, simulation=replace(base.simulation, summary=None))) == []
    assert check_summary(make_ctx(flight=None)) == []


def test_summary_mismatch_whitetail_sim2_not_sim1(whitetail_path, whitetail_openrocket_path):
    io = pytest.importorskip("orkcfd.io")
    original = io.load_ork(whitetail_path)
    resimulated = io.load_ork(whitetail_openrocket_path)
    results = []
    for index in (0, 1):
        ctx = DiagnosticContext(rocket=original.rocket, simulation=original.simulations[index],
                                flight=resimulated.simulations[index].flight,
                                flight_source="re-simulated by OpenRocket from this file")
        results.append(codes(check_summary(ctx)))
    assert results == [[], ["SUMMARY_MISMATCH"]]


# ------------------------------------------------------------------------------------------------- registry

def test_failing_check_becomes_info(make_ctx):
    def broken(ctx):
        raise RuntimeError("boom")
    findings = run_diagnostics(make_ctx(), checks=[broken, check_unsupported])
    assert codes(findings) == ["CHECK_FAILED"]
    assert findings[0].severity is Severity.INFO and "boom" in findings[0].detail


def test_registry_runs_on_flight_and_steady_contexts(make_ctx, make_flow_result, make_condition):
    assert len(CHECKS) >= 12
    flight_ctx = make_ctx(keyframes=[make_flow_result()], stability_margin=margin_series([1.9, 1.9]))
    steady_ctx = make_ctx(flight=None, keyframes=[make_flow_result(condition=make_condition(time=0.0))],
                          stability_margin=(np.array([0.0]), np.array([1.9])))
    assert "CHECK_FAILED" not in codes(run_diagnostics(flight_ctx))
    steady_codes = codes(run_diagnostics(steady_ctx))
    assert "CHECK_FAILED" not in steady_codes
    assert not {"RAIL_EXIT_SLOW", "FIN_FLUTTER", "SUMMARY_MISMATCH"} & set(steady_codes)


def test_minimal_context_runs_all_checks(make_rocket):
    findings = run_diagnostics(DiagnosticContext(rocket=make_rocket()))
    assert "CHECK_FAILED" not in codes(findings)


# ------------------------------------------------------------------------------------------------- info items

def test_info_items_flight_analysis(synthetic_analysis):
    values = {item.label: item.compute(synthetic_analysis) for item in INFO_ITEMS}
    assert all(isinstance(value, str) and value for value in values.values())
    assert values["Length"].startswith("1.0136")
    assert values["Apogee"] != NOT_APPLICABLE and values["Mean OpenRocket Cd (ascent)"] != NOT_APPLICABLE
    assert "HP-H135W" in values["Motor"]


def test_info_items_steady_analysis(steady_analysis):
    values = {item.label: item.compute(steady_analysis) for item in INFO_ITEMS}
    for label in ("Apogee", "Max velocity", "Max Mach", "Mean OpenRocket Cd (ascent)", "Stability at burnout"):
        assert values[label] == NOT_APPLICABLE
    assert values["Stability at ascent start"] == "1.90 cal (launch mass)"


def test_info_stability_reports_first_analysed_time(synthetic_analysis):
    item = next(item for item in INFO_ITEMS if item.label == "Stability at ascent start")
    first_time = synthetic_analysis.stability_margin[0][0]
    assert item.compute(synthetic_analysis) == f"1.90 cal at t = {first_time:.2f} s"


def test_info_items_are_extensible(synthetic_analysis):
    item = InfoItem("Fin count", lambda analysis: str(analysis.document.rocket.fin_sets[0].count))
    assert item.compute(synthetic_analysis) == "4"
    assert len({item.label for item in INFO_ITEMS}) == len(INFO_ITEMS)
