"""M4b tests: ascent sampling, keyframe selection, Mach bins, solution cache and analyze() orchestration.

Orchestration tests replace the solver, flight/motor sources, mass, stability and diagnostics with small fakes
(monkeypatched into orkcfd.pipeline.analysis) so they check only the pipeline logic; the whitetail tests run the
real stack on the committed OpenRocket reference file.
"""

from __future__ import annotations

import importlib.util
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from orkcfd.model import (
    COL_AIR_DENSITY, COL_AIR_PRESSURE, COL_AIR_TEMPERATURE, COL_MACH, COL_SPEED_OF_SOUND, AnalysisCancelled,
    AnalysisSettings, DragBreakdown, Finding, FlightEvent, FlightSeries, Severity, SolverSettings,
)
from orkcfd.atmosphere import isa
from orkcfd.pipeline import analysis as analysis_module
from orkcfd.pipeline.sampling import (
    ascent_window, cd_sample_times, flow_condition_at, keyframe_schedule, keyframe_times, mach_at, mach_bin,
    steady_condition,
)
from orkcfd.pipeline.solution_cache import SolutionCache

SETTINGS = SolverSettings()
ROOT = Path(__file__).resolve().parents[1]
WHITETAIL_OPENROCKET_ORK = ROOT / "tests" / "data" / "whitetail_openrocket.ork"


# --- helpers ----------------------------------------------------------------------------------------------------

def _truncated(flight: FlightSeries, t_end: float, drop_events=("apogee", "simulationend")) -> FlightSeries:
    keep = flight.time <= t_end
    columns = {name: values[keep] for name, values in flight.columns.items()}
    events = tuple(e for e in flight.events if e.kind not in drop_events)
    return FlightSeries(columns=columns, events=events, source=flight.source)


def _with_events(flight: FlightSeries, events) -> FlightSeries:
    return FlightSeries(columns=dict(flight.columns), events=tuple(events), source=flight.source)


class FakeSolver:
    """Deterministic stand-in for a FlowSolver: Cd depends on Mach, counts solves and evaluations."""

    def __init__(self, mode, make_inviscid, make_flow_result):
        self.mode = mode
        self._make_inviscid = make_inviscid
        self._make_flow_result = make_flow_result
        self.inviscid_machs = []
        self.evaluations = 0

    def solve_inviscid(self, rocket, mach, settings, cancel=None):
        self.inviscid_machs.append(mach)
        return self._make_inviscid(rocket, self.mode, mach, settings)

    def evaluate(self, rocket, inviscid, condition, settings, with_fields, cancel=None):
        self.evaluations += 1
        result = self._make_flow_result(rocket, self.mode, condition, with_fields)
        drag = DragBreakdown(0.3 + 0.1 * condition.mach, 0.05, 0.12, 0.1 + 0.01 * inviscid.mach_used,
                             rocket.reference_area)
        return replace(result, drag=drag, inviscid_mach=inviscid.mach_used)

    def solve(self, rocket, condition, settings, cancel=None):
        return self.evaluate(rocket, self.solve_inviscid(rocket, condition.mach, settings), condition, settings, True)


class FakeMassModel:
    burnout_time = 2.07

    def __init__(self, rocket, config_id, curves):
        if not curves:
            raise analysis_module.MotorNotFoundError("no curve")

    def mass_at(self, t):
        return 0.65965 + 0.082 * np.clip(1.0 - np.asarray(t, dtype=float) / 2.07, 0.0, 1.0)

    def cg_at(self, t):
        return np.full_like(np.asarray(t, dtype=float), 0.65)

    def motor_mass_at(self, t):
        return self.mass_at(t) - 0.52965


@pytest.fixture
def fakes(monkeypatch, make_inviscid, make_flow_result):
    """Patch all upstream collaborators of analyze(); returns a namespace to tweak them per test."""
    state = SimpleNamespace(flight="document", note="file data", source_findings=[],
                            curves={"HP-H135W": SimpleNamespace(burn_time=2.072)}, solvers={}, contexts=[])

    def resolve_flight(document, sim_index, preference, cancel, progress, steady_velocity=100.0):
        flight = document.simulations[0].flight if state.flight == "document" else state.flight
        return SimpleNamespace(flight=flight, note=state.note, findings=list(state.source_findings))

    def get_solver(mode):
        return state.solvers.setdefault(mode, FakeSolver(mode, make_inviscid, make_flow_result))

    def run_diagnostics(context):
        state.contexts.append(context)
        return []

    monkeypatch.setattr(analysis_module, "resolve_flight", resolve_flight)
    monkeypatch.setattr(analysis_module, "curves_for", lambda doc, config, cancel, progress: (dict(state.curves), []))
    monkeypatch.setattr(analysis_module, "get_solver", get_solver)
    monkeypatch.setattr(analysis_module, "MassModel", FakeMassModel)
    monkeypatch.setattr(analysis_module, "stability_margin", lambda rocket, model, t, mach: 1.9 + 0.1 * mach)
    monkeypatch.setattr(analysis_module, "run_diagnostics", run_diagnostics)
    return state


FAST = AnalysisSettings(cd_points=40, keyframes_2d=6)


# --- sampling ---------------------------------------------------------------------------------------------------

def test_ascent_window_starts_at_5_mps_and_ends_before_apogee(synthetic_flight):
    start, end = ascent_window(synthetic_flight)
    first_fast = synthetic_flight.time[np.argmax(synthetic_flight.column("Total velocity") >= 5.0)]
    assert start == pytest.approx(first_fast)
    assert end == pytest.approx(synthetic_flight.apogee_time - 0.01)


def test_keyframes_inside_window_include_burnout_max_mach_and_crossings(synthetic_flight):
    window = ascent_window(synthetic_flight)
    times = keyframe_times(synthetic_flight, window, 16, 0.1)
    assert np.all(np.diff(times) > 0)
    assert window[0] <= times[0] and times[-1] <= window[1]
    assert np.min(np.abs(times - 2.07)) < 1e-9, "burnout must be a keyframe"
    max_mach = float(np.max(mach_at(synthetic_flight, times)))
    assert max_mach == pytest.approx(np.nanmax(synthetic_flight.column(COL_MACH)), rel=1e-2)
    for level in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6):
        crossing = times[np.argmin(np.abs(mach_at(synthetic_flight, times) - level))]
        assert float(mach_at(synthetic_flight, crossing)) == pytest.approx(level, abs=1e-6), level
    spacing = min(0.05, (window[1] - window[0]) / 32)
    assert np.min(np.diff(times)) >= spacing - 1e-12
    assert len(times) >= 16


def test_short_ascent_has_no_window(make_flight):
    slow = make_flight(burnout_time=0.5, boost_accel=4.0, coast_decel=9.8)   # peaks at 2 m/s
    assert ascent_window(slow) is None
    brief = make_flight(burnout_time=0.1, boost_accel=60.0, coast_decel=60.0)   # 0.2 s ascent, mostly < 5 m/s
    assert ascent_window(brief) is None


def test_databranch_ending_before_apogee_ends_window_at_last_point(synthetic_flight):
    flight = _truncated(synthetic_flight, 5.0)
    start, end = ascent_window(flight)
    assert end <= flight.time[-1] and end >= flight.time[-1] - 0.0101
    times = keyframe_times(flight, (start, end), 8, 0.1)
    assert times[-1] <= end


def test_burnout_after_apogee_is_ignored_for_keyframes(synthetic_flight):
    late_burnout = synthetic_flight.apogee_time + 3.0
    events = [e for e in synthetic_flight.events if e.kind != "burnout"] + [FlightEvent(late_burnout, "burnout")]
    flight = _with_events(synthetic_flight, events)
    window = ascent_window(flight)
    times = keyframe_times(flight, window, 8, 0.1)
    assert np.all(times <= window[1])
    assert flow_condition_at(flight, 1.0, late_burnout).thrusting


def test_flow_condition_uses_columns_and_isa_fallback(make_flight):
    full = make_flight()
    condition = flow_condition_at(full, 1.0, full.burnout_time)
    assert condition.velocity == pytest.approx(110.0)
    assert condition.density == pytest.approx(full.at(COL_AIR_DENSITY, 1.0))
    assert condition.thrusting and not flow_condition_at(full, 3.0, full.burnout_time).thrusting
    bare = make_flight(drop_columns=(COL_AIR_DENSITY, COL_AIR_TEMPERATURE, COL_AIR_PRESSURE, COL_SPEED_OF_SOUND,
                                     COL_MACH))
    fallback = flow_condition_at(bare, 1.0, None)
    air = isa(bare.at("Altitude", 1.0))
    assert fallback.density == pytest.approx(air.density)
    assert fallback.mach == pytest.approx(110.0 / air.speed_of_sound)
    assert fallback.dynamic_viscosity == pytest.approx(air.dynamic_viscosity)
    assert not fallback.thrusting


def test_mach_bin_rounds_and_clamps():
    assert mach_bin(0.34, 0.1, SETTINGS) == pytest.approx(0.3)
    assert mach_bin(0.36, 0.1, SETTINGS) == pytest.approx(0.4)
    assert mach_bin(1.3, 0.2, SETTINGS) == pytest.approx(0.8)
    np.testing.assert_allclose(mach_bin(np.array([0.01, 0.51]), 0.2, SETTINGS), [0.0, 0.6])


def test_cd_sample_times_and_steady_condition():
    times = cd_sample_times((0.1, 10.1), 101)
    assert len(times) == 101 and times[0] == 0.1 and times[-1] == 10.1
    condition = steady_condition(100.0, 0.0)
    assert condition.time == 0.0 and condition.mach == pytest.approx(100.0 / 340.29, rel=1e-3)


# --- cache ------------------------------------------------------------------------------------------------------

def test_solution_cache_lru_and_counts(synthetic_rocket, make_inviscid, make_flow_result):
    solver = FakeSolver("2d", make_inviscid, make_flow_result)
    cache = SolutionCache(max_entries=2)
    first = cache.get_or_solve(solver, synthetic_rocket, 0.1, SETTINGS)
    assert cache.get_or_solve(solver, synthetic_rocket, 0.1, SETTINGS) is first
    cache.get_or_solve(solver, synthetic_rocket, 0.2, SETTINGS)
    cache.get_or_solve(solver, synthetic_rocket, 0.1, SETTINGS)       # 0.1 becomes most recent
    cache.get_or_solve(solver, synthetic_rocket, 0.3, SETTINGS)       # evicts 0.2
    assert len(cache) == 2 and cache.solves == 3 and cache.hits == 2
    cache.get_or_solve(solver, synthetic_rocket, 0.2, SETTINGS)
    assert cache.solves == 4
    other = replace(SETTINGS, axisym_panels=120)
    cache.get_or_solve(solver, synthetic_rocket, 0.2, other)
    assert cache.solves == 5, "settings are part of the key"


def test_keyframe_field_cache_reuses_and_is_bounded(synthetic_rocket, make_inviscid, make_flow_result):
    solver = FakeSolver("2d", make_inviscid, make_flow_result)
    cache = SolutionCache(max_keyframes=2)
    conditions = [steady_condition(v, 0.0) for v in (50.0, 60.0, 70.0)]
    first = cache.get_or_evaluate_fields(solver, synthetic_rocket, 0.1, conditions[0], SETTINGS)
    assert cache.get_or_evaluate_fields(solver, synthetic_rocket, 0.1, conditions[0], SETTINGS) is first
    assert cache.field_evaluations == 1 and cache.solves == 1
    for condition in conditions[1:]:                                    # evicts conditions[0]
        cache.get_or_evaluate_fields(solver, synthetic_rocket, 0.1, condition, SETTINGS)
    assert cache.field_evaluations == 3 and cache.solves == 1
    cache.get_or_evaluate_fields(solver, synthetic_rocket, 0.1, conditions[0], SETTINGS)
    assert cache.field_evaluations == 4, "least recently used keyframe was evicted"
    cache.clear()
    assert len(cache) == 0


# --- analyze orchestration --------------------------------------------------------------------------------------

def test_flight_analysis_shapes_and_values(fakes, make_document):
    progress = []
    result = analysis_module.analyze(make_document(), 0, FAST, progress=lambda f, m: progress.append(f))
    window = result.ascent_window
    times = [kf.condition.time for kf in result.keyframes]
    assert not result.steady and times == sorted(times)
    assert all(window[0] <= t <= window[1] for t in times)
    assert all(kf.fields for kf in result.keyframes)
    cd = result.cd
    assert len(cd.time) == 40 and cd.cd_openrocket is not None
    np.testing.assert_allclose(cd.cd_openrocket, 0.6)
    q = np.array([flow_condition_at(result.flight, t, 2.07).dynamic_pressure for t in cd.time])
    np.testing.assert_allclose(cd.drag_force_cfd, cd.cd_cfd * q * result.document.rocket.reference_area)
    solver = fakes.solvers["2d"]
    bins = {mach_bin(kf.condition.mach, 0.1, SETTINGS) for kf in result.keyframes}
    bins |= {mach_bin(m, 0.1, SETTINGS) for m in cd.mach}
    assert sorted(solver.inviscid_machs) == sorted(bins)
    assert result.mass.source == "model" and len(result.mass.time) == len(result.flight.time)
    assert len(result.stability_margin[0]) == 40
    assert progress == sorted(progress) and progress[-1] == 1.0
    assert fakes.contexts[0].flight is result.flight


def test_warm_cache_rerun_uses_no_new_solves(fakes, make_document):
    cache = SolutionCache()
    first = analysis_module.analyze(make_document(), 0, FAST, cache=cache)
    solves = cache.solves
    field_evaluations = cache.field_evaluations
    second = analysis_module.analyze(make_document(), 0, FAST, cache=cache)
    assert cache.solves == solves and cache.hits >= solves
    assert cache.field_evaluations == field_evaluations == len(first.keyframes)
    np.testing.assert_array_equal(first.cd.cd_cfd, second.cd.cd_cfd)
    third = analysis_module.analyze(make_document(), 0, replace(FAST, mode="3d"), cache=cache)
    assert cache.solves > solves and third.mode == "3d"
    assert [kf.condition.time for kf in third.keyframes] == [kf.condition.time for kf in first.keyframes], \
        "keyframe times are mode-independent"


def test_keyframe_schedule_is_mode_independent():
    settings = AnalysisSettings(keyframes_2d=16, keyframes_3d=8, mach_bin_2d=0.1, mach_bin_3d=0.2)
    assert keyframe_schedule(settings) == keyframe_schedule(replace(settings, mode="3d")) == (16, 0.1)


def test_out_of_range_simulation_index_is_a_clear_error(whitetail_2d):
    document, _, _ = whitetail_2d
    with pytest.raises(ValueError, match="out of range"):
        analysis_module.analyze(document, len(document.simulations), AnalysisSettings(mode="2d"))


def test_compare_cd_summary_excludes_low_airspeed_samples(capsys):
    spec = importlib.util.spec_from_file_location("compare_cd", ROOT / "scripts" / "compare_cd.py")
    compare_cd = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(compare_cd)
    columns = {"t_s": np.array([0.0, 1.0, 2.0, 3.0]), "Mach": np.array([0.3, 0.4, 0.3, 0.005]),
               "Cd_CFD": np.array([0.6, 0.6, 0.6, 0.9]), "Cd_OR": np.array([0.5, 0.5, 0.5, 118.98])}
    compare_cd.print_summary(columns)
    out = capsys.readouterr().out
    assert "3 of 4 samples" in out and "excluded" in out
    mean_row = next(line for line in out.splitlines() if line.startswith("mean"))
    assert [float(v) for v in mean_row.split()[1:]] == pytest.approx([1 / 3, 0.6, 0.5], abs=1e-5)


def test_cancel_raises(fakes, make_document):
    calls = {"n": 0}

    def cancel():
        calls["n"] += 1
        return calls["n"] > 3

    with pytest.raises(AnalysisCancelled):
        analysis_module.analyze(make_document(), 0, FAST, cancel=cancel)


def test_steady_mode_without_flight(fakes, make_document):
    fakes.flight, fakes.note = None, "no flight data"
    result = analysis_module.analyze(make_document(flight=None), 0, FAST)
    assert result.steady and result.ascent_window is None and len(result.keyframes) == 1
    assert len(result.cd.time) == 1 and result.cd.time[0] == 0.0 and result.cd.cd_openrocket is None
    assert result.keyframes[0].condition.velocity == pytest.approx(FAST.steady_velocity)
    assert "steady" in result.flight_source_note
    assert result.mass.source == "model" and result.mass.time[0] == 0.0
    assert len(result.stability_margin[1]) == 1
    assert fakes.contexts[0].flight is None


def test_short_ascent_falls_back_to_steady(fakes, make_document, make_flight):
    document = make_document(flight=make_flight(burnout_time=0.5, boost_accel=4.0, coast_decel=9.8))
    result = analysis_module.analyze(document, 0, FAST)
    assert result.steady
    assert any(f.code == "ASCENT_TOO_SHORT" and f.severity == Severity.WARNING for f in result.findings)


def test_reference_area_mismatch_rescales_openrocket_cd(fakes, make_document, make_flight):
    document = make_document(flight=make_flight(reference_area=0.0025880591 * 1.5))
    result = analysis_module.analyze(document, 0, FAST)
    assert any(f.code == "REFERENCE_AREA_MISMATCH" for f in result.findings)
    np.testing.assert_allclose(result.cd.cd_openrocket, 0.6 * 1.5)


def test_reference_area_rounded_by_openrocket_is_not_a_mismatch(fakes, make_document, make_flight):
    """OpenRocket saves 3 decimals: 0.0025881 m² is written as 0.003 and must not trigger a rescale."""
    document = make_document(flight=make_flight(reference_area=0.003))
    result = analysis_module.analyze(document, 0, FAST)
    assert not any(f.code == "REFERENCE_AREA_MISMATCH" for f in result.findings)
    np.testing.assert_allclose(result.cd.cd_openrocket, 0.6)
    flight = make_flight()
    flight.columns["Reference length"] = np.full(len(flight.time), 0.057)
    assert analysis_module.openrocket_area_scale(flight, 0.0025880591) == 1.0
    flight.columns["Reference length"] = np.full(len(flight.time), 0.070)
    assert analysis_module.openrocket_area_scale(flight, 0.0025880591) == pytest.approx((0.070 / 0.057404) ** 2,
                                                                                        rel=1e-4)


def test_mass_falls_back_to_flight_column_without_curves(fakes, make_document):
    fakes.curves = {}
    result = analysis_module.analyze(make_document(), 0, FAST)
    assert result.mass.source == "flight"
    assert any(f.code == "MASS_FROM_FLIGHT" for f in result.findings)
    assert result.stability_margin[0].size == 0


def test_findings_from_sources_are_kept(fakes, make_document):
    fakes.source_findings = [Finding("NO_FLIGHT_DATA", Severity.INFO, "No data", "steady")]
    fakes.flight = None
    result = analysis_module.analyze(make_document(flight=None), 0, FAST)
    assert [f.code for f in result.findings][:1] == ["NO_FLIGHT_DATA"]


# --- real stack on the committed OpenRocket reference -----------------------------------------------------------

@pytest.fixture(scope="module")
def whitetail_2d():
    if not WHITETAIL_OPENROCKET_ORK.exists():
        pytest.skip("tests/data/whitetail_openrocket.ork not generated yet (M1b)")
    from orkcfd.io import load_ork
    cache = SolutionCache()
    document = load_ork(WHITETAIL_OPENROCKET_ORK)
    result = analysis_module.analyze(document, 0, AnalysisSettings(mode="2d"), cache=cache)
    return document, result, cache


def test_whitetail_2d_analysis(whitetail_2d):
    _, result, cache = whitetail_2d
    assert not result.steady and result.flight_source_note == "file data"
    assert cache.solves == 8, "whitetail Sim 1 spans 8 Mach bins of 0.1"
    assert result.cd.cd_openrocket is not None and np.all(np.isfinite(result.cd.cd_openrocket))
    assert np.all((result.cd.cd_cfd > 0.1) & (result.cd.cd_cfd < 2.0))
    assert np.min(np.abs([kf.condition.time - 2.072 for kf in result.keyframes])) < 0.02
    assert result.mass is not None and result.mass.source == "model"
    assert result.stability_margin[0].size == result.cd.time.size
    assert not any(f.code in ("ASCENT_TOO_SHORT", "REFERENCE_AREA_MISMATCH") for f in result.findings)
    errors = [f.code for f in result.findings if f.severity == Severity.ERROR]
    assert errors == [], f"whitetail must analyse without ERROR findings, got {errors}"


def test_whitetail_2d_warm_rerun_is_identical_without_solves(whitetail_2d):
    document, result, cache = whitetail_2d
    solves = cache.solves
    again = analysis_module.analyze(document, 0, AnalysisSettings(mode="2d"), cache=cache)
    assert cache.solves == solves
    np.testing.assert_array_equal(again.cd.cd_cfd, result.cd.cd_cfd)


@pytest.mark.slow
def test_whitetail_3d_analysis(whitetail_2d):
    document, _, _ = whitetail_2d
    cache = SolutionCache()
    result = analysis_module.analyze(document, 0, AnalysisSettings(mode="3d"), cache=cache)
    assert cache.solves == 4 and result.mode == "3d"
    assert all(kf.surface_mesh is not None for kf in result.keyframes)
    assert result.cd.cd_openrocket is not None


@pytest.mark.slow
def test_whitetail_2d_fresh_cache_is_deterministic(whitetail_2d):
    document, result, _ = whitetail_2d
    again = analysis_module.analyze(document, 0, AnalysisSettings(mode="2d"), cache=SolutionCache())
    np.testing.assert_array_equal(again.cd.cd_cfd, result.cd.cd_cfd)
