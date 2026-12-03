"""Analysis orchestration: flight/motor sources -> CFD keyframes and Cd series -> mass, stability, diagnostics."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from orkcfd.cfd import get_solver
from orkcfd.diagnostics import DiagnosticContext, run_diagnostics
from orkcfd.model.analysis import (
    AnalysisCancelled, AnalysisSettings, CdSeries, Finding, FlightAnalysis, MassSeries, Severity,
)
from orkcfd.model.flight import (
    COL_CD, COL_CG, COL_DRAG_FORCE, COL_MASS, COL_MOTOR_MASS, COL_REF_AREA, FlightSeries, OrkDocument, SimulationInfo,
)
from orkcfd.model.flow import CancelCheck, FlowCondition, FlowResult, FlowSolver, InviscidSolution
from orkcfd.model.geometry import Rocket
from orkcfd.physics.mass import MassModel
from orkcfd.physics.motors import MotorNotFoundError, ThrustCurve
from orkcfd.physics.stability import stability_margin
from orkcfd.pipeline.flight_source import resolve_flight
from orkcfd.pipeline.motor_source import curves_for
from orkcfd.pipeline.sampling import (
    ascent_window, burn_end_time, cd_sample_times, flow_condition_at, keyframe_times, mach_bin, mode_bin_width,
    keyframe_schedule, steady_condition,
)
from orkcfd.pipeline.solution_cache import SolutionCache

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[float, str], None]

REFERENCE_AREA_TOLERANCE = 0.01   # relative; larger file/our reference differences are flagged and rescaled
OPENROCKET_ROUNDING = 0.0005      # OpenRocket saves datapoints with 3 decimals (half a step of rounding error)
COL_REF_LENGTH = "Reference length"
CD_BATCH_SIZE = 10                # Cd evaluations between cancel polls / progress updates
STEADY_MASS_SAMPLES = 50


class _ProgressReporter:
    """Monotone 0->1 progress with sub-ranges handed to sub-steps."""

    def __init__(self, callback: ProgressCallback | None) -> None:
        self._callback = callback
        self._last = 0.0

    def report(self, fraction: float, message: str) -> None:
        self._last = max(self._last, min(1.0, float(fraction)))
        if self._callback is not None:
            self._callback(self._last, message)

    def span(self, low: float, high: float) -> ProgressCallback:
        return lambda fraction, message: self.report(low + (high - low) * fraction, message)


@dataclass
class _CfdRun:
    """CFD part of an analysis (flight or steady)."""

    keyframes: list[FlowResult]
    cd: CdSeries
    conditions_mach: np.ndarray     # Mach at the stability sample times (= Cd times)


def _raise_if_cancelled(cancel: CancelCheck | None) -> None:
    if cancel is not None and cancel():
        raise AnalysisCancelled("analysis cancelled")


def analyze(document: OrkDocument, sim_index: int | None, settings: AnalysisSettings = AnalysisSettings(),
            progress: ProgressCallback | None = None, cancel: CancelCheck | None = None,
            cache: SolutionCache | None = None) -> FlightAnalysis:
    """Run the full analysis of one simulation (or steady CFD when no usable flight data exists)."""
    reporter = _ProgressReporter(progress)
    cache = cache if cache is not None else SolutionCache()
    reporter.report(0.0, "Resolving flight data…")
    resolution = resolve_flight(document, sim_index, settings.flight_source, cancel, reporter.span(0.0, 0.05),
                                steady_velocity=settings.steady_velocity)
    findings = list(resolution.findings)
    simulation = _simulation(document, sim_index)
    config_id = simulation.config_id if simulation is not None else document.rocket.default_config_id
    curves, curve_findings = _motor_curves(document, config_id, cancel, reporter.span(0.05, 0.1))
    findings += curve_findings
    mass_model = _mass_model(document.rocket, config_id, curves)
    flight, window, note = _usable_flight(resolution.flight, resolution.note, settings, findings)
    _raise_if_cancelled(cancel)
    solver = get_solver(settings.mode)
    if flight is None:
        run = _steady_cfd(solver, document.rocket, settings, cache, reporter, cancel)
    else:
        run = _flight_cfd(solver, document.rocket, flight, window, settings, cache, reporter, cancel)
        findings += _reference_area_findings(flight, document.rocket)
    mass = _mass_series(mass_model, flight, findings)
    stability = _stability_series(document.rocket, mass_model, run)
    reporter.report(0.96, "Running diagnostics…")
    context = DiagnosticContext(rocket=document.rocket, simulation=simulation, flight=flight, flight_source=note,
                                mass_model=mass_model, keyframes=run.keyframes, cd=run.cd,
                                stability_margin=stability if len(stability[0]) else None, motor_curves=curves)
    findings += run_diagnostics(context)
    reporter.report(1.0, "Analysis complete")
    return FlightAnalysis(document=document, simulation_index=sim_index, mode=settings.mode, flight=flight,
                          flight_source_note=note, keyframes=run.keyframes, cd=run.cd, mass=mass,
                          stability_margin=stability, findings=findings, ascent_window=window)


# --- sources ----------------------------------------------------------------------------------------------------

def _simulation(document: OrkDocument, sim_index: int | None) -> SimulationInfo | None:
    if sim_index is None or not 0 <= sim_index < len(document.simulations):
        return None
    return document.simulations[sim_index]


def _motor_curves(document: OrkDocument, config_id: str | None, cancel: CancelCheck | None,
                  progress: ProgressCallback) -> tuple[dict[str, ThrustCurve], list[Finding]]:
    """Thrust curves of the configuration's motors (empty when the configuration has no motors)."""
    if not config_id or not document.rocket.motors.get(config_id):
        return {}, []
    return curves_for(document, config_id, cancel, progress)


def _mass_model(rocket: Rocket, config_id: str | None, curves: dict[str, ThrustCurve]) -> MassModel | None:
    """MassModel for the configuration, or None without a configuration or with missing curves."""
    if not config_id or not rocket.motors.get(config_id):
        return None
    try:
        return MassModel(rocket, config_id, curves)
    except MotorNotFoundError as error:
        logger.info("mass model unavailable: %s", error)
        return None


def _usable_flight(flight: FlightSeries | None, note: str, settings: AnalysisSettings,
                   findings: list[Finding]) -> tuple[FlightSeries | None, tuple[float, float] | None, str]:
    """(flight, window, note); a flight whose ascent is too short is dropped in favour of steady mode."""
    window = ascent_window(flight) if flight is not None else None
    if flight is not None and window is None:
        findings.append(Finding(
            "ASCENT_TOO_SHORT", Severity.WARNING, "Ascent too short for flight CFD",
            f"The flight never reaches 5 m/s or its ascent lasts less than 0.2 s; showing steady CFD at "
            f"{settings.steady_velocity:g} m/s instead."))
        flight = None
    if flight is None:
        return None, None, _steady_note(note, settings)
    return flight, window, note


def _steady_note(note: str, settings: AnalysisSettings) -> str:
    """Flight-source note for steady mode (the source note is kept when it already describes steady CFD)."""
    if "steady" in note.lower():
        return note
    steady_text = f"steady CFD at {settings.steady_velocity:g} m/s"
    return f"{note}; {steady_text}" if note else steady_text


# --- CFD --------------------------------------------------------------------------------------------------------

def _solve_bins(solver: FlowSolver, rocket: Rocket, bins: Sequence[float], settings: AnalysisSettings,
                cache: SolutionCache, progress: ProgressCallback,
                cancel: CancelCheck | None) -> dict[float, InviscidSolution]:
    """Inviscid solution per Mach bin, through the cache."""
    solutions = {}
    for index, centre in enumerate(bins):
        _raise_if_cancelled(cancel)
        progress(index / len(bins), f"Inviscid {solver.mode.upper()} solve at Mach {centre:.2f} "
                                    f"({index + 1}/{len(bins)})…")
        solutions[centre] = cache.get_or_solve(solver, rocket, centre, settings.solver, cancel)
    progress(1.0, "Inviscid solves done")
    return solutions


def _evaluate_all(solver: FlowSolver, rocket: Rocket, conditions: Sequence[FlowCondition],
                  solutions: dict[float, InviscidSolution], settings: AnalysisSettings, cache: SolutionCache | None,
                  progress: ProgressCallback, cancel: CancelCheck | None) -> list[FlowResult]:
    """Evaluate every condition with the inviscid solution of its Mach bin.

    With a `cache`, conditions are keyframes: evaluated with fields and memoised in the cache. Without one they
    are field-free Cd points, checked for cancellation every CD_BATCH_SIZE evaluations.
    """
    bin_width = mode_bin_width(settings)
    with_fields = cache is not None
    batch = 1 if with_fields else CD_BATCH_SIZE
    label = "Keyframe" if with_fields else "Cd point"
    results = []
    for index, condition in enumerate(conditions):
        if index % batch == 0:
            _raise_if_cancelled(cancel)
            progress(index / len(conditions), f"{label} {index + 1}/{len(conditions)} (t = {condition.time:.2f} s)")
        centre = mach_bin(condition.mach, bin_width, settings.solver)
        if cache is not None:
            results.append(cache.get_or_evaluate_fields(solver, rocket, centre, condition, settings.solver, cancel))
        else:
            results.append(solver.evaluate(rocket, solutions[centre], condition, settings.solver, False, cancel))
    progress(1.0, f"{label}s done")
    return results


def _flight_cfd(solver: FlowSolver, rocket: Rocket, flight: FlightSeries, window: tuple[float, float],
                settings: AnalysisSettings, cache: SolutionCache, reporter: _ProgressReporter,
                cancel: CancelCheck | None) -> _CfdRun:
    """Keyframes with fields plus a field-free CFD Cd at every Cd sample time."""
    bin_width = mode_bin_width(settings)
    burn_end = burn_end_time(flight)
    key_times = keyframe_times(flight, window, *keyframe_schedule(settings))    # same times in 2D and 3D
    key_conditions = [flow_condition_at(flight, t, burn_end) for t in key_times]
    cd_conditions = [flow_condition_at(flight, t, burn_end) for t in cd_sample_times(window, settings.cd_points)]
    bins = sorted({mach_bin(c.mach, bin_width, settings.solver) for c in key_conditions + cd_conditions})
    solutions = _solve_bins(solver, rocket, bins, settings, cache, reporter.span(0.1, 0.6), cancel)
    keyframes = _evaluate_all(solver, rocket, key_conditions, solutions, settings, cache,
                              reporter.span(0.6, 0.85), cancel)
    cd_results = _evaluate_all(solver, rocket, cd_conditions, solutions, settings, None,
                               reporter.span(0.85, 0.95), cancel)
    cd = _cd_series(cd_results, flight, rocket)
    return _CfdRun(keyframes=keyframes, cd=cd, conditions_mach=cd.mach)


def _steady_cfd(solver: FlowSolver, rocket: Rocket, settings: AnalysisSettings, cache: SolutionCache,
                reporter: _ProgressReporter, cancel: CancelCheck | None) -> _CfdRun:
    """One CFD solve (with fields) at the steady condition; Cd series of length 1 at t = 0."""
    condition = steady_condition(settings.steady_velocity, settings.steady_altitude)
    solve_mach = min(condition.mach, settings.solver.max_mach_for_compressibility)
    reporter.report(0.1, f"Steady {solver.mode.upper()} solve at Mach {condition.mach:.2f}…")
    cache.get_or_solve(solver, rocket, solve_mach, settings.solver, cancel)
    _raise_if_cancelled(cancel)
    reporter.report(0.6, "Evaluating steady flow field…")
    result = cache.get_or_evaluate_fields(solver, rocket, solve_mach, condition, settings.solver, cancel)
    cd = _cd_series([result], None, rocket)
    return _CfdRun(keyframes=[result], cd=cd, conditions_mach=cd.mach)


# --- Cd series --------------------------------------------------------------------------------------------------

def openrocket_area_scale(flight: FlightSeries, reference_area: float) -> float:
    """Factor converting the file's Cd values to our reference area (1.0 when they agree or are unknown).

    OpenRocket writes datapoints rounded to 3 decimals, so values agree when they differ by at most the
    rounding step plus 1 %. The (more precise) "Reference length" column is preferred over "Reference area".
    """
    reference_length = 2.0 * np.sqrt(reference_area / np.pi)
    file_length = _median_positive(flight, COL_REF_LENGTH)
    if file_length is not None:
        if _agrees(file_length, reference_length):
            return 1.0
        return (file_length / reference_length) ** 2
    file_area = _median_positive(flight, COL_REF_AREA)
    if file_area is None or _agrees(file_area, reference_area):
        return 1.0
    return file_area / reference_area


def _median_positive(flight: FlightSeries, col: str) -> float | None:
    if not flight.has(col):
        return None
    values = flight.column(col)
    values = values[np.isfinite(values) & (values > 0)]
    return float(np.median(values)) if len(values) else None


def _agrees(file_value: float, ours: float) -> bool:
    return abs(file_value - ours) <= OPENROCKET_ROUNDING + REFERENCE_AREA_TOLERANCE * ours


def _reference_area_findings(flight: FlightSeries, rocket: Rocket) -> list[Finding]:
    scale = openrocket_area_scale(flight, rocket.reference_area)
    if scale == 1.0 or not flight.has(COL_CD):
        return []
    file_area = scale * rocket.reference_area
    return [Finding("REFERENCE_AREA_MISMATCH", Severity.WARNING, "Reference area differs from OpenRocket's",
                    f"The file's reference area (≈{file_area:.6g} m²) differs from OrkCFD's "
                    f"{rocket.reference_area:.6g} m² beyond rounding and 1 %; OpenRocket's Cd was rescaled to "
                    f"OrkCFD's reference area for comparison.")]


def _cd_series(results: Sequence[FlowResult], flight: FlightSeries | None, rocket: Rocket) -> CdSeries:
    """CdSeries from CFD results, with OpenRocket's Cd interpolated at the same times when available."""
    times = np.array([r.condition.time for r in results])
    dynamic_pressure = np.array([r.condition.dynamic_pressure for r in results])
    component = lambda name: np.array([getattr(r.drag, name) for r in results])  # noqa: E731
    cd_cfd = np.array([r.drag.cd_total for r in results])
    cd_or, drag_or = _openrocket_cd(flight, times, dynamic_pressure, rocket.reference_area)
    return CdSeries(time=times, mach=np.array([r.condition.mach for r in results]), cd_cfd=cd_cfd,
                    drag_force_cfd=np.array([r.drag.drag_force(q) for r, q in zip(results, dynamic_pressure)]),
                    cd_friction=component("cd_friction_body"), cd_pressure=component("cd_pressure_body"),
                    cd_base=component("cd_base"), cd_fins=component("cd_fins"),
                    cd_openrocket=cd_or, drag_force_openrocket=drag_or)


def _openrocket_cd(flight: FlightSeries | None, times: np.ndarray, dynamic_pressure: np.ndarray,
                   reference_area: float) -> tuple[np.ndarray | None, np.ndarray | None]:
    """OpenRocket Cd (rescaled to our reference area) and drag force at `times`, or (None, None)."""
    if flight is None or not flight.has(COL_CD):
        return None, None
    cd_or = np.asarray(flight.at(COL_CD, times), dtype=float) * openrocket_area_scale(flight, reference_area)
    if flight.has(COL_DRAG_FORCE):
        drag_or = np.asarray(flight.at(COL_DRAG_FORCE, times), dtype=float)
    else:
        drag_or = cd_or * dynamic_pressure * reference_area
    return cd_or, drag_or


# --- mass and stability -----------------------------------------------------------------------------------------

def _mass_series(mass_model: MassModel | None, flight: FlightSeries | None,
                 findings: list[Finding]) -> MassSeries | None:
    """Model mass over the flight (steady: over the burn); file Mass column as flagged fallback; else None."""
    if mass_model is not None:
        times = flight.time if flight is not None else np.linspace(0.0, mass_model.burnout_time,
                                                                     STEADY_MASS_SAMPLES)
        return MassSeries(time=times, mass=np.asarray(mass_model.mass_at(times), dtype=float),
                          cg=np.asarray(mass_model.cg_at(times), dtype=float),
                          motor_mass=np.asarray(mass_model.motor_mass_at(times), dtype=float), source="model")
    if flight is None or not flight.has(COL_MASS):
        return None
    findings.append(Finding("MASS_FROM_FLIGHT", Severity.INFO, "Mass taken from the flight data",
                            "The mass model is unavailable (motor curve missing); the mass plot shows the file's "
                            "simulated Mass column instead."))
    nan_column = np.full(len(flight.time), np.nan)
    return MassSeries(time=flight.time, mass=flight.column(COL_MASS),
                      cg=flight.column(COL_CG) if flight.has(COL_CG) else nan_column,
                      motor_mass=flight.column(COL_MOTOR_MASS) if flight.has(COL_MOTOR_MASS) else nan_column,
                      source="flight")


def _stability_series(rocket: Rocket, mass_model: MassModel | None, run: _CfdRun) -> tuple[np.ndarray, np.ndarray]:
    """Static margin (calibers) at the Cd sample times (steady: t = 0); empty without a mass model."""
    if mass_model is None:
        return np.array([]), np.array([])
    times = run.cd.time
    margins = [float(stability_margin(rocket, mass_model, float(t), float(mach)))
               for t, mach in zip(times, run.conditions_mach)]
    return np.asarray(times, dtype=float), np.array(margins)
