"""INFO_ITEMS registry: the rocket-information values (label + formatter) shown in the GUI info table.

Adding a value = append one `InfoItem(label, compute)`; `compute` returns NOT_APPLICABLE when it does not apply.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable

import numpy as np

from orkcfd.atmosphere import isa
from orkcfd.model import (
    COL_AIR_DENSITY, COL_ALTITUDE, COL_MACH, COL_THRUST, COL_VELOCITY, FlightAnalysis, MotorRef,
)

logger = logging.getLogger(__name__)

NOT_APPLICABLE = "—"
CP_REFERENCE_MACH = 0.3   # OpenRocket's default Mach for component/CP analysis


@dataclass(frozen=True)
class InfoItem:
    """One labelled value of the info table, computed from a finished analysis."""

    label: str
    compute: Callable[[FlightAnalysis], str]


# ----------------------------------------------------------------------------------------------- shared helpers

def _motors(analysis: FlightAnalysis) -> tuple[MotorRef, ...]:
    rocket = analysis.document.rocket
    config_id = rocket.default_config_id
    if analysis.simulation_index is not None and analysis.simulation_index < len(analysis.document.simulations):
        config_id = analysis.document.simulations[analysis.simulation_index].config_id or config_id
    return tuple(rocket.motors.get(config_id, ())) if config_id else ()


def _flight_max(analysis: FlightAnalysis, col: str) -> tuple[float, float] | None:
    """(max value, time) of a flight column; None in steady mode or when absent."""
    flight = analysis.flight
    if flight is None or not flight.has(col):
        return None
    values = flight.column(col)
    if not np.any(np.isfinite(values)):
        return None
    index = int(np.nanargmax(values))
    return float(values[index]), float(flight.time[index])


def _finite_mean(values: np.ndarray | None) -> float | None:
    if values is None:
        return None
    values = np.asarray(values, dtype=float)
    return float(np.mean(values[np.isfinite(values)])) if np.any(np.isfinite(values)) else None


def _burnout_time(analysis: FlightAnalysis) -> float | None:
    if analysis.flight is not None and analysis.flight.burnout_time is not None:
        return analysis.flight.burnout_time
    if analysis.mass is None:
        return None
    return float(analysis.mass.time[int(np.argmin(analysis.mass.mass))])


def _total_impulse(analysis: FlightAnalysis, motors: tuple[MotorRef, ...]) -> float | None:
    """Σ count × curve impulse (vendored/user .eng), else the integral of the flight's thrust column."""
    try:
        from orkcfd.physics.motors import find_motor  # noqa: PLC0415 - optional at import time
        return sum(ref.count * find_motor(ref).total_impulse for ref in motors)
    except Exception as error:  # noqa: BLE001 - info table must never fail
        logger.debug("thrust curve unavailable for info table: %s", error)
    flight = analysis.flight
    if flight is None or not flight.has(COL_THRUST):
        return None
    thrust = np.nan_to_num(flight.column(COL_THRUST))
    return float(np.sum(0.5 * (thrust[1:] + thrust[:-1]) * np.diff(flight.time)))


# ----------------------------------------------------------------------------------------------- item computations

def _length(analysis: FlightAnalysis) -> str:
    return f"{analysis.document.rocket.length:.4f} m"


def _max_diameter(analysis: FlightAnalysis) -> str:
    return f"{2000.0 * analysis.document.rocket.max_radius:.1f} mm"


def _reference(analysis: FlightAnalysis) -> str:
    rocket = analysis.document.rocket
    return f"{rocket.reference_area * 1e4:.3f} cm² ({rocket.reference_type}, d = {rocket.reference_length * 1000:.1f} mm)"


def _launch_mass(analysis: FlightAnalysis) -> str:
    return NOT_APPLICABLE if analysis.mass is None else f"{analysis.mass.mass[0]:.4f} kg"


def _burnout_mass(analysis: FlightAnalysis) -> str:
    burnout = _burnout_time(analysis)
    if analysis.mass is None or burnout is None:
        return NOT_APPLICABLE
    return f"{np.interp(burnout, analysis.mass.time, analysis.mass.mass):.4f} kg"


def _motor(analysis: FlightAnalysis) -> str:
    motors = _motors(analysis)
    if not motors:
        return NOT_APPLICABLE
    names = ", ".join(f"{ref.count}× {ref.manufacturer} {ref.designation}" if ref.count > 1
                      else f"{ref.manufacturer} {ref.designation}" for ref in motors)
    impulse = _total_impulse(analysis, motors)
    return names if impulse is None else f"{names} ({impulse:.1f} N·s total impulse)"


def _cg_launch(analysis: FlightAnalysis) -> str:
    return NOT_APPLICABLE if analysis.mass is None else f"{analysis.mass.cg[0]:.4f} m from nose tip"


def _cp(analysis: FlightAnalysis) -> str:
    try:
        from orkcfd.physics.stability import cp_x  # noqa: PLC0415 - optional at import time
        return f"{cp_x(analysis.document.rocket, CP_REFERENCE_MACH):.4f} m from nose tip (M {CP_REFERENCE_MACH})"
    except Exception as error:  # noqa: BLE001 - info table must never fail
        logger.debug("CP unavailable for info table: %s", error)
        return NOT_APPLICABLE


def _stability_at(analysis: FlightAnalysis, t: float | None) -> str:
    times, margin = (np.atleast_1d(np.asarray(a, dtype=float)) for a in analysis.stability_margin)
    if t is None or len(margin) == 0:
        return NOT_APPLICABLE
    return f"{np.interp(t, times, margin):.2f} cal"


def _stability_ascent_start(analysis: FlightAnalysis) -> str:
    """Margin at the first analysed time (launch mass in steady mode, ascent-window start in flight mode)."""
    times = np.atleast_1d(np.asarray(analysis.stability_margin[0], dtype=float))
    if len(times) == 0:
        return NOT_APPLICABLE
    value = _stability_at(analysis, float(times[0]))
    return f"{value} (launch mass)" if analysis.steady else f"{value} at t = {times[0]:.2f} s"


def _stability_burnout(analysis: FlightAnalysis) -> str:
    return NOT_APPLICABLE if analysis.steady else _stability_at(analysis, _burnout_time(analysis))


def _flight_source(analysis: FlightAnalysis) -> str:
    return analysis.flight_source_note or NOT_APPLICABLE


def _apogee(analysis: FlightAnalysis) -> str:
    peak = _flight_max(analysis, COL_ALTITUDE)
    return NOT_APPLICABLE if peak is None else f"{peak[0]:.1f} m at t = {analysis.flight.apogee_time:.2f} s"


def _max_velocity(analysis: FlightAnalysis) -> str:
    peak = _flight_max(analysis, COL_VELOCITY)
    return NOT_APPLICABLE if peak is None else f"{peak[0]:.1f} m/s at t = {peak[1]:.2f} s"


def _max_mach(analysis: FlightAnalysis) -> str:
    peak = _flight_max(analysis, COL_MACH)
    return NOT_APPLICABLE if peak is None else f"{peak[0]:.3f} at t = {peak[1]:.2f} s"


def _max_dynamic_pressure(analysis: FlightAnalysis) -> str:
    """Peak q = ½ρv² over the flight; density from the flight column, else ISA at the flight altitude."""
    flight = analysis.flight
    if flight is None or not flight.has(COL_VELOCITY):
        return NOT_APPLICABLE
    if flight.has(COL_AIR_DENSITY):
        density = flight.column(COL_AIR_DENSITY)
    elif flight.has(COL_ALTITUDE):
        density = isa(flight.column(COL_ALTITUDE)).density
    else:
        return NOT_APPLICABLE
    pressure = 0.5 * density * flight.column(COL_VELOCITY) ** 2
    if not np.any(np.isfinite(pressure)):
        return NOT_APPLICABLE
    index = int(np.nanargmax(pressure))
    return f"{pressure[index] / 1000.0:.2f} kPa at t = {flight.time[index]:.2f} s"


def _max_drag_force(analysis: FlightAnalysis) -> str:
    if analysis.steady:
        return NOT_APPLICABLE
    index = int(np.nanargmax(analysis.cd.drag_force_cfd))
    text = f"{analysis.cd.drag_force_cfd[index]:.1f} N (CFD) at t = {analysis.cd.time[index]:.2f} s"
    if analysis.cd.drag_force_openrocket is not None:
        text += f"; OpenRocket max {np.nanmax(analysis.cd.drag_force_openrocket):.1f} N"
    return text


def _mean_cd_cfd(analysis: FlightAnalysis) -> str:
    mean = _finite_mean(analysis.cd.cd_cfd)
    return NOT_APPLICABLE if analysis.steady or mean is None else f"{mean:.3f}"


def _mean_cd_openrocket(analysis: FlightAnalysis) -> str:
    mean = _finite_mean(analysis.cd.cd_openrocket)
    return NOT_APPLICABLE if analysis.steady or mean is None else f"{mean:.3f}"


def _mean_difference(analysis: FlightAnalysis) -> str:
    difference, percent = _finite_mean(analysis.cd.difference), _finite_mean(analysis.cd.difference_percent)
    if analysis.steady or difference is None or percent is None:
        return NOT_APPLICABLE
    return f"{difference:+.3f} ({percent:+.1f} %, method difference)"


INFO_ITEMS: list[InfoItem] = [
    InfoItem("Length", _length),
    InfoItem("Max diameter", _max_diameter),
    InfoItem("Reference area", _reference),
    InfoItem("Launch mass", _launch_mass),
    InfoItem("Burnout mass", _burnout_mass),
    InfoItem("Motor", _motor),
    InfoItem("CG at launch", _cg_launch),
    InfoItem("CP", _cp),
    InfoItem("Stability at ascent start", _stability_ascent_start),
    InfoItem("Stability at burnout", _stability_burnout),
    InfoItem("Flight source", _flight_source),
    InfoItem("Apogee", _apogee),
    InfoItem("Max velocity", _max_velocity),
    InfoItem("Max Mach", _max_mach),
    InfoItem("Max dynamic pressure", _max_dynamic_pressure),
    InfoItem("Max drag force", _max_drag_force),
    InfoItem("Mean CFD Cd (ascent)", _mean_cd_cfd),
    InfoItem("Mean OpenRocket Cd (ascent)", _mean_cd_openrocket),
    InfoItem("Mean Cd difference (CFD − OR)", _mean_difference),
]
