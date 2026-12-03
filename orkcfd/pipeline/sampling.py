"""Flight sampling for the analysis: ascent window, keyframe and Cd sample times, Mach bins, FlowConditions."""

from __future__ import annotations

import numpy as np

from orkcfd.atmosphere import isa, speed_of_sound, sutherland_viscosity
from orkcfd.model.analysis import AnalysisSettings
from orkcfd.model.flight import (
    COL_ALTITUDE, COL_AOA, COL_AIR_DENSITY, COL_AIR_PRESSURE, COL_AIR_TEMPERATURE, COL_MACH, COL_SPEED_OF_SOUND,
    COL_THRUST, COL_VELOCITY, FlightSeries,
)
from orkcfd.model.flow import FlowCondition, SolverSettings

MIN_FLOW_VELOCITY = 5.0        # m/s; below this (on the pad) the flow is not meaningful
APOGEE_MARGIN = 0.01           # s; the window ends this long before apogee (velocity ~ 0 at apogee)
MIN_WINDOW_DURATION = 0.2      # s; shorter ascents fall back to steady mode
MAX_KEYFRAME_SPACING = 0.05    # s; upper bound of the minimum spacing between keyframes


def ascent_window(flight: FlightSeries) -> tuple[float, float] | None:
    """(start, end) of the analysed ascent, or None when it is too short or never reaches 5 m/s.

    Start = first time with velocity >= 5 m/s; end = apogee - 0.01 s, clipped to the last data point
    (databranches that end before apogee end the window at their last sample).
    """
    time = flight.time
    if len(time) < 2:
        return None
    end = min(flight.apogee_time - APOGEE_MARGIN, float(time[-1]))
    velocity = flight.column(COL_VELOCITY)
    fast = np.flatnonzero((velocity >= MIN_FLOW_VELOCITY) & (time <= end))
    if len(fast) == 0:
        return None
    start = float(time[fast[0]])
    if end - start < MIN_WINDOW_DURATION:
        return None
    return start, end


def burn_end_time(flight: FlightSeries) -> float | None:
    """Motor burnout time: the 'burnout' event, else the last sample with positive thrust, else None."""
    burnout = flight.burnout_time
    if burnout is not None:
        return burnout
    if not flight.has(COL_THRUST):
        return None
    burning = np.flatnonzero(np.nan_to_num(flight.column(COL_THRUST)) > 0.0)
    return float(flight.time[burning[-1]]) if len(burning) else None


def mach_at(flight: FlightSeries, times: np.ndarray | float) -> np.ndarray | float:
    """Mach number at the given times: the Mach column if present, else velocity / ISA speed of sound."""
    if flight.has(COL_MACH):
        return flight.at(COL_MACH, times)
    return flight.at(COL_VELOCITY, times) / isa(flight.at(COL_ALTITUDE, times)).speed_of_sound


def mach_bin(mach: float | np.ndarray, bin_width: float, settings: SolverSettings) -> float | np.ndarray:
    """Mach bin centre round(M/bin)*bin, clamped to the solver's compressibility limit."""
    centre = np.minimum(np.round(np.asarray(mach, dtype=float) / bin_width) * bin_width,
                        settings.max_mach_for_compressibility)
    centre = np.round(centre, 9)    # stable float values for cache keys
    return float(centre) if centre.ndim == 0 else centre


def mode_bin_width(settings: AnalysisSettings) -> float:
    """Mach bin width of the selected mode."""
    return settings.mach_bin_3d if settings.mode == "3d" else settings.mach_bin_2d


def keyframe_schedule(settings: AnalysisSettings) -> tuple[int, float]:
    """(keyframe count, Mach-crossing bin width) shared by both modes.

    Keyframe times are mode-independent so a given slider/export time shows the same flight condition in 2D
    and 3D: the denser count and the finer Mach bin of the two modes are used. Only the inviscid solves are
    binned per mode (`mode_bin_width`).
    """
    count = max(1, settings.keyframes_2d, settings.keyframes_3d)
    return count, min(settings.mach_bin_2d, settings.mach_bin_3d)


def cd_sample_times(window: tuple[float, float], count: int) -> np.ndarray:
    """`count` evenly spaced Cd sample times over the ascent window."""
    return np.linspace(window[0], window[1], max(1, count))


def keyframe_times(flight: FlightSeries, window: tuple[float, float], count: int, bin_width: float) -> np.ndarray:
    """Sorted keyframe times inside the window.

    Priority times (max Mach, burnout if inside, Mach-bin crossings during boost) are always kept; evenly
    spaced filler times are added when at least `min(0.05 s, window/(2N))` away from every kept time.
    """
    start, end = window
    spacing = min(MAX_KEYFRAME_SPACING, (end - start) / (2 * count))
    burnout = burn_end_time(flight)
    burnout_inside = burnout if burnout is not None and start <= burnout <= end else None
    max_mach_time = _max_mach_time(flight, window)
    boost_end = burnout_inside if burnout_inside is not None else max_mach_time
    priority = [] if burnout_inside is None else [burnout_inside]    # burnout wins over a nearby max-Mach sample
    priority += [max_mach_time, *_mach_crossing_times(flight, start, boost_end, bin_width)]
    filler = np.linspace(start, end, count) if count > 1 else np.array([0.5 * (start + end)])
    kept = _merge_with_spacing(priority, [], spacing)
    return np.array(_merge_with_spacing(filler, kept, spacing))


def _window_samples(flight: FlightSeries, start: float, end: float) -> np.ndarray:
    """Flight sample times inside [start, end], plus both ends."""
    time = flight.time
    inside = time[(time > start) & (time < end)]
    return np.concatenate(([start], inside, [end]))


def _max_mach_time(flight: FlightSeries, window: tuple[float, float]) -> float:
    """Time of maximum Mach inside the window (first occurrence)."""
    times = _window_samples(flight, *window)
    mach = np.nan_to_num(np.asarray(mach_at(flight, times), dtype=float), nan=-1.0)
    return float(times[int(np.argmax(mach))])


def _mach_crossing_times(flight: FlightSeries, start: float, end: float, bin_width: float) -> list[float]:
    """Times at which Mach crosses a multiple of `bin_width` within [start, end] (linear interpolation)."""
    if end <= start:
        return []
    times = _window_samples(flight, start, end)
    mach = np.asarray(mach_at(flight, times), dtype=float)
    level = np.floor(mach / bin_width)
    crossings = []
    for index in np.flatnonzero(np.isfinite(level[:-1]) & np.isfinite(level[1:]) & (level[1:] != level[:-1])):
        boundary = max(level[index], level[index + 1]) * bin_width
        fraction = (boundary - mach[index]) / (mach[index + 1] - mach[index])
        crossings.append(float(times[index] + fraction * (times[index + 1] - times[index])))
    return crossings


def _merge_with_spacing(candidates, kept: list[float], spacing: float) -> list[float]:
    """Add candidates (in order) to `kept` when at least `spacing` from all kept times; returns sorted list."""
    result = list(kept)
    for t in candidates:
        if all(abs(t - other) >= spacing for other in result):
            result.append(float(t))
    return sorted(result)


def flow_condition_at(flight: FlightSeries, t: float, burn_end: float | None) -> FlowCondition:
    """Freestream at time t: flight columns when present, otherwise ISA at the flight altitude."""
    altitude = float(flight.at(COL_ALTITUDE, t))
    air = isa(altitude)
    temperature = _column_or(flight, COL_AIR_TEMPERATURE, t, air.temperature)
    sound_speed = _column_or(flight, COL_SPEED_OF_SOUND, t, float(speed_of_sound(temperature)))
    velocity = float(flight.at(COL_VELOCITY, t))
    mach = _column_or(flight, COL_MACH, t, velocity / sound_speed)
    aoa = _column_or(flight, COL_AOA, t, 0.0)
    return FlowCondition(
        time=float(t), velocity=velocity, mach=mach, altitude=altitude,
        density=_column_or(flight, COL_AIR_DENSITY, t, air.density),
        pressure=_column_or(flight, COL_AIR_PRESSURE, t, air.pressure),
        temperature=temperature, speed_of_sound=sound_speed,
        dynamic_viscosity=float(sutherland_viscosity(temperature)),
        aoa=aoa, thrusting=burn_end is not None and t < burn_end,
    )


def _column_or(flight: FlightSeries, col: str, t: float, fallback: float) -> float:
    """Interpolated column value, or `fallback` when the column is absent or NaN."""
    if not flight.has(col):
        return float(fallback)
    value = float(flight.at(col, t))
    return value if np.isfinite(value) else float(fallback)


def steady_condition(velocity: float, altitude: float) -> FlowCondition:
    """Steady freestream at the given speed and altitude from ISA (time 0, motor off)."""
    air = isa(altitude)
    return FlowCondition(time=0.0, velocity=float(velocity), mach=float(velocity) / air.speed_of_sound,
                         altitude=float(altitude), density=air.density, pressure=air.pressure,
                         temperature=air.temperature, speed_of_sound=air.speed_of_sound,
                         dynamic_viscosity=air.dynamic_viscosity, aoa=0.0, thrusting=False)
