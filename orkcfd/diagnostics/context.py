"""DiagnosticContext: everything a design check may read, plus small shared flight-window helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from orkcfd.atmosphere import isa
from orkcfd.model import (
    COL_AIR_PRESSURE, COL_ALTITUDE, COL_SPEED_OF_SOUND, COL_VELOCITY, CdSeries, FlightSeries, FlowResult, MotorRef,
    Rocket, SimulationInfo,
)


@dataclass(frozen=True)
class DiagnosticContext:
    """Inputs of the design checks; flight is None in steady mode (checks needing flight data then skip).

    `mass_model` is a `physics.mass.MassModel` (or anything with `mass_at(t)`); `motor_curves` maps
    `MotorRef.designation` to a `physics.motors.ThrustCurve`; `stability_margin` is (time, calibers).
    """

    rocket: Rocket
    simulation: SimulationInfo | None = None
    flight: FlightSeries | None = None
    flight_source: str = ""
    mass_model: Any | None = None
    keyframes: Sequence[FlowResult] = ()
    cd: CdSeries | None = None
    stability_margin: tuple[np.ndarray, np.ndarray] | None = None
    motor_curves: Mapping[str, Any] = field(default_factory=dict)

    @property
    def steady(self) -> bool:
        return self.flight is None

    @property
    def config_id(self) -> str | None:
        if self.simulation is not None and self.simulation.config_id:
            return self.simulation.config_id
        return self.rocket.default_config_id

    @property
    def motors(self) -> tuple[MotorRef, ...]:
        """Motors of the active configuration (empty when there is none)."""
        config_id = self.config_id
        return tuple(self.rocket.motors.get(config_id, ())) if config_id else ()

    @property
    def launch_altitude(self) -> float:
        return self.simulation.conditions.launch_altitude if self.simulation is not None else 0.0


def rod_exit_time(ctx: DiagnosticContext) -> float | None:
    """Time the rocket leaves the launch rod: `launchrod` event, else altitude reaching the rod height."""
    flight = ctx.flight
    if flight is None:
        return None
    event = flight.event_time("launchrod")
    if event is not None:
        return event
    if ctx.simulation is not None and flight.has(COL_ALTITUDE):
        conditions = ctx.simulation.conditions
        rod_height = conditions.rod_length * np.cos(conditions.rod_angle)
        above = np.nonzero(flight.column(COL_ALTITUDE) >= rod_height)[0]
        if len(above):
            return float(flight.time[above[0]])
    return flight.event_time("liftoff")


def ascent_mask(ctx: DiagnosticContext, times: np.ndarray, from_rod_exit: bool = False) -> np.ndarray:
    """Boolean mask of `times` inside launch (or rod exit) → apogee; all True in steady mode."""
    times = np.asarray(times, dtype=float)
    flight = ctx.flight
    if flight is None:
        return np.ones(times.shape, dtype=bool)
    start = rod_exit_time(ctx) if from_rod_exit else None
    start = float(flight.time[0]) if start is None else start
    return (times >= start) & (times <= flight.apogee_time)


def max_ascent_velocity(ctx: DiagnosticContext) -> tuple[float, float] | None:
    """(time, velocity) of the highest total velocity during the ascent; None without flight data."""
    flight = ctx.flight
    if flight is None or not flight.has(COL_VELOCITY):
        return None
    velocity = np.where(ascent_mask(ctx, flight.time), flight.column(COL_VELOCITY), np.nan)
    if not np.any(np.isfinite(velocity)):
        return None
    index = int(np.nanargmax(velocity))
    return float(flight.time[index]), float(velocity[index])


def ambient_air_at(ctx: DiagnosticContext, t: float) -> tuple[float, float]:
    """(static pressure Pa, speed of sound m/s) at flight time t: file columns when present, else ISA."""
    flight = ctx.flight
    altitude = flight.at(COL_ALTITUDE, t) if flight is not None and flight.has(COL_ALTITUDE) else 0.0
    air = isa(ctx.launch_altitude + altitude)
    pressure, sound = air.pressure, air.speed_of_sound
    if flight is not None and flight.has(COL_AIR_PRESSURE):
        pressure = flight.at(COL_AIR_PRESSURE, t)
    if flight is not None and flight.has(COL_SPEED_OF_SOUND):
        sound = flight.at(COL_SPEED_OF_SOUND, t)
    return float(pressure), float(sound)
