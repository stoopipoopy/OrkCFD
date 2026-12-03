"""Parsed .ork document, its simulations and flight time series (OpenRocket column names)."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np

from orkcfd.model.geometry import Rocket

COL_TIME = "Time"
COL_ALTITUDE = "Altitude"
COL_VELOCITY = "Total velocity"
COL_VERTICAL_VELOCITY = "Vertical velocity"
COL_MACH = "Mach number"
COL_MASS = "Mass"
COL_MOTOR_MASS = "Motor mass"
COL_THRUST = "Thrust"
COL_CD = "Drag coefficient"
COL_DRAG_FORCE = "Drag force"
COL_CD_FRICTION = "Friction drag coefficient"
COL_CD_PRESSURE = "Pressure drag coefficient"
COL_CD_BASE = "Base drag coefficient"
COL_AOA = "Angle of attack"
COL_AIR_DENSITY = "Air density"
COL_AIR_TEMPERATURE = "Air temperature"
COL_AIR_PRESSURE = "Air pressure"
COL_SPEED_OF_SOUND = "Speed of sound"
COL_REYNOLDS = "Reynolds number"
COL_CG = "CG location"
COL_CP = "CP location"
COL_STABILITY = "Stability margin calibers"
COL_REF_AREA = "Reference area"

_UNIT_SUFFIX = re.compile(r"\s*\([^()]*\)\s*$")


def normalize_column_name(name: str) -> str:
    """Lower-case column name with any trailing ' (unit)' removed, for tolerant lookup."""
    return _UNIT_SUFFIX.sub("", name).strip().lower()


@dataclass(frozen=True)
class FlightEvent:
    """A simulation event (OpenRocket event string, e.g. 'burnout', 'apogee')."""

    time: float
    kind: str


@dataclass
class FlightSeries:
    """Simulated trajectory: equal-length columns keyed by OpenRocket names; Time strictly increasing."""

    columns: dict[str, np.ndarray]
    events: tuple[FlightEvent, ...]
    source: Literal["file", "openrocket"]

    def __post_init__(self) -> None:
        self.columns = {name: np.asarray(values, dtype=np.float64) for name, values in self.columns.items()}
        self.events = tuple(self.events)
        time_name = self._resolve(COL_TIME)
        if time_name is not None:
            self._make_time_strictly_increasing(self.columns[time_name])

    def _make_time_strictly_increasing(self, time: np.ndarray) -> None:
        """Sort by time and keep the last sample of duplicated times."""
        order = np.argsort(time, kind="stable")
        sorted_time = time[order]
        keep_last = np.append(sorted_time[1:] != sorted_time[:-1], True)
        index = order[keep_last]
        if len(index) != len(time) or np.any(index != np.arange(len(time))):
            self.columns = {name: values[index] for name, values in self.columns.items()}

    def _resolve(self, col: str) -> str | None:
        if col in self.columns:
            return col
        wanted = normalize_column_name(col)
        for name in self.columns:
            if normalize_column_name(name) == wanted:
                return name
        return None

    def has(self, col: str) -> bool:
        return self._resolve(col) is not None

    def column(self, col: str) -> np.ndarray:
        """Raw column array (tolerant name lookup); KeyError if absent."""
        name = self._resolve(col)
        if name is None:
            raise KeyError(f"flight data has no column {col!r}")
        return self.columns[name]

    def at(self, col: str, t: float | np.ndarray) -> float | np.ndarray:
        """Column value at time t: linear interpolation, clamped at the ends, NaN samples skipped."""
        values = self.column(col)
        valid = np.isfinite(values) & np.isfinite(self.time)
        t_arr = np.asarray(t, dtype=float)
        if not np.any(valid):
            result = np.full_like(t_arr, np.nan)
        else:
            result = np.interp(t_arr, self.time[valid], values[valid])
        return float(result) if result.ndim == 0 else result

    def event_time(self, kind: str) -> float | None:
        """Time of the first event of this kind (case-insensitive), else None."""
        kind = kind.lower()
        times = [e.time for e in self.events if e.kind.lower() == kind]
        return min(times) if times else None

    @property
    def time(self) -> np.ndarray:
        return self.column(COL_TIME)

    @property
    def duration(self) -> float:
        time = self.time
        return float(time[-1] - time[0]) if len(time) else 0.0

    @property
    def apogee_time(self) -> float:
        event = self.event_time("apogee")
        if event is not None:
            return event
        altitude = self.column(COL_ALTITUDE)
        return float(self.time[int(np.nanargmax(altitude))])

    @property
    def burnout_time(self) -> float | None:
        return self.event_time("burnout")


@dataclass(frozen=True)
class LaunchConditions:
    """Launch site and simulation options of one OpenRocket simulation (angles in rad)."""

    rod_length: float
    rod_angle: float
    rod_direction: float
    wind_speed: float
    wind_direction: float
    launch_altitude: float
    base_temperature: float | None
    base_pressure: float | None
    time_step: float
    max_time: float


@dataclass(frozen=True)
class SimulationSummary:
    """The <flightdata> summary attributes stored in the file."""

    max_altitude: float | None
    max_velocity: float | None
    max_mach: float | None
    time_to_apogee: float | None
    flight_time: float | None


@dataclass
class SimulationInfo:
    """One simulation of the document; `flight` is None when the file stores no <databranch>."""

    name: str
    config_id: str | None
    status: str
    conditions: LaunchConditions
    summary: SimulationSummary | None
    flight: FlightSeries | None


@dataclass
class OrkDocument:
    """A loaded .ork file: rocket, simulations and load warnings.

    `content_sha256` is computed from the file bytes at construction when not given.
    """

    path: Path
    rocket: Rocket
    simulations: list[SimulationInfo]
    warnings: list[str] = field(default_factory=list)
    content_sha256: str = ""

    def __post_init__(self) -> None:
        self.path = Path(self.path)
        if not self.content_sha256:
            self.content_sha256 = _file_sha256(self.path)

    @property
    def sha256(self) -> str:
        """Hex digest of the file bytes (of the path string when the file does not exist)."""
        return self.content_sha256


def _file_sha256(path: Path) -> str:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return hashlib.sha256(str(path).encode("utf-8")).hexdigest()
