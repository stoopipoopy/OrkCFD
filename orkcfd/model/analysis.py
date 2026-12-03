"""Analysis results: findings, Cd and mass series, analysis settings and the FlightAnalysis aggregate."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Literal

import numpy as np

from orkcfd.model.flight import FlightSeries, OrkDocument
from orkcfd.model.flow import FlowResult, SolverSettings


class AnalysisCancelled(Exception):
    """Raised by long-running work when the cancel check returns True."""


class Severity(str, Enum):
    ERROR = "error"
    WARNING = "warning"
    INFO = "info"


@dataclass(frozen=True)
class Finding:
    """One diagnostic message; `code` is a stable identifier (e.g. STABILITY_LOW)."""

    code: str
    severity: Severity
    title: str
    detail: str
    time: float | None = None
    x: float | None = None


@dataclass(frozen=True, eq=False)
class CdSeries:
    """CFD drag over time next to OpenRocket's values (steady mode: length-1 arrays at t = 0)."""

    time: np.ndarray
    mach: np.ndarray
    cd_cfd: np.ndarray
    drag_force_cfd: np.ndarray
    cd_friction: np.ndarray
    cd_pressure: np.ndarray
    cd_base: np.ndarray
    cd_fins: np.ndarray
    cd_openrocket: np.ndarray | None
    drag_force_openrocket: np.ndarray | None

    @property
    def difference(self) -> np.ndarray | None:
        return None if self.cd_openrocket is None else self.cd_cfd - self.cd_openrocket

    @property
    def difference_percent(self) -> np.ndarray | None:
        if self.cd_openrocket is None:
            return None
        with np.errstate(divide="ignore", invalid="ignore"):
            return 100.0 * (self.cd_cfd - self.cd_openrocket) / self.cd_openrocket


@dataclass(frozen=True, eq=False)
class MassSeries:
    """Rocket mass and CG over time; source "flight" means the file's Mass column was used as fallback."""

    time: np.ndarray
    mass: np.ndarray
    cg: np.ndarray
    motor_mass: np.ndarray
    source: Literal["model", "flight"]


@dataclass(frozen=True)
class AnalysisSettings:
    """User-selectable analysis options."""

    mode: Literal["2d", "3d"] = "2d"
    keyframes_2d: int = 16
    # Keyframe times are mode-independent (pipeline.sampling.keyframe_schedule uses the larger count and the finer
    # Mach bin of the two modes), so keyframes_3d / mach_bin_3d only affect keyframe selection when they are larger
    # / finer than the 2D values. mach_bin_3d still sets the Mach bins of the 3D inviscid solves.
    keyframes_3d: int = 8
    mach_bin_2d: float = 0.1
    mach_bin_3d: float = 0.2
    cd_points: int = 150
    flight_source: Literal["auto", "file", "openrocket"] = "auto"
    steady_velocity: float = 100.0
    steady_altitude: float = 0.0
    solver: SolverSettings = field(default_factory=SolverSettings)


@dataclass
class FlightAnalysis:
    """Everything one analysis run produced; `flight is None` means steady mode."""

    document: OrkDocument
    simulation_index: int | None
    mode: str
    flight: FlightSeries | None
    flight_source_note: str
    keyframes: list[FlowResult]
    cd: CdSeries
    mass: MassSeries | None
    stability_margin: tuple[np.ndarray, np.ndarray]
    findings: list[Finding]
    ascent_window: tuple[float, float] | None

    @property
    def steady(self) -> bool:
        return self.flight is None

    def keyframe_at(self, t: float) -> FlowResult | None:
        """Nearest keyframe for t inside the ascent window (steady: the single result), else None."""
        if not self.keyframes:
            return None
        if self.steady:
            return self.keyframes[0]
        if self.ascent_window is None or not (self.ascent_window[0] <= t <= self.ascent_window[1]):
            return None
        return min(self.keyframes, key=lambda result: abs(result.condition.time - t))

    def phase_at(self, t: float) -> Literal["pad", "boost", "coast", "recovery", "steady"]:
        """Flight phase at time t from the flight events (liftoff, burnout, apogee)."""
        if self.flight is None:
            return "steady"
        liftoff = self.flight.event_time("liftoff")
        if liftoff is None:
            liftoff = self.ascent_window[0] if self.ascent_window else float(self.flight.time[0])
        if t < liftoff:
            return "pad"
        burnout = self.flight.burnout_time
        if burnout is not None and t < burnout:
            return "boost"
        return "coast" if t <= self.flight.apogee_time else "recovery"
