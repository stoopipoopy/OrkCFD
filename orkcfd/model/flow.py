"""CFD data contracts: flow conditions, solver settings, inviscid/viscous results and the FlowSolver protocol."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Literal, Mapping, Protocol, runtime_checkable

import numpy as np

if TYPE_CHECKING:
    from orkcfd.model.geometry import Rocket

CancelCheck = Callable[[], bool]
"""Returns True when the user cancelled; long loops poll it (~every 0.5 s of work) and raise AnalysisCancelled."""


@dataclass(frozen=True)
class FlowCondition:
    """Freestream state at one flight time (SI units)."""

    time: float
    velocity: float
    mach: float
    altitude: float
    density: float
    pressure: float
    temperature: float
    speed_of_sound: float
    dynamic_viscosity: float
    aoa: float = 0.0
    thrusting: bool = False

    @property
    def dynamic_pressure(self) -> float:
        return 0.5 * self.density * self.velocity**2

    @property
    def reynolds_per_m(self) -> float:
        return self.density * self.velocity / self.dynamic_viscosity


@dataclass(frozen=True)
class SolverSettings:
    """Resolution and model settings shared by both solvers."""

    axisym_panels: int = 240
    field_nx: int = 400
    field_nr: int = 100
    field_extent_radii: float = 6.0
    mesh_axial: int = 72
    mesh_circumferential: int = 24
    fin_chordwise: int = 12
    fin_spanwise: int = 6
    slice_nx: int = 240
    slice_ny: int = 90
    transition_reynolds: float = 5e5
    wake_length_diameters: float = 1.5
    max_mach_for_compressibility: float = 0.8

    def key(self) -> str:
        """Stable cache key derived from repr()."""
        return hashlib.sha256(repr(self).encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True, eq=False)
class WakeRegion:
    """Modelled separated base wake ("dead-air" closure); length 0 means no wake."""

    x_start: float
    r_start: float
    length: float
    x: np.ndarray
    r: np.ndarray
    separated_from: Literal["base", "boattail", "none"]


@dataclass(frozen=True, eq=False)
class MeridianVelocity:
    """Inviscid edge velocity along one body meridian (wake closure excluded)."""

    label: str
    x: np.ndarray
    r: np.ndarray
    s: np.ndarray
    velocity_ratio: np.ndarray


@dataclass(frozen=True)
class FinStripVelocity:
    """Mean edge velocity ratio over one spanwise strip of one fin."""

    fin_set_index: int
    span_y: float
    chord: float
    width: float
    velocity_ratio: float


@dataclass(frozen=True, eq=False)
class InviscidSolution:
    """Picklable inviscid solve at one Mach number, reused for all flight points in its Mach bin."""

    mode: Literal["2d", "3d"]
    geometry_key: str
    settings_key: str
    mach_used: float
    meridians: tuple[MeridianVelocity, ...]
    fin_strips: tuple[FinStripVelocity, ...]
    wake: WakeRegion
    payload: Mapping[str, np.ndarray]
    panel_count: int
    solve_seconds: float
    warnings: tuple[str, ...]


@dataclass(frozen=True, eq=False)
class SurfaceDistribution:
    """Surface quantities along one body meridian (body only, no wake closure)."""

    x: np.ndarray
    r: np.ndarray
    cp: np.ndarray
    velocity_ratio: np.ndarray
    local_mach: np.ndarray
    cf: np.ndarray
    displacement_thickness: np.ndarray
    separated: np.ndarray
    label: str


@dataclass(frozen=True, eq=False)
class FieldSlice:
    """Flow field on a plane; 1-D uniform coords, 2-D arrays shaped (len(coord2), len(coord1))."""

    plane: Literal["meridional", "cross"]
    axis_labels: tuple[str, str]
    coord1: np.ndarray
    coord2: np.ndarray
    u1: np.ndarray
    u2: np.ndarray
    speed: np.ndarray
    cp: np.ndarray
    pressure: np.ndarray
    local_mach: np.ndarray
    solid: np.ndarray
    wake: np.ndarray
    outlines: tuple[np.ndarray, ...]


@dataclass(frozen=True, eq=False)
class SurfaceMesh:
    """3D quad surface mesh with per-quad Cp, for rendering."""

    vertices: np.ndarray
    quads: np.ndarray
    cp: np.ndarray
    is_fin: np.ndarray


@dataclass(frozen=True)
class DragBreakdown:
    """Drag coefficient components, all based on `reference_area`."""

    cd_friction_body: float
    cd_pressure_body: float
    cd_base: float
    cd_fins: float
    reference_area: float

    @property
    def cd_total(self) -> float:
        return self.cd_friction_body + self.cd_pressure_body + self.cd_base + self.cd_fins

    def drag_force(self, dynamic_pressure: float) -> float:
        return self.cd_total * dynamic_pressure * self.reference_area


@dataclass(frozen=True, eq=False)
class FlowResult:
    """Complete CFD evaluation at one flight condition."""

    mode: Literal["2d", "3d"]
    condition: FlowCondition
    surfaces: tuple[SurfaceDistribution, ...]
    fields: tuple[FieldSlice, ...]
    drag: DragBreakdown
    mach_used: float
    inviscid_mach: float
    wake: WakeRegion
    panel_count: int
    solve_seconds: float
    warnings: tuple[str, ...]
    surface_mesh: SurfaceMesh | None


@runtime_checkable
class FlowSolver(Protocol):
    """A CFD solver mode ("2d", "3d"); registered in orkcfd.cfd.SOLVERS."""

    mode: str

    def solve_inviscid(self, rocket: Rocket, mach: float, settings: SolverSettings,
                       cancel: CancelCheck | None = None) -> InviscidSolution: ...

    def evaluate(self, rocket: Rocket, inviscid: InviscidSolution, condition: FlowCondition,
                 settings: SolverSettings, with_fields: bool, cancel: CancelCheck | None = None) -> FlowResult: ...

    def solve(self, rocket: Rocket, condition: FlowCondition, settings: SolverSettings,
              cancel: CancelCheck | None = None) -> FlowResult:
        """Equivalent to evaluate(rocket, solve_inviscid(rocket, condition.mach, ...), condition, settings, True)."""
        ...
