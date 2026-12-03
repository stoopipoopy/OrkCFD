"""Reference validation cases for the CFD solvers: a 6:1 prolate spheroid checked against Lamb's exact potential flow
and Hoerner's streamlined-body drag correlation, plus the flat-plate friction baseline (SPEC §5.3d).
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, replace

import numpy as np

from orkcfd.atmosphere import isa
from orkcfd.model import BodySection, FlowCondition, FlowResult, NoseShape, Rocket, SolverSettings

log = logging.getLogger(__name__)

# Hoerner, S. F., "Fluid-Dynamic Drag" (1965), ch. 6 (streamlined bodies of revolution): frontal-area drag of a
# streamlined body  C_D = C_f [3 (L/D) + 4.5 (D/L)^0.5 + 21 (D/L)^2]  with the turbulent flat-plate C_f below.
HOERNER_CITATION = 'Hoerner, S. F., "Fluid-Dynamic Drag" (1965), ch. 6, streamlined bodies of revolution'
HOERNER_CD_SPEC_QUOTED = 0.0617    # SPEC §5.3d's evaluation of the correlation (L/D 6, Re_L 1e7); exact 0.0613
LAMB_CITATION = 'Lamb, H., "Hydrodynamics" (6th ed., 1932), §104 / §373: potential flow about a prolate spheroid'
SCHLICHTING_CF_CITATION = "Prandtl-Schlichting turbulent flat plate C_f = 0.455 / (log10 Re)^2.58"
MEASURED_DATA_NOTE = (
    "no verified measured point: no individual measured drag value for a streamlined body of revolution could be "
    "verified to a figure/table by this project (candidate source to consult: Gertler, M., DTMB Report C-297, 1950, "
    "Series 58 resistance data); no value is quoted rather than an unverified one")

DRAG_TOLERANCE = 0.20               # ORIGINAL_REQUEST: computed C_D within 20 % of the reference value
CP_TOLERANCE = {"2d": 0.03, "3d": 0.06}
CP_CHECK_RANGE = (0.05, 0.95)       # x/L window of the Cp comparison (stagnation points excluded)


@dataclass(frozen=True)
class SpheroidCase:
    """Prolate spheroid at a chosen fineness, length Reynolds number and Mach number (ISA sea level)."""

    fineness: float = 6.0
    reynolds_length: float = 1e7
    mach: float = 0.1
    altitude: float = 0.0
    transition_reynolds: float = 1e5   # boundary layer tripped near the nose to match the turbulent correlation

    def condition(self) -> FlowCondition:
        air = isa(self.altitude)
        velocity = self.mach * air.speed_of_sound
        return FlowCondition(time=0.0, velocity=velocity, mach=self.mach, altitude=self.altitude,
                             density=air.density, pressure=air.pressure, temperature=air.temperature,
                             speed_of_sound=air.speed_of_sound, dynamic_viscosity=air.dynamic_viscosity)

    @property
    def length(self) -> float:
        """Body length giving `reynolds_length` at the case's freestream."""
        flow = self.condition()
        return self.reynolds_length * flow.dynamic_viscosity / (flow.density * flow.velocity)

    @property
    def diameter(self) -> float:
        return self.length / self.fineness

    def rocket(self) -> Rocket:
        return prolate_spheroid(self.length, self.fineness)

    def settings(self, base: SolverSettings | None = None) -> SolverSettings:
        return replace(base or SolverSettings(), transition_reynolds=self.transition_reynolds)


def _ellipsoid_section(kind: str, name: str, x_start: float, half_length: float,
                       r_fore: float, r_aft: float) -> BodySection:
    return BodySection(kind=kind, name=name, x_start=x_start, length=half_length, r_fore=r_fore, r_aft=r_aft,
                       shape=NoseShape.ELLIPSOID, shape_param=0.0, thickness=0.0, filled=True, material=None,
                       mass_override=None, override_includes_children=False, fore_shoulder=None,
                       aft_shoulder=None, finish="polished")


def prolate_spheroid(length: float, fineness: float) -> Rocket:
    """Closed prolate spheroid as two ellipsoid sections back to back (closed tail, so no modelled wake)."""
    half_length, radius = length / 2.0, length / (2.0 * fineness)
    nose = _ellipsoid_section("nosecone", "fore half", 0.0, half_length, 0.0, radius)
    tail = _ellipsoid_section("transition", "aft half", half_length, half_length, radius, 0.0)
    return Rocket(name=f"{fineness:g}:1 prolate spheroid", sections=(nose, tail), fin_sets=(), internals=(),
                  motors={}, default_config_id=None, unsupported=())


def _eccentricity(fineness: float) -> float:
    return math.sqrt(1.0 - (1.0 / fineness) ** 2)


def lamb_axial_coefficient(fineness: float) -> float:
    """Lamb's added-mass coefficient k1 = α0 / (2 − α0) for axial motion of a prolate spheroid."""
    e = _eccentricity(fineness)
    alpha0 = 2.0 * (1.0 - e**2) / e**3 * (0.5 * math.log((1.0 + e) / (1.0 - e)) - e)
    return alpha0 / (2.0 - alpha0)


def lamb_velocity_ratio(x: np.ndarray, length: float, fineness: float) -> np.ndarray:
    """Exact surface speed U/V∞ on a prolate spheroid in axial potential flow; x from the nose tip."""
    e = _eccentricity(fineness)
    x_hat = np.clip((np.asarray(x, dtype=float) - length / 2.0) / (length / 2.0), -1.0, 1.0)
    return (1.0 + lamb_axial_coefficient(fineness)) * np.sqrt((1.0 - x_hat**2) / (1.0 - e**2 * x_hat**2))


def lamb_cp(x: np.ndarray, length: float, fineness: float) -> np.ndarray:
    """Exact incompressible surface pressure coefficient Cp = 1 − (U/V∞)²."""
    return 1.0 - lamb_velocity_ratio(x, length, fineness) ** 2


def turbulent_flat_plate_cf(reynolds_length: float) -> float:
    """Average turbulent skin-friction coefficient of a flat plate (Prandtl–Schlichting)."""
    return 0.455 / math.log10(reynolds_length) ** 2.58


def hoerner_streamlined_cd(reynolds_length: float, fineness: float) -> float:
    """Hoerner's frontal-area drag coefficient of a streamlined body of revolution."""
    thinness = 1.0 / fineness
    return turbulent_flat_plate_cf(reynolds_length) * (3.0 * fineness + 4.5 * thinness**0.5 + 21.0 * thinness**2)


def spheroid_wetted_area(length: float, fineness: float) -> float:
    """Surface area of a prolate spheroid of the given length and fineness."""
    a, b = length / 2.0, length / (2.0 * fineness)
    e = _eccentricity(fineness)
    return 2.0 * math.pi * b**2 * (1.0 + a / (b * e) * math.asin(e))


def flat_plate_baseline_cd(reynolds_length: float, fineness: float) -> float:
    """Friction-only baseline C_f · S_wet / A_frontal (no form factor) for the spheroid."""
    length = 1.0   # the ratio is scale free
    frontal_area = math.pi * (length / (2.0 * fineness)) ** 2
    return turbulent_flat_plate_cf(reynolds_length) * spheroid_wetted_area(length, fineness) / frontal_area


@dataclass(frozen=True)
class ModeValidation:
    """Outcome of the spheroid checks for one solver mode."""

    mode: str
    panel_count: int
    max_cp_error: float
    cp_tolerance: float
    cd_friction: float
    cd_pressure: float
    cd_total: float
    cd_formula: float          # Hoerner correlation evaluated exactly for the case
    cd_spec_quoted: float      # the same correlation as quoted (rounded) in the SPEC
    seconds: float

    @property
    def cp_passed(self) -> bool:
        return self.max_cp_error <= self.cp_tolerance

    @property
    def cd_error(self) -> float:
        """Relative difference of the computed C_D to the evaluated Hoerner correlation."""
        return (self.cd_total - self.cd_formula) / self.cd_formula

    @property
    def cd_passed(self) -> bool:
        within = [abs(self.cd_total - ref) / ref <= DRAG_TOLERANCE for ref in (self.cd_formula, self.cd_spec_quoted)]
        return all(within)

    @property
    def passed(self) -> bool:
        return self.cp_passed and self.cd_passed


def max_cp_error(result: FlowResult, length: float, fineness: float) -> float:
    """Largest |Cp_solver − Cp_Lamb| over all surface meridians inside CP_CHECK_RANGE."""
    errors = []
    for surface in result.surfaces:
        x_over_l = surface.x / length
        inside = (x_over_l > CP_CHECK_RANGE[0]) & (x_over_l < CP_CHECK_RANGE[1])
        if np.any(inside):
            exact = lamb_cp(surface.x[inside], length, fineness)
            errors.append(float(np.max(np.abs(surface.cp[inside] - exact))))
    if not errors:
        raise ValueError("solver returned no surface stations inside the Cp check range")
    return max(errors)


def validate_mode(mode: str, case: SpheroidCase = SpheroidCase(),
                  base_settings: SolverSettings | None = None) -> ModeValidation:
    """Solve the spheroid with the registered solver for `mode` and compare with Lamb and Hoerner."""
    from orkcfd.cfd import get_solver   # local import: the solver registry loads solver modules lazily

    solver, rocket = get_solver(mode), case.rocket()
    settings, condition = case.settings(base_settings), case.condition()
    started = time.perf_counter()
    inviscid = solver.solve_inviscid(rocket, condition.mach, settings)
    result = solver.evaluate(rocket, inviscid, condition, settings, with_fields=False)
    seconds = time.perf_counter() - started
    log.info("%s spheroid solve: %d panels in %.2f s", mode, result.panel_count, seconds)
    drag = result.drag
    return ModeValidation(
        mode=mode, panel_count=result.panel_count,
        max_cp_error=max_cp_error(result, case.length, case.fineness), cp_tolerance=CP_TOLERANCE[mode],
        cd_friction=drag.cd_friction_body, cd_pressure=drag.cd_pressure_body + drag.cd_base + drag.cd_fins,
        cd_total=drag.cd_total, cd_formula=hoerner_streamlined_cd(case.reynolds_length, case.fineness),
        cd_spec_quoted=HOERNER_CD_SPEC_QUOTED, seconds=seconds)
