"""Empirical aerodynamic constants and correlations (base pressure, fin edges, roughness, boattail separation).

Every constant used by the CFD drag/wake models lives here, each with its source.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

# Hoerner, *Fluid-Dynamic Drag* (1965), ch. 3 (afterbodies) and ch. 13 (boattails): attached flow over a
# conical afterbody is lost at a half-angle of roughly 10 deg; steeper boattails separate at their start.
BOATTAIL_SEPARATION_ANGLE_DEG = 10.0

# A tail whose base radius is below this fraction of the maximum radius counts as closed (no base wake).
CLOSED_TAIL_RADIUS_FRACTION = 0.02

# Surface roughness heights (m) per OpenRocket finish name (OpenRocket `ExternalComponent.Finish`).
FINISH_ROUGHNESS = {
    "rough": 500e-6,
    "unfinished": 150e-6,
    "normal": 60e-6,
    "smooth": 20e-6,
    "finishpolished": 2e-6,
    "polished": 2e-6,
    "mirror": 0.0,
}
DEFAULT_FINISH = "normal"

# Roughness-limited skin friction cf = 0.032 (eps/L)^0.2 (Hoerner ch. 2; OpenRocket technical documentation §3.4.1).
ROUGHNESS_CF_COEFFICIENT = 0.032
ROUGHNESS_CF_EXPONENT = 0.2

# Turbulent skin-friction compressibility factor (1 + 0.144 M^2)^-0.65 (OpenRocket technical documentation §3.4.1).
FRICTION_COMPRESSIBILITY_COEFFICIENT = 0.144
FRICTION_COMPRESSIBILITY_EXPONENT = -0.65

# Subsonic base pressure Cp_base = -(0.12 + 0.13 M^2) (Hoerner ch. 3; OpenRocket technical documentation eq. 3.94).
BASE_PRESSURE_CONSTANT = 0.12
BASE_PRESSURE_MACH_COEFFICIENT = 0.13
# Supersonic branch used by OpenRocket for completeness (eq. 3.94): Cp_base = -0.25 / M.
SUPERSONIC_BASE_PRESSURE_COEFFICIENT = 0.25

# Mean pressure coefficient on a flat, forward-facing face ending in a sharp corner (flat-faced cylinder forebody,
# Hoerner ch. 3: C_D ~ 0.8-0.85 at subcritical Reynolds numbers; OpenRocket technical documentation §3.4.3 uses 0.85
# for blunt faces). The flow separates at the corner, so the potential-flow corner suction never acts on the face.
# Scaled by the stagnation factor f(M).
BLUNT_FACE_CP = 0.85
# The shear layer separating at the corner of a flat forward face reattaches x/D ~ 1.6 behind a blunt-faced
# cylinder (Ota, J. Appl. Mech. 42, 1975), i.e. about 3.2 face heights (face height = R for a full flat nose).
FACE_REATTACHMENT_HEIGHTS = 3.2
# Separated shear layers reattach about 6-8 step heights behind a backward-facing step (Eaton & Johnston,
# AIAA J. 19(9), 1981); the lower end is used (also for separation on a reducer, height = radius lost).
STEP_REATTACHMENT_HEIGHTS = 6.0

# Engineering threshold (modelling assumption, not a fitted value): a vertex of the body outline at which the
# surface turns away from the flow (convex) by more than this angle is a *sharp corner* that always separates the
# flow (flat faces, diameter steps, blunt-cone shoulders, steep reducers). Smaller turns are left to the boundary-
# layer separation criteria. The attached panel solution produces forebody thrust at cone shoulders from about
# 30 deg (Gate 2 review); typical rocket shoulders and boattails turn by less than 15 deg.
SHARP_CORNER_TURN_DEG = 25.0
# Mean pressure under the separation bubble behind a blunt leading edge (flat face or blunt-cone shoulder).
# Measured bubble pressures are roughly -0.3 to -1 (e.g. Ota, J. Appl. Mech. 42, 1975, blunt-faced cylinder;
# Kiya & Sasaki, J. Fluid Mech. 137, 1983, blunt flat plate); a representative -0.5 is used.
LEADING_EDGE_BUBBLE_CP = -0.5
# Ahead of a forward-facing step the layer separates about one step height upstream (modelling assumption of the
# order of the upstream recirculation measured ahead of forward-facing steps).
FORWARD_STEP_UPSTREAM_HEIGHTS = 1.0
# Near a sharp corner the potential-flow surface speed is singular; within this many corner heights of the corner
# the surface Cp is limited from below by the bubble Cp (free-streamline separation: the pressure on the attached
# wall just upstream of a fixed separation line does not fall below the pressure of the separated region).
CORNER_LIMIT_HEIGHTS = 1.0
# Attached corners (convex turns between this and SHARP_CORNER_TURN_DEG, concave turns above it) keep a weak,
# panel-count-dependent potential-flow peak (suction at a convex corner, stagnation-like at a concave one). The
# boundary layer rounds the corner over about one boundary-layer thickness, delta ~ 8 delta* for a turbulent
# 1/7-power-law profile (White, Viscous Fluid Flow, §6.4); within that distance the surface Cp is limited by the
# potential Cp just outside it.
ATTACHED_CORNER_MIN_TURN_DEG = 2.0
CORNER_ROUNDING_DISPLACEMENT_THICKNESSES = 8.0

# Fin leading-edge pressure drag coefficients on the edge area t*span (OpenRocket technical documentation §3.4.3,
# after Hoerner ch. 3): blunt (square) 0.85, rounded 0.12, airfoil 0 -- all scaled by the stagnation factor f(M).
# drag.fins_cd further multiplies by cos^2 of the leading-edge sweep angle (OpenRocket / Hoerner sweep correction).
FIN_LEADING_EDGE_CD = {"square": BLUNT_FACE_CP, "rounded": 0.12, "airfoil": 0.0}
# Fin cross-sections whose trailing edge is blunt and carries base drag.
FIN_BLUNT_TRAILING_EDGE = {"square": True, "rounded": True, "airfoil": False}


def roughness_height(finish: str) -> float:
    """Roughness height (m) of an OpenRocket finish name; unknown names fall back to 'normal' paint."""
    key = (finish or DEFAULT_FINISH).strip().lower()
    if key not in FINISH_ROUGHNESS:
        logger.debug("unknown finish %r, using %r", finish, DEFAULT_FINISH)
        key = DEFAULT_FINISH
    return FINISH_ROUGHNESS[key]


def stagnation_pressure_factor(mach: float) -> float:
    """Subsonic stagnation-pressure factor f(M) = 1 + M^2/4 + M^4/40 (OpenRocket technical documentation eq. 3.86)."""
    return 1.0 + mach**2 / 4.0 + mach**4 / 40.0


def base_pressure_coefficient(mach: float, thrusting: bool) -> float:
    """Base pressure coefficient behind a blunt base (negative = suction).

    `thrusting` is accepted for the base-drag rule of §5.3a. OpenRocket 24.12 applies no change while the motor
    burns (its stored "Base drag coefficient" column follows the same Mach curve during boost and coast; verified
    against OpenRocket-simulated whitetail data in tests/test_cfd_common.py), so it is ignored here.
    """
    del thrusting
    if mach < 1.0:
        return -(BASE_PRESSURE_CONSTANT + BASE_PRESSURE_MACH_COEFFICIENT * mach**2)
    return -SUPERSONIC_BASE_PRESSURE_COEFFICIENT / mach


def blunt_face_cp(mach: float) -> float:
    """Mean pressure coefficient on a flat forward-facing face with a separating corner."""
    return BLUNT_FACE_CP * stagnation_pressure_factor(mach)


def bubble_cp(mach: float, forward: bool) -> float:
    """Mean Cp in the separation bubble of a sharp corner: the blunt-leading-edge bubble value behind a forward-
    facing corner (flat face, blunt-cone shoulder), the base pressure behind a backward step or steep reducer
    (the recirculation behind a step is fed like a base wake)."""
    return LEADING_EDGE_BUBBLE_CP if forward else base_pressure_coefficient(mach, thrusting=False)


def fin_leading_edge_cd(cross_section: str, mach: float) -> float:
    """Leading-edge pressure drag coefficient on the edge area t*span for a fin cross-section."""
    return FIN_LEADING_EDGE_CD.get(cross_section, FIN_LEADING_EDGE_CD["square"]) * stagnation_pressure_factor(mach)


def fin_trailing_edge_cd(cross_section: str, mach: float) -> float:
    """Trailing-edge base drag coefficient on the edge area t*span (blunt edges only)."""
    if not FIN_BLUNT_TRAILING_EDGE.get(cross_section, True):
        return 0.0
    return -base_pressure_coefficient(mach, thrusting=False)
