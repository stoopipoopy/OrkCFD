"""Göthert / Prandtl–Glauert compressibility helpers: Mach clamping, perturbation rescaling, Cp and local Mach.

The only home of compressibility math (SPEC §5.3a.2); both solvers and the viscous evaluation use it.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from orkcfd.atmosphere import GAMMA_AIR
from orkcfd.model.flow import MeridianVelocity, SolverSettings

TRANSONIC_WARNING = ("transonic/supersonic: linearized compressibility outside validity, "
                     "field computed at M={mach:.1f}")


def clamp_mach(mach: float, settings: SolverSettings) -> tuple[float, float]:
    """(mach_used, beta): Mach clamped to the linearized-theory limit and beta = sqrt(1 - M_used^2)."""
    mach_used = float(min(max(mach, 0.0), settings.max_mach_for_compressibility))
    return mach_used, float(np.sqrt(1.0 - mach_used**2))


def mach_warnings(mach: float, settings: SolverSettings) -> tuple[str, ...]:
    """Warnings for a Mach number outside the validity of linearized compressibility (empty when valid)."""
    if mach > settings.max_mach_for_compressibility:
        return (TRANSONIC_WARNING.format(mach=settings.max_mach_for_compressibility),)
    return ()


def _beta_ratio(mach_from: float, mach_to: float, settings: SolverSettings) -> float:
    """beta_from / beta_to with both Mach numbers clamped."""
    return clamp_mach(mach_from, settings)[1] / clamp_mach(mach_to, settings)[1]


def rescale_axial(u_pert, mach_from: float, mach_to: float, settings: SolverSettings):
    """Axial velocity perturbation at `mach_to` from one at `mach_from` (factor beta_from^2 / beta_to^2).

    With mach_from = 0 this maps an incompressible (affine-body) perturbation to the physical one (1/beta^2).
    """
    return np.asarray(u_pert, dtype=float) * _beta_ratio(mach_from, mach_to, settings) ** 2


def rescale_lateral(v_pert, mach_from: float, mach_to: float, settings: SolverSettings):
    """Lateral (radial / cross-flow) perturbation at `mach_to` from one at `mach_from` (factor beta_from / beta_to)."""
    return np.asarray(v_pert, dtype=float) * _beta_ratio(mach_from, mach_to, settings)


def cp_from_perturbation(u_pert, v_pert_sq, v_inf: float, mach: float = 0.0):
    """Second-order pressure coefficient from dimensional perturbations.

    Cp = -2u'/V - ((1 - M^2) u'^2 + v'^2 + w'^2) / V^2 (`v_pert_sq` = v'^2 + w'^2). At M = 0 this is the exact
    incompressible Bernoulli value 1 - |V|^2/V^2 (so stagnation points give Cp = 1); the leading terms are the
    linearized -2u'/V - (v'^2 + w'^2)/V^2 of SPEC §5.3a.
    """
    u_ratio = np.asarray(u_pert, dtype=float) / v_inf
    lateral_sq = np.asarray(v_pert_sq, dtype=float) / v_inf**2
    return -2.0 * u_ratio - ((1.0 - mach**2) * u_ratio**2 + lateral_sq)


def local_mach(cp, mach: float):
    """Local Mach from the isentropic relation with p/p_inf = 1 + gamma M^2 Cp / 2 (clamped > 0)."""
    cp = np.asarray(cp, dtype=float)
    if mach <= 0.0:
        return np.zeros_like(cp)
    exponent = (GAMMA_AIR - 1.0) / GAMMA_AIR
    total_to_static_inf = 1.0 + 0.5 * (GAMMA_AIR - 1.0) * mach**2
    pressure_ratio = np.maximum(1.0 + 0.5 * GAMMA_AIR * mach**2 * cp, 1e-6)
    total_to_static = total_to_static_inf / pressure_ratio**exponent
    return np.sqrt(np.maximum(2.0 / (GAMMA_AIR - 1.0) * (total_to_static - 1.0), 0.0))


def surface_slope_angle(x: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Local meridian slope angle atan2(dr, dx) at body stations."""
    if len(x) < 2:
        return np.zeros_like(np.asarray(x, dtype=float))
    return np.arctan2(np.gradient(r), np.gradient(x))


def surface_perturbations(meridian: MeridianVelocity) -> tuple[np.ndarray, np.ndarray]:
    """(u', v') per unit V_inf on the surface, assuming the edge velocity is tangent to the body meridian."""
    slope = surface_slope_angle(meridian.x, meridian.r)
    ratio = np.asarray(meridian.velocity_ratio, dtype=float)
    return ratio * np.cos(slope) - 1.0, ratio * np.sin(slope)


def rescale_meridian(meridian: MeridianVelocity, mach_from: float, mach_to: float,
                     settings: SolverSettings) -> MeridianVelocity:
    """Edge-velocity meridian at `mach_to` from one solved at `mach_from` (Prandtl–Glauert rescaling).

    The tangential perturbation q = V - cos(slope) is scaled by a blend of the axial factor beta_from^2/beta_to^2
    and the lateral factor beta_from/beta_to, weighted geometrically by cos^2 / sin^2 of the surface slope
    (factor = axial^cos^2 * lateral^sin^2). The edge velocity stays tangent to the body, and because the blended
    factor is multiplicative in beta the rescaling composes exactly (round trips are lossless outside the
    clamped stagnation region).
    """
    slope = surface_slope_angle(meridian.x, meridian.r)
    axial_factor = float(rescale_axial(1.0, mach_from, mach_to, settings))
    lateral_factor = float(rescale_lateral(1.0, mach_from, mach_to, settings))
    factor = axial_factor ** (np.cos(slope) ** 2) * lateral_factor ** (np.sin(slope) ** 2)
    freestream_tangential = np.cos(slope)
    ratio = np.asarray(meridian.velocity_ratio, dtype=float)
    rescaled = freestream_tangential + factor * (ratio - freestream_tangential)
    return replace(meridian, velocity_ratio=np.maximum(rescaled, 0.0))


def meridian_cp(meridian: MeridianVelocity, mach: float) -> np.ndarray:
    """Surface Cp along a meridian whose velocity ratio is physical at `mach` (already clamped by the caller)."""
    u_pert, v_pert = surface_perturbations(meridian)
    return cp_from_perturbation(u_pert, v_pert**2, 1.0, mach)


def rescale_velocity_ratio(velocity_ratio, mach_from: float, mach_to: float, settings: SolverSettings):
    """Rescale an edge-velocity ratio whose perturbation is axial (e.g. fin strips) between Mach numbers."""
    ratio = np.asarray(velocity_ratio, dtype=float)
    return np.maximum(1.0 + rescale_axial(ratio - 1.0, mach_from, mach_to, settings), 0.0)
