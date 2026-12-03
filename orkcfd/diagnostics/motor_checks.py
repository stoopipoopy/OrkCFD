"""Motor-related checks: launch-rod exit speed and average thrust-to-weight ratio."""

from __future__ import annotations

import numpy as np

from orkcfd.atmosphere import GRAVITY
from orkcfd.diagnostics.context import DiagnosticContext, rod_exit_time
from orkcfd.model import COL_MASS, COL_THRUST, COL_VELOCITY, Finding, Severity

RAIL_EXIT_MIN_VELOCITY = 15.0   # m/s, common minimum safe rail/rod exit speed (NAR/Tripoli guidance)
THRUST_TO_WEIGHT_MIN = 5.0      # average thrust / launch weight (common amateur-rocketry guideline)


def check_rail_exit(ctx: DiagnosticContext) -> list[Finding]:
    """RAIL_EXIT_SLOW: total velocity when leaving the launch rod below the safe minimum."""
    exit_time = rod_exit_time(ctx)
    if exit_time is None or not ctx.flight.has(COL_VELOCITY):
        return []
    velocity = float(ctx.flight.at(COL_VELOCITY, exit_time))
    if velocity >= RAIL_EXIT_MIN_VELOCITY:
        return []
    return [Finding(
        "RAIL_EXIT_SLOW", Severity.WARNING, "Slow launch-rod exit",
        f"Velocity at rod exit is {velocity:.1f} m/s (t = {exit_time:.2f} s), below {RAIL_EXIT_MIN_VELOCITY:.0f} m/s. "
        "Use a longer rod/rail, a higher-thrust motor or reduce mass.", time=exit_time)]


def _average_thrust_from_curves(ctx: DiagnosticContext) -> float | None:
    """Sum over the configuration's motors of count × total impulse / burn time; None if a curve is missing."""
    motors = ctx.motors
    if not motors or any(ref.designation not in ctx.motor_curves for ref in motors):
        return None
    total = 0.0
    for ref in motors:
        curve = ctx.motor_curves[ref.designation]
        total += ref.count * curve.total_impulse / curve.burn_time
    return total


def _average_thrust_from_flight(ctx: DiagnosticContext) -> float | None:
    """Mean of the flight's positive thrust samples (fallback when no thrust curve is available)."""
    if ctx.flight is None or not ctx.flight.has(COL_THRUST):
        return None
    thrust = ctx.flight.column(COL_THRUST)
    burning = np.isfinite(thrust) & (thrust > 0.0)
    return float(np.mean(thrust[burning])) if np.any(burning) else None


def _launch_mass(ctx: DiagnosticContext) -> float | None:
    if ctx.mass_model is not None:
        return float(ctx.mass_model.mass_at(0.0))
    if ctx.flight is not None and ctx.flight.has(COL_MASS):
        return float(ctx.flight.at(COL_MASS, float(ctx.flight.time[0])))
    return None


def check_thrust_to_weight(ctx: DiagnosticContext) -> list[Finding]:
    """THRUST_TO_WEIGHT_LOW: average thrust over launch weight below the guideline."""
    thrust = _average_thrust_from_curves(ctx)
    if thrust is None:
        thrust = _average_thrust_from_flight(ctx)
    mass = _launch_mass(ctx)
    if thrust is None or not mass:
        return []
    ratio = thrust / (mass * GRAVITY)
    if ratio >= THRUST_TO_WEIGHT_MIN:
        return []
    return [Finding(
        "THRUST_TO_WEIGHT_LOW", Severity.WARNING, "Low thrust-to-weight ratio",
        f"Average thrust {thrust:.0f} N over launch weight {mass * GRAVITY:.1f} N gives {ratio:.1f}:1, below "
        f"{THRUST_TO_WEIGHT_MIN:.0f}:1.")]
