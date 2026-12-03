"""Mach-number checks: transonic/supersonic flight and locally supersonic surface flow at keyframes."""

from __future__ import annotations

import numpy as np

from orkcfd.diagnostics.context import DiagnosticContext, ascent_mask
from orkcfd.model import COL_MACH, Finding, Severity

TRANSONIC_MACH = 0.8    # onset of transonic drag rise / limit of linearized compressibility
SUPERSONIC_MACH = 1.2   # fully supersonic regime
CRITICAL_LOCAL_MACH = 1.0


def _max_mach(ctx: DiagnosticContext) -> tuple[float, float | None] | None:
    """(max Mach, time) over the ascent from the flight data, else over the keyframe conditions."""
    flight = ctx.flight
    if flight is not None and flight.has(COL_MACH):
        mach = np.where(ascent_mask(ctx, flight.time), flight.column(COL_MACH), np.nan)
        if np.any(np.isfinite(mach)):
            index = int(np.nanargmax(mach))
            return float(mach[index]), float(flight.time[index])
    if ctx.keyframes:
        fastest = max(ctx.keyframes, key=lambda result: result.condition.mach)
        return fastest.condition.mach, None if ctx.steady else fastest.condition.time
    return None


def check_flight_mach(ctx: DiagnosticContext) -> list[Finding]:
    """TRANSONIC for max Mach in [0.8, 1.2), SUPERSONIC for max Mach >= 1.2."""
    peak = _max_mach(ctx)
    if peak is None or peak[0] < TRANSONIC_MACH:
        return []
    mach, time = peak
    if mach >= SUPERSONIC_MACH:
        return [Finding("SUPERSONIC", Severity.WARNING, "Supersonic flight",
                        f"Maximum Mach {mach:.2f} >= {SUPERSONIC_MACH}. Shocks are not modelled; the panel-method "
                        "flow field is computed at the compressibility clamp and drag is underestimated.", time=time)]
    return [Finding("TRANSONIC", Severity.WARNING, "Transonic flight",
                    f"Maximum Mach {mach:.2f} is in the transonic range [{TRANSONIC_MACH}, {SUPERSONIC_MACH}); "
                    "drag rise and shocks are outside the linearized compressibility model.", time=time)]


def check_critical_mach(ctx: DiagnosticContext) -> list[Finding]:
    """CRITICAL_MACH: the highest local surface Mach over all keyframes reaches 1."""
    best = None
    for result in ctx.keyframes:
        for surface in result.surfaces:
            local = np.where(np.isfinite(surface.local_mach), surface.local_mach, -np.inf)
            if len(local) and (best is None or local.max() > best[0]):
                index = int(np.argmax(local))
                best = (float(local[index]), float(surface.x[index]), result.condition)
    if best is None or best[0] < CRITICAL_LOCAL_MACH:
        return []
    local_mach, x, condition = best
    return [Finding("CRITICAL_MACH", Severity.WARNING, "Locally supersonic surface flow",
                    f"Local surface Mach reaches {local_mach:.2f} at x = {x:.3f} m (freestream M {condition.mach:.2f}); "
                    "local shocks are not resolved by the panel method.",
                    time=None if ctx.steady else condition.time, x=x)]
