"""Static stability check: minimum/maximum margin (calibers) over the ascent after rod exit."""

from __future__ import annotations

import numpy as np

from orkcfd.diagnostics.context import DiagnosticContext, ascent_mask
from orkcfd.model import COL_STABILITY, Finding, Severity

STABILITY_LOW_CALIBERS = 1.0       # below: unstable/very marginal (common amateur-rocketry rule of thumb)
STABILITY_MARGINAL_CALIBERS = 1.5  # 1.0–1.5: marginal
STABILITY_HIGH_CALIBERS = 3.5      # above: over-stable (weathercocking)


def _margin_series(ctx: DiagnosticContext) -> tuple[np.ndarray, np.ndarray] | None:
    """(time, calibers) from the analysis, else from the flight's stability column."""
    if ctx.stability_margin is not None and len(np.atleast_1d(ctx.stability_margin[0])):
        times, margin = ctx.stability_margin
        return np.atleast_1d(np.asarray(times, dtype=float)), np.atleast_1d(np.asarray(margin, dtype=float))
    if ctx.flight is not None and ctx.flight.has(COL_STABILITY):
        return ctx.flight.time, ctx.flight.column(COL_STABILITY)
    return None


def _ascent_values(ctx: DiagnosticContext) -> tuple[np.ndarray, np.ndarray]:
    """Finite margin samples between rod exit and apogee (all samples in steady mode)."""
    series = _margin_series(ctx)
    if series is None:
        return np.zeros(0), np.zeros(0)
    times, margin = series
    keep = ascent_mask(ctx, times, from_rod_exit=True) & np.isfinite(margin)
    return times[keep], margin[keep]


def check_stability(ctx: DiagnosticContext) -> list[Finding]:
    """STABILITY_LOW / STABILITY_MARGINAL (minimum margin) and STABILITY_HIGH (maximum margin)."""
    times, margin = _ascent_values(ctx)
    if len(margin) == 0:
        return []
    where = "at launch mass (steady mode)" if ctx.steady else "over the ascent after rod exit"
    findings = []
    low = int(np.argmin(margin))
    low_time = None if ctx.steady else float(times[low])
    if margin[low] < STABILITY_LOW_CALIBERS:
        findings.append(Finding(
            "STABILITY_LOW", Severity.ERROR, "Stability margin too low",
            f"Minimum margin {margin[low]:.2f} cal {where} is below {STABILITY_LOW_CALIBERS:.1f} cal. "
            "Move the CG forward (nose weight) or the CP aft (larger or more rearward fins).", time=low_time))
    elif margin[low] < STABILITY_MARGINAL_CALIBERS:
        findings.append(Finding(
            "STABILITY_MARGINAL", Severity.WARNING, "Marginal stability",
            f"Minimum margin {margin[low]:.2f} cal {where} is between {STABILITY_LOW_CALIBERS:.1f} and "
            f"{STABILITY_MARGINAL_CALIBERS:.1f} cal.", time=low_time))
    high = int(np.argmax(margin))
    if margin[high] > STABILITY_HIGH_CALIBERS:
        findings.append(Finding(
            "STABILITY_HIGH", Severity.WARNING, "Over-stable design",
            f"Maximum margin {margin[high]:.2f} cal {where} exceeds {STABILITY_HIGH_CALIBERS:.1f} cal; the rocket "
            "may weathercock strongly into the wind.", time=None if ctx.steady else float(times[high])))
    return findings
