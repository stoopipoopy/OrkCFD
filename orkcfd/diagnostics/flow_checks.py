"""Flow checks from the CFD keyframes: boundary-layer/boattail separation and base-drag dominance."""

from __future__ import annotations

import numpy as np

from orkcfd.diagnostics.context import DiagnosticContext
from orkcfd.model import Finding, FlowResult, Severity

SEPARATION_TOLERANCE_RADII = 0.02   # separation flags this close to the wake start count as the base corner
BLUFF_BASE_FRACTION = 0.35          # cd_base / cd_total above this at max q => base drag dominates


def _first_separation(result: FlowResult) -> float | None:
    """Most upstream separated surface station (x) ahead of the wake start, over all surfaces."""
    limit = result.wake.x_start - SEPARATION_TOLERANCE_RADII * max(result.wake.r_start, 1e-6)
    candidates = [surface.x[np.asarray(surface.separated, dtype=bool) & (surface.x < limit)]
                  for surface in result.surfaces]
    upstream = np.concatenate(candidates) if candidates else np.zeros(0)
    return float(upstream.min()) if len(upstream) else None


def _separation_finding(result: FlowResult, x: float, steady: bool) -> Finding:
    return Finding("FLOW_SEPARATION", Severity.WARNING, "Boundary-layer separation on the body",
                   f"The boundary layer separates at x = {x:.3f} m ahead of the base (t = {result.condition.time:.2f} s, "
                   f"M {result.condition.mach:.2f}); expect extra pressure drag. Smooth the contour there.",
                   time=None if steady else result.condition.time, x=x)


def _boattail_finding(result: FlowResult, steady: bool) -> Finding:
    wake = result.wake
    return Finding("FLOW_SEPARATION", Severity.WARNING, "Flow separates at the boattail",
                   f"The boattail is too steep for attached flow: the modelled wake starts at the boattail start "
                   f"(x = {wake.x_start:.3f} m, r = {wake.r_start * 1000:.1f} mm). Use a longer, shallower boattail "
                   "(half-angle below about 10°).", time=None if steady else result.condition.time, x=wake.x_start)


def check_flow_separation(ctx: DiagnosticContext) -> list[Finding]:
    """FLOW_SEPARATION: earliest keyframe with separation upstream of the wake, and/or a boattail wake."""
    findings = []
    for result in ctx.keyframes:
        x = _first_separation(result)
        if x is not None:
            findings.append(_separation_finding(result, x, ctx.steady))
            break
    boattail = next((result for result in ctx.keyframes if result.wake.separated_from == "boattail"), None)
    if boattail is not None:
        findings.append(_boattail_finding(boattail, ctx.steady))
    return findings


def check_drag_plausible(ctx: DiagnosticContext) -> list[Finding]:
    """CFD_DRAG_IMPLAUSIBLE: a keyframe or Cd-series total drag coefficient that is non-finite or not positive."""
    samples = [(result.condition.time, result.drag.cd_total) for result in ctx.keyframes]
    if ctx.cd is not None:
        samples += zip(np.atleast_1d(ctx.cd.time).tolist(), np.atleast_1d(ctx.cd.cd_cfd).tolist())
    bad = [(time, cd) for time, cd in samples if not np.isfinite(cd) or cd <= 0.0]
    if not bad:
        return []
    time, cd = bad[0]
    return [Finding("CFD_DRAG_IMPLAUSIBLE", Severity.WARNING, "Implausible CFD drag coefficient",
                    f"{len(bad)} CFD sample(s) have a non-positive or invalid total Cd (first: Cd = {cd:.3f} at "
                    f"t = {time:.2f} s). The geometry is probably outside the panel method's validity; treat the "
                    "drag results and drag-based diagnostics with caution.", time=None if ctx.steady else time)]


def check_bluff_base(ctx: DiagnosticContext) -> list[Finding]:
    """BLUFF_BASE: base drag above the threshold fraction of total drag at the max-q keyframe.

    A non-positive total Cd cannot be judged here; it is reported by `check_drag_plausible`.
    """
    if not ctx.keyframes:
        return []
    max_q = max(ctx.keyframes, key=lambda result: result.condition.dynamic_pressure)
    total = max_q.drag.cd_total
    if total <= 0.0 or max_q.drag.cd_base / total <= BLUFF_BASE_FRACTION:
        return []
    fraction = max_q.drag.cd_base / total
    return [Finding("BLUFF_BASE", Severity.WARNING, "Base drag dominates",
                    f"Base drag is {fraction:.0%} of the total Cd {total:.3f} at maximum dynamic pressure "
                    f"(t = {max_q.condition.time:.2f} s). A gentle boattail would reduce it.",
                    time=None if ctx.steady else max_q.condition.time)]
