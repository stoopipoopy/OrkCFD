"""Geometry checks: forward-facing diameter steps, invalid dimensions and unsupported components."""

from __future__ import annotations

from orkcfd.diagnostics.context import DiagnosticContext
from orkcfd.model import Finding, Severity

DIAMETER_STEP_FRACTION = 0.03   # forward-facing radius jump above 3 % of the larger radius


def check_diameter_steps(ctx: DiagnosticContext) -> list[Finding]:
    """DIAMETER_STEP: an aft section starts noticeably wider than the section ahead of it ends."""
    findings = []
    sections = ctx.rocket.sections
    for fore, aft in zip(sections, sections[1:]):
        if aft.r_fore <= 0.0 or (aft.r_fore - fore.r_aft) / aft.r_fore <= DIAMETER_STEP_FRACTION:
            continue
        findings.append(Finding(
            "DIAMETER_STEP", Severity.WARNING, "Forward-facing diameter step",
            f"Radius jumps from {fore.r_aft * 1000:.1f} mm ({fore.name}) to {aft.r_fore * 1000:.1f} mm ({aft.name}) "
            f"at x = {aft.x_start:.3f} m; add a transition to avoid a pressure-drag step.", x=aft.x_start))
    return findings


def _invalid_dimensions(ctx: DiagnosticContext) -> list[str]:
    """Human-readable descriptions of zero/negative lengths and fins without area."""
    rocket = ctx.rocket
    problems = [] if rocket.sections else ["the rocket has no body sections"]
    problems += [f"{s.name}: length {s.length:.4f} m" for s in rocket.sections if s.length <= 0.0]
    problems += [f"{s.name}: negative radius" for s in rocket.sections if min(s.r_fore, s.r_aft) < 0.0]
    problems += [f"{f.name}: fin has no area" for f in rocket.fin_sets if f.planform_area <= 0.0 or f.span <= 0.0]
    problems += [f"{f.name}: thickness {f.thickness:.4f} m" for f in rocket.fin_sets if f.thickness <= 0.0]
    return problems


def check_geometry_valid(ctx: DiagnosticContext) -> list[Finding]:
    """GEOMETRY_INVALID: one ERROR per invalid dimension."""
    return [Finding("GEOMETRY_INVALID", Severity.ERROR, "Invalid geometry", problem)
            for problem in _invalid_dimensions(ctx)]


def check_unsupported(ctx: DiagnosticContext) -> list[Finding]:
    """UNSUPPORTED_COMPONENT: components that were parsed but excluded from the analysis."""
    return [Finding("UNSUPPORTED_COMPONENT", Severity.INFO, "Unsupported component ignored",
                    f"{name} is not modelled by OrkCFD (excluded from mass and CFD).")
            for name in ctx.rocket.unsupported]
