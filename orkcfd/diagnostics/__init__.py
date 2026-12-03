"""Design diagnostics: the CHECKS registry and run_diagnostics(ctx), isolating failures of single checks.

Adding a diagnostic = write one `check_*(ctx) -> list[Finding]` function and append it to `CHECKS`.
"""

from __future__ import annotations

import logging
from typing import Callable

from orkcfd.diagnostics import fin_flutter, flow_checks, geometry_checks, mach_checks, motor_checks
from orkcfd.diagnostics import stability_check, summary_check
from orkcfd.diagnostics.context import DiagnosticContext
from orkcfd.model import Finding, Severity

logger = logging.getLogger(__name__)

Check = Callable[[DiagnosticContext], list[Finding]]

CHECKS: list[Check] = [
    geometry_checks.check_geometry_valid,
    geometry_checks.check_diameter_steps,
    geometry_checks.check_unsupported,
    stability_check.check_stability,
    motor_checks.check_rail_exit,
    motor_checks.check_thrust_to_weight,
    mach_checks.check_flight_mach,
    mach_checks.check_critical_mach,
    flow_checks.check_flow_separation,
    flow_checks.check_drag_plausible,
    flow_checks.check_bluff_base,
    fin_flutter.check_fin_flutter,
    summary_check.check_summary,
]


def _failure_finding(check: Check, error: Exception) -> Finding:
    name = getattr(check, "__name__", repr(check))
    return Finding("CHECK_FAILED", Severity.INFO, f"Diagnostic {name} could not run",
                   f"{type(error).__name__}: {error}")


def run_diagnostics(ctx: DiagnosticContext, checks: list[Check] | None = None) -> list[Finding]:
    """Run every registered check; a check that raises yields one INFO finding instead of aborting."""
    findings: list[Finding] = []
    for check in CHECKS if checks is None else checks:
        try:
            findings.extend(check(ctx))
        except Exception as error:  # noqa: BLE001 - failure isolation is the contract (SPEC §6)
            logger.exception("diagnostic check %s failed", getattr(check, "__name__", check))
            findings.append(_failure_finding(check, error))
    return findings


__all__ = ["CHECKS", "Check", "DiagnosticContext", "run_diagnostics"]
