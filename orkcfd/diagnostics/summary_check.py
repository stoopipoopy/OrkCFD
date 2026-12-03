"""Summary consistency check: the file's stored <flightdata> summary vs the flight series actually used."""

from __future__ import annotations

import numpy as np

from orkcfd.diagnostics.context import DiagnosticContext
from orkcfd.model import COL_ALTITUDE, COL_VELOCITY, Finding, FlightSeries, Severity

SUMMARY_TOLERANCE = 0.05   # relative difference above which the stored summary is considered stale


def _used_values(flight: FlightSeries) -> dict[str, float | None]:
    """Max velocity, max altitude and time to apogee of the flight series."""
    def column_max(col: str) -> float | None:
        if not flight.has(col):
            return None
        values = flight.column(col)
        return float(np.nanmax(values)) if np.any(np.isfinite(values)) else None
    apogee = flight.apogee_time if (flight.event_time("apogee") is not None or flight.has(COL_ALTITUDE)) else None
    return {"max velocity": column_max(COL_VELOCITY), "max altitude": column_max(COL_ALTITUDE),
            "time to apogee": apogee}


def _mismatches(ctx: DiagnosticContext) -> list[str]:
    summary = ctx.simulation.summary
    stored = {"max velocity": (summary.max_velocity, "m/s"), "max altitude": (summary.max_altitude, "m"),
              "time to apogee": (summary.time_to_apogee, "s")}
    used = _used_values(ctx.flight)
    lines = []
    for name, (stored_value, unit) in stored.items():
        used_value = used[name]
        if stored_value is None or used_value is None or stored_value == 0.0:
            continue
        difference = (used_value - stored_value) / abs(stored_value)
        if abs(difference) > SUMMARY_TOLERANCE:
            lines.append(f"{name}: summary {stored_value:.2f} {unit} vs used {used_value:.2f} {unit} ({difference:+.1%})")
    return lines


def check_summary(ctx: DiagnosticContext) -> list[Finding]:
    """SUMMARY_MISMATCH: any compared quantity differs by more than 5 % from the stored summary."""
    if ctx.flight is None or ctx.simulation is None or ctx.simulation.summary is None:
        return []
    lines = _mismatches(ctx)
    if not lines:
        return []
    source = f" ({ctx.flight_source})" if ctx.flight_source else ""
    return [Finding("SUMMARY_MISMATCH", Severity.WARNING, "Stored simulation summary is stale",
                    f"The file's summary for '{ctx.simulation.name}' differs from the flight data used{source}: "
                    + "; ".join(lines) + ". Re-run the simulation in OpenRocket to refresh it.")]
