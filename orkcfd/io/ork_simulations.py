"""Parse .ork <simulations>: launch conditions, <flightdata> summary and the first <databranch> time series."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET

import numpy as np

from orkcfd.io.ork_values import attr_float, child_float, child_optional_float, child_text
from orkcfd.model.flight import (
    COL_ALTITUDE,
    COL_TIME,
    COL_VELOCITY,
    FlightEvent,
    FlightSeries,
    LaunchConditions,
    SimulationInfo,
    SimulationSummary,
    normalize_column_name,
)

# Columns without which a trajectory is unusable; such branches are treated as "no flight data".
REQUIRED_COLUMNS = (COL_TIME, COL_ALTITUDE, COL_VELOCITY)

_DEFAULT_ROD_LENGTH = 1.0      # OpenRocket defaults used when a value is missing
_DEFAULT_TIME_STEP = 0.05
_DEFAULT_MAX_TIME = 1200.0


def parse_simulations(root: ET.Element) -> tuple[list[SimulationInfo], list[str]]:
    """All simulations of the document (empty when there is no <simulations>) and parse warnings."""
    warnings: list[str] = []
    simulations = [_simulation(element, index, warnings)
                   for index, element in enumerate(root.findall("simulations/simulation"), start=1)]
    return simulations, warnings


def _simulation(element: ET.Element, index: int, warnings: list[str]) -> SimulationInfo:
    name = child_text(element, "name") or f"Simulation {index}"
    conditions = element.find("conditions")
    if conditions is None:
        conditions = ET.Element("conditions")
    return SimulationInfo(
        name=name, config_id=child_text(conditions, "configid") or None,
        status=element.get("status", ""), conditions=_launch_conditions(conditions),
        summary=_summary(element.find("flightdata")),
        flight=_first_databranch(element, name, warnings),
    )


def _launch_conditions(conditions: ET.Element) -> LaunchConditions:
    """Launch conditions; rod angle/direction are stored in degrees, wind direction in radians."""
    wind_speed = child_optional_float(conditions, "windaverage")
    if wind_speed is None:
        wind_speed = child_float(conditions, "wind/speed")
    atmosphere = conditions.find("atmosphere")
    is_custom_atmosphere = atmosphere is not None and atmosphere.get("model", "isa").lower() != "isa"
    return LaunchConditions(
        rod_length=child_float(conditions, "launchrodlength", _DEFAULT_ROD_LENGTH),
        rod_angle=math.radians(child_float(conditions, "launchrodangle")),
        rod_direction=math.radians(child_float(conditions, "launchroddirection")),
        wind_speed=wind_speed, wind_direction=child_float(conditions, "winddirection"),
        launch_altitude=child_float(conditions, "launchaltitude"),
        base_temperature=child_optional_float(atmosphere, "basetemperature") if is_custom_atmosphere else None,
        base_pressure=child_optional_float(atmosphere, "basepressure") if is_custom_atmosphere else None,
        time_step=child_float(conditions, "timestep", _DEFAULT_TIME_STEP),
        max_time=child_float(conditions, "maxtime", _DEFAULT_MAX_TIME),
    )


def _summary(flightdata: ET.Element | None) -> SimulationSummary | None:
    if flightdata is None:
        return None
    return SimulationSummary(
        max_altitude=attr_float(flightdata, "maxaltitude"), max_velocity=attr_float(flightdata, "maxvelocity"),
        max_mach=attr_float(flightdata, "maxmach"), time_to_apogee=attr_float(flightdata, "timetoapogee"),
        flight_time=attr_float(flightdata, "flighttime"),
    )


def _first_databranch(simulation: ET.Element, name: str, warnings: list[str]) -> FlightSeries | None:
    """FlightSeries from databranch[0]; extra branches (other stages) are ignored with a warning."""
    branches = simulation.findall("flightdata/databranch")
    if not branches:
        return None
    if len(branches) > 1:
        warnings.append(f"{name}: {len(branches) - 1} extra data branch(es) ignored (multi-stage not supported)")
    return _flight_series(branches[0], name, warnings)


def _flight_series(branch: ET.Element, name: str, warnings: list[str]) -> FlightSeries | None:
    column_names = [c.strip() for c in branch.get("types", "").split(",") if c.strip()]
    present = {normalize_column_name(col) for col in column_names}
    missing = [col for col in REQUIRED_COLUMNS if normalize_column_name(col) not in present]
    if missing:
        warnings.append(f"{name}: flight data ignored, missing column(s) {', '.join(missing)}")
        return None
    rows = _datapoint_rows(branch, len(column_names), name, warnings)
    if not rows:
        warnings.append(f"{name}: data branch has no usable data points")
        return None
    values = np.array(rows, dtype=np.float64)
    columns = {column: values[:, index] for index, column in enumerate(column_names)}
    events = tuple(_events(branch))
    return FlightSeries(columns=columns, events=events, source="file")


def _datapoint_rows(branch: ET.Element, width: int, name: str, warnings: list[str]) -> list[list[float]]:
    rows, skipped = [], 0
    for point in branch.findall("datapoint"):
        fields = (point.text or "").split(",")
        if len(fields) != width:
            skipped += 1
            continue
        rows.append([_to_float(field) for field in fields])
    if skipped:
        warnings.append(f"{name}: {skipped} malformed data point(s) skipped")
    return rows


def _to_float(text: str) -> float:
    try:
        return float(text)
    except ValueError:
        return math.nan


def _events(branch: ET.Element) -> list[FlightEvent]:
    events = []
    for event in branch.findall("event"):
        time = attr_float(event, "time")
        if time is not None and event.get("type"):
            events.append(FlightEvent(time=time, kind=event.get("type")))
    return events
