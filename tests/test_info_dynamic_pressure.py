"""Unit tests for the "Max dynamic pressure" info item (q = ½ρv² peak over the flight)."""

from dataclasses import replace

import numpy as np
import pytest

from orkcfd.info_items import INFO_ITEMS, NOT_APPLICABLE
from orkcfd.model import COL_AIR_DENSITY, COL_VELOCITY

LABEL = "Max dynamic pressure"


def _value(analysis):
    return {item.label: item for item in INFO_ITEMS}[LABEL].compute(analysis)


def test_max_dynamic_pressure_matches_half_rho_v_squared(synthetic_analysis):
    flight = synthetic_analysis.flight
    q = 0.5 * flight.column(COL_AIR_DENSITY) * flight.column(COL_VELOCITY) ** 2
    index = int(np.nanargmax(q))
    text = _value(synthetic_analysis)
    assert text.endswith(f"at t = {flight.time[index]:.2f} s")
    assert float(text.split(" kPa")[0]) == pytest.approx(q[index] / 1000.0, abs=0.005)


def test_max_dynamic_pressure_falls_back_to_isa_density(synthetic_analysis, make_flight):
    with_column = _value(synthetic_analysis)
    without_column = _value(replace(synthetic_analysis, flight=make_flight(drop_columns=(COL_AIR_DENSITY,))))
    assert without_column == with_column   # synthetic flight density is ISA


def test_max_dynamic_pressure_not_applicable_in_steady_mode(steady_analysis):
    assert _value(steady_analysis) == NOT_APPLICABLE
