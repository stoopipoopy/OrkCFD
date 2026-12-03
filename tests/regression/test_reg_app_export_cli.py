"""Regression (Gate 2, shard C-APP): export CLI must reject bad arguments up front with a usage error (exit 2).

Before the fix, `--times nan` crashed with a traceback inside the timeline (int(NaN)), and `--quantities foo`
ran the full (slow) analysis and then crashed in MainWindow.set_field_quantity; `--modes` was already validated.
"""

from __future__ import annotations

import pytest

from orkcfd.export import parse_args


@pytest.mark.parametrize("times", ["nan", "1,nan,3", "inf", "1,-inf"])
def test_non_finite_times_are_a_usage_error(times):
    with pytest.raises(SystemExit) as excinfo:
        parse_args(["rocket.ork", "--times", times])
    assert excinfo.value.code == 2


def test_unknown_quantity_is_a_usage_error():
    with pytest.raises(SystemExit) as excinfo:
        parse_args(["rocket.ork", "--quantities", "speed,foo"])
    assert excinfo.value.code == 2


def test_valid_arguments_still_parse():
    options = parse_args(["rocket.ork", "--times", "1.0,2.5", "--quantities", "speed,pressure,cp,mach",
                          "--modes", "2d,3d"])
    assert options.times == (1.0, 2.5)
    assert options.quantities == ("speed", "pressure", "cp", "mach")
