"""Acceptance: flawed vs sound design diagnostics (ORIGINAL_REQUEST "Rocket information" #2; SPEC §10 row 5, §5.4c).

Drives `scripts/check_diagnostics.py` as a subprocess (two 2D flight analyses; marked slow).
"""
import pytest

from acc_helpers import run_cli

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def diagnostics_run():
    return run_cli(["scripts/check_diagnostics.py"], timeout=900)


def test_check_diagnostics_exits_zero(diagnostics_run):
    assert diagnostics_run.returncode == 0, diagnostics_run.describe()


def test_flawed_rocket_reports_stability_low(diagnostics_run):
    assert "STABILITY_LOW" in diagnostics_run.stdout, diagnostics_run.describe()


def test_both_rockets_are_reported(diagnostics_run):
    low = diagnostics_run.stdout.lower()
    assert "sound" in low and "flawed" in low, diagnostics_run.describe()
