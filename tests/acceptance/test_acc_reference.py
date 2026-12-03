"""Acceptance: solver sanity on a published reference case (ORIGINAL_REQUEST "Solver sanity" #1; SPEC §10 row 2, §5.3d).

Drives `scripts/validate_reference.py` (2D + 3D) as a subprocess. Marked slow because the 3D solve is included.
"""
import re

import pytest

from acc_helpers import HOERNER_CD, run_cli

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def validation_run():
    return run_cli(["scripts/validate_reference.py"], timeout=900)


def test_validate_reference_exits_zero(validation_run):
    assert validation_run.returncode == 0, validation_run.describe()


def test_validate_reference_prints_published_value_and_citations(validation_run):
    out = validation_run.stdout
    assert "0.0617" in out, "Hoerner C_D reference value must be printed\n" + validation_run.describe()
    assert "Hoerner" in out and "Lamb" in out, "citations must be printed\n" + validation_run.describe()
    assert re.search(r"flat[- ]plate", out, re.I), "flat-plate baseline must be printed\n" + validation_run.describe()
    assert re.search(r"\b2D\b", out, re.I) and re.search(r"\b3D\b", out, re.I), "both modes must be reported"


def test_validate_reference_both_modes_within_20_percent(validation_run):
    """Independent re-check of the gate: some printed line mentioning the mode (2D / 3D) must carry a value other
    than 0.0617 itself that lies within +-20 % of 0.0617 (expects one table row per mode)."""
    out = validation_run.stdout
    for mode in ("2D", "3D"):
        lines = [l for l in out.splitlines() if re.search(rf"\b{mode}\b", l, re.I)]
        candidates = [float(v) for l in lines for v in re.findall(r"\b0\.\d{3,}\b", l)]
        assert any(abs(v - HOERNER_CD) / HOERNER_CD <= 0.20 for v in candidates if v != HOERNER_CD), (
            f"no {mode} C_D within 20 % of {HOERNER_CD} found in output lines: {lines}\n" + validation_run.describe()
        )
