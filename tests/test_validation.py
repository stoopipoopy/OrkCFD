"""M3d tests: spheroid reference geometry, analytic Lamb/Hoerner/flat-plate values and the validation checks (§5.3d)."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

from orkcfd.cfd import reference_bodies as ref

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "validate_reference.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("validate_reference", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_case_matches_spec_numbers():
    case = ref.SpheroidCase()
    flow = case.condition()
    assert flow.density == pytest.approx(1.225, abs=1e-3)
    assert flow.velocity == pytest.approx(34.03, abs=0.02)
    assert case.length == pytest.approx(4.29, abs=0.01)
    assert flow.density * flow.velocity * case.length / flow.dynamic_viscosity == pytest.approx(1e7, rel=1e-9)
    assert case.settings().transition_reynolds == 1e5


def test_spheroid_rocket_is_a_closed_ellipse():
    length, fineness = 4.0, 6.0
    rocket = ref.prolate_spheroid(length, fineness)
    a, b = length / 2, length / (2 * fineness)
    x = np.linspace(0.0, length, 201)
    expected = b * np.sqrt(np.clip(1.0 - ((x - a) / a) ** 2, 0.0, None))
    assert rocket.length == pytest.approx(length)
    assert rocket.reference_area == pytest.approx(math.pi * b**2)
    assert np.allclose(rocket.radius_at(x), expected, atol=1e-12)
    assert rocket.fin_sets == () and rocket.sections[-1].r_aft == 0.0


def test_lamb_solution_known_values():
    k1 = ref.lamb_axial_coefficient(6.0)
    assert k1 == pytest.approx(0.045, abs=0.001)        # Lamb's tabulated k1 for a 6:1 spheroid
    length = 6.0
    assert ref.lamb_velocity_ratio(length / 2, length, 6.0) == pytest.approx(1.0 + k1)
    assert ref.lamb_cp(np.array([0.0, length]), length, 6.0) == pytest.approx([1.0, 1.0])
    # a sphere (fineness -> 1) tends to the classic 1.5 V peak velocity
    assert 1.0 + ref.lamb_axial_coefficient(1.0001) == pytest.approx(1.5, abs=1e-3)


def test_hoerner_and_flat_plate_values():
    cd = ref.hoerner_streamlined_cd(1e7, 6.0)
    assert ref.turbulent_flat_plate_cf(1e7) == pytest.approx(0.00300, abs=2e-5)
    assert cd == pytest.approx(ref.HOERNER_CD_SPEC_QUOTED, rel=0.01)
    baseline = ref.flat_plate_baseline_cd(1e7, 6.0)
    assert baseline == pytest.approx(0.0576, rel=0.01)
    assert baseline < cd


def test_wetted_area_sphere_limit():
    assert ref.spheroid_wetted_area(2.0, 1.0001) == pytest.approx(4 * math.pi, rel=1e-3)


def _validation(cd_total: float, cp_error: float) -> ref.ModeValidation:
    return ref.ModeValidation(mode="2d", panel_count=10, max_cp_error=cp_error, cp_tolerance=0.03,
                              cd_friction=cd_total, cd_pressure=0.0, cd_total=cd_total, cd_formula=0.0613,
                              cd_spec_quoted=0.0617, seconds=0.1)


@pytest.mark.parametrize(("cd_total", "cp_error", "passed"), [
    (0.060, 0.01, True), (0.080, 0.01, False), (0.045, 0.01, False), (0.060, 0.05, False)])
def test_mode_validation_gates(cd_total, cp_error, passed):
    assert _validation(cd_total, cp_error).passed is passed


def test_validate_2d_passes():
    result = ref.validate_mode("2d")
    assert result.cp_passed, f"max |dCp| {result.max_cp_error:.4f}"
    assert result.cd_passed, f"C_D {result.cd_total:.5f}"


@pytest.mark.slow
def test_validate_3d_passes():
    result = ref.validate_mode("3d")
    assert result.cp_passed, f"max |dCp| {result.max_cp_error:.4f}"
    assert result.cd_passed, f"C_D {result.cd_total:.5f}"


def test_script_prints_table_and_flat_plate_baseline(capsys):
    exit_code = _load_script().main(["--modes", "2d"])
    out = capsys.readouterr().out
    assert exit_code == 0, out
    assert "flat-plate baseline" in out and "0.0617" in out and "Lamb" in out
    assert "no verified measured point" in out
    assert any(line.startswith("2D ") for line in out.splitlines())
