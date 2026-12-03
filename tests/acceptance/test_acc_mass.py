"""Acceptance: motor mass loss (ORIGINAL_REQUEST "Motor mass loss"; SPEC §10 row 3, §5.2b check_mass.py, §6 mass).

Drives `scripts/check_mass.py` as a subprocess; the yardstick (OpenRocket's Mass column) is read independently from
the committed reference file's raw XML.
"""
import pytest

from acc_helpers import USER_SAMPLE, WHITETAIL, WHITETAIL_BURNOUT_S, WHITETAIL_OR, databranch_column, numeric_rows, ork_xml, run_cli


def test_check_mass_default_passes_with_printed_table():
    result = run_cli(["scripts/check_mass.py"], timeout=300)
    assert result.returncode == 0, result.describe()
    rows = numeric_rows(result.stdout, min_numbers=3)
    assert len(rows) >= 20, f"expected >=20 table rows (t, ours, OpenRocket, err); got {len(rows)}\n" + result.describe()


def test_check_mass_explicit_arguments_pass():
    result = run_cli(["scripts/check_mass.py", "--ork", WHITETAIL, "--reference", WHITETAIL_OR, "--tolerance", "0.05"], timeout=300)
    assert result.returncode == 0, result.describe()


@pytest.mark.skipif(not USER_SAMPLE.exists(), reason="user's original attachment not present")
def test_check_mass_on_users_original_file():
    result = run_cli(["scripts/check_mass.py", "--ork", USER_SAMPLE, "--reference", WHITETAIL_OR], timeout=300)
    assert result.returncode == 0, result.describe()


def test_check_mass_gate_is_not_vacuous():
    """With an impossible tolerance the script must FAIL (proves it really compares every point)."""
    result = run_cli(["scripts/check_mass.py", "--tolerance", "1e-9"], timeout=300)
    assert result.returncode == 1, result.describe()


def test_reference_mass_column_decreases_launch_to_burnout():
    """Sanity of the yardstick itself (SPEC §1.3: Sim 1 0.74165 -> 0.65965 kg, burnout 2.072 s)."""
    times, mass = databranch_column(ork_xml(WHITETAIL_OR), "Mass", branch_index=0)
    assert abs(mass[0] - 0.74165) / 0.74165 < 0.01
    after_burnout = [m for t, m in zip(times, mass) if t > WHITETAIL_BURNOUT_S + 0.1]
    assert after_burnout and abs(after_burnout[0] - 0.65965) / 0.65965 < 0.01
    during_burn = [m for t, m in zip(times, mass) if t <= WHITETAIL_BURNOUT_S]
    assert all(b <= a + 1e-9 for a, b in zip(during_burn, during_burn[1:]))
