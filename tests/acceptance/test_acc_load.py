"""Acceptance: .ork input (ORIGINAL_REQUEST ".ork input"; SPEC §10 row 1, §5.1a, §6 units/frames).

Drives `scripts/check_load.py` as a subprocess and the frozen public `orkcfd.io.load_ork` API (SPEC §4.6).
"""
import hashlib

import pytest

from acc_helpers import (
    DATA_DIR, FLAWED, SOUND, USER_SAMPLE, WHITETAIL, WHITETAIL_OR,
    make_corrupt_ork, make_no_simulation_ork, run_cli,
)

ALL_FILES = [WHITETAIL, SOUND, FLAWED, WHITETAIL_OR]


def test_check_load_all_four_files_exit_zero_and_list_whitetail_sims():
    result = run_cli(["scripts/check_load.py", *ALL_FILES], timeout=180)
    assert result.returncode == 0, result.describe()
    out = result.stdout
    assert "Whitetail" in out, result.describe()
    assert "Simulation 1" in out and "Simulation 2" in out, "both whitetail simulations must be listed\n" + result.describe()
    assert "H135" in out and "H100" in out, "each simulation's motor must be listed\n" + result.describe()


def test_check_load_default_arguments_exit_zero():
    result = run_cli(["scripts/check_load.py"], timeout=180)
    assert result.returncode == 0, result.describe()
    assert "Whitetail" in result.stdout, result.describe()


@pytest.mark.skipif(not USER_SAMPLE.exists(), reason="user's original attachment not present on this machine")
def test_check_load_users_original_attachment():
    result = run_cli(["scripts/check_load.py", USER_SAMPLE], timeout=180)
    assert result.returncode == 0, result.describe()
    assert "Simulation 1" in result.stdout and "Simulation 2" in result.stdout, result.describe()


@pytest.mark.skipif(not USER_SAMPLE.exists(), reason="user's original attachment not present on this machine")
def test_committed_whitetail_is_byte_exact_copy_of_user_sample():
    digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731
    assert digest(WHITETAIL) == digest(USER_SAMPLE)


def test_check_load_corrupt_file_exits_one(tmp_path):
    result = run_cli(["scripts/check_load.py", make_corrupt_ork(tmp_path)], timeout=120)
    assert result.returncode == 1, result.describe()


def test_team_made_files_exist():
    for path in (SOUND, FLAWED, WHITETAIL_OR):
        assert path.is_file(), f"missing committed test file {path.relative_to(DATA_DIR.parent.parent)}"


# ---- frozen public API (SPEC §4.6 load_ork, §4.1/§4.2 contracts, §6 invariants) ----

def test_load_whitetail_geometry_and_simulations():
    from orkcfd.io import load_ork
    doc = load_ork(WHITETAIL)
    assert doc.rocket.name == "Whitetail"
    assert abs(doc.rocket.length - 1.0136) <= 1e-4
    assert abs(doc.rocket.reference_area - 0.0025880591) <= 1e-8
    assert len(doc.rocket.fin_sets) == 1 and doc.rocket.fin_sets[0].count == 4
    assert len(doc.rocket.motors) == 2
    assert [s.name for s in doc.simulations] == ["Simulation 1", "Simulation 2"]
    assert all(s.flight is None for s in doc.simulations), "whitetail.ork has no <databranch>"
    assert abs(doc.simulations[0].summary.max_velocity - 231.059) < 1e-3


def test_load_reference_file_has_flight_series_with_mass_and_cd():
    from orkcfd.io import load_ork
    doc = load_ork(WHITETAIL_OR)
    assert len(doc.simulations) == 2
    for sim in doc.simulations:
        assert sim.flight is not None
        assert sim.flight.has("Mass") and sim.flight.has("Drag coefficient")
    assert abs(doc.simulations[0].flight.apogee_time - 11.967) / 11.967 <= 0.02


@pytest.mark.parametrize("path", [SOUND, FLAWED], ids=["sound", "flawed"])
def test_load_team_rockets_have_simulated_flights(path):
    from orkcfd.io import load_ork
    doc = load_ork(path)
    assert doc.rocket.fin_sets, "team rockets have fins"
    assert doc.simulations and any(s.flight is not None for s in doc.simulations)


def test_load_corrupt_file_raises_value_error(tmp_path):
    from orkcfd.io import load_ork
    with pytest.raises(ValueError):
        load_ork(make_corrupt_ork(tmp_path))


def test_load_file_without_simulations(tmp_path):
    from orkcfd.io import load_ork
    doc = load_ork(make_no_simulation_ork(tmp_path))
    assert doc.simulations == []
    assert doc.rocket.name == "Whitetail"
