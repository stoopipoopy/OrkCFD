"""Tests for orkcfd.physics.motors: RASP parsing, impulse, propellant loss, motor lookup."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from orkcfd.model.geometry import MotorRef
from orkcfd.physics import motors
from orkcfd.physics.motors import (
    BUNDLED_MOTOR_DIR, USER_MOTOR_DIR, MotorFileError, MotorNotFoundError, ThrustCurve, find_motor, load_eng,
    normalize_designation, parse_eng, relaxed_designation,
)

# HP-H135W thrust curve as exported by OpenRocket 24.12 (SPEC §1.3).
OR_H135_TIME = [0, 0.014, 0.045, 0.104, 0.131, 0.252, 0.293, 0.387, 1.005, 1.261, 1.297, 1.324, 1.387, 1.518,
                1.595, 1.685, 1.797, 1.896, 2.072]
OR_H135_THRUST = [0, 159.81, 110.93, 144.43, 135.64, 154.31, 130.70, 149.92, 140.04, 119.17, 142.23, 109.83,
                  120.27, 110.38, 80.73, 60.41, 33.50, 14.28, 0]
OR_H135_IMPULSE = float(np.trapezoid(OR_H135_THRUST, OR_H135_TIME))
BUNDLED_H135 = BUNDLED_MOTOR_DIR / "AeroTech_HP-H135W.eng"


def _eng_text(designation="HP-H135W", manufacturer="AeroTech", time=OR_H135_TIME, thrust=OR_H135_THRUST,
              propellant=0.082, total=0.212) -> str:
    lines = ["; generated test motor", f"{designation} 29 216 0-6-10-14 {propellant} {total} {manufacturer}"]
    lines += [f"   {t:.3f} {f:.2f}   ; point" for t, f in zip(time, thrust)]
    return "\n".join(lines) + "\n"


@pytest.fixture
def h135_file(tmp_path) -> Path:
    path = tmp_path / "AeroTech_HP-H135W.eng"
    path.write_text(_eng_text(), encoding="utf-8")
    return path


@pytest.fixture
def h135(h135_file) -> ThrustCurve:
    return load_eng(h135_file)


@pytest.fixture
def isolated_dirs(tmp_path, monkeypatch):
    """Point bundled and user motor dirs at empty temp dirs so lookups only see the test's files."""
    bundled, user = tmp_path / "bundled", tmp_path / "user"
    bundled.mkdir()
    user.mkdir()
    monkeypatch.setattr(motors, "BUNDLED_MOTOR_DIR", bundled)
    monkeypatch.setattr(motors, "USER_MOTOR_DIR", user)
    return bundled, user


def _ref(designation="HP-H135W", manufacturer="AeroTech") -> MotorRef:
    return MotorRef(config_id="c", manufacturer=manufacturer, designation=designation, diameter=0.029,
                    length=0.216, delay=12.0, x_aft=1.0236, ignition_delay=0.0)


# ------------------------------------------------------------------------------------------------ parsing

def test_parse_header_and_points(h135):
    assert h135.designation == "HP-H135W"
    assert h135.manufacturer == "AeroTech"
    assert h135.diameter == pytest.approx(0.029)
    assert h135.length == pytest.approx(0.216)
    assert h135.total_mass == pytest.approx(0.212)
    assert h135.propellant_mass == pytest.approx(0.082)
    assert h135.burnout_mass == pytest.approx(0.130)
    assert h135.burn_time == pytest.approx(2.072)
    assert h135.time.size == len(OR_H135_TIME)


def test_total_impulse_matches_openrocket_curve(h135):
    assert h135.total_impulse == pytest.approx(OR_H135_IMPULSE, rel=0.02)
    assert 200.0 < h135.total_impulse < 320.0            # an "H" motor: 160–320 N·s
    assert h135.average_thrust == pytest.approx(h135.total_impulse / 2.072)


def test_missing_start_and_end_points_are_added():
    curve = parse_eng("X1 18 70 5 0.01 0.02 Test\n0.1 10\n0.5 10\n")[0]
    assert curve.time[0] == 0.0 and curve.thrust[0] == 0.0
    assert curve.thrust[-1] == 0.0 and curve.time[-1] == pytest.approx(0.5)
    assert curve.total_impulse == pytest.approx(0.5 * 10 * 0.1 + 10 * 0.4)


def test_multiple_motors_in_one_file():
    text = _eng_text("A8", "Estes", [0, 0.5], [5, 0]) + _eng_text("B6", "Estes", [0, 0.8], [6, 0])
    names = [c.designation for c in parse_eng(text)]
    assert names == ["A8", "B6"]


@pytest.mark.parametrize("text", ["", "; only comments\n", "0.1 10\n", "X1 18 70 5 a b Test\n0 1\n1 0\n",
                                  "X1 18 70 5 0.01 0.02 Test\n0.1 ten\n", "X1 18 70 5 0.01 0.02 Test\n"])
def test_malformed_files_raise(text):
    with pytest.raises(MotorFileError):
        parse_eng(text)


# ------------------------------------------------------------------------------------------------ mass loss

def test_cumulative_impulse_endpoints_and_interpolation(h135):
    assert h135.cumulative_impulse(-1.0) == 0.0
    assert h135.cumulative_impulse(0.0) == 0.0
    assert h135.cumulative_impulse(10.0) == pytest.approx(h135.total_impulse)
    t = np.linspace(0, 2.072, 2001)
    numeric = np.concatenate(([0.0], np.cumsum(0.5 * np.diff(t) * (h135.thrust_at(t)[1:] + h135.thrust_at(t)[:-1]))))
    assert np.allclose(h135.cumulative_impulse(t), numeric, atol=0.05)


def test_propellant_remaining_follows_impulse_fraction(h135):
    t = np.linspace(-0.5, 3.0, 400)
    remaining = h135.propellant_remaining(t)
    assert np.all(np.diff(remaining) <= 1e-12)                       # monotone non-increasing
    assert remaining[0] == pytest.approx(0.082)                     # before ignition: full
    assert remaining[-1] == pytest.approx(0.0, abs=1e-12)           # after burnout: empty
    mid = 1.0
    expected = 0.082 * (1 - h135.cumulative_impulse(mid) / h135.total_impulse)
    assert h135.propellant_remaining(mid) == pytest.approx(expected)
    assert isinstance(h135.propellant_remaining(mid), float)


def test_motor_mass_launch_and_burnout(h135):
    assert h135.motor_mass_at(0.0) == pytest.approx(0.212)
    assert h135.motor_mass_at(h135.burn_time) == pytest.approx(0.130)
    assert h135.motor_mass_at(np.array([0.0, 5.0])) == pytest.approx([0.212, 0.130])


def test_thrust_at_is_zero_outside_burn(h135):
    assert h135.thrust_at(-0.1) == 0.0
    assert h135.thrust_at(3.0) == 0.0
    assert h135.thrust_at(0.014) == pytest.approx(159.81)


# ------------------------------------------------------------------------------------------------ lookup

def test_designation_normalisation():
    assert normalize_designation(" hp-h135 w ") == "HP-H135W"
    assert relaxed_designation("HP-H135W") == "H135W"
    assert relaxed_designation("H100W_DMS") == "H100W"


def test_find_motor_exact_and_relaxed(isolated_dirs, tmp_path):
    bundled, user = isolated_dirs
    (bundled / "a.eng").write_text(_eng_text("H135W", "AT"), encoding="utf-8")
    (user / "b.eng").write_text(_eng_text("H100W_DMS", "Aerotech", propellant=0.121, total=0.240), encoding="utf-8")
    assert find_motor(_ref("hp-h135w", "aerotech")).designation == "H135W"       # prefix removed, alias AT
    assert find_motor(_ref("H100W_DMS", "AeroTech")).total_mass == pytest.approx(0.240)
    assert find_motor(_ref("H100W", "AeroTech")).designation == "H100W_DMS"      # suffix removed
    with pytest.raises(MotorNotFoundError):
        find_motor(_ref("H135W", "Cesaroni"))                                    # manufacturer must match


def test_find_motor_prefers_exact_match_and_search_order(isolated_dirs, tmp_path):
    bundled, user = isolated_dirs
    extra = tmp_path / "extra"
    extra.mkdir()
    (bundled / "a.eng").write_text(_eng_text("H135W", total=0.300), encoding="utf-8")
    (extra / "b.eng").write_text(_eng_text("HP-H135W", total=0.212), encoding="utf-8")
    assert find_motor(_ref("HP-H135W"), [extra]).total_mass == pytest.approx(0.212)   # exact beats relaxed
    (user / "c.eng").write_text(_eng_text("HP-H135W", total=0.250), encoding="utf-8")
    assert find_motor(_ref("HP-H135W"), [extra]).total_mass == pytest.approx(0.250)   # user dir before extra


def test_find_motor_skips_bad_files(isolated_dirs):
    bundled, _ = isolated_dirs
    (bundled / "broken.eng").write_text("garbage\n", encoding="utf-8")
    (bundled / "good.eng").write_text(_eng_text(), encoding="utf-8")
    assert find_motor(_ref()).designation == "HP-H135W"


def test_not_found_message_names_user_dir(isolated_dirs):
    with pytest.raises(MotorNotFoundError) as info:
        find_motor(_ref("Z9999"))
    message = str(info.value)
    assert "Z9999" in message and ".eng" in message
    assert str(motors.USER_MOTOR_DIR) in message


def test_user_motor_dir_default():
    assert USER_MOTOR_DIR == Path.home() / ".orkcfd" / "motors"


# ------------------------------------------------------------------------------------------------ bundled data (M1b)

@pytest.mark.skipif(not BUNDLED_H135.exists(), reason="bundled .eng files not generated yet (M1b)")
def test_bundled_h135_matches_openrocket():
    curve = load_eng(BUNDLED_H135)
    assert curve.total_impulse == pytest.approx(OR_H135_IMPULSE, rel=0.02)
    assert curve.propellant_mass == pytest.approx(0.082, abs=5e-4)
    assert curve.total_mass == pytest.approx(0.212, abs=5e-4)
    assert curve.burn_time == pytest.approx(2.072, abs=0.01)


@pytest.mark.skipif(not (BUNDLED_MOTOR_DIR / "AeroTech_H100W_DMS.eng").exists(),
                    reason="bundled .eng files not generated yet (M1b)")
def test_bundled_motors_found_for_whitetail_refs():
    assert find_motor(_ref("HP-H135W")).propellant_mass == pytest.approx(0.082, abs=5e-4)
    h100 = find_motor(_ref("H100W_DMS"))
    # SPEC §1.3 Sim 2: launch 0.79065 / burnout 0.66965 kg with dry mass 0.52965 kg
    assert h100.total_mass == pytest.approx(0.79065 - 0.52965, abs=0.005)
    assert h100.burnout_mass == pytest.approx(0.66965 - 0.52965, abs=0.005)
