"""Tests for the OpenRocket bridge (M1b): committed reference data, RASP export format and the subprocess runner.

The reference-data tests read the XML directly so they do not depend on the M1a parser. Live tests that start
OpenRocket are marked `openrocket` and skip automatically when OpenRocket 24.12+ or JPype is absent.
"""

from __future__ import annotations

import re
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
import pytest

from orkcfd.io import openrocket_bridge as bridge
from orkcfd.model import AnalysisCancelled

REPO_ROOT = Path(__file__).resolve().parents[1]
REFERENCE_ORK = REPO_ROOT / "tests" / "data" / "whitetail_openrocket.ork"
WHITETAIL_ORK = REPO_ROOT / "tests" / "data" / "whitetail.ork"
MOTOR_DIR = REPO_ROOT / "orkcfd" / "data" / "motors"
SLEEPER = [sys.executable, "-c", "import time; time.sleep(60)"]

SIM1_SUMMARY_MAX_VELOCITY = 231.059   # whitetail.ork <flightdata maxvelocity>, written by the user's OpenRocket
SIM1_SUMMARY_APOGEE_TIME = 11.967


# ---------------------------------------------------------------------------------------------------------------
# Helpers: read databranches straight from the XML
# ---------------------------------------------------------------------------------------------------------------

def _read_ork_root(path: Path) -> ET.Element:
    with zipfile.ZipFile(path) as archive:
        return ET.fromstring(archive.read("rocket.ork"))


def _branch_columns(branch: ET.Element) -> dict[str, np.ndarray]:
    names = branch.get("types").split(",")
    rows = [[float(value) for value in point.text.split(",")] for point in branch.findall("datapoint")]
    table = np.array(rows, dtype=float)
    return {name: table[:, index] for index, name in enumerate(names)}


def _branch_events(branch: ET.Element) -> dict[str, float]:
    events: dict[str, float] = {}
    for event in branch.findall("event"):
        events.setdefault(event.get("type"), float(event.get("time")))
    return events


@pytest.fixture(scope="module")
def reference_branches() -> list[ET.Element]:
    root = _read_ork_root(REFERENCE_ORK)
    return [sim.find("flightdata/databranch") for sim in root.iter("simulation")]


# ---------------------------------------------------------------------------------------------------------------
# Committed reference data
# ---------------------------------------------------------------------------------------------------------------

def test_reference_file_has_two_simulated_databranches(reference_branches):
    assert len(reference_branches) == 2
    for branch in reference_branches:
        assert branch is not None
        columns = _branch_columns(branch)
        for name in ("Time", "Mass", "Motor mass", "Drag coefficient", "Total velocity", "Reference area"):
            assert name in columns
        assert len(columns["Time"]) > 100


def test_reference_sim1_provenance_matches_original_summary(reference_branches):
    columns = _branch_columns(reference_branches[0])
    max_velocity = np.nanmax(columns["Total velocity"])
    apogee_time = _branch_events(reference_branches[0])["apogee"]
    assert max_velocity == pytest.approx(SIM1_SUMMARY_MAX_VELOCITY, rel=0.02)
    assert apogee_time == pytest.approx(SIM1_SUMMARY_APOGEE_TIME, rel=0.02)


def test_reference_sim1_mass_drops_by_propellant_during_burn(reference_branches):
    columns = _branch_columns(reference_branches[0])
    burnout = _branch_events(reference_branches[0])["burnout"]
    mass_launch = columns["Mass"][0]
    mass_burnout = np.interp(burnout, columns["Time"], columns["Mass"])
    assert mass_launch == pytest.approx(0.74165, abs=0.002)
    assert mass_launch - mass_burnout == pytest.approx(0.082, abs=0.002)   # HP-H135W propellant


def test_reference_columns_are_rounded_to_three_decimals(reference_branches):
    """OpenRocket saves datapoints with 3 decimals, so 'Reference area' 0.0025881 m² is stored as 0.003."""
    columns = _branch_columns(reference_branches[0])
    assert np.nanmedian(columns["Reference area"]) == pytest.approx(round(np.pi * 0.028702**2, 3))
    assert np.nanmedian(columns["Reference length"]) == pytest.approx(2 * 0.028702, abs=5e-4)


# ---------------------------------------------------------------------------------------------------------------
# RASP .eng export
# ---------------------------------------------------------------------------------------------------------------

def _eng_header_and_points(path: Path) -> tuple[list[str], np.ndarray]:
    lines = [line.strip() for line in path.read_text().splitlines()]
    data = [line for line in lines if line and not line.startswith(";")]
    points = np.array([[float(v) for v in line.split()] for line in data[1:]])
    return data[0].split(), points


@pytest.mark.parametrize("file_name, designation, diameter_mm, total_kg", [
    ("AeroTech_HP-H135W.eng", "HP-H135W", 29.0, 0.212),
    ("AeroTech_H100W_DMS.eng", "H100W_DMS", 38.0, 0.261),
])
def test_committed_eng_files_have_rasp_header(file_name, designation, diameter_mm, total_kg):
    header, points = _eng_header_and_points(MOTOR_DIR / file_name)
    assert len(header) == 7
    assert header[0] == designation and header[6] == "AeroTech"
    assert float(header[1]) == pytest.approx(diameter_mm)
    assert re.fullmatch(r"P|\d+(-\d+)*", header[3])
    assert float(header[5]) == pytest.approx(total_kg, abs=1e-3)
    assert 0 < float(header[4]) < float(header[5])
    assert np.all(np.diff(points[:, 0]) > 0) and points[-1, 1] == 0.0


def test_hp_h135w_curve_matches_openrocket_points():
    _, points = _eng_header_and_points(MOTOR_DIR / "AeroTech_HP-H135W.eng")
    assert points[0] == pytest.approx([0.014, 159.81], abs=0.01)
    assert points[-1, 0] == pytest.approx(2.072)
    impulse = np.trapezoid(np.r_[0.0, points[:, 1]], np.r_[0.0, points[:, 0]])
    assert impulse == pytest.approx(240.0, rel=0.05)   # H-class, OR curve integrates to ~240 N·s


def test_format_rasp_appends_zero_thrust_and_formats_header():
    record = {"designation": "F 50T", "manufacturer": "Cesaroni Technology", "diameter": 0.029, "length": 0.098,
              "delays": [4.0, 6.0, float("nan")], "launch_mass": 0.1, "burnout_mass": 0.06,
              "time": [0.0, 0.5, 1.0], "thrust": [0.0, 60.0, 30.0], "comment": "test"}
    lines = bridge.format_rasp(record).splitlines()
    assert lines[1] == "F_50T 29 98 4-6 0.04000 0.10000 Cesaroni_Technology"
    assert lines[-2].split() == ["1.0000", "0.000"]


def test_format_delays_plugged_when_empty():
    assert bridge.format_delays([]) == "P"
    assert bridge.format_delays([-1.0]) == "P"
    assert bridge.format_delays([0.0, 6.0, 10.0]) == "0-6-10"


def test_eng_file_name_sanitises():
    assert bridge.eng_file_name("AeroTech", "HP-H135W") == "AeroTech_HP-H135W.eng"
    assert bridge.eng_file_name("Cesaroni Technology", "F50/T") == "Cesaroni_Technology_F50_T.eng"


# ---------------------------------------------------------------------------------------------------------------
# Locating OpenRocket, lazy import, subprocess runner
# ---------------------------------------------------------------------------------------------------------------

def test_module_import_does_not_import_jpype():
    code = "import sys, orkcfd.io.openrocket_bridge; print('jpype' in sys.modules)"
    output = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert output.strip() == "False"


def test_find_openrocket_none_when_configured_jar_missing(monkeypatch, tmp_path):
    monkeypatch.setenv(bridge.JAR_ENV, str(tmp_path / "missing.jar"))
    assert bridge.find_openrocket() is None


def test_run_subprocess_kills_on_cancel():
    started = time.monotonic()
    with pytest.raises(AnalysisCancelled):
        bridge.run_subprocess(SLEEPER, cancel=lambda: time.monotonic() - started > 0.5, timeout=60)
    assert time.monotonic() - started < 5


def test_run_subprocess_kills_on_timeout():
    started = time.monotonic()
    with pytest.raises(bridge.BridgeError, match="timed out"):
        bridge.run_subprocess(SLEEPER, cancel=None, timeout=0.6)
    assert time.monotonic() - started < 5


def test_run_subprocess_returns_exit_code_and_output_tail():
    code, tail = bridge.run_subprocess([sys.executable, "-c", "print('hello'); raise SystemExit(4)"], None, 30)
    assert code == 4 and "hello" in tail


def test_run_bridge_reports_bad_arguments():
    with pytest.raises(bridge.BridgeError, match="exited with code 2"):
        bridge.run_bridge(["no-such-command"], cancel=None, timeout=60)


def test_run_bridge_unsupported_when_openrocket_missing(monkeypatch, tmp_path):
    monkeypatch.setenv(bridge.JAR_ENV, str(tmp_path / "missing.jar"))
    with pytest.raises(bridge.UnsupportedOpenRocketError, match="24.12"):
        bridge.run_bridge(["simulate", str(WHITETAIL_ORK), str(tmp_path / "out.ork")], cancel=None, timeout=60)


# ---------------------------------------------------------------------------------------------------------------
# Live OpenRocket (skipped when absent)
# ---------------------------------------------------------------------------------------------------------------

@pytest.mark.openrocket
def test_live_simulate_writes_databranches(tmp_path):
    destination = tmp_path / "whitetail_sim.ork"
    bridge.run_bridge(["simulate", str(WHITETAIL_ORK), str(destination)], cancel=None)
    root = _read_ork_root(destination)
    branches = [sim.find("flightdata/databranch") for sim in root.iter("simulation")]
    assert len(branches) == 2 and all(branch is not None for branch in branches)
    max_velocity = np.nanmax(_branch_columns(branches[0])["Total velocity"])
    assert max_velocity == pytest.approx(SIM1_SUMMARY_MAX_VELOCITY, rel=0.02)


@pytest.mark.openrocket
def test_live_motors_export_matches_committed_files(tmp_path):
    bridge.run_bridge(["motors", str(WHITETAIL_ORK), str(tmp_path)], cancel=None)
    written = sorted(path.name for path in tmp_path.glob("*.eng"))
    assert written == ["AeroTech_H100W_DMS.eng", "AeroTech_HP-H135W.eng"]
    for name in written:
        assert (tmp_path / name).read_text() == (MOTOR_DIR / name).read_text()
