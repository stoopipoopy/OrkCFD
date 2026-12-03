"""Tests for the team-made test rockets (SPEC §5.1c): committed OpenRocket flight data meets the design targets.

The committed `tests/data/{sound,flawed}_rocket.ork` files are built by `scripts/make_test_rockets.py` from the
hand-authored XML in `tests/data/team_rockets/`. These tests read OpenRocket's own databranch directly (no
dependency on the orkcfd parser), check the stability / rail-exit / flight targets, check that every intended
flaw is present in the flawed design (and absent from the sound one), and that each committed .ork was built from
its current XML source. A slow OpenRocket test rebuilds both rockets from source to prove reproducibility.
"""

from __future__ import annotations

import importlib.util
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "tests" / "data"
SOURCE_DIR = DATA_DIR / "team_rockets"
ROCKETS = ("sound_rocket", "flawed_rocket")


def _load_builder():
    """Import scripts/make_test_rockets.py (scripts/ is not a package)."""
    spec = importlib.util.spec_from_file_location("make_test_rockets", REPO_ROOT / "scripts" / "make_test_rockets.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolve annotations through sys.modules
    spec.loader.exec_module(module)
    return module


builder = _load_builder()


@pytest.fixture(scope="module")
def metrics():
    return {name: builder.flight_metrics(DATA_DIR / f"{name}.ork") for name in ROCKETS}


def _source_root(name: str) -> ET.Element:
    return ET.parse(SOURCE_DIR / f"{name}.xml").getroot()


def _committed_root(name: str) -> ET.Element:
    return builder.read_ork_root(DATA_DIR / f"{name}.ork")


def _float(root: ET.Element, path: str) -> float:
    return float(root.find(path).text.split()[-1])


# ---- committed flight data ---------------------------------------------------------------------------------------

@pytest.mark.parametrize("name", ROCKETS)
def test_committed_file_has_openrocket_flight_data(name):
    columns, events = builder.read_databranch(DATA_DIR / f"{name}.ork")
    for column in ("Time", "Altitude", "Total velocity", "Mass", "Stability margin calibers", "Drag coefficient"):
        assert column in columns, f"{name}: databranch lacks {column!r}"
    assert len(columns["Time"]) > 100
    assert {"launchrod", "burnout", "apogee"} <= set(events)


def test_sound_rocket_margin_within_1_3_to_2_8_calibers(metrics):
    sound = metrics["sound_rocket"]
    assert 1.3 <= sound.min_ascent_margin
    assert sound.max_ascent_margin <= 2.8


def test_sound_rocket_leaves_rail_at_15_m_s_or_faster(metrics):
    assert metrics["sound_rocket"].rail_exit_velocity >= 15.0


def test_flawed_rocket_minimum_margin_within_0_3_to_0_8_calibers(metrics):
    flawed = metrics["flawed_rocket"]
    assert 0.3 <= flawed.min_ascent_margin <= 0.8
    assert flawed.min_ascent_margin < metrics["sound_rocket"].min_ascent_margin


def test_flawed_rocket_leaves_rail_slower_than_15_m_s(metrics):
    assert metrics["flawed_rocket"].rail_exit_velocity < 15.0


@pytest.mark.parametrize("name", ROCKETS)
def test_rocket_flies_sensibly(metrics, name):
    flight = metrics[name]
    assert flight.apogee_time > flight.burnout_time
    assert flight.apogee_altitude > 50.0
    assert not flight.event_kinds & {"tumble", "simabort"}


@pytest.mark.parametrize("name", ROCKETS)
def test_builder_reports_no_missed_targets(metrics, name):
    assert builder.target_failures(name, metrics[name]) == []


# ---- design content --------------------------------------------------------------------------------------------

def test_flawed_design_contains_every_intended_flaw():
    root = _source_root("flawed_rocket")
    fins = root.find(".//trapezoidfinset")
    assert "balsa" in fins.find("material").text.lower()
    assert _float(fins, "thickness") == pytest.approx(0.001)
    assert _float(fins, "axialoffset") < -0.05, "fins moved forward of the tube end"
    assert root.find(".//masscomponent/mass") is not None, "ballast mass component"
    boattail = root.find(".//transition")
    assert _float(boattail, "length") == pytest.approx(0.015)
    assert _float(boattail, "aftradius") == pytest.approx(0.016)


def test_sound_design_has_none_of_the_flaws():
    root = _source_root("sound_rocket")
    fins = root.find(".//trapezoidfinset")
    assert "plywood" in fins.find("material").text.lower()
    assert _float(fins, "thickness") == pytest.approx(0.0048)
    assert root.find(".//masscomponent") is None
    assert root.find(".//transition") is None


@pytest.mark.parametrize("name", ROCKETS)
def test_shared_airframe_and_motor(name):
    root = _source_root(name)
    assert _float(root, ".//nosecone/length") == pytest.approx(0.15)
    assert root.find(".//nosecone/shape").text == "ogive"
    assert _float(root, ".//bodytube/radius") == pytest.approx(0.0287)
    assert root.find(".//innertube//motor/designation").text == "HP-H135W"
    assert root.find(".//parachute") is not None
    assert _float(root, ".//simulation/conditions/launchrodlength") == pytest.approx(1.0)


DESIGN_FIELDS = (
    ".//bodytube/length", ".//trapezoidfinset/rootchord", ".//trapezoidfinset/tipchord",
    ".//trapezoidfinset/height", ".//trapezoidfinset/thickness", ".//trapezoidfinset/axialoffset",
    ".//masscomponent/mass", ".//transition/aftradius",
)


@pytest.mark.parametrize("name", ROCKETS)
def test_committed_file_was_built_from_current_source(name):
    source, committed = _source_root(name), _committed_root(name)
    for path in DESIGN_FIELDS:
        if source.find(path) is None:
            assert committed.find(path) is None, f"{name}: {path} present only in committed file"
            continue
        assert _float(committed, path) == pytest.approx(_float(source, path)), \
            f"{name}: {path} differs; rerun scripts/make_test_rockets.py"


# ---- reproducibility (needs OpenRocket) --------------------------------------------------------------------------

@pytest.mark.slow
@pytest.mark.openrocket
def test_rebuild_from_source_meets_targets(tmp_path):
    for name in ROCKETS:
        rebuilt = builder.build_rocket(name, tmp_path)
        assert builder.target_failures(name, builder.flight_metrics(rebuilt)) == []
