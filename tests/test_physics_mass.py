"""Tests for physics/mass.py: OpenRocket-matching component formulas, MassModel invariants and check_mass logic."""

from __future__ import annotations

import dataclasses
import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from orkcfd.io import load_ork
from orkcfd.model import FinSet, InternalComponent, Material
from orkcfd.physics.mass import (
    ComponentMass, MassModel, component_masses, fillet_cross_section, fin_set_mass, internal_mass, section_mass,
)
from orkcfd.physics.motors import MotorNotFoundError, ThrustCurve

# Synthetic rockets/flights come from the conftest factory fixtures `make_rocket` / `make_flight`.
REPO_ROOT = Path(__file__).resolve().parents[1]
WHITETAIL_ORK = REPO_ROOT / "tests" / "data" / "whitetail.ork"
PLYWOOD = Material("Plywood (birch)", "bulk", 630.0)
BALSA = Material("Balsa", "bulk", 170.0)

# §1.3: AeroTech HP-H135W as exported by OpenRocket 24.12
H135_TIME = [0, 0.014, 0.045, 0.104, 0.131, 0.252, 0.293, 0.387, 1.005, 1.261, 1.297, 1.324, 1.387, 1.518, 1.595,
             1.685, 1.797, 1.896, 2.072]
H135_THRUST = [0, 159.81, 110.93, 144.43, 135.64, 154.31, 130.70, 149.92, 140.04, 119.17, 142.23, 109.83, 120.27,
               110.38, 80.73, 60.41, 33.50, 14.28, 0]
WHITETAIL_FIN_POINTS = (
    (0.0, 0.0), (0.06535909039484997, 0.009273924988458441), (0.10996225343457866, 0.018547849976916882),
    (0.1536821855230256, 0.030029852343579716), (0.19121950095250026, 0.049019317796137475),
    (0.22743196995505227, 0.0706584761025405), (0.21959460936977251, 0.03940246045694202),
    (0.2209302859954316, 0.029718804920913895), (0.22566550805248875, 0.019872696403839516),
    (0.23528880972126634, 0.011019332161687176), (0.25127920563965966, 0.0))
BODY_RADIUS = 0.028702

# OpenRocket 24.12 component masses for whitetail (SPEC §1.3), keyed by (kind, expected mass, tolerance)
OR_COMPONENTS = [("bodytube", 0.19759, 0.02), ("streamer", 0.00168, 0.02), ("innertube", 0.01640, 0.02),
                 ("shockcord", 0.02926, 0.02), ("parachute", 0.03250, 0.02), ("nosecone", 0.10800, 0.01),
                 ("finset", 0.10403, 0.03), ("railbutton", 0.00202, 0.02), ("masscomponent", 0.01800, 0.02)]
OR_RINGS = (0.00987, 0.00537, 0.00494)
OR_DRY_TOTAL = 0.52965


@pytest.fixture
def h135() -> ThrustCurve:
    return ThrustCurve("HP-H135W", "AeroTech", 0.029, 0.216, np.array(H135_TIME), np.array(H135_THRUST),
                       propellant_mass=0.082, total_mass=0.212)


def _constant_radius(x):
    return np.full_like(np.asarray(x, dtype=float), BODY_RADIUS)


def _whitetail_fins(**changes) -> FinSet:
    fins = FinSet(name="Fins", x_root_le=0.75732, count=4, points=WHITETAIL_FIN_POINTS, thickness=0.005,
                  cross_section="square", cant=0.0, base_angle=0.0, body_radius=BODY_RADIUS, material=PLYWOOD,
                  fillet_radius=0.02, fillet_material=BALSA, tab_height=0.013, tab_length=0.12, mass_override=None,
                  finish="normal")
    return dataclasses.replace(fins, **changes)


def _component(kind, **fields) -> InternalComponent:
    base = dict(kind=kind, name=kind, x_start=0.5, length=0.01, radius_outer=0.0, radius_inner=0.0, material=None,
                line_material=None, mass_override=None, cg_override=None, instance_count=1, params={},
                is_external=False)
    base.update(fields)
    return InternalComponent(**base)


# ------------------------------------------------------------------------------------------- component formulas

def test_body_tube_shell_matches_openrocket(make_rocket):
    tube = make_rocket().sections[1]
    assert tube.material.density == pytest.approx(855.2)
    assert section_mass(tube).mass == pytest.approx(0.19759, rel=0.002)
    assert section_mass(tube).cg_x == pytest.approx(tube.x_start + tube.length / 2)


def test_fillet_cross_section_is_openrocket_formula():
    # hand evaluation of FinSet.calculateFilletCrossSection for r_f = 0.02, R = 0.028702 (both sides)
    assert fillet_cross_section(0.02, BODY_RADIUS) == pytest.approx(8.05e-5, rel=0.01)
    assert fillet_cross_section(0.0, BODY_RADIUS) == 0.0
    # large body radius -> flat-wall limit 2 * r^2 (1 - pi/4)
    assert fillet_cross_section(0.01, 1e4) == pytest.approx(2 * 0.01**2 * (1 - math.pi / 4), rel=1e-3)


def test_whitetail_fin_set_within_three_percent_of_openrocket():
    fins = fin_set_mass(_whitetail_fins(), _constant_radius)
    assert fins.mass == pytest.approx(0.10403, rel=0.03)
    without_fillet = fin_set_mass(_whitetail_fins(fillet_radius=0.0), _constant_radius)
    assert without_fillet.mass == pytest.approx(0.0903, rel=0.01)
    assert 0.75732 < fins.cg_x < 0.75732 + 0.25128


def test_fin_override_is_total_for_the_set():
    assert fin_set_mass(_whitetail_fins(mass_override=0.05), _constant_radius).mass == 0.05


def test_ring_parachute_streamer_shockcord_formulas():
    pla = Material("PLA", "bulk", 1250.0)
    ring = _component("centeringring", length=0.005, radius_outer=0.027178, radius_inner=0.015367, material=pla)
    assert internal_mass(ring).mass == pytest.approx(0.00987, rel=0.01)
    chute = _component("parachute", material=Material("Nylon", "surface", 0.0589),
                       line_material=Material("Paracord", "line", 0.0016),
                       params={"diameter": 0.7112, "line_count": 8, "line_length": 0.7112})
    assert internal_mass(chute).mass == pytest.approx(0.03250, rel=0.01)
    streamer = _component("streamer", material=Material("Ripstop", "surface", 0.067),
                          params={"strip_length": 0.5, "strip_width": 0.05})
    assert internal_mass(streamer).mass == pytest.approx(0.001675, rel=1e-6)
    cord = _component("shockcord", material=Material("Elastic", "line", 0.008), params={"cord_length": 3.6576})
    assert internal_mass(cord).mass == pytest.approx(0.02926, rel=0.001)


def test_instances_override_and_cg_override():
    pla = Material("PLA", "bulk", 1250.0)
    ring = _component("bulkhead", length=0.005, radius_outer=0.02, material=pla)
    double = dataclasses.replace(ring, instance_count=2)
    assert internal_mass(double).mass == pytest.approx(2 * internal_mass(ring).mass)
    overridden = dataclasses.replace(double, mass_override=0.00202, cg_override=0.7)
    assert internal_mass(overridden) == ComponentMass("bulkhead", "bulkhead", 0.00202, 0.7)
    assert internal_mass(_component("masscomponent", params={"mass": 0.018})).mass == 0.018


def test_nose_shell_and_shoulder_volume_without_override(make_rocket):
    nose = dataclasses.replace(make_rocket().sections[0], mass_override=None)
    shell = dataclasses.replace(nose, aft_shoulder=None)
    filled = dataclasses.replace(shell, filled=True)
    assert 0.0 < section_mass(shell).mass < section_mass(nose).mass
    assert section_mass(shell).mass < section_mass(filled).mass
    # filled ogive: volume ~ 0.5 * cylinder for a tangent ogive (exact ≈ 0.533)
    cylinder = math.pi * nose.r_aft**2 * nose.length * nose.material.density
    assert section_mass(filled).mass / cylinder == pytest.approx(0.533, abs=0.01)
    assert nose.x_start < section_mass(shell).cg_x < nose.x_end


def test_override_including_children_excludes_contained_components(make_rocket):
    rocket = make_rocket()
    tube = dataclasses.replace(rocket.sections[1], mass_override=0.5, override_includes_children=True)
    heavy = dataclasses.replace(rocket, sections=(rocket.sections[0], tube))
    kinds = [c.kind for c in component_masses(heavy)]
    assert kinds == ["nosecone", "bodytube"]
    assert sum(c.mass for c in component_masses(heavy)) == pytest.approx(0.608)


def test_component_masses_cover_sections_fins_and_internals(make_rocket):
    rocket = make_rocket()
    masses = component_masses(rocket)
    assert len(masses) == len(rocket.sections) + len(rocket.fin_sets) + len(rocket.internals)
    assert all(m.mass >= 0.0 for m in masses)


# ------------------------------------------------------------------------------------------- MassModel

def test_mass_model_invariants(h135, make_rocket):
    model = MassModel(make_rocket(), make_rocket().default_config_id, {"HP-H135W": h135})
    t = np.linspace(-0.5, 10.0, 400)
    mass = model.mass_at(t)
    assert model.mass_at(0.0) == pytest.approx(model.dry_mass + 0.212)
    assert model.mass_at(5.0) == pytest.approx(model.dry_mass + 0.130)
    assert np.all(np.diff(mass) <= 1e-12)
    assert np.ptp(mass[t >= h135.burn_time]) < 1e-12 and np.ptp(mass[t <= 0.0]) < 1e-12
    assert model.burnout_time == pytest.approx(2.072)
    assert isinstance(model.mass_at(1.0), float) and isinstance(model.cg_at(1.0), float)
    assert model.cg_at(5.0) < model.cg_at(0.0)       # aft motor loses mass -> CG moves forward


def test_cluster_count_multiplies_motor_mass(h135, make_rocket):
    rocket = make_rocket()
    config = rocket.default_config_id
    motor = rocket.motors[config][0]
    clustered = dataclasses.replace(rocket, motors={config: (dataclasses.replace(motor, count=3),)})
    single = MassModel(rocket, config, {"HP-H135W": h135})
    triple = MassModel(clustered, config, {"HP-H135W": h135})
    assert triple.motor_mass_at(0.0) == pytest.approx(3 * single.motor_mass_at(0.0))
    assert triple.mass_at(1.0) - triple.dry_mass == pytest.approx(3 * (single.mass_at(1.0) - single.dry_mass))


def test_ignition_delay_shifts_burn(h135, make_rocket):
    rocket = make_rocket()
    config = rocket.default_config_id
    motor = dataclasses.replace(rocket.motors[config][0], ignition_delay=1.0)
    delayed = MassModel(dataclasses.replace(rocket, motors={config: (motor,)}), config,
                        {"HP-H135W": h135})
    assert delayed.motor_mass_at(0.9) == pytest.approx(0.212)
    assert delayed.burnout_time == pytest.approx(3.072)


def test_missing_curve_raises_and_no_config_is_dry(h135, make_rocket):
    with pytest.raises(MotorNotFoundError):
        MassModel(make_rocket(), make_rocket().default_config_id, {})
    dry = MassModel(make_rocket(), None, {})
    assert dry.mass_at(1.0) == pytest.approx(dry.dry_mass) and dry.burnout_time == 0.0


# ------------------------------------------------------------------------------------------- whitetail (parser)

@pytest.fixture(scope="module")
def whitetail_rocket():
    return load_ork(WHITETAIL_ORK).rocket


def test_whitetail_components_match_openrocket(whitetail_rocket):
    masses = component_masses(whitetail_rocket)
    for kind, expected, tolerance in OR_COMPONENTS:
        found = [m.mass for m in masses if m.kind == kind]
        assert len(found) == 1, kind
        assert found[0] == pytest.approx(expected, rel=tolerance), kind
    rings = sorted((m.mass for m in masses if m.kind == "centeringring"), reverse=True)
    assert rings == pytest.approx(sorted(OR_RINGS, reverse=True), rel=0.02)
    assert sum(m.mass for m in masses) == pytest.approx(OR_DRY_TOTAL, rel=0.02)


def test_whitetail_launch_cg(whitetail_rocket, h135):
    config = next(c for c, motors in whitetail_rocket.motors.items() if motors[0].designation == "HP-H135W")
    model = MassModel(whitetail_rocket, config, {"HP-H135W": h135})
    assert model.mass_at(0.0) == pytest.approx(0.74165, rel=0.02)
    assert model.cg_at(0.0) == pytest.approx(0.65598, abs=0.02)
    assert model.cg_at(5.0) == pytest.approx(0.62371, abs=0.02)


# ------------------------------------------------------------------------------------------- check_mass logic

def _load_check_mass():
    spec = importlib.util.spec_from_file_location("check_mass", REPO_ROOT / "scripts" / "check_mass.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("check_mass", module)    # dataclasses resolve annotations via sys.modules
    spec.loader.exec_module(module)
    return module


def test_check_mass_logic_on_synthetic_flight(h135, make_rocket, make_flight):
    check_mass = _load_check_mass()
    model = MassModel(make_rocket(), make_rocket().default_config_id, {"HP-H135W": h135})
    flight = make_flight(burnout_time=2.072, launch_mass=model.mass_at(0.0), burnout_mass=model.mass_at(5.0))
    comparison = check_mass.compare_mass(model, flight)
    assert comparison.time.size == flight.time.size
    assert check_mass.check_failures(comparison, 0.05) == []
    assert check_mass.check_failures(comparison, 1e-9)            # linear synthetic mass != impulse-based model
    indices = check_mass.table_indices(comparison)
    assert len(indices) >= 20 and 0 in indices and comparison.max_error_index in indices


def test_check_mass_flags_increasing_model_mass():
    check_mass = _load_check_mass()
    time = np.linspace(0.0, 4.0, 50)
    ours = np.where(time < 1.0, 0.7 + 0.01 * time, 0.65)
    comparison = check_mass.MassComparison(time, ours, ours.copy(), burnout_time=2.0)
    failures = check_mass.check_failures(comparison, 0.05)
    assert any("increases" in failure for failure in failures)
