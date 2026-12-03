"""M0 contract tests: geometry shapes, reference area, flight series lookup, flow/analysis dataclasses, ISA."""

from __future__ import annotations

import dataclasses
import pickle

import numpy as np
import pytest

from orkcfd import __version__
from orkcfd.atmosphere import isa, sutherland_viscosity
from orkcfd.model import (
    AnalysisSettings, BodySection, DragBreakdown, FlightEvent, FlightSeries, FlowSolver, NoseShape, SolverSettings,
)

R, L = 0.028702, 0.15
ALL_SHAPES = [(NoseShape.CONICAL, 0.0), (NoseShape.OGIVE, 1.0), (NoseShape.OGIVE, 0.5), (NoseShape.OGIVE, 0.0),
              (NoseShape.ELLIPSOID, 0.0), (NoseShape.POWER, 0.5), (NoseShape.PARABOLIC, 1.0),
              (NoseShape.HAACK, 0.0), (NoseShape.HAACK, 1 / 3)]


def nose(shape, param, r_fore=0.0, r_aft=R, x_start=0.0, kind="nosecone"):
    return BodySection(kind=kind, name="n", x_start=x_start, length=L, r_fore=r_fore, r_aft=r_aft, shape=shape,
                       shape_param=param, thickness=0.002, filled=False, material=None, mass_override=None,
                       override_includes_children=False, fore_shoulder=None, aft_shoulder=None, finish="normal")


def test_version():
    assert __version__


def test_geometry_is_frozen(synthetic_rocket):
    with pytest.raises(dataclasses.FrozenInstanceError):
        synthetic_rocket.name = "x"
    with pytest.raises(dataclasses.FrozenInstanceError):
        synthetic_rocket.sections[0].length = 1.0
    assert isinstance(synthetic_rocket.sections, tuple)


@pytest.mark.parametrize("shape,param", ALL_SHAPES)
def test_nose_endpoints(shape, param):
    section = nose(shape, param)
    r = section.radius_at(np.array([0.0, L]))
    assert r[0] == pytest.approx(0.0, abs=1e-12)
    assert r[1] == pytest.approx(R, rel=1e-9)
    mid = section.radius_at(np.linspace(0, L, 50))
    assert np.all(np.diff(mid) >= -1e-12) and np.all(mid <= R + 1e-12)


def test_tangent_ogive_slope_vanishes_at_base():
    section = nose(NoseShape.OGIVE, 1.0)
    dx = 1e-6
    slope = (section.radius_at(L) - section.radius_at(L - dx)) / dx
    assert abs(slope) < 1e-3
    conical_slope = R / L
    secant = nose(NoseShape.OGIVE, 0.5)
    assert (secant.radius_at(L) - secant.radius_at(L - dx)) / dx > 0.05 * conical_slope


def test_specific_shape_values():
    assert nose(NoseShape.CONICAL, 0).radius_at(L / 2) == pytest.approx(R / 2)
    assert nose(NoseShape.ELLIPSOID, 0).radius_at(L / 2) == pytest.approx(R * np.sqrt(0.75))
    assert nose(NoseShape.POWER, 0.5).radius_at(L / 4) == pytest.approx(R * 0.5)
    assert nose(NoseShape.PARABOLIC, 1.0).radius_at(L / 2) == pytest.approx(R * 0.75)
    # tangent ogive: rho = (L^2+R^2)/(2R)
    rho = (L**2 + R**2) / (2 * R)
    x = 0.05
    expected = np.sqrt(rho**2 - (L - x) ** 2) - (rho - R)
    assert nose(NoseShape.OGIVE, 1.0).radius_at(x) == pytest.approx(expected, rel=1e-9)


def test_transition_and_boattail_radius():
    taper = nose(NoseShape.CONICAL, 0, r_fore=0.02, r_aft=0.03, x_start=1.0, kind="transition")
    assert taper.radius_at(np.array([1.0, 1.0 + L / 2, 1.0 + L])) == pytest.approx([0.02, 0.025, 0.03])
    boattail = nose(NoseShape.OGIVE, 1.0, r_fore=0.03, r_aft=0.016, x_start=1.0, kind="transition")
    r = boattail.radius_at(np.array([1.0, 1.0 + L]))
    assert r == pytest.approx([0.03, 0.016])
    flipped = nose(NoseShape.ELLIPSOID, 0, r_fore=R, r_aft=0.0, x_start=0.5)
    assert flipped.radius_at(np.array([0.5, 0.5 + L])) == pytest.approx([R, 0.0], abs=1e-12)


def test_body_tube_constant(synthetic_rocket):
    tube = synthetic_rocket.sections[1]
    assert np.allclose(tube.radius_at(np.linspace(tube.x_start, tube.x_end, 7)), R)


def test_rocket_properties(synthetic_rocket):
    assert synthetic_rocket.length == pytest.approx(1.0136)
    assert synthetic_rocket.max_radius == pytest.approx(R)
    assert synthetic_rocket.reference_area == pytest.approx(0.0025880591, abs=1e-9)
    x, r = synthetic_rocket.outline(200)
    assert x.shape == r.shape and abs(len(x) - 200) < 10
    assert x[0] == 0.0 and x[-1] == pytest.approx(1.0136) and np.all(np.diff(x) >= 0)
    assert synthetic_rocket.radius_at(np.array([-0.1, 0.5, 2.0])) == pytest.approx([0.0, R, 0.0])


def test_reference_area_by_type(make_rocket):
    boattail = make_rocket(boattail=(0.05, 0.02))
    assert boattail.reference_length == pytest.approx(2 * R)
    big_nose = make_rocket(reference_type="nosecone")
    assert big_nose.reference_area == pytest.approx(np.pi * R**2)
    custom = make_rocket(reference_type="custom", custom_reference_length=0.1)
    assert custom.reference_length == 0.1
    assert custom.reference_area == pytest.approx(np.pi * 0.05**2)


def test_fin_properties(synthetic_rocket):
    fins = synthetic_rocket.fin_sets[0]
    assert fins.root_chord == pytest.approx(0.25128)
    assert fins.span == pytest.approx(0.07066)
    expected_area = 0.5 * (0.25128 + 0.06) * 0.07066
    assert fins.planform_area == pytest.approx(expected_area)
    assert fins.tip_chord_equivalent == pytest.approx(0.06)


def test_geometry_key_stable(make_rocket):
    assert make_rocket().geometry_key() == make_rocket().geometry_key()
    assert make_rocket().geometry_key() != make_rocket(tube_length=0.9).geometry_key()


def make_series():
    columns = {"Time": [0.0, 1.0, 1.0, 2.0, 3.0], "Altitude (m)": [0.0, 10.0, 11.0, 30.0, 25.0],
               "Mach number": [0.0, 0.1, 0.2, np.nan, 0.4]}
    return FlightSeries(columns=columns, events=(FlightEvent(2.5, "apogee"),), source="file")


def test_flight_series_lookup_and_interpolation():
    series = make_series()
    assert np.array_equal(series.time, [0.0, 1.0, 2.0, 3.0])            # duplicate time -> keep last
    assert series.at("Altitude", 1.0) == pytest.approx(11.0)
    assert series.has("mach number") and series.has("altitude") and not series.has("Thrust")
    assert series.at("Altitude", 0.5) == pytest.approx(5.5)
    assert series.at("Altitude", -1.0) == 0.0 and series.at("Altitude", 9.0) == 25.0   # clamped
    assert series.at("mach number", 2.0) == pytest.approx(0.3)           # NaN sample skipped
    assert isinstance(series.at("Mach number", 0.5), float)
    assert series.at("Mach number", np.array([0.5, 1.5])).shape == (2,)
    assert series.event_time("APOGEE") == 2.5 and series.event_time("burnout") is None
    assert series.apogee_time == 2.5 and series.burnout_time is None and series.duration == 3.0
    with pytest.raises(KeyError):
        series.at("Thrust", 1.0)


def test_apogee_from_altitude_without_event():
    series = FlightSeries(columns={"Time": [0, 1, 2], "Altitude": [0, 5, 3]}, events=(), source="openrocket")
    assert series.apogee_time == 1.0


def test_synthetic_flight(synthetic_flight):
    assert synthetic_flight.burnout_time == pytest.approx(2.07)
    assert 13 < synthetic_flight.apogee_time < 15
    assert synthetic_flight.at("Mass", 0.0) > synthetic_flight.at("Mass", 3.0)


def test_document_sha256(make_document, whitetail_path):
    import hashlib
    doc = make_document()
    assert doc.sha256 == hashlib.sha256(whitetail_path.read_bytes()).hexdigest()
    assert whitetail_path.read_bytes()[:2] == b"PK"


def test_flow_contracts(make_flow_result, make_condition, make_inviscid):
    condition = make_condition(velocity=100.0, altitude=0.0)
    assert condition.dynamic_pressure == pytest.approx(0.5 * 1.225 * 100**2, rel=1e-3)
    assert condition.reynolds_per_m == pytest.approx(1.225 * 100 / 1.789e-5, rel=1e-2)
    drag = DragBreakdown(0.3, 0.05, 0.12, 0.1, 0.0025)
    assert drag.cd_total == pytest.approx(0.57)
    assert drag.drag_force(1000.0) == pytest.approx(0.57 * 1000 * 0.0025)
    assert SolverSettings().key() == SolverSettings().key() != SolverSettings(axisym_panels=100).key()
    assert AnalysisSettings().solver == SolverSettings()
    result = make_flow_result(mode="3d")
    field = result.fields[1]
    assert field.speed.shape == (len(field.coord2), len(field.coord1))
    assert result.surface_mesh is not None and len(result.surfaces) == 2
    inviscid = make_inviscid()
    assert pickle.loads(pickle.dumps(inviscid)).mach_used == inviscid.mach_used


def test_flow_solver_protocol_runtime_check():
    class Dummy:
        mode = "2d"
        def solve_inviscid(self, rocket, mach, settings, cancel=None): ...
        def evaluate(self, rocket, inviscid, condition, settings, with_fields, cancel=None): ...
        def solve(self, rocket, condition, settings, cancel=None): ...
    assert isinstance(Dummy(), FlowSolver)


def test_analysis_flight_mode(synthetic_analysis):
    analysis = synthetic_analysis
    assert not analysis.steady
    lo, hi = analysis.ascent_window
    assert analysis.keyframe_at(lo - 1.0) is None and analysis.keyframe_at(hi + 1.0) is None
    near = analysis.keyframe_at(hi)
    assert near is analysis.keyframes[-1]
    assert analysis.phase_at(0.0) == "pad" and analysis.phase_at(1.0) == "boost"
    assert analysis.phase_at(5.0) == "coast" and analysis.phase_at(30.0) == "recovery"
    assert analysis.cd.difference is not None and analysis.cd.difference_percent.shape == analysis.cd.time.shape


def test_analysis_steady_mode(steady_analysis):
    assert steady_analysis.steady and steady_analysis.phase_at(3.0) == "steady"
    assert steady_analysis.keyframe_at(99.0) is steady_analysis.keyframes[0]
    assert steady_analysis.cd.cd_openrocket is None and steady_analysis.cd.difference is None


def test_isa_sea_level():
    air = isa(0.0)
    assert air.density == pytest.approx(1.225, abs=1e-3)
    assert air.speed_of_sound == pytest.approx(340.3, abs=0.2)
    assert air.dynamic_viscosity == pytest.approx(1.789e-5, rel=0.01)
    assert isinstance(air.density, float)


def test_isa_layers_and_arrays():
    air = isa(np.array([0.0, 11_000.0, 15_000.0]))
    assert air.temperature == pytest.approx([288.15, 216.65, 216.65])
    assert air.pressure[1] == pytest.approx(22632, rel=1e-3)
    assert air.pressure[2] == pytest.approx(12045, rel=2e-3)
    assert sutherland_viscosity(np.array([288.15])).shape == (1,)
