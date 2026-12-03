"""Shared pytest setup: headless Qt/matplotlib, repository paths, marker skips and synthetic model factories.

Factories are exposed as fixtures returning callables (`make_rocket`, `make_flight`, `make_flow_result`,
`make_inviscid`, `make_analysis`, `make_document`) so every milestone can test against the M0 contracts without
depending on the parser, solvers or pipeline.
"""

from __future__ import annotations

import glob
import importlib.util
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import pytest

from orkcfd.atmosphere import isa
from orkcfd.model import (
    COL_AIR_DENSITY, COL_AIR_PRESSURE, COL_AIR_TEMPERATURE, COL_ALTITUDE, COL_CD, COL_DRAG_FORCE, COL_MACH,
    COL_MASS, COL_MOTOR_MASS, COL_REF_AREA, COL_SPEED_OF_SOUND, COL_STABILITY, COL_THRUST, COL_TIME, COL_VELOCITY,
    COL_VERTICAL_VELOCITY, AnalysisSettings, BodySection, CdSeries, DragBreakdown, FieldSlice, Finding,
    FinSet, FinStripVelocity, FlightAnalysis, FlightEvent, FlightSeries, FlowCondition, FlowResult, InternalComponent,
    InviscidSolution, LaunchConditions, MassSeries, Material, MeridianVelocity, MotorRef, NoseShape, OrkDocument,
    Rocket, Severity, Shoulder, SimulationInfo, SimulationSummary, SolverSettings, SurfaceDistribution, SurfaceMesh,
    WakeRegion,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "tests" / "data"
WHITETAIL_ORK = DATA_DIR / "whitetail.ork"
WHITETAIL_OPENROCKET_ORK = DATA_DIR / "whitetail_openrocket.ork"
SOUND_ROCKET_ORK = DATA_DIR / "sound_rocket.ork"
FLAWED_ROCKET_ORK = DATA_DIR / "flawed_rocket.ork"

GRAVITY = 9.80665
SYNTHETIC_CONFIG_ID = "synthetic-h135"


# ---------------------------------------------------------------------------------------------------------------
# Marker handling
# ---------------------------------------------------------------------------------------------------------------

def _openrocket_available() -> bool:
    """True when JPype and an OpenRocket jar are present (uses the bridge's finder once it exists)."""
    try:
        from orkcfd.io.openrocket_bridge import find_openrocket  # noqa: PLC0415 (optional M1b module)
        return find_openrocket() is not None
    except ImportError:
        pass
    if importlib.util.find_spec("jpype") is None:
        return False
    jar_env = os.environ.get("ORKCFD_OPENROCKET_JAR")
    return bool(jar_env and Path(jar_env).exists()) or bool(
        glob.glob(r"C:\Program Files\OpenRocket\jar\OpenRocket-*.jar"))


def pytest_collection_modifyitems(config, items):
    needs_or = [item for item in items if "openrocket" in item.keywords]
    if needs_or and not _openrocket_available():
        skip = pytest.mark.skip(reason="OpenRocket 24.12+ and JPype not available")
        for item in needs_or:
            item.add_marker(skip)
    if importlib.util.find_spec("PySide6") is None:
        skip_gui = pytest.mark.skip(reason="PySide6 not installed")
        for item in items:
            if "gui" in item.keywords:
                item.add_marker(skip_gui)


# ---------------------------------------------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------------------------------------------

@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture(scope="session")
def data_dir() -> Path:
    return DATA_DIR


@pytest.fixture(scope="session")
def whitetail_path() -> Path:
    return WHITETAIL_ORK


@pytest.fixture(scope="session")
def whitetail_openrocket_path() -> Path:
    """Path of the OpenRocket-simulated whitetail reference (skips until M1b has generated it)."""
    if not WHITETAIL_OPENROCKET_ORK.exists():
        pytest.skip("tests/data/whitetail_openrocket.ork not generated yet (M1b)")
    return WHITETAIL_OPENROCKET_ORK


# ---------------------------------------------------------------------------------------------------------------
# Synthetic rocket (whitetail-like dimensions, §1.1)
# ---------------------------------------------------------------------------------------------------------------

PAPER = Material("Cardboard", "bulk", 680.0)
LOC_PAPER = Material("Paper (office)", "bulk", 855.2)
PLYWOOD = Material("Plywood (birch)", "bulk", 630.0)
BALSA = Material("Balsa", "bulk", 170.0)
POLYSTYRENE = Material("Polystyrene", "bulk", 1050.0)
RIPSTOP = Material("Ripstop nylon", "surface", 0.067)
SHROUD_LINE = Material("Elastic cord (round 2 mm, 1/16 in)", "line", 0.0018)
KEVLAR_LINE = Material("Tubular nylon (11 mm, 7/16 in)", "line", 0.013)
POLY_STRIP = Material("Polyethylene (thin)", "surface", 0.010)


def _section(kind, name, x_start, length, r_fore, r_aft, shape=NoseShape.CONICAL, shape_param=0.0,
             thickness=0.002, material=PAPER, mass_override=None, fore_shoulder=None, aft_shoulder=None):
    return BodySection(kind=kind, name=name, x_start=x_start, length=length, r_fore=r_fore, r_aft=r_aft,
                       shape=shape, shape_param=shape_param, thickness=thickness, filled=False, material=material,
                       mass_override=mass_override, override_includes_children=False,
                       fore_shoulder=fore_shoulder, aft_shoulder=aft_shoulder, finish="normal")


def make_sections(radius=0.028702, nose_length=0.15, tube_length=0.8636, boattail=None):
    """Ogive nose + body tube (+ optional boattail given as (length, aft_radius))."""
    shoulder = Shoulder(radius=0.0272, length=0.0544, thickness=0.002, capped=False)
    nose = _section("nosecone", "Nose cone", 0.0, nose_length, 0.0, radius, NoseShape.OGIVE, 1.0,
                    material=POLYSTYRENE, mass_override=0.108, aft_shoulder=shoulder)
    tube = _section("bodytube", "Body tube", nose_length, tube_length, radius, radius,
                    thickness=0.001524, material=LOC_PAPER)
    sections = [nose, tube]
    if boattail is not None:
        length, aft_radius = boattail
        sections.append(_section("transition", "Boattail", tube.x_end, length, radius, aft_radius))
    return tuple(sections)


def make_fin_set(x_root_le, body_radius, count=4, root=0.25128, tip=0.06, span=0.07066, sweep=0.15,
                 thickness=0.005, material=PLYWOOD):
    points = ((0.0, 0.0), (sweep, span), (sweep + tip, span), (root, 0.0))
    return FinSet(name="Fins", x_root_le=x_root_le, count=count, points=points, thickness=thickness,
                  cross_section="square", cant=0.0, base_angle=0.0, body_radius=body_radius, material=material,
                  fillet_radius=0.02, fillet_material=BALSA, tab_height=0.013, tab_length=0.12,
                  mass_override=None, finish="normal")


def _internal(kind, name, x_start, length, r_out=0.0, r_in=0.0, material=None, line_material=None,
              mass_override=None, instance_count=1, params=None, is_external=False):
    return InternalComponent(kind=kind, name=name, x_start=x_start, length=length, radius_outer=r_out,
                             radius_inner=r_in, material=material, line_material=line_material,
                             mass_override=mass_override, cg_override=None, instance_count=instance_count,
                             params=dict(params or {}), is_external=is_external)


def make_internals(body_end, radius=0.028702):
    """Motor mount, rings and recovery gear placed relative to the body end."""
    mount_start, inner_r = body_end - 0.23, radius - 0.001524
    return (
        _internal("innertube", "Inner tube", mount_start, 0.23, 0.015367, 0.0145, PAPER),
        _internal("centeringring", "Centering ring 1", mount_start, 0.00635, inner_r, 0.015367, PLYWOOD),
        _internal("centeringring", "Centering ring 2", body_end - 0.00635, 0.00635, inner_r, 0.015367, PLYWOOD),
        _internal("parachute", "Parachute", 0.25, 0.08, 0.02, material=RIPSTOP, line_material=SHROUD_LINE,
                  params={"diameter": 0.7112, "line_count": 8, "line_length": 0.7112}),
        _internal("streamer", "Streamer", 0.33, 0.03, 0.02, material=POLY_STRIP,
                  params={"strip_length": 0.5, "strip_width": 0.05}),
        _internal("shockcord", "Shock cord", 0.36, 0.05, material=KEVLAR_LINE, params={"cord_length": 2.25}),
        _internal("masscomponent", "Retaining ring", body_end - 0.02, 0.01, params={"mass": 0.018}),
        _internal("railbutton", "Rail button", 0.6, 0.01, 0.005, mass_override=0.00202, instance_count=2,
                  is_external=True),
    )


def make_rocket(*, name="Synthetic Whitetail", radius=0.028702, nose_length=0.15, tube_length=0.8636,
                boattail=None, fins=True, fin_kwargs=None, reference_type="maximum",
                custom_reference_length=0.0, with_motor=True) -> Rocket:
    """Whitetail-like rocket built only from the model dataclasses."""
    sections = make_sections(radius, nose_length, tube_length, boattail)
    tube_end = sections[1].x_end
    fin_sets = ()
    if fins:
        kwargs = dict(fin_kwargs or {})
        root = kwargs.get("root", 0.25128)
        fin_sets = (make_fin_set(tube_end - root - 0.005, radius, **kwargs),)
    motor = MotorRef(config_id=SYNTHETIC_CONFIG_ID, manufacturer="AeroTech", designation="HP-H135W",
                     diameter=0.029, length=0.216, delay=12.0, x_aft=tube_end + 0.01, ignition_delay=0.0)
    motors = {SYNTHETIC_CONFIG_ID: (motor,)} if with_motor else {}
    return Rocket(name=name, sections=sections, fin_sets=fin_sets, internals=make_internals(tube_end, radius),
                  motors=motors, default_config_id=SYNTHETIC_CONFIG_ID if with_motor else None, unsupported=(),
                  reference_type=reference_type, custom_reference_length=custom_reference_length)


# ---------------------------------------------------------------------------------------------------------------
# Synthetic flight
# ---------------------------------------------------------------------------------------------------------------

def _synthetic_velocity(time, burnout_time, boost_accel, coast_decel, descent_rate):
    """Piecewise vertical velocity: constant boost acceleration, constant coast deceleration, steady descent."""
    burnout_velocity = boost_accel * burnout_time
    apogee_time = burnout_time + burnout_velocity / coast_decel
    vertical = np.where(time < burnout_time, boost_accel * time,
                        burnout_velocity - coast_decel * (time - burnout_time))
    vertical = np.where(time > apogee_time, -descent_rate, vertical)
    return vertical, apogee_time


def make_flight(*, burnout_time=2.07, boost_accel=110.0, coast_decel=19.0, descent_rate=5.0,
                duration=40.0, dt=0.05, launch_mass=0.74165, burnout_mass=0.65965, cd=0.6,
                reference_area=0.0025880591, source="file", drop_columns=()) -> FlightSeries:
    """Synthetic OpenRocket-like trajectory with all commonly used columns and events."""
    time = np.arange(0.0, duration + dt / 2, dt)
    vertical, apogee_time = _synthetic_velocity(time, burnout_time, boost_accel, coast_decel, descent_rate)
    altitude = np.concatenate(([0.0], np.cumsum(0.5 * (vertical[1:] + vertical[:-1]) * np.diff(time))))
    air = isa(altitude)
    speed = np.abs(vertical)
    burn_fraction = np.clip(time / burnout_time, 0.0, 1.0)
    mass = launch_mass - (launch_mass - burnout_mass) * burn_fraction
    columns = {
        COL_TIME: time, COL_ALTITUDE: altitude, COL_VERTICAL_VELOCITY: vertical, COL_VELOCITY: speed,
        COL_MACH: speed / air.speed_of_sound, COL_MASS: mass, COL_MOTOR_MASS: mass - (launch_mass - 0.212),
        COL_THRUST: np.where(time < burnout_time, 140.0, 0.0), COL_CD: np.full_like(time, cd),
        COL_DRAG_FORCE: cd * 0.5 * air.density * speed**2 * reference_area,
        COL_AIR_DENSITY: air.density, COL_AIR_TEMPERATURE: air.temperature, COL_AIR_PRESSURE: air.pressure,
        COL_SPEED_OF_SOUND: air.speed_of_sound, COL_STABILITY: np.full_like(time, 1.9),
        COL_REF_AREA: np.full_like(time, reference_area),
    }
    for name in drop_columns:
        columns.pop(name, None)
    events = (FlightEvent(0.0, "launch"), FlightEvent(0.0, "ignition"), FlightEvent(0.03, "liftoff"),
              FlightEvent(0.12, "launchrod"), FlightEvent(burnout_time, "burnout"),
              FlightEvent(apogee_time, "apogee"), FlightEvent(time[-1], "simulationend"))
    return FlightSeries(columns=columns, events=events, source=source)


def make_conditions() -> LaunchConditions:
    return LaunchConditions(rod_length=1.0, rod_angle=0.0, rod_direction=0.0, wind_speed=2.0, wind_direction=0.0,
                            launch_altitude=0.0, base_temperature=None, base_pressure=None, time_step=0.05,
                            max_time=1200.0)


def make_document(rocket=None, flight="default", path=WHITETAIL_ORK) -> OrkDocument:
    """OrkDocument with one simulation; pass flight=None for a file without databranch."""
    rocket = rocket or make_rocket()
    flight = make_flight() if flight == "default" else flight
    summary = SimulationSummary(max_altitude=984.083, max_velocity=231.059, max_mach=0.681,
                                time_to_apogee=11.967, flight_time=None)
    sim = SimulationInfo(name="Simulation 1", config_id=rocket.default_config_id, status="uptodate",
                         conditions=make_conditions(), summary=summary, flight=flight)
    return OrkDocument(path=Path(path), rocket=rocket, simulations=[sim], warnings=[])


# ---------------------------------------------------------------------------------------------------------------
# Synthetic flow results
# ---------------------------------------------------------------------------------------------------------------

def make_condition(time=1.0, velocity=100.0, altitude=200.0, thrusting=False) -> FlowCondition:
    air = isa(altitude)
    return FlowCondition(time=time, velocity=velocity, mach=velocity / air.speed_of_sound, altitude=altitude,
                         density=air.density, pressure=air.pressure, temperature=air.temperature,
                         speed_of_sound=air.speed_of_sound, dynamic_viscosity=air.dynamic_viscosity,
                         thrusting=thrusting)


def make_wake(rocket, length_diameters=1.5) -> WakeRegion:
    x_start = rocket.x_start + rocket.length
    r_start = rocket.sections[-1].r_aft
    length = length_diameters * 2.0 * r_start
    xi = np.linspace(0.0, 1.0, 20)
    return WakeRegion(x_start=x_start, r_start=r_start, length=length, x=x_start + xi * length,
                      r=r_start * (1.0 - xi**2), separated_from="base" if r_start > 0 else "none")


def _surface(rocket, label, n=120) -> SurfaceDistribution:
    x, r = rocket.outline(n)
    ratio = 1.0 + 0.3 * np.exp(-((x - 0.05) / 0.03) ** 2) - 0.1 * np.exp(-((x - 0.15) / 0.02) ** 2)
    cp = 1.0 - ratio**2
    return SurfaceDistribution(x=x, r=r, cp=cp, velocity_ratio=ratio, local_mach=0.3 * ratio,
                               cf=np.full_like(x, 0.003), displacement_thickness=1e-3 * np.sqrt(x + 1e-3),
                               separated=np.zeros_like(x, dtype=bool), label=label)


def _field(rocket, condition, plane, n1=60, n2=30) -> FieldSlice:
    """Analytic-looking field on a uniform grid with solid mask from the body radius."""
    if plane == "meridional":
        coord1 = np.linspace(-0.25 * rocket.length, 1.4 * rocket.length, n1)
        coord2 = np.linspace(0.0, 6.0 * rocket.max_radius, n2)
        labels = ("x (m)", "r (m)")
        c1, c2 = np.meshgrid(coord1, coord2)
        solid = c2 < rocket.radius_at(c1)
    else:
        coord1 = np.linspace(-4 * rocket.max_radius, 4 * rocket.max_radius, n1)
        coord2 = np.linspace(-4 * rocket.max_radius, 4 * rocket.max_radius, n2)
        labels = ("y (m)", "z (m)")
        c1, c2 = np.meshgrid(coord1, coord2)
        solid = np.hypot(c1, c2) < rocket.max_radius
    u1 = np.where(solid, 0.0, condition.velocity * (1.0 + 0.05 * np.exp(-c2**2 / 1e-3)))
    u2 = np.where(solid, 0.0, 0.02 * condition.velocity * np.sin(c1))
    speed = np.hypot(u1, u2)
    cp = 1.0 - (speed / condition.velocity) ** 2
    outline_x, outline_r = rocket.outline(80)
    return FieldSlice(plane=plane, axis_labels=labels, coord1=coord1, coord2=coord2, u1=u1, u2=u2, speed=speed,
                      cp=cp, pressure=condition.pressure + condition.dynamic_pressure * cp,
                      local_mach=speed / condition.speed_of_sound, solid=solid,
                      wake=np.zeros_like(solid), outlines=(np.column_stack([outline_x, outline_r]),))


def _surface_mesh(rocket, n_axial=12, n_circ=8) -> SurfaceMesh:
    x, r = rocket.outline(n_axial)
    phi = np.linspace(0.0, 2 * np.pi, n_circ, endpoint=False)
    vertices = np.array([(xi, ri * np.cos(p), ri * np.sin(p)) for xi, ri in zip(x, r) for p in phi])
    quads = np.array([(i * n_circ + j, i * n_circ + (j + 1) % n_circ, (i + 1) * n_circ + (j + 1) % n_circ,
                       (i + 1) * n_circ + j) for i in range(len(x) - 1) for j in range(n_circ)])
    return SurfaceMesh(vertices=vertices, quads=quads, cp=np.linspace(-0.5, 0.5, len(quads)),
                       is_fin=np.zeros(len(quads), dtype=bool))


def make_flow_result(rocket=None, mode="2d", condition=None, with_fields=True) -> FlowResult:
    """Synthetic FlowResult with contract-shaped surfaces, fields and drag (not a CFD solution)."""
    rocket = rocket or make_rocket()
    condition = condition or make_condition()
    labels = ("meridian",) if mode == "2d" else ("through fin", "between fins")
    planes = ("meridional",) if mode == "2d" else ("meridional", "cross")
    fields = tuple(_field(rocket, condition, plane) for plane in planes) if with_fields else ()
    drag = DragBreakdown(cd_friction_body=0.30, cd_pressure_body=0.05, cd_base=0.12, cd_fins=0.10,
                         reference_area=rocket.reference_area)
    return FlowResult(mode=mode, condition=condition, surfaces=tuple(_surface(rocket, label) for label in labels),
                      fields=fields, drag=drag, mach_used=min(condition.mach, 0.8), inviscid_mach=0.3,
                      wake=make_wake(rocket), panel_count=240 if mode == "2d" else 2400, solve_seconds=0.1,
                      warnings=(), surface_mesh=_surface_mesh(rocket) if mode == "3d" and with_fields else None)


def make_inviscid(rocket=None, mode="2d", mach=0.3, settings=None) -> InviscidSolution:
    """Synthetic InviscidSolution (analytic-ish velocity, not a panel solve)."""
    rocket = rocket or make_rocket()
    settings = settings or SolverSettings()
    x, r = rocket.outline(120)
    s = np.concatenate(([0.0], np.cumsum(np.hypot(np.diff(x), np.diff(r)))))
    ratio = 1.0 + 0.2 * np.exp(-((x - 0.05) / 0.03) ** 2)
    labels = ("meridian",) if mode == "2d" else ("through fin", "between fins")
    meridians = tuple(MeridianVelocity(label=label, x=x, r=r, s=s, velocity_ratio=ratio) for label in labels)
    strips = tuple(FinStripVelocity(fin_set_index=0, span_y=(k + 0.5) * 0.07066 / 6, chord=0.2,
                                    width=0.07066 / 6, velocity_ratio=1.02) for k in range(6))
    return InviscidSolution(mode=mode, geometry_key=rocket.geometry_key(), settings_key=settings.key(),
                            mach_used=mach, meridians=meridians, fin_strips=strips, wake=make_wake(rocket),
                            payload={}, panel_count=len(x), solve_seconds=0.01, warnings=())


# ---------------------------------------------------------------------------------------------------------------
# Synthetic analysis
# ---------------------------------------------------------------------------------------------------------------

def _cd_series(times, flight, reference_area) -> CdSeries:
    n = len(times)
    mach = flight.at(COL_MACH, times) if flight is not None else np.full(n, 0.29)
    velocity = flight.at(COL_VELOCITY, times) if flight is not None else np.full(n, 100.0)
    q = 0.5 * 1.2 * np.asarray(velocity) ** 2
    cd_cfd = 0.55 + 0.05 * np.asarray(mach)
    cd_or = flight.at(COL_CD, times) if flight is not None else None
    return CdSeries(time=times, mach=np.asarray(mach), cd_cfd=cd_cfd, drag_force_cfd=cd_cfd * q * reference_area,
                    cd_friction=0.6 * cd_cfd, cd_pressure=0.1 * cd_cfd, cd_base=0.2 * cd_cfd, cd_fins=0.1 * cd_cfd,
                    cd_openrocket=cd_or, drag_force_openrocket=None if cd_or is None else cd_or * q * reference_area)


def _sample_findings() -> list[Finding]:
    return [Finding("STABILITY_MARGINAL", Severity.WARNING, "Marginal stability", "Margin 1.2 cal.", time=0.2),
            Finding("FIN_FLUTTER", Severity.ERROR, "Fin flutter", "Estimate exceeds flutter speed.", time=2.0),
            Finding("UNSUPPORTED_COMPONENT", Severity.INFO, "Unsupported", "Pod ignored.")]


def make_analysis(*, steady=False, mode="2d", rocket=None, n_keyframes=4) -> FlightAnalysis:
    """Synthetic FlightAnalysis in flight mode (default) or steady mode."""
    rocket = rocket or make_rocket()
    flight = None if steady else make_flight()
    document = make_document(rocket, flight=flight)
    if steady:
        window, key_times, cd_times = None, np.array([0.0]), np.array([0.0])
        keyframes = [make_flow_result(rocket, mode, make_condition(time=0.0))]
        note = f"no flight data: steady CFD at {AnalysisSettings().steady_velocity:.0f} m/s"
    else:
        window = (0.05, flight.apogee_time - 0.01)
        key_times = np.linspace(window[0], window[1], n_keyframes)
        cd_times = np.linspace(window[0], window[1], 30)
        keyframes = [make_flow_result(rocket, mode, make_condition(time=t, velocity=max(flight.at(COL_VELOCITY, t), 5.0),
                                                                   altitude=flight.at(COL_ALTITUDE, t)))
                     for t in key_times]
        note = "file data"
    mass_time = np.linspace(0.0, 4.0 if steady else flight.time[-1], 50)
    mass = 0.65965 + 0.082 * np.clip(1.0 - mass_time / 2.07, 0.0, 1.0)
    mass_series = MassSeries(time=mass_time, mass=mass, cg=0.62 + 0.4 * (mass - 0.65965), motor_mass=mass - 0.52965,
                             source="model")
    stability = (key_times, np.full(len(key_times), 1.9))
    return FlightAnalysis(document=document, simulation_index=0, mode=mode, flight=flight, flight_source_note=note,
                          keyframes=keyframes, cd=_cd_series(cd_times, flight, rocket.reference_area),
                          mass=mass_series, stability_margin=stability, findings=_sample_findings(),
                          ascent_window=window)


# ---------------------------------------------------------------------------------------------------------------
# Factory fixtures
# ---------------------------------------------------------------------------------------------------------------

@pytest.fixture(name="make_rocket")
def make_rocket_fixture():
    return make_rocket


@pytest.fixture(name="make_flight")
def make_flight_fixture():
    return make_flight


@pytest.fixture(name="make_document")
def make_document_fixture():
    return make_document


@pytest.fixture(name="make_condition")
def make_condition_fixture():
    return make_condition


@pytest.fixture(name="make_flow_result")
def make_flow_result_fixture():
    return make_flow_result


@pytest.fixture(name="make_inviscid")
def make_inviscid_fixture():
    return make_inviscid


@pytest.fixture(name="make_analysis")
def make_analysis_fixture():
    return make_analysis


@pytest.fixture
def synthetic_rocket() -> Rocket:
    return make_rocket()


@pytest.fixture
def synthetic_flight() -> FlightSeries:
    return make_flight()


@pytest.fixture
def synthetic_analysis() -> FlightAnalysis:
    return make_analysis()


@pytest.fixture
def steady_analysis() -> FlightAnalysis:
    return make_analysis(steady=True)
