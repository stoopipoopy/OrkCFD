"""Component masses/CGs and the time-dependent rocket mass model (the ONLY home of mass formulas in OrkCFD).

Formulas follow OpenRocket 24.12: shells and rings from material density × volume, fins incl. OpenRocket's fillet
cross-section, recovery gear from surface/line densities, overrides replacing a component's own mass, and motor
mass from the thrust curve (`ThrustCurve.motor_mass_at`) multiplied by the mount's cluster count.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Iterable, Mapping

import numpy as np

from orkcfd.model import BodySection, FinSet, InternalComponent, MotorRef, Rocket, Shoulder
from orkcfd.physics.motors import MotorNotFoundError, ThrustCurve

_SECTION_SAMPLES = 401                 # integration stations per nose cone / transition
_FILLET_SAMPLES = 64                   # stations along a fin root for the fillet integral
# Rail-button proportions used only when the parser supplies no flange/base heights: OpenRocket's default
# rail button (RB-10 class) has flange and standoff each ≈ 22 % of the total height.
_RAIL_BUTTON_FLANGE_FRACTION = 0.222
_RAIL_BUTTON_BASE_FRACTION = 0.222

_TUBE_KINDS = ("innertube", "tubecoupler", "launchlug")
_RING_KINDS = ("centeringring", "bulkhead", "engineblock")


@dataclass(frozen=True)
class ComponentMass:
    """Mass (kg) and absolute axial CG (m from nose tip) of one component (all instances / fins included)."""

    name: str
    kind: str
    mass: float
    cg_x: float


# ---------------------------------------------------------------------------------------------------------------
# Elementary volumes
# ---------------------------------------------------------------------------------------------------------------

def _ring_volume(radius_outer: float, radius_inner: float, length: float) -> float:
    """Volume of an annular cylinder (a full cylinder when radius_inner is 0)."""
    return math.pi * max(radius_outer**2 - radius_inner**2, 0.0) * max(length, 0.0)


def _weighted_centroid(parts: Iterable[tuple[float, float]]) -> tuple[float, float]:
    """(total weight, centroid) of (weight, x) pairs; centroid 0 when the total weight is 0."""
    parts = [(float(weight), float(x)) for weight, x in parts]
    total = sum(weight for weight, _ in parts)
    if total <= 0.0:
        return 0.0, (parts[0][1] if parts else 0.0)
    return total, sum(weight * x for weight, x in parts) / total


def _density(material) -> float:
    return material.density if material is not None else 0.0


# ---------------------------------------------------------------------------------------------------------------
# Body sections (nose cones, body tubes, transitions)
# ---------------------------------------------------------------------------------------------------------------

def _shell_volume(section: BodySection) -> tuple[float, float]:
    """(volume, centroid x) of the section's wall; inner surface offset by the thickness normal to the wall."""
    if section.length <= 0.0:
        return 0.0, section.x_start
    x = np.linspace(section.x_start, section.x_end, _SECTION_SAMPLES)
    outer = section.radius_at(x)
    if section.filled:
        inner = np.zeros_like(outer)
    else:
        slope = np.gradient(outer, x)
        inner = np.maximum(outer - section.thickness * np.sqrt(1.0 + slope**2), 0.0)
    area = math.pi * (outer**2 - inner**2)
    volume = float(np.trapezoid(area, x))
    if volume <= 0.0:
        return 0.0, section.x_start + section.length / 2.0
    return volume, float(np.trapezoid(area * x, x)) / volume


def _shoulder_volume(shoulder: Shoulder | None, joint_x: float, direction: float) -> tuple[float, float]:
    """(volume, centroid x) of a shoulder tube (+ end cap) extending from joint_x in `direction` (±1)."""
    if shoulder is None or shoulder.length <= 0.0:
        return 0.0, joint_x
    inner_radius = max(shoulder.radius - shoulder.thickness, 0.0)
    parts = [(_ring_volume(shoulder.radius, inner_radius, shoulder.length),
              joint_x + direction * shoulder.length / 2.0)]
    if shoulder.capped:
        cap_thickness = min(shoulder.thickness, shoulder.length)
        parts.append((_ring_volume(inner_radius, 0.0, cap_thickness),
                      joint_x + direction * (shoulder.length - cap_thickness / 2.0)))
    return _weighted_centroid(parts)


def section_mass(section: BodySection) -> ComponentMass:
    """Mass and CG of a nose cone / body tube / transition including its shoulders (override replaces mass)."""
    volume, cg_x = _weighted_centroid([
        _shell_volume(section),
        _shoulder_volume(section.fore_shoulder, section.x_start, -1.0),
        _shoulder_volume(section.aft_shoulder, section.x_end, +1.0),
    ])
    mass = volume * _density(section.material)
    if section.mass_override is not None:
        mass = section.mass_override
    return ComponentMass(section.name, section.kind, mass, cg_x)


# ---------------------------------------------------------------------------------------------------------------
# Fin sets
# ---------------------------------------------------------------------------------------------------------------

def _planform_centroid_x(points: tuple[tuple[float, float], ...]) -> float:
    """Fin-local x of the planform area centroid (polygon centroid formula)."""
    xs = np.array([p[0] for p in points])
    ys = np.array([p[1] for p in points])
    cross = xs * np.roll(ys, -1) - np.roll(xs, -1) * ys
    signed_area = 0.5 * float(cross.sum())
    if abs(signed_area) < 1e-15:
        return float(xs.mean())
    return float(((xs + np.roll(xs, -1)) * cross).sum()) / (6.0 * signed_area)


def fillet_cross_section(fillet_radius: float, body_radius: float) -> float:
    """OpenRocket's fillet cross-section area for both sides of one fin root (FinSet.calculateFilletCrossSection).

    The fillet is the region between the fin, the body circle and a fillet circle of radius r_f tangent to both.
    """
    if fillet_radius <= 0.0:
        return 0.0
    hypotenuse = fillet_radius + body_radius
    inner_arc_angle = math.asin(fillet_radius / hypotenuse)
    outer_arc_angle = math.acos(fillet_radius / hypotenuse)
    triangle_area = math.tan(outer_arc_angle) * fillet_radius**2 / 2.0
    one_side = (triangle_area - fillet_radius**2 * outer_arc_angle / 2.0
                - body_radius**2 * inner_arc_angle / 2.0)
    return 2.0 * max(one_side, 0.0)


def _fillet_volume(fin_set: FinSet, body_radius_at: Callable[[np.ndarray], np.ndarray]) -> tuple[float, float]:
    """(volume, centroid x) of one fin's fillets, integrated along the root over the local body radius."""
    if fin_set.fillet_radius <= 0.0 or fin_set.root_chord <= 0.0:
        return 0.0, fin_set.x_root_le
    x = np.linspace(fin_set.x_root_le, fin_set.x_root_le + fin_set.root_chord, _FILLET_SAMPLES)
    radius = np.asarray(body_radius_at(x), dtype=float)
    radius = np.where(radius > 0.0, radius, fin_set.body_radius)
    x_mid, r_mid = 0.5 * (x[1:] + x[:-1]), 0.5 * (radius[1:] + radius[:-1])
    segment_length = np.hypot(np.diff(x), np.diff(radius))
    area = np.array([fillet_cross_section(fin_set.fillet_radius, r) for r in r_mid])
    return _weighted_centroid(zip(area * segment_length, x_mid))


def fin_set_mass(fin_set: FinSet, body_radius_at: Callable[[np.ndarray], np.ndarray]) -> ComponentMass:
    """Mass and CG of a whole fin set: count × (planform + tab) × thickness × ρ + fillets (OpenRocket)."""
    planform_volume = fin_set.planform_area * fin_set.thickness
    tab_volume = fin_set.tab_height * fin_set.tab_length * fin_set.thickness
    fillet_volume, fillet_cg = _fillet_volume(fin_set, body_radius_at)
    fillet_material = fin_set.fillet_material or fin_set.material
    root_mid = fin_set.x_root_le + fin_set.root_chord / 2.0
    mass_one, cg_x = _weighted_centroid([
        (planform_volume * _density(fin_set.material), fin_set.x_root_le + _planform_centroid_x(fin_set.points)),
        (tab_volume * _density(fin_set.material), root_mid),        # tab assumed centred on the root chord
        (fillet_volume * _density(fillet_material), fillet_cg),
    ])
    mass = fin_set.count * mass_one
    if fin_set.mass_override is not None:
        mass = fin_set.mass_override
    return ComponentMass(fin_set.name, "finset", mass, cg_x)


# ---------------------------------------------------------------------------------------------------------------
# Internal components
# ---------------------------------------------------------------------------------------------------------------

def _rail_button_volume(component: InternalComponent) -> float:
    """OpenRocket RailButton volume: flange + standoff discs of the outer diameter + inner post."""
    height = component.length
    flange = component.params.get("flange_height", _RAIL_BUTTON_FLANGE_FRACTION * height)
    base = component.params.get("base_height", _RAIL_BUTTON_BASE_FRACTION * height)
    post = max(height - flange - base, 0.0)
    return (_ring_volume(component.radius_outer, 0.0, flange + base)
            + _ring_volume(component.radius_inner, 0.0, post))


def _parachute_mass(component: InternalComponent) -> float:
    canopy_area = math.pi * (component.params.get("diameter", 0.0) / 2.0) ** 2
    line_length = component.params.get("line_count", 0.0) * component.params.get("line_length", 0.0)
    return canopy_area * _density(component.material) + line_length * _density(component.line_material)


def _streamer_mass(component: InternalComponent) -> float:
    strip_area = component.params.get("strip_length", 0.0) * component.params.get("strip_width", 0.0)
    return strip_area * _density(component.material)


def _bulk_volume(component: InternalComponent) -> float:
    """Volume of tubes, rings, bulkheads and other cylindrical parts from their radii."""
    if component.kind == "railbutton":
        return _rail_button_volume(component)
    return _ring_volume(component.radius_outer, component.radius_inner, component.length)


def _single_instance_mass(component: InternalComponent) -> float:
    """Mass of one instance of an internal component from its raw dimensions and material."""
    if component.kind == "parachute":
        return _parachute_mass(component)
    if component.kind == "streamer":
        return _streamer_mass(component)
    if component.kind == "shockcord":
        return component.params.get("cord_length", 0.0) * _density(component.material)
    if component.kind == "masscomponent":
        return component.params.get("mass", 0.0)
    return _bulk_volume(component) * _density(component.material)


def internal_mass(component: InternalComponent) -> ComponentMass:
    """Mass (all instances; an override is the total) and CG of an internal or small external component."""
    if component.mass_override is not None:
        mass = component.mass_override
    else:
        mass = component.instance_count * _single_instance_mass(component)
    cg_x = component.cg_override
    if cg_x is None:
        cg_x = component.x_start + component.length / 2.0
    return ComponentMass(component.name, component.kind, mass, cg_x)


# ---------------------------------------------------------------------------------------------------------------
# Whole rocket
# ---------------------------------------------------------------------------------------------------------------

def _inside(x: float, section: BodySection) -> bool:
    return section.x_start <= x < section.x_end


def _covered_by_override(x: float, rocket: Rocket) -> bool:
    """True if x lies inside a body section whose mass override includes its children.

    The model has no parent links, so children are identified by axial position inside the section.
    """
    return any(s.mass_override is not None and s.override_includes_children and _inside(x, s)
               for s in rocket.sections)


def component_masses(rocket: Rocket) -> list[ComponentMass]:
    """Masses and CGs of every body section, fin set and internal component (motors excluded)."""
    masses = [section_mass(section) for section in rocket.sections]
    masses += [fin_set_mass(fin_set, rocket.radius_at) for fin_set in rocket.fin_sets
               if not _covered_by_override(fin_set.x_root_le, rocket)]
    masses += [internal_mass(component) for component in rocket.internals
               if not _covered_by_override(component.x_start, rocket)]
    return masses


class MassModel:
    """Rocket mass and CG over time for one motor configuration (vectorized over t, seconds from launch)."""

    def __init__(self, rocket: Rocket, config_id: str | None, curves: Mapping[str, ThrustCurve]):
        self.rocket = rocket
        self.config_id = config_id
        self.components = component_masses(rocket)
        self.dry_mass, self.dry_cg = _weighted_centroid((c.mass, c.cg_x) for c in self.components)
        self.motors: tuple[MotorRef, ...] = tuple(rocket.motors.get(config_id, ())) if config_id else ()
        self._curves = [self._curve_for(motor, curves) for motor in self.motors]

    @staticmethod
    def _curve_for(motor: MotorRef, curves: Mapping[str, ThrustCurve]) -> ThrustCurve:
        if motor.designation not in curves:
            raise MotorNotFoundError(f"no thrust curve supplied for motor {motor.manufacturer} {motor.designation}")
        return curves[motor.designation]

    @property
    def burnout_time(self) -> float:
        """Time from launch at which the last motor of the configuration burns out (0 without motors)."""
        return max((m.ignition_delay + c.burn_time for m, c in zip(self.motors, self._curves)), default=0.0)

    def _single_motor_mass(self, motor: MotorRef, curve: ThrustCurve, t: np.ndarray) -> np.ndarray:
        """Mass of one motor of the cluster at times t (full mass before its ignition)."""
        time_since_ignition = np.maximum(t - motor.ignition_delay, 0.0)
        return np.asarray(curve.motor_mass_at(time_since_ignition), dtype=float) * np.ones_like(t)

    def motor_mass_at(self, t) -> float | np.ndarray:
        """Total motor mass (kg) at time t: Σ count × motor mass over the configuration's motors."""
        times = np.asarray(t, dtype=float)
        total = np.zeros_like(times)
        for motor, curve in zip(self.motors, self._curves):
            total = total + motor.count * self._single_motor_mass(motor, curve, times)
        return float(total) if total.ndim == 0 else total

    def mass_at(self, t) -> float | np.ndarray:
        """Total rocket mass (kg) at time t."""
        return self.dry_mass + self.motor_mass_at(t)

    def cg_at(self, t) -> float | np.ndarray:
        """Axial CG (m from nose tip) at time t; each motor's CG is at its centre."""
        times = np.asarray(t, dtype=float)
        moment = np.full_like(times, self.dry_mass * self.dry_cg)
        for motor, curve in zip(self.motors, self._curves):
            motor_centre = motor.x_aft - motor.length / 2.0
            moment = moment + motor.count * self._single_motor_mass(motor, curve, times) * motor_centre
        cg = moment / np.asarray(self.mass_at(times), dtype=float)
        return float(cg) if cg.ndim == 0 else cg
