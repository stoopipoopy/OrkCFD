"""Rocket geometry dataclasses and the body-of-revolution shape formulas (the only home of shape math)."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from enum import Enum
from typing import Literal, Mapping

import numpy as np

_MIN_OGIVE_PARAM = 0.001     # OpenRocket: ogive parameter below this is treated as a cone
_MIN_POWER_PARAM = 1e-5      # OpenRocket: power series with ~zero exponent is a cylinder


@dataclass(frozen=True)
class Material:
    """A named material; density in kg/m3 (bulk), kg/m2 (surface) or kg/m (line)."""

    name: str
    kind: Literal["bulk", "surface", "line"]
    density: float


class NoseShape(str, Enum):
    """OpenRocket shape families for nose cones and transitions."""

    CONICAL = "conical"
    OGIVE = "ogive"
    ELLIPSOID = "ellipsoid"
    POWER = "power"
    PARABOLIC = "parabolic"
    HAACK = "haack"
    CYLINDER = "cylinder"


@dataclass(frozen=True)
class Shoulder:
    """Nose/transition shoulder (inserted tube)."""

    radius: float
    length: float
    thickness: float
    capped: bool


def _ogive_profile(xi: np.ndarray, length: float, radius: float, param: float) -> np.ndarray:
    """OpenRocket ogive radius at normalized position xi (0 = tip)."""
    if param < _MIN_OGIVE_PARAM:
        return radius * xi
    if length < radius:    # OpenRocket: scale instead of computing an impossible ogive
        return radius * _ogive_profile(xi, length / radius, 1.0, param)
    circle_r = np.sqrt((length**2 + radius**2) * (((2.0 - param) * length) ** 2 + (param * radius) ** 2)
                       / (4.0 * (param * radius) ** 2))
    centre_x = length / param
    y0 = np.sqrt(max(circle_r**2 - centre_x**2, 0.0))
    return np.sqrt(np.maximum(circle_r**2 - (centre_x - xi * length) ** 2, 0.0)) - y0


def shape_profile(shape: NoseShape, xi: np.ndarray, length: float, radius: float, param: float) -> np.ndarray:
    """Radius of a shape of base radius `radius` at xi = x/L measured from its small end (§5.1a)."""
    xi = np.clip(np.asarray(xi, dtype=float), 0.0, 1.0)
    if shape is NoseShape.CONICAL:
        return radius * xi
    if shape is NoseShape.OGIVE:
        return _ogive_profile(xi, length, radius, param)
    if shape is NoseShape.ELLIPSOID:
        return radius * np.sqrt(np.maximum(2.0 * xi - xi**2, 0.0))
    if shape is NoseShape.POWER:
        if param <= _MIN_POWER_PARAM:
            return np.where(xi <= 0.0, 0.0, radius)
        return radius * xi**param
    if shape is NoseShape.PARABOLIC:
        return radius * (2.0 * xi - param * xi**2) / (2.0 - param)
    if shape is NoseShape.HAACK:
        theta = np.arccos(1.0 - 2.0 * xi)
        inner = theta - np.sin(2.0 * theta) / 2.0 + param * np.sin(theta) ** 3
        return radius / np.sqrt(np.pi) * np.sqrt(np.maximum(inner, 0.0))
    return np.full_like(xi, radius)   # CYLINDER


@dataclass(frozen=True)
class BodySection:
    """External body section: nose cone, body tube or transition (incl. boattail and flipped nose)."""

    kind: Literal["nosecone", "bodytube", "transition"]
    name: str
    x_start: float
    length: float
    r_fore: float
    r_aft: float
    shape: NoseShape
    shape_param: float
    thickness: float
    filled: bool
    material: Material | None
    mass_override: float | None
    override_includes_children: bool
    fore_shoulder: Shoulder | None
    aft_shoulder: Shoulder | None
    finish: str

    @property
    def x_end(self) -> float:
        return self.x_start + self.length

    def radius_at(self, x: np.ndarray) -> np.ndarray:
        """Outer radius at absolute x (clamped to the section); small end is xi = 0 (OpenRocket convention)."""
        x = np.asarray(x, dtype=float)
        if self.length <= 0.0 or self.r_fore == self.r_aft:
            return np.full_like(x, self.r_fore)
        r_small, r_large = min(self.r_fore, self.r_aft), max(self.r_fore, self.r_aft)
        xi = (x - self.x_start) / self.length
        if self.r_fore > self.r_aft:          # converging: small end is aft (boattail / tail cone)
            xi = 1.0 - xi
        return r_small + shape_profile(self.shape, xi, self.length, r_large - r_small, self.shape_param)


@dataclass(frozen=True)
class FinSet:
    """A set of identical fins; `points` are fin-local (x aft from root LE, y outward), root edge on y = 0."""

    name: str
    x_root_le: float
    count: int
    points: tuple[tuple[float, float], ...]
    thickness: float
    cross_section: Literal["square", "rounded", "airfoil"]
    cant: float
    base_angle: float
    body_radius: float
    material: Material | None
    fillet_radius: float
    fillet_material: Material | None
    tab_height: float
    tab_length: float
    mass_override: float | None
    finish: str

    @property
    def root_chord(self) -> float:
        root_x = [x for x, y in self.points if abs(y) < 1e-9]
        if len(root_x) < 2:
            root_x = [self.points[0][0], self.points[-1][0]]
        return max(root_x) - min(root_x)

    @property
    def span(self) -> float:
        return max(y for _, y in self.points)

    @property
    def planform_area(self) -> float:
        """Area of one fin's planform (shoelace formula)."""
        xs = np.array([p[0] for p in self.points])
        ys = np.array([p[1] for p in self.points])
        return 0.5 * abs(float(np.dot(xs, np.roll(ys, -1)) - np.dot(ys, np.roll(xs, -1))))

    @property
    def tip_chord_equivalent(self) -> float:
        """Tip chord of the trapezoid with the same root chord, span and area."""
        if self.span <= 0.0:
            return 0.0
        return max(2.0 * self.planform_area / self.span - self.root_chord, 0.0)


@dataclass(frozen=True)
class InternalComponent:
    """Internal (or small external) component with raw dimensions only; masses live in physics/mass.py."""

    kind: str
    name: str
    x_start: float
    length: float
    radius_outer: float
    radius_inner: float
    material: Material | None
    line_material: Material | None
    mass_override: float | None
    cg_override: float | None
    instance_count: int
    params: Mapping[str, float]
    is_external: bool


@dataclass(frozen=True)
class MotorRef:
    """Motor placed in a motor mount for one configuration (thrust curve is looked up separately)."""

    config_id: str
    manufacturer: str
    designation: str
    diameter: float
    length: float
    delay: float | None
    x_aft: float
    ignition_delay: float
    count: int = 1

    @property
    def x_fore(self) -> float:
        return self.x_aft - self.length


@dataclass(frozen=True)
class Rocket:
    """Whole rocket: external body sections (sorted, contiguous), fin sets, internals and motor configs."""

    name: str
    sections: tuple[BodySection, ...]
    fin_sets: tuple[FinSet, ...]
    internals: tuple[InternalComponent, ...]
    motors: Mapping[str, tuple[MotorRef, ...]]
    default_config_id: str | None
    unsupported: tuple[str, ...]
    reference_type: Literal["maximum", "nosecone", "custom"] = "maximum"
    custom_reference_length: float = 0.0

    @property
    def x_start(self) -> float:
        return self.sections[0].x_start if self.sections else 0.0

    @property
    def length(self) -> float:
        if not self.sections:
            return 0.0
        return max(s.x_end for s in self.sections) - self.x_start

    @property
    def max_radius(self) -> float:
        return max((max(s.r_fore, s.r_aft) for s in self.sections), default=0.0)

    @property
    def reference_length(self) -> float:
        """Reference diameter as OpenRocket defines it for the rocket's reference type."""
        if self.reference_type == "custom" and self.custom_reference_length > 0.0:
            return self.custom_reference_length
        if self.reference_type == "nosecone":
            noses = [s for s in self.sections if s.kind == "nosecone"]
            if noses:
                return 2.0 * noses[0].r_aft
        return 2.0 * self.max_radius

    @property
    def reference_area(self) -> float:
        return float(np.pi * (self.reference_length / 2.0) ** 2)

    def radius_at(self, x: np.ndarray) -> np.ndarray:
        """External body radius at absolute x (0 outside the body; aft section wins at a joint)."""
        x = np.asarray(x, dtype=float)
        radius = np.zeros_like(x)
        for section in self.sections:
            inside = (x >= section.x_start) & (x <= section.x_end)
            radius = np.where(inside, section.radius_at(x), radius)
        return radius

    def outline(self, n: int = 400) -> tuple[np.ndarray, np.ndarray]:
        """(x, r) of the external body profile; points are shared out by section length.

        Section joints appear twice (once per section) so diameter steps are exact.
        """
        total = self.length
        xs, rs = [], []
        for section in self.sections:
            count = max(2, int(round(n * section.length / total))) if total > 0 else 2
            x = np.linspace(section.x_start, section.x_end, count)
            xs.append(x)
            rs.append(section.radius_at(x))
        if not xs:
            return np.zeros(0), np.zeros(0)
        return np.concatenate(xs), np.concatenate(rs)

    def geometry_key(self) -> str:
        """Stable sha256 of the rocket's repr, used as a cache key."""
        return hashlib.sha256(repr(self).encode("utf-8")).hexdigest()
