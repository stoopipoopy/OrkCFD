"""Child components of body sections (.ork <subcomponents>): fin sets, internal components and motors."""

from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field, replace
from typing import Callable, NamedTuple

from orkcfd.io.ork_archive import OrkFormatError
from orkcfd.io.ork_values import (
    axial_position,
    child_bool,
    child_float,
    child_float_or_auto,
    child_int,
    child_material,
    child_optional_float,
    child_text,
    resolve_axial_start,
)
from orkcfd.model.geometry import BodySection, FinSet, InternalComponent, MotorRef

FIN_TAGS = ("trapezoidfinset", "ellipticalfinset", "freeformfinset")
EXTERNAL_KINDS = ("launchlug", "railbutton")
CLUSTER_WARNING = "motor cluster: mass uses count × motor; CFD ignores motor layout"
_ELLIPSE_POINTS = 17
_DEFAULT_FIN_COUNT = 3          # OpenRocket default fin count
_CROSS_SECTIONS = ("square", "rounded", "airfoil")
_CLUSTER_COUNTS = {"single": 1, "double": 2, "triangle": 3, "square": 4, "diamond": 4}


@dataclass(frozen=True)
class ParentFrame:
    """Where a child component sits: its parent's absolute extent and radii (section is None for internals)."""

    x_start: float
    length: float
    outer_radius: float
    inner_radius: float
    section: BodySection | None = None

    def body_radius_at(self, x: float) -> float:
        if self.section is None:
            return self.outer_radius
        return float(self.section.radius_at(x))


class _Dimensions(NamedTuple):
    """Raw kind-specific size of an internal component; radius_inner None = OpenRocket 'auto' (inner tube)."""

    length: float
    radius_outer: float
    radius_inner: float | None
    params: dict[str, float]


# ---- fin sets -------------------------------------------------------------------------------------------

def _trapezoid_points(element: ET.Element) -> tuple[tuple[float, float], ...]:
    root, tip = child_float(element, "rootchord"), child_float(element, "tipchord")
    height, sweep = child_float(element, "height"), child_float(element, "sweeplength")
    return ((0.0, 0.0), (sweep, height), (sweep + tip, height), (root, 0.0))


def _elliptical_points(element: ET.Element) -> tuple[tuple[float, float], ...]:
    root, height = child_float(element, "rootchord"), child_float(element, "height")
    angles = [math.pi * i / (_ELLIPSE_POINTS - 1) for i in range(_ELLIPSE_POINTS)]
    points = [(root / 2.0 * (1.0 - math.cos(a)), height * math.sin(a)) for a in angles]
    points[0], points[-1] = (0.0, 0.0), (root, 0.0)
    return tuple(points)


def _freeform_points(element: ET.Element) -> tuple[tuple[float, float], ...]:
    points = []
    for point in element.findall("finpoints/point"):
        try:
            points.append((float(point.get("x", "nan")), float(point.get("y", "nan"))))
        except ValueError as error:
            raise OrkFormatError(f"invalid fin point in {child_text(element, 'name')!r}") from error
    return tuple(points)


_FIN_POINT_BUILDERS: dict[str, Callable[[ET.Element], tuple[tuple[float, float], ...]]] = {
    "trapezoidfinset": _trapezoid_points,
    "ellipticalfinset": _elliptical_points,
    "freeformfinset": _freeform_points,
}


def parse_fin_set(element: ET.Element, frame: ParentFrame) -> FinSet:
    """FinSet with absolute root-LE position; angles converted from degrees to radians."""
    name = child_text(element, "name") or element.tag
    points = _FIN_POINT_BUILDERS[element.tag](element)
    if len(points) < 3 or not all(math.isfinite(v) for p in points for v in p):
        raise OrkFormatError(f"fin set {name!r} has no valid fin outline")
    root_chord = points[-1][0] - points[0][0]
    method, offset = axial_position(element)
    x_root_le = resolve_axial_start(method, offset, frame.x_start, frame.length, root_chord)
    cross_section = (child_text(element, "crosssection") or "square").lower()
    angle_deg = child_optional_float(element, "angleoffset")
    if angle_deg is None:     # OpenRocket writes the fin base rotation as both <angleoffset> and <rotation>
        angle_deg = child_float(element, "rotation")
    return FinSet(
        name=name, x_root_le=x_root_le,
        count=child_int(element, "instancecount", child_int(element, "fincount", _DEFAULT_FIN_COUNT)),
        points=points, thickness=child_float(element, "thickness"),
        cross_section=cross_section if cross_section in _CROSS_SECTIONS else "square",
        cant=math.radians(child_float(element, "cant")), base_angle=math.radians(angle_deg),
        body_radius=frame.body_radius_at(x_root_le),
        material=child_material(element), fillet_radius=child_float(element, "filletradius"),
        fillet_material=child_material(element, "filletmaterial"),
        tab_height=child_float(element, "tabheight"), tab_length=child_float(element, "tablength"),
        mass_override=child_optional_float(element, "overridemass"),
        finish=child_text(element, "finish") or "normal",
    )


# ---- internal components --------------------------------------------------------------------------------

def _radius(element: ET.Element, tag: str, auto_value: float) -> float:
    value = child_float_or_auto(element, tag)
    return auto_value if value is None else value


def _tube(element: ET.Element, frame: ParentFrame, radius_tag: str = "outerradius") -> _Dimensions:
    outer = _radius(element, radius_tag, frame.inner_radius)
    inner = max(outer - child_float(element, "thickness"), 0.0)
    return _Dimensions(child_float(element, "length"), outer, inner, {})


def _centering_ring(element: ET.Element, frame: ParentFrame) -> _Dimensions:
    outer = _radius(element, "outerradius", frame.inner_radius)
    return _Dimensions(child_float(element, "length"), outer, child_float_or_auto(element, "innerradius"), {})


def _bulkhead(element: ET.Element, frame: ParentFrame) -> _Dimensions:
    return _Dimensions(child_float(element, "length"), _radius(element, "outerradius", frame.inner_radius), 0.0, {})


def _launch_lug(element: ET.Element, frame: ParentFrame) -> _Dimensions:
    return _tube(element, frame, radius_tag="radius")


def _rail_button(element: ET.Element, frame: ParentFrame) -> _Dimensions:
    """Rail button: length = total height (radial extent, used by the mass model as the cylinder length)."""
    params = {"base_height": child_float(element, "baseheight"), "flange_height": child_float(element, "flangeheight")}
    return _Dimensions(child_float(element, "height"), child_float(element, "outerdiameter") / 2.0,
                       child_float(element, "innerdiameter") / 2.0, params)


def _packed(element: ET.Element, frame: ParentFrame, params: dict[str, float]) -> _Dimensions:
    outer = _radius(element, "packedradius", frame.inner_radius)
    return _Dimensions(child_float(element, "packedlength"), outer, 0.0, params)


def _parachute(element: ET.Element, frame: ParentFrame) -> _Dimensions:
    return _packed(element, frame, {"diameter": child_float(element, "diameter"),
                                    "line_count": child_float(element, "linecount"),
                                    "line_length": child_float(element, "linelength")})


def _streamer(element: ET.Element, frame: ParentFrame) -> _Dimensions:
    return _packed(element, frame, {"strip_length": child_float(element, "striplength"),
                                    "strip_width": child_float(element, "stripwidth")})


def _shock_cord(element: ET.Element, frame: ParentFrame) -> _Dimensions:
    return _packed(element, frame, {"cord_length": child_float(element, "cordlength")})


def _mass_component(element: ET.Element, frame: ParentFrame) -> _Dimensions:
    return _packed(element, frame, {"mass": child_float(element, "mass")})


INTERNAL_PARSERS: dict[str, Callable[[ET.Element, ParentFrame], _Dimensions]] = {
    "innertube": _tube, "tubecoupler": _tube, "engineblock": _tube,
    "centeringring": _centering_ring, "bulkhead": _bulkhead,
    "launchlug": _launch_lug, "railbutton": _rail_button,
    "parachute": _parachute, "streamer": _streamer, "shockcord": _shock_cord, "masscomponent": _mass_component,
}


def parse_internal(element: ET.Element, frame: ParentFrame) -> tuple[InternalComponent, bool]:
    """InternalComponent with absolute x; the flag is True when the inner radius is 'auto' (resolved later)."""
    size = INTERNAL_PARSERS[element.tag](element, frame)
    method, offset = axial_position(element)
    x_start = resolve_axial_start(method, offset, frame.x_start, frame.length, size.length)
    cg_offset = child_optional_float(element, "overridecg")
    component = InternalComponent(
        kind=element.tag, name=child_text(element, "name") or element.tag,
        x_start=x_start, length=size.length,
        radius_outer=size.radius_outer, radius_inner=size.radius_inner or 0.0,
        material=child_material(element), line_material=child_material(element, "linematerial"),
        mass_override=child_optional_float(element, "overridemass"),
        cg_override=None if cg_offset is None else x_start + cg_offset,
        instance_count=max(child_int(element, "instancecount", 1), 1),
        params=size.params, is_external=element.tag in EXTERNAL_KINDS,
    )
    return component, size.radius_inner is None


def resolve_auto_inner_radius(ring: InternalComponent, internals: list[InternalComponent]) -> InternalComponent:
    """Auto ring inner radius = outer radius of the largest inner tube overlapping the ring axially, else 0."""
    ring_end = ring.x_start + ring.length
    overlapping = [c.radius_outer for c in internals if c.kind == "innertube"
                   and c.x_start < ring_end + 1e-9 and c.x_start + c.length > ring.x_start - 1e-9]
    return replace(ring, radius_inner=max(overlapping, default=0.0))


# ---- motors ---------------------------------------------------------------------------------------------

def cluster_count(element: ET.Element) -> int:
    """Motor count from an OpenRocket cluster configuration name ('single', '3-row', 'square', ...)."""
    name = (child_text(element, "clusterconfiguration") or "single").lower()
    if name in _CLUSTER_COUNTS:
        return _CLUSTER_COUNTS[name]
    leading = re.match(r"(\d+)", name)
    return int(leading.group(1)) if leading else 1


def _motor_delay(element: ET.Element) -> float | None:
    text = (child_text(element, "delay") or "none").lower()
    if text in ("none", "nan", "plugged"):
        return None
    return child_optional_float(element, "delay")


def parse_motors(element: ET.Element, mount_x_end: float) -> list[MotorRef]:
    """MotorRefs of a motor mount (inner tube or body tube with <motormount>), one per configuration."""
    mount = element.find("motormount")
    if mount is None:
        return []
    overhang = child_float(mount, "overhang")
    default_delay = child_float(mount, "ignitiondelay")
    ignition = {c.get("configid"): child_float(c, "ignitiondelay", default_delay)
                for c in mount.findall("ignitionconfiguration")}
    count = cluster_count(element)
    return [MotorRef(
        config_id=motor.get("configid") or "", manufacturer=child_text(motor, "manufacturer") or "",
        designation=child_text(motor, "designation") or "", diameter=child_float(motor, "diameter"),
        length=child_float(motor, "length"), delay=_motor_delay(motor),
        x_aft=mount_x_end + overhang, ignition_delay=ignition.get(motor.get("configid"), default_delay),
        count=count,
    ) for motor in mount.findall("motor")]


# ---- collection over the component tree -------------------------------------------------------------------

@dataclass
class ComponentCollector:
    """Walks <subcomponents> trees and accumulates fins, internals, motors, unsupported parts and warnings."""

    fin_sets: list[FinSet] = field(default_factory=list)
    internals: list[InternalComponent] = field(default_factory=list)
    motors: dict[str, list[MotorRef]] = field(default_factory=dict)
    unsupported: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    _auto_inner: list[int] = field(default_factory=list)

    def add_children(self, element: ET.Element, frame: ParentFrame) -> None:
        """Parse every component under element/<subcomponents>, recursing into nested children."""
        for child in element.findall("subcomponents/*"):
            if child.tag in FIN_TAGS:
                self.fin_sets.append(parse_fin_set(child, frame))
            elif child.tag in INTERNAL_PARSERS:
                self._add_internal(child, frame)
            else:
                self.mark_unsupported(child)

    def add_motors(self, element: ET.Element, mount_x_end: float) -> None:
        for motor in parse_motors(element, mount_x_end):
            self.motors.setdefault(motor.config_id, []).append(motor)
            if motor.count > 1 and CLUSTER_WARNING not in self.warnings:
                self.warnings.append(CLUSTER_WARNING)

    def mark_unsupported(self, element: ET.Element) -> None:
        label = f"{element.tag} '{child_text(element, 'name') or element.tag}'"
        self.unsupported.append(label)
        self.warnings.append(f"unsupported component {label} ignored")

    def resolved_internals(self) -> tuple[InternalComponent, ...]:
        """Internals with 'auto' ring inner radii resolved against the inner tubes."""
        internals = list(self.internals)
        for index in self._auto_inner:
            internals[index] = resolve_auto_inner_radius(internals[index], self.internals)
        return tuple(internals)

    def _add_internal(self, element: ET.Element, frame: ParentFrame) -> None:
        component, inner_is_auto = parse_internal(element, frame)
        if inner_is_auto:
            self._auto_inner.append(len(self.internals))
        self.internals.append(component)
        x_end = component.x_start + component.length
        self.add_motors(element, x_end)
        self.add_children(element, ParentFrame(component.x_start, component.length,
                                               component.radius_outer, component.radius_inner))
