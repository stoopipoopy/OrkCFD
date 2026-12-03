"""Build a Rocket from the .ork <rocket> element: stacked body sections, 'auto' radii, child components."""

from __future__ import annotations

import logging
import xml.etree.ElementTree as ET
from dataclasses import dataclass

from orkcfd.io.ork_archive import OrkFormatError
from orkcfd.io.ork_parts import ComponentCollector, ParentFrame
from orkcfd.io.ork_values import (
    child_bool,
    child_float,
    child_float_or_auto,
    child_material,
    child_optional_float,
    child_text,
)
from orkcfd.model.geometry import BodySection, MotorRef, NoseShape, Rocket, Shoulder

logger = logging.getLogger(__name__)

BODY_TAGS = ("nosecone", "bodytube", "transition")
_REFERENCE_TYPES = ("maximum", "nosecone", "custom")
_DEFAULT_SHAPE_PARAMS = {NoseShape.OGIVE: 1.0, NoseShape.POWER: 0.5, NoseShape.PARABOLIC: 1.0}


@dataclass
class _RawSection:
    """A body section before 'auto' radii are resolved (None = auto)."""

    element: ET.Element
    x_start: float
    length: float
    r_fore: float | None
    r_aft: float | None

    @property
    def kind(self) -> str:
        return self.element.tag


def parse_rocket(root: ET.Element) -> tuple[Rocket, list[str]]:
    """Rocket and parse warnings from the <openrocket> root element."""
    rocket_element = root.find("rocket")
    if rocket_element is None:
        raise OrkFormatError("the file contains no <rocket> definition")
    collector = ComponentCollector()
    raw_sections = _stack_body_sections(rocket_element, collector)
    if not raw_sections:
        raise OrkFormatError("the rocket has no nose cone, body tube or transition")
    _resolve_auto_radii(raw_sections, collector.warnings)
    _check_body_dimensions(raw_sections)
    sections = _build_sections(raw_sections)
    for raw, section in zip(raw_sections, sections):
        collector.add_motors(raw.element, section.x_end)
        collector.add_children(raw.element, _section_frame(section))
    reference_type = _reference_type(rocket_element, collector.warnings)
    rocket = Rocket(
        name=child_text(rocket_element, "name") or "Unnamed rocket",
        sections=tuple(sections), fin_sets=tuple(collector.fin_sets), internals=collector.resolved_internals(),
        motors=_motor_configurations(rocket_element, collector.motors),
        default_config_id=_default_config_id(rocket_element, collector.motors),
        unsupported=tuple(collector.unsupported), reference_type=reference_type,
        custom_reference_length=child_float(rocket_element, "customreference"),
    )
    return rocket, collector.warnings


# ---- body sections ------------------------------------------------------------------------------------

def _stack_body_sections(rocket_element: ET.Element, collector: ComponentCollector) -> list[_RawSection]:
    """Body components of all stages, stacked nose to tail in document order."""
    raw_sections: list[_RawSection] = []
    x_cursor = 0.0
    for stage in rocket_element.findall("subcomponents/*"):
        if stage.tag != "stage":
            collector.mark_unsupported(stage)
            continue
        for component in stage.findall("subcomponents/*"):
            if component.tag not in BODY_TAGS:
                collector.mark_unsupported(component)
                continue
            raw = _raw_section(component, x_cursor)
            raw_sections.append(raw)
            x_cursor += raw.length
    return raw_sections


def _raw_section(element: ET.Element, x_start: float) -> _RawSection:
    length = child_float(element, "length")
    if element.tag == "bodytube":
        radius = child_float_or_auto(element, "radius")
        return _RawSection(element, x_start, length, radius, radius)
    if element.tag == "transition":
        return _RawSection(element, x_start, length, child_float_or_auto(element, "foreradius"),
                           child_float_or_auto(element, "aftradius"))
    base = child_float_or_auto(element, "aftradius")
    if child_bool(element, "isflipped"):     # flipped nose = tail cone
        return _RawSection(element, x_start, length, base, 0.0)
    return _RawSection(element, x_start, length, 0.0, base)


def _resolve_auto_radii(raw_sections: list[_RawSection], warnings: list[str]) -> None:
    """Fill 'auto' radii from adjacent sections (OpenRocket semantics); body tubes keep one radius."""
    changed = True
    while changed:
        changed = False
        for index, raw in enumerate(raw_sections):
            before = (raw.r_fore, raw.r_aft)
            if raw.r_fore is None and index > 0:
                raw.r_fore = raw_sections[index - 1].r_aft
            if raw.r_aft is None and index + 1 < len(raw_sections):
                raw.r_aft = raw_sections[index + 1].r_fore
            if raw.kind == "bodytube":
                raw.r_fore = raw.r_aft = raw.r_fore if raw.r_fore is not None else raw.r_aft
            changed = changed or before != (raw.r_fore, raw.r_aft)
    _default_unresolved_radii(raw_sections, warnings)


def _default_unresolved_radii(raw_sections: list[_RawSection], warnings: list[str]) -> None:
    """Give still-'auto' radii the largest known radius; a rocket without any radius is rejected."""
    known = [r for raw in raw_sections for r in (raw.r_fore, raw.r_aft) if r is not None]
    fallback = max(known, default=0.0)
    unresolved = [raw for raw in raw_sections if raw.r_fore is None or raw.r_aft is None]
    if unresolved and fallback <= 0.0:
        raise OrkFormatError("the body radii are all 'auto' and cannot be resolved; set a body tube radius")
    for raw in unresolved:
        name = child_text(raw.element, "name") or raw.kind
        warnings.append(f"automatic radius of {name!r} could not be resolved; using {fallback:.4f} m")
        raw.r_fore = fallback if raw.r_fore is None else raw.r_fore
        raw.r_aft = fallback if raw.r_aft is None else raw.r_aft


def _check_body_dimensions(raw_sections: list[_RawSection]) -> None:
    """Reject negative lengths/radii and a body without any radius (no reference area)."""
    for raw in raw_sections:
        if raw.length < 0.0 or raw.r_fore < 0.0 or raw.r_aft < 0.0:
            name = child_text(raw.element, "name") or raw.kind
            raise OrkFormatError(f"body component {name!r} has a negative length or radius")
    if max(max(raw.r_fore, raw.r_aft) for raw in raw_sections) <= 0.0:
        raise OrkFormatError("the rocket body has zero radius everywhere (no reference area)")


def _build_sections(raw_sections: list[_RawSection]) -> list[BodySection]:
    sections = []
    for index, raw in enumerate(raw_sections):
        previous = raw_sections[index - 1] if index > 0 else None
        following = raw_sections[index + 1] if index + 1 < len(raw_sections) else None
        sections.append(_body_section(raw, previous, following))
    return sections


def _body_section(raw: _RawSection, previous: _RawSection | None, following: _RawSection | None) -> BodySection:
    element = raw.element
    shape = _shape(element)
    thickness = child_float(element, "thickness")
    return BodySection(
        kind=raw.kind, name=child_text(element, "name") or raw.kind,
        x_start=raw.x_start, length=raw.length, r_fore=raw.r_fore, r_aft=raw.r_aft,
        shape=shape, shape_param=child_float(element, "shapeparameter", _DEFAULT_SHAPE_PARAMS.get(shape, 0.0)),
        thickness=thickness, filled=child_bool(element, "filled"),
        material=child_material(element), mass_override=child_optional_float(element, "overridemass"),
        override_includes_children=child_bool(element, "overridesubcomponentsmass"),
        fore_shoulder=_shoulder(element, "fore", _inner_radius(previous, "aft", raw.r_fore - thickness)),
        aft_shoulder=_shoulder(element, "aft", _inner_radius(following, "fore", raw.r_aft - thickness)),
        finish=child_text(element, "finish") or "normal",
    )


def _shape(element: ET.Element) -> NoseShape:
    if element.tag == "bodytube":
        return NoseShape.CYLINDER
    text = (child_text(element, "shape") or "conical").lower()
    try:
        return NoseShape(text)
    except ValueError:
        logger.warning("unknown nose/transition shape %r treated as conical", text)
        return NoseShape.CONICAL


def _inner_radius(neighbour: _RawSection | None, end: str, fallback: float) -> float:
    """Inner radius of the neighbouring section at its touching end (where an 'auto' shoulder fits)."""
    if neighbour is None:
        return max(fallback, 0.0)
    radius = neighbour.r_aft if end == "aft" else neighbour.r_fore
    return max(radius - child_float(neighbour.element, "thickness"), 0.0)


def _shoulder(element: ET.Element, end: str, auto_radius: float) -> Shoulder | None:
    length = child_float(element, f"{end}shoulderlength")
    if length <= 0.0:
        return None
    radius = child_float_or_auto(element, f"{end}shoulderradius")
    return Shoulder(radius=auto_radius if radius is None else radius, length=length,
                    thickness=child_float(element, f"{end}shoulderthickness"),
                    capped=child_bool(element, f"{end}shouldercapped"))


def _section_frame(section: BodySection) -> ParentFrame:
    outer = section.r_aft if section.kind == "nosecone" else max(section.r_fore, section.r_aft)
    inner = max(outer - section.thickness, 0.0)
    return ParentFrame(section.x_start, section.length, outer, inner, section)


# ---- rocket-level settings ---------------------------------------------------------------------------

def _reference_type(rocket_element: ET.Element, warnings: list[str]) -> str:
    text = (child_text(rocket_element, "referencetype") or "maximum").lower()
    if text not in _REFERENCE_TYPES:
        warnings.append(f"unknown reference type {text!r}; using the maximum diameter")
        return "maximum"
    return text


def _declared_config_ids(rocket_element: ET.Element) -> list[str]:
    return [c.get("configid") for c in rocket_element.findall("motorconfiguration") if c.get("configid")]


def _motor_configurations(rocket_element: ET.Element,
                          motors: dict[str, list[MotorRef]]) -> dict[str, tuple[MotorRef, ...]]:
    """Every declared configuration (empty tuple when it has no motor) plus any configuration with motors."""
    configs = {config_id: () for config_id in _declared_config_ids(rocket_element)}
    configs.update({config_id: tuple(refs) for config_id, refs in motors.items()})
    return configs


def _default_config_id(rocket_element: ET.Element, motors: dict[str, list[MotorRef]]) -> str | None:
    for config in rocket_element.findall("motorconfiguration"):
        if config.get("default") == "true" and config.get("configid"):
            return config.get("configid")
    declared = _declared_config_ids(rocket_element)
    if declared:
        return declared[0]
    return next(iter(motors), None)
