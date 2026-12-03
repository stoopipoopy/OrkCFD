"""Typed readers for OpenRocket XML values (numbers, "auto" values, booleans, materials, positions)."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET

from orkcfd.io.ork_archive import OrkFormatError
from orkcfd.model.geometry import Material

_AUTO = "auto"
_MATERIAL_KINDS = ("bulk", "surface", "line")


def child_text(element: ET.Element, tag: str) -> str | None:
    """Stripped text of the first child `tag`, or None when the child is absent."""
    child = element.find(tag)
    if child is None or child.text is None:
        return None
    return child.text.strip()


def parse_number(text: str | None, what: str) -> float | None:
    """Parse an OpenRocket number; 'auto 0.03' gives 0.03, bare 'auto' or missing gives None."""
    if text is None or text == "":
        return None
    if text.lower().startswith(_AUTO):
        text = text[len(_AUTO):].strip()
        if not text:
            return None
    try:
        return float(text)
    except ValueError as error:
        raise OrkFormatError(f"invalid number {text!r} for {what}") from error


def child_float(element: ET.Element, tag: str, default: float = 0.0) -> float:
    """Finite numeric child value; `default` when absent or bare 'auto'; NaN/Infinity raise OrkFormatError."""
    value = child_float_or_auto(element, tag)
    return default if value is None else value


def child_float_or_auto(element: ET.Element, tag: str) -> float | None:
    """Finite numeric child value, or None when the value is bare 'auto' or absent (caller resolves it)."""
    value = parse_number(child_text(element, tag), f"<{tag}>")
    if value is not None and not math.isfinite(value):
        name = child_text(element, "name") or element.tag
        raise OrkFormatError(f"non-finite value {value} for <{tag}> of {name!r}")
    return value


def child_optional_float(element: ET.Element, tag: str) -> float | None:
    """Numeric child value or None when absent; non-finite values (e.g. NaN) also give None."""
    value = parse_number(child_text(element, tag), f"<{tag}>")
    return value if value is not None and math.isfinite(value) else None


def attr_float(element: ET.Element, name: str) -> float | None:
    """Numeric attribute or None when absent / not finite."""
    value = parse_number(element.get(name), f"attribute {name}")
    return value if value is not None and math.isfinite(value) else None


def child_bool(element: ET.Element, tag: str, default: bool = False) -> bool:
    text = child_text(element, tag)
    return default if text is None else text.lower() == "true"


def child_int(element: ET.Element, tag: str, default: int) -> int:
    value = child_optional_float(element, tag)
    return default if value is None else int(round(value))


def child_material(element: ET.Element, tag: str = "material") -> Material | None:
    """Material from `<material type="bulk" density="...">name</material>`, or None when absent."""
    child = element.find(tag)
    if child is None:
        return None
    kind = (child.get("type") or "bulk").lower()
    if kind not in _MATERIAL_KINDS:
        kind = "bulk"
    density = parse_number(child.get("density"), f"<{tag}> density") or 0.0
    return Material(name=(child.text or "").strip(), kind=kind, density=density)


def axial_position(element: ET.Element) -> tuple[str, float]:
    """(method, offset) from <axialoffset method=...>, falling back to <position type=...>; default top 0."""
    for tag, method_attr in (("axialoffset", "method"), ("position", "type")):
        node = element.find(tag)
        if node is not None:
            value = parse_number(node.text, f"<{tag}>") or 0.0
            if not math.isfinite(value):
                name = element.findtext("name") or element.tag
                raise OrkFormatError(f"non-finite <{tag}> value {node.text!r} in component '{name}'")
            return (node.get(method_attr) or "top").lower(), value
    return "top", 0.0


def resolve_axial_start(method: str, offset: float, parent_x: float, parent_length: float, length: float) -> float:
    """Absolute x of a child's fore end relative to its parent (OpenRocket axial methods)."""
    if method == "middle":
        return parent_x + (parent_length - length) / 2.0 + offset
    if method == "bottom":
        return parent_x + parent_length - length + offset
    if method == "absolute":
        return offset
    if method == "after":
        return parent_x + parent_length + offset
    return parent_x + offset    # "top" and unknown methods
