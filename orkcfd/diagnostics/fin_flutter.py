"""Fin-flutter estimate (NACA TN-4197, Martin) at the maximum-velocity point of the ascent."""

from __future__ import annotations

import math
import re

from orkcfd.diagnostics.context import DiagnosticContext, ambient_air_at, max_ascent_velocity
from orkcfd.model import Finding, FinSet, Severity

GIGAPASCAL = 1e9
# Approximate shear moduli by material-name keyword (Pa). Rough handbook/hobby values for an *estimate*
# (wood: USDA Wood Handbook FPL-GTR-190 order of magnitude; composites/plastics: typical datasheet values).
SHEAR_MODULUS_BY_KEYWORD = (
    (("plywood",), 0.62 * GIGAPASCAL),
    (("balsa",), 0.03 * GIGAPASCAL),
    (("basswood",), 0.4 * GIGAPASCAL),
    (("g10", "g-10", "fiberglass", "fibreglass", "glass"), 4.0 * GIGAPASCAL),
    (("carbon",), 5.0 * GIGAPASCAL),
    (("aluminum", "aluminium"), 26.0 * GIGAPASCAL),
    (("pla", "polylactic"), 1.2 * GIGAPASCAL),
    (("petg", "abs"), 0.8 * GIGAPASCAL),
    (("cardboard", "paper"), 0.1 * GIGAPASCAL),
)
MARTIN_CONSTANT = 1.337           # NACA TN-4197 constant as given in Apogee "Peak of Flight" #291 (consistent units)
FLUTTER_WARNING_FRACTION = 0.8    # warn when max velocity exceeds this fraction of the flutter speed


def shear_modulus(material_name: str) -> float | None:
    """Shear modulus (Pa) for a material name by whole-word keyword, None if unknown."""
    words = set(re.findall(r"[a-z0-9-]+", material_name.lower()))
    for keywords, modulus in SHEAR_MODULUS_BY_KEYWORD:
        if words.intersection(keywords):
            return modulus
    return None


def flutter_velocity(fins: FinSet, shear: float, pressure: float, sound_speed: float) -> float:
    """Martin's flutter speed V_f = a·sqrt(G / (1.337·AR³·p·(λ+1) / (2(AR+2)(t/c)³))) for one fin set."""
    area = fins.planform_area
    aspect_ratio = fins.span**2 / area
    taper = fins.tip_chord_equivalent / fins.root_chord
    thickness_ratio = fins.thickness / fins.root_chord
    denominator = (MARTIN_CONSTANT * aspect_ratio**3 * pressure * (taper + 1.0)
                   / (2.0 * (aspect_ratio + 2.0) * thickness_ratio**3))
    return sound_speed * math.sqrt(shear / denominator)


def _not_evaluated(fins: FinSet, reason: str) -> Finding:
    return Finding("FLUTTER_NOT_EVALUATED", Severity.INFO, f"Flutter not evaluated ({fins.name})",
                   f"Fin flutter not evaluated: {reason}.")


def _assess(fins: FinSet, velocity: float, time: float, flutter: float) -> Finding | None:
    if velocity <= FLUTTER_WARNING_FRACTION * flutter:
        return None
    # Always a WARNING (orchestrator decision): Martin's formula is a conservative estimate and the shear moduli
    # are approximate defaults, so exceeding V_f is a strong hint, not a verdict.
    verdict = "exceeds" if velocity > flutter else "is close to"
    return Finding("FIN_FLUTTER", Severity.WARNING, f"Fin flutter risk ({fins.name})",
                   f"Maximum velocity {velocity:.0f} m/s {verdict} the estimated flutter speed V_f = {flutter:.0f} m/s "
                   f"({velocity / flutter:.0%}; NACA TN-4197 estimate with approximate material shear modulus). "
                   "Use thicker or stiffer fins, or a smaller span.", time=time, x=fins.x_root_le)


def _check_fin_set(ctx: DiagnosticContext, fins: FinSet, peak: tuple[float, float]) -> Finding | None:
    if fins.planform_area <= 0.0 or fins.root_chord <= 0.0 or fins.thickness <= 0.0:
        return None   # reported by GEOMETRY_INVALID
    shear = shear_modulus(fins.material.name) if fins.material is not None else None
    if shear is None:
        name = fins.material.name if fins.material is not None else "none"
        return _not_evaluated(fins, f"unknown shear modulus for material {name!r}")
    time, velocity = peak
    pressure, sound_speed = ambient_air_at(ctx, time)
    return _assess(fins, velocity, time, flutter_velocity(fins, shear, pressure, sound_speed))


def check_fin_flutter(ctx: DiagnosticContext) -> list[Finding]:
    """FIN_FLUTTER WARNING when max velocity exceeds 80 % of the estimated flutter speed (flight data required)."""
    peak = max_ascent_velocity(ctx)
    if peak is None:
        return []
    findings = (_check_fin_set(ctx, fins, peak) for fins in ctx.rocket.fin_sets)
    return [finding for finding in findings if finding is not None]
