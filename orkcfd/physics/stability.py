"""Barrowman centre of pressure and static stability margin (CG from the mass model)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from orkcfd.model.geometry import BodySection, FinSet, Rocket

# Barrowman (1967), "The Practical Calculation of the Aerodynamic Characteristics of Slender Finned Vehicles":
# body-section normal-force slope is 2·ΔA/A_ref; fin compressibility uses β = sqrt(|1 − M²|).
MAX_MACH_FOR_FIN_CORRECTION = 0.8     # subsonic formula; Mach clamped here (SPEC §5.2c)
_VOLUME_SAMPLES = 201                 # Simpson samples per body section for the volume integral
_TIP_TOLERANCE = 1e-9                 # points within this of the max span count as the fin tip


class CenterOfGravityModel(Protocol):
    """The part of `physics.mass.MassModel` stability needs: CG position (absolute x) at time t."""

    def cg_at(self, t: float | np.ndarray) -> float | np.ndarray: ...


@dataclass(frozen=True)
class NormalForceTerm:
    """One component's normal-force slope (per rad, referenced to A_ref) and its CP x (absolute)."""

    name: str
    cn_alpha: float
    cp_x: float


@dataclass(frozen=True)
class EquivalentTrapezoid:
    """Trapezoid with the planform's root chord, span and area; tip_le_offset = axial root LE to tip LE."""

    root_chord: float
    tip_chord: float
    span: float
    tip_le_offset: float
    area: float                       # true planform area (differs from the trapezoid only if tip chord clamps at 0)

    @property
    def midchord_sweep_cos(self) -> float:
        """cos of the mid-chord line angle (from root mid-chord to tip mid-chord)."""
        axial = self.tip_le_offset + 0.5 * self.tip_chord - 0.5 * self.root_chord
        return self.span / math.hypot(self.span, axial) if self.span > 0.0 else 1.0


def _section_volume(section: BodySection) -> float:
    """Volume of revolution of a body section (Simpson integration of π r²)."""
    x = np.linspace(section.x_start, section.x_end, _VOLUME_SAMPLES)
    area = np.pi * section.radius_at(x) ** 2
    step = (x[-1] - x[0]) / (_VOLUME_SAMPLES - 1)
    return float(step / 3.0 * (area[0] + area[-1] + 4.0 * area[1:-1:2].sum() + 2.0 * area[2:-1:2].sum()))


def body_section_term(section: BodySection, reference_area: float) -> NormalForceTerm | None:
    """Barrowman term of a nose/transition: CNα = 2ΔA/A_ref, CP x from x_cp = (L·A_aft − V)/(A_aft − A_fore)."""
    area_fore, area_aft = np.pi * section.r_fore**2, np.pi * section.r_aft**2
    delta_area = area_aft - area_fore
    if section.length <= 0.0 or abs(delta_area) < 1e-12 * max(area_aft, area_fore, 1e-30):
        return None
    cp_local = (section.length * area_aft - _section_volume(section)) / delta_area
    return NormalForceTerm(section.name, 2.0 * delta_area / reference_area, section.x_start + cp_local)


def equivalent_trapezoid(fin_set: FinSet) -> EquivalentTrapezoid:
    """Equivalent trapezoid of a (possibly freeform) planform; tip LE = fore-most point at the max span."""
    span = fin_set.span
    tip_x = [x for x, y in fin_set.points if y >= span - _TIP_TOLERANCE]
    tip_chord = fin_set.tip_chord_equivalent
    tip_mid = 0.5 * (min(tip_x) + max(tip_x))
    return EquivalentTrapezoid(root_chord=fin_set.root_chord, tip_chord=tip_chord, span=span,
                               tip_le_offset=tip_mid - 0.5 * tip_chord, area=fin_set.planform_area)


def fin_compressibility_beta(mach: float) -> float:
    """β = sqrt(|1 − M²|) with M clamped to the subsonic validity limit."""
    clamped = min(abs(mach), MAX_MACH_FOR_FIN_CORRECTION)
    return math.sqrt(abs(1.0 - clamped**2))


def _fin_cp_offset(trapezoid: EquivalentTrapezoid) -> float:
    """Barrowman fin CP aft of the root leading edge."""
    root, tip, sweep = trapezoid.root_chord, trapezoid.tip_chord, trapezoid.tip_le_offset
    chord_sum = root + tip
    return sweep / 3.0 * (root + 2.0 * tip) / chord_sum + (chord_sum - root * tip / chord_sum) / 6.0


def fin_set_term(fin_set: FinSet, reference_area: float, mach: float) -> NormalForceTerm | None:
    """Barrowman fin-set term with body interference K = 1 + r/(s + r) and compressibility β."""
    trapezoid = equivalent_trapezoid(fin_set)
    if trapezoid.span <= 0.0 or trapezoid.area <= 0.0 or fin_set.count <= 0:
        return None
    aspect_ratio = 2.0 * trapezoid.span**2 / trapezoid.area
    beta_term = fin_compressibility_beta(mach) * aspect_ratio / trapezoid.midchord_sweep_cos
    single_fin = (2.0 * math.pi * aspect_ratio * trapezoid.area / reference_area
                  / (2.0 + math.sqrt(4.0 + beta_term**2)))
    interference = 1.0 + fin_set.body_radius / (trapezoid.span + fin_set.body_radius)
    cn_alpha = single_fin * fin_set.count / 2.0 * interference
    return NormalForceTerm(fin_set.name, cn_alpha, fin_set.x_root_le + _fin_cp_offset(trapezoid))


def normal_force_terms(rocket: Rocket, mach: float) -> list[NormalForceTerm]:
    """All Barrowman contributions of the rocket at the given Mach number."""
    reference_area = rocket.reference_area
    terms = [body_section_term(section, reference_area) for section in rocket.sections]
    terms += [fin_set_term(fin_set, reference_area, mach) for fin_set in rocket.fin_sets]
    return [term for term in terms if term is not None]


def cp_x(rocket: Rocket, mach: float) -> float:
    """Absolute x of the Barrowman centre of pressure (m from the nose tip)."""
    terms = normal_force_terms(rocket, mach)
    total = sum(term.cn_alpha for term in terms)
    if total <= 0.0:
        raise ValueError(f"rocket '{rocket.name}' has no positive normal-force slope; CP undefined")
    return sum(term.cn_alpha * term.cp_x for term in terms) / total


def stability_margin(rocket: Rocket, mass_model: CenterOfGravityModel, t: float | np.ndarray,
                     mach: float) -> float | np.ndarray:
    """Static margin (CP − CG) in calibres of `rocket.reference_length`; vectorized over t."""
    margin = (cp_x(rocket, mach) - np.asarray(mass_model.cg_at(t), dtype=float)) / rocket.reference_length
    return float(margin) if np.ndim(margin) == 0 else margin
