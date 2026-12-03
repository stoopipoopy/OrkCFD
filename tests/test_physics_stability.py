"""Tests for the Barrowman CP and static stability margin (physics/stability.py)."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from conftest import make_rocket
from orkcfd.model import NoseShape
from orkcfd.physics import stability
from orkcfd.physics.stability import cp_x, stability_margin

WHITETAIL_OR_CP = 0.76353        # OpenRocket 24.12 Barrowman CP at M 0.3, AoA 0 (SPEC §1.3)
WHITETAIL_CP_TOLERANCE = 0.03


class StubMassModel:
    """Mass-model stand-in whose CG moves linearly from `cg_launch` to `cg_burnout` over 2 s."""

    def __init__(self, cg_launch: float, cg_burnout: float | None = None):
        self.cg_launch = cg_launch
        self.cg_burnout = cg_launch if cg_burnout is None else cg_burnout

    def cg_at(self, t):
        fraction = np.clip(np.asarray(t, dtype=float) / 2.0, 0.0, 1.0)
        return self.cg_launch + (self.cg_burnout - self.cg_launch) * fraction


def _nose_only(shape=NoseShape.CONICAL, length=0.3, radius=0.05):
    rocket = make_rocket(fins=False, nose_length=length, radius=radius)
    nose = dataclasses.replace(rocket.sections[0], shape=shape, shape_param=0.0)
    return dataclasses.replace(rocket, sections=(nose, rocket.sections[1]))


def test_whitetail_cp_matches_openrocket(whitetail_path):
    try:
        from orkcfd.io import load_ork
    except ImportError:
        pytest.skip("M1a parser (orkcfd.io.load_ork) not available yet")
    rocket = load_ork(whitetail_path).rocket
    assert abs(cp_x(rocket, 0.3) - WHITETAIL_OR_CP) <= WHITETAIL_CP_TOLERANCE


def test_conical_nose_cp_at_two_thirds_length():
    rocket = _nose_only(NoseShape.CONICAL, length=0.3)
    assert cp_x(rocket, 0.3) == pytest.approx(0.2, abs=1e-5)


def test_ogive_nose_cp_between_cone_and_base():
    rocket = _nose_only(NoseShape.OGIVE, length=0.3)
    nose = dataclasses.replace(rocket.sections[0], shape_param=1.0)
    rocket = dataclasses.replace(rocket, sections=(nose, rocket.sections[1]))
    assert 0.3 * 0.4 < cp_x(rocket, 0.3) < 0.3 * 2 / 3      # tangent ogive ≈ 0.466 L (Barrowman)


def test_fin_term_matches_classic_barrowman_formula():
    rocket = make_rocket()
    fin_set = rocket.fin_sets[0]
    term = stability.fin_set_term(fin_set, rocket.reference_area, mach=0.0)
    root, tip, span = 0.25128, 0.06, 0.07066
    midchord_length = math.hypot(span, 0.15 + tip / 2 - root / 2)
    diameter = rocket.reference_length
    classic = (4 * fin_set.count * (span / diameter) ** 2
               / (1 + math.sqrt(1 + (2 * midchord_length / (root + tip)) ** 2)))
    interference = 1 + fin_set.body_radius / (span + fin_set.body_radius)
    assert term.cn_alpha == pytest.approx(classic * interference, rel=1e-9)
    expected_cp = (0.15 / 3 * (root + 2 * tip) / (root + tip)
                   + (root + tip - root * tip / (root + tip)) / 6)
    assert term.cp_x == pytest.approx(fin_set.x_root_le + expected_cp, rel=1e-9)


def test_fin_lift_grows_with_mach_and_clamps_at_limit():
    rocket = make_rocket()
    fin_set, area = rocket.fin_sets[0], rocket.reference_area
    slopes = [stability.fin_set_term(fin_set, area, m).cn_alpha for m in (0.0, 0.5, 0.8, 0.95)]
    assert slopes[0] < slopes[1] < slopes[2]
    assert slopes[3] == pytest.approx(slopes[2])


def test_boattail_moves_cp_forward():
    plain = make_rocket()
    boattailed = make_rocket(boattail=(0.05, 0.02))
    terms = stability.normal_force_terms(boattailed, 0.3)
    assert any(term.cn_alpha < 0 for term in terms)
    assert cp_x(boattailed, 0.3) < cp_x(plain, 0.3)     # negative lift aft of the fins pulls the CP forward


def test_margin_sign_and_vectorization():
    rocket = make_rocket()
    cp = cp_x(rocket, 0.3)
    stable = stability_margin(rocket, StubMassModel(cp - 0.1), 0.0, 0.3)
    tail_heavy = stability_margin(rocket, StubMassModel(cp + 0.05), 0.0, 0.3)
    assert isinstance(stable, float) and stable == pytest.approx(0.1 / rocket.reference_length)
    assert tail_heavy < 0
    margins = stability_margin(rocket, StubMassModel(cp - 0.10, cp - 0.13), np.array([0.0, 1.0, 3.0]), 0.3)
    assert margins.shape == (3,)
    assert np.all(np.diff(margins) > 0)                             # CG moves forward as propellant burns


def test_margin_uses_rocket_reference_length():
    rocket = make_rocket(reference_type="custom", custom_reference_length=0.1)
    cp = cp_x(rocket, 0.3)
    assert stability_margin(rocket, StubMassModel(cp - 0.2), 0.0, 0.3) == pytest.approx(2.0)


def test_rocket_without_lifting_surfaces_raises():
    rocket = make_rocket(fins=False)
    tube_only = dataclasses.replace(rocket, sections=(rocket.sections[1],))
    with pytest.raises(ValueError):
        cp_x(tube_only, 0.3)
