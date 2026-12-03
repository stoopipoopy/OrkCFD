"""Gate 2 physics regressions, round 2 (shard C-PHYSICS): blunt noses other than a full flat face.

* A flat-tipped frustum nose (a transition widening aft as the first component, or a short meplat tube followed
  by a flare) has a separation bubble from the tip corner that lies on a surface with forward-facing projected area.
  The bubble pressure must stay bounded (real bubbles: Cp about -0.3 to -1). The singular corner Cp of the panel
  solution must not be frozen over the bubble, because that gives forebody thrust that grows with panel count.
* A very blunt cone (80 deg half-angle) is aerodynamically almost a flat face. Its drag must not be a small fraction
  of the flat-faced cylinder's.
"""

from __future__ import annotations

import numpy as np
import pytest

from tests.regression.test_reg_physics_blunt_and_reducer import _drag, _flat_faced_cylinder, _rocket, _section
from orkcfd.model import NoseShape


def _face_to_flare(r_face=0.035):
    return _rocket("flat-tipped frustum", [
        _section("transition", 0.0, 0.1, r_face, 0.05),
        _section("bodytube", 0.1, 1.0, 0.05, 0.05, NoseShape.CYLINDER),
    ])


def _meplat_flare(r_tip=0.035, tip_length=0.05):
    return _rocket("meplat tube + flare", [
        _section("bodytube", 0.0, tip_length, r_tip, r_tip, NoseShape.CYLINDER),
        _section("transition", tip_length, 0.1, r_tip, 0.05),
        _section("bodytube", tip_length + 0.1, 1.0, 0.05, 0.05, NoseShape.CYLINDER),
    ])


def _blunt_cone(half_angle_deg):
    length = 0.05 / np.tan(np.radians(half_angle_deg))
    return _rocket(f"cone {half_angle_deg} deg", [
        _section("nosecone", 0.0, length, 0.0, 0.05, NoseShape.CONICAL),
        _section("bodytube", length, 1.0, 0.05, 0.05, NoseShape.CYLINDER),
    ])


@pytest.mark.parametrize("panels", [120, 240, 480])
@pytest.mark.parametrize("builder", [_face_to_flare, _meplat_flare], ids=["face_to_flare", "meplat_flare"])
def test_flat_tipped_frustum_has_no_forebody_thrust(builder, panels):
    drag = _drag(builder(), panels=panels)
    assert np.isfinite(drag.cd_total)
    assert drag.cd_pressure_body > 0.0, f"forebody thrust: Cd_pressure = {drag.cd_pressure_body:+.4f}"
    assert drag.cd_total > drag.cd_base, f"total Cd {drag.cd_total:+.4f} below the base drag alone"


def test_flat_tipped_frustum_drag_is_panel_converged():
    coarse, fine = _drag(_face_to_flare(), panels=240), _drag(_face_to_flare(), panels=480)
    assert abs(fine.cd_total - coarse.cd_total) <= 0.1 * abs(coarse.cd_total), (
        f"Cd {coarse.cd_total:+.4f} (240 panels) vs {fine.cd_total:+.4f} (480 panels)")


def test_flat_tipped_frustum_has_no_forebody_thrust_3d():
    drag = _drag(_meplat_flare(), mode="3d")
    assert drag.cd_pressure_body > 0.0, f"3D forebody thrust: Cd_pressure = {drag.cd_pressure_body:+.4f}"


def test_very_blunt_cone_drag_close_to_flat_face():
    flat, cone = _drag(_flat_faced_cylinder()), _drag(_blunt_cone(80.0))
    assert cone.cd_total > 0.5 * flat.cd_total, (
        f"80 deg cone Cd {cone.cd_total:+.4f} vs flat-faced cylinder Cd {flat.cd_total:+.4f}")
