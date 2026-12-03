"""Gate 2 physics regressions (shard C-PHYSICS): drag of a flat-faced forebody and of a mid-body reducer.

Both cases are plain body-of-revolution geometries that OpenRocket accepts (a body tube with no nose cone; a
payload section wider than the booster joined by a conical reducer).

* A flat (blunt) forebody can never produce net forebody thrust; published flat-face cylinders have a forebody
  pressure drag of roughly 0.8 (Hoerner, Fluid-Dynamic Drag, ch. 3). The panel solution has an unbounded corner
  suction peak there, so the integrated pressure drag must not go negative.
* Boundary-layer separation on a mid-body reducer must not switch off skin friction on the whole downstream body
  (the flow reattaches within a few step heights); a steeper reducer must not have *less* drag than a gentle one.
"""

from __future__ import annotations

import numpy as np
import pytest

from orkcfd.cfd import get_solver
from orkcfd.model import BodySection, NoseShape, Rocket, SolverSettings
from orkcfd.pipeline.sampling import steady_condition


def _section(kind, x_start, length, r_fore, r_aft, shape=NoseShape.CONICAL, param=0.0):
    return BodySection(kind=kind, name=kind, x_start=x_start, length=length, r_fore=r_fore, r_aft=r_aft,
                       shape=shape, shape_param=param, thickness=0.002, filled=False, material=None,
                       mass_override=None, override_includes_children=False, fore_shoulder=None,
                       aft_shoulder=None, finish="normal")


def _rocket(name, sections):
    return Rocket(name=name, sections=tuple(sections), fin_sets=(), internals=(), motors={},
                  default_config_id=None, unsupported=())


def _flat_faced_cylinder(radius=0.05, length=1.0):
    return _rocket("flat-faced cylinder", [_section("bodytube", 0.0, length, radius, radius, NoseShape.CYLINDER)])


def _reducer_rocket(half_angle_deg):
    reducer_length = 0.015 / np.tan(np.radians(half_angle_deg))
    return _rocket(f"reducer {half_angle_deg} deg", [
        _section("nosecone", 0.0, 0.25, 0.0, 0.05, NoseShape.OGIVE, 1.0),
        _section("bodytube", 0.25, 0.3, 0.05, 0.05, NoseShape.CYLINDER),
        _section("transition", 0.55, reducer_length, 0.05, 0.035),
        _section("bodytube", 0.55 + reducer_length, 0.7, 0.035, 0.035, NoseShape.CYLINDER),
    ])


def _drag(rocket, mode="2d", panels=240):
    solver = get_solver(mode)
    condition = steady_condition(100.0, 0.0)
    settings = SolverSettings(axisym_panels=panels)
    inviscid = solver.solve_inviscid(rocket, condition.mach, settings)
    return solver.evaluate(rocket, inviscid, condition, settings, with_fields=False).drag


@pytest.mark.parametrize("panels", [120, 240, 480])
def test_flat_faced_forebody_has_positive_pressure_drag(panels):
    drag = _drag(_flat_faced_cylinder(), panels=panels)
    assert np.isfinite(drag.cd_total)
    assert drag.cd_pressure_body > 0.0, f"blunt face gives forebody thrust: Cd_pressure = {drag.cd_pressure_body:+.4f}"
    assert drag.cd_total > drag.cd_base, f"total Cd {drag.cd_total:+.4f} below the base drag alone"


def test_flat_faced_forebody_has_positive_pressure_drag_3d():
    drag = _drag(_flat_faced_cylinder(), mode="3d")
    assert drag.cd_pressure_body > 0.0, f"3D blunt face gives forebody thrust: Cd_pressure = {drag.cd_pressure_body:+.4f}"


def test_reducer_separation_keeps_downstream_skin_friction():
    gentle, steep = _drag(_reducer_rocket(5.0)), _drag(_reducer_rocket(15.0))
    # wetted area differs by about 9 % between the two bodies, so friction must stay comparable
    assert steep.cd_friction_body > 0.8 * gentle.cd_friction_body, (
        f"friction {steep.cd_friction_body:.4f} (15 deg) vs {gentle.cd_friction_body:.4f} (5 deg)")


def test_steeper_reducer_does_not_reduce_total_drag():
    gentle, steep = _drag(_reducer_rocket(5.0)), _drag(_reducer_rocket(15.0))
    assert steep.cd_total >= 0.95 * gentle.cd_total, (
        f"Cd {steep.cd_total:.4f} (15 deg reducer) < Cd {gentle.cd_total:.4f} (5 deg reducer)")
