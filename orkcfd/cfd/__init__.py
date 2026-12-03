"""CFD solver registry: `get_solver(mode)` lazily imports the solver class registered in `SOLVERS`.

Adding a solver = a new module implementing `model.flow.FlowSolver` + one entry here.
"""

from __future__ import annotations

import importlib

from orkcfd.model.flow import FlowSolver

SOLVERS: dict[str, str] = {
    "2d": "orkcfd.cfd.solver_2d:AxisymmetricSolver",
    "3d": "orkcfd.cfd.solver_3d:Panel3DSolver",
}


def get_solver(mode: str) -> FlowSolver:
    """New solver instance for `mode` ("2d" axisymmetric or "3d"); ValueError for an unknown mode."""
    target = SOLVERS.get(mode)
    if target is None:
        raise ValueError(f"unknown CFD mode {mode!r}; available: {', '.join(sorted(SOLVERS))}")
    module_name, class_name = target.split(":")
    solver_class = getattr(importlib.import_module(module_name), class_name)
    return solver_class()
