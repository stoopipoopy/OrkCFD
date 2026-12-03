"""In-memory LRU caches of inviscid solutions (per geometry, mode, solver settings, Mach bin) and of evaluated
keyframe flow fields; owned by the caller, never persisted to disk."""

from __future__ import annotations

import logging
import threading
from collections import OrderedDict
from typing import Generic, Hashable, TypeVar

from orkcfd.model.flow import CancelCheck, FlowCondition, FlowResult, FlowSolver, InviscidSolution, SolverSettings
from orkcfd.model.geometry import Rocket

logger = logging.getLogger(__name__)

CacheKey = tuple[str, str, str, float]
Value = TypeVar("Value")


class _LruStore(Generic[Value]):
    """Thread-safe bounded mapping that evicts the least recently used entry."""

    def __init__(self, max_entries: int) -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be >= 1")
        self.max_entries = max_entries
        self._entries: OrderedDict[Hashable, Value] = OrderedDict()
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return len(self._entries)

    def get(self, key: Hashable) -> Value | None:
        with self._lock:
            value = self._entries.get(key)
            if value is not None:
                self._entries.move_to_end(key)
            return value

    def put(self, key: Hashable, value: Value) -> None:
        with self._lock:
            self._entries[key] = value
            self._entries.move_to_end(key)
            while len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()


class SolutionCache:
    """Inviscid solutions (the expensive panel solves) plus the last keyframe field evaluations.

    One instance per loaded document in the GUI, so mode toggles and re-runs reuse earlier work. `solves`,
    `hits` and `field_evaluations` count solver work for diagnostics and tests.
    """

    def __init__(self, max_entries: int = 64, max_keyframes: int = 48) -> None:
        self._solutions: _LruStore[InviscidSolution] = _LruStore(max_entries)
        self._keyframes: _LruStore[FlowResult] = _LruStore(max_keyframes)
        self.max_entries = max_entries
        self.solves = 0
        self.hits = 0
        self.field_evaluations = 0

    @staticmethod
    def key(rocket: Rocket, mode: str, settings: SolverSettings, mach_bin: float) -> CacheKey:
        return rocket.geometry_key(), mode, settings.key(), round(float(mach_bin), 9)

    def __len__(self) -> int:
        return len(self._solutions)

    def get(self, key: CacheKey) -> InviscidSolution | None:
        """Cached inviscid solution (marked most recently used), else None."""
        return self._solutions.get(key)

    def put(self, key: CacheKey, solution: InviscidSolution) -> None:
        self._solutions.put(key, solution)

    def clear(self) -> None:
        self._solutions.clear()
        self._keyframes.clear()

    def get_or_solve(self, solver: FlowSolver, rocket: Rocket, mach_bin: float, settings: SolverSettings,
                     cancel: CancelCheck | None = None) -> InviscidSolution:
        """Cached inviscid solution for this Mach bin, solving (outside any lock) on a miss."""
        key = self.key(rocket, solver.mode, settings, mach_bin)
        solution = self._solutions.get(key)
        if solution is not None:
            self.hits += 1
            return solution
        logger.debug("inviscid solve: mode %s, Mach bin %.3f", solver.mode, mach_bin)
        solution = solver.solve_inviscid(rocket, float(mach_bin), settings, cancel)
        self.solves += 1
        self._solutions.put(key, solution)
        return solution

    def get_or_evaluate_fields(self, solver: FlowSolver, rocket: Rocket, mach_bin: float, condition: FlowCondition,
                               settings: SolverSettings, cancel: CancelCheck | None = None) -> FlowResult:
        """Keyframe evaluation with fields at `condition`, reused when the same keyframe is requested again."""
        key = (self.key(rocket, solver.mode, settings, mach_bin), condition)
        result = self._keyframes.get(key)
        if result is not None:
            return result
        inviscid = self.get_or_solve(solver, rocket, mach_bin, settings, cancel)
        result = solver.evaluate(rocket, inviscid, condition, settings, True, cancel)
        self.field_evaluations += 1
        self._keyframes.put(key, result)
        return result
