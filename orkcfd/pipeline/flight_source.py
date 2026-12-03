"""Choose the flight time series for a simulation: file data, an OpenRocket re-simulation, or none (steady CFD).

Decision order (SPEC §5.4a): no simulations -> no motor -> file data -> OpenRocket bridge -> steady fallback.
OpenRocket output is memoised in memory per file content hash for the session; no built-in flight simulator exists.
"""

from __future__ import annotations

import dataclasses
import logging
import shutil
import tempfile
import threading
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from orkcfd.io import OrkFormatError, load_ork
from orkcfd.io.openrocket_bridge import BridgeError, find_openrocket, run_bridge
from orkcfd.model import CancelCheck, Finding, FlightSeries, OrkDocument, Severity

logger = logging.getLogger(__name__)

FlightPreference = Literal["auto", "file", "openrocket"]
ProgressCallback = Callable[[float, str], None]

NOTE_FILE = "file data"
NOTE_OPENROCKET = "re-simulated by OpenRocket from this file"
SIMULATE_MESSAGE = "Running OpenRocket simulation…"
MEMO_MAX_DOCUMENTS = 8          # re-simulated files kept in memory per session (LRU)


@dataclass
class FlightResolution:
    """Outcome of `resolve_flight`: the series to analyse (None => steady mode), a GUI note and source findings."""

    flight: FlightSeries | None
    note: str
    findings: list[Finding] = field(default_factory=list)

    @property
    def steady(self) -> bool:
        return self.flight is None


class _SimulationMemo:
    """Small thread-safe LRU: file sha256 -> per-simulation flights produced by OpenRocket."""

    def __init__(self, max_entries: int = MEMO_MAX_DOCUMENTS) -> None:
        self._entries: OrderedDict[str, tuple[FlightSeries | None, ...]] = OrderedDict()
        self._max_entries = max_entries
        self._lock = threading.Lock()

    def get(self, key: str) -> tuple[FlightSeries | None, ...] | None:
        with self._lock:
            flights = self._entries.get(key)
            if flights is not None:
                self._entries.move_to_end(key)
            return flights

    def put(self, key: str, flights: tuple[FlightSeries | None, ...]) -> None:
        with self._lock:
            self._entries[key] = flights
            self._entries.move_to_end(key)
            while len(self._entries) > self._max_entries:
                self._entries.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()


_openrocket_memo = _SimulationMemo()


def clear_memo() -> None:
    """Forget all memoised OpenRocket re-simulations (e.g. after the user edits the file)."""
    _openrocket_memo.clear()


def resolve_flight(document: OrkDocument, sim_index: int | None, preference: FlightPreference = "auto",
                   cancel: CancelCheck | None = None, progress: ProgressCallback | None = None,
                   steady_velocity: float = 100.0) -> FlightResolution:
    """Pick the flight series for `document.simulations[sim_index]` following SPEC §5.4a.

    Raises AnalysisCancelled when `cancel()` becomes true while OpenRocket runs (the subprocess is killed).
    `steady_velocity` is only used in the user-facing fallback messages.
    """
    if sim_index is None or not document.simulations:
        return _steady(Finding("NO_SIMULATIONS", Severity.INFO, "No simulations in the file",
                               f"file has no simulations — showing geometry and steady CFD at "
                               f"{steady_velocity:g} m/s"), steady_velocity)
    if not 0 <= sim_index < len(document.simulations):
        raise ValueError(f"simulation index {sim_index} is out of range: the file has "
                         f"{len(document.simulations)} simulation(s), valid indices are 0..{len(document.simulations) - 1}")
    simulation = document.simulations[sim_index]
    if not _has_motor(document, simulation.config_id):
        return _steady(Finding("NO_MOTOR", Severity.WARNING, "Simulation has no motor",
                               f"Simulation '{simulation.name}' has no motor configuration, so there is no flight "
                               f"to follow — showing geometry and steady CFD at {steady_velocity:g} m/s."),
                       steady_velocity)
    if preference in ("auto", "file") and simulation.flight is not None:
        return FlightResolution(simulation.flight, NOTE_FILE)
    return _resolve_without_file_data(document, sim_index, preference, cancel, progress, steady_velocity)


def _resolve_without_file_data(document: OrkDocument, sim_index: int, preference: FlightPreference,
                               cancel: CancelCheck | None, progress: ProgressCallback | None,
                               steady_velocity: float) -> FlightResolution:
    """Branches 4 and 5: try the OpenRocket bridge, otherwise fall back to steady CFD with a clear message."""
    findings: list[Finding] = []
    openrocket_found = preference in ("auto", "openrocket") and find_openrocket() is not None
    if openrocket_found:
        try:
            flight = _openrocket_flight(document, sim_index, cancel, progress)
            return FlightResolution(flight, NOTE_OPENROCKET)
        except (BridgeError, OrkFormatError, OSError) as error:
            logger.warning("OpenRocket re-simulation failed: %s", error)
            findings.append(Finding("OPENROCKET_FAILED", Severity.WARNING, "OpenRocket re-simulation failed",
                                    f"Could not obtain flight data from OpenRocket: {error}"))
    findings.append(_no_flight_data_finding(_fallback_reason(preference, openrocket_found), steady_velocity))
    return FlightResolution(None, _steady_note(steady_velocity), findings)


def _fallback_reason(preference: FlightPreference, openrocket_attempted: bool) -> str:
    if openrocket_attempted:
        return "No usable simulation data in the file and the OpenRocket re-simulation failed."
    if preference == "file":
        return "No simulation data in the file (flight source set to file data only)."
    return "No simulation data in the file and OpenRocket was not found."


def _openrocket_flight(document: OrkDocument, sim_index: int, cancel: CancelCheck | None,
                       progress: ProgressCallback | None) -> FlightSeries:
    """Flight of one simulation re-simulated by OpenRocket (memoised per file hash); BridgeError if unusable."""
    flights = _openrocket_memo.get(document.sha256)
    if flights is None:
        if progress is not None:
            progress(0.0, SIMULATE_MESSAGE)
        flights = _simulate_all(document.path, cancel)
        _openrocket_memo.put(document.sha256, flights)
        if progress is not None:
            progress(1.0, "OpenRocket simulation finished")
    if sim_index >= len(flights) or flights[sim_index] is None:
        raise BridgeError(f"OpenRocket produced no flight data for simulation {sim_index + 1}")
    return flights[sim_index]


def _simulate_all(source: Path, cancel: CancelCheck | None) -> tuple[FlightSeries | None, ...]:
    """Run the bridge `simulate` command into a temp file and return every simulation's flight (temp deleted)."""
    temp_dir = Path(tempfile.mkdtemp(prefix="orkcfd_bridge_"))
    try:
        destination = temp_dir / "simulated.ork"
        run_bridge(["simulate", str(source), str(destination)], cancel)
        simulated = load_ork(destination)
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)
    return tuple(_as_openrocket_source(sim.flight) for sim in simulated.simulations)


def _as_openrocket_source(flight: FlightSeries | None) -> FlightSeries | None:
    return None if flight is None else dataclasses.replace(flight, source="openrocket")


def _has_motor(document: OrkDocument, config_id: str | None) -> bool:
    return bool(config_id) and bool(document.rocket.motors.get(config_id))


def _steady_note(steady_velocity: float) -> str:
    return f"no flight data: steady CFD at {steady_velocity:g} m/s"


def _steady(finding: Finding, steady_velocity: float) -> FlightResolution:
    return FlightResolution(None, _steady_note(steady_velocity), [finding])


def _no_flight_data_finding(reason: str, steady_velocity: float) -> Finding:
    return Finding("NO_FLIGHT_DATA", Severity.INFO, "No flight data",
                   f"{reason} Showing geometry and steady CFD at {steady_velocity:g} m/s. In OpenRocket, run the "
                   f"simulation and save with simulation data, or install OpenRocket 24.12+.")
