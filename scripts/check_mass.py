"""Compare OrkCFD's mass model with OpenRocket's simulated Mass column at every reference datapoint.

Usage: python scripts/check_mass.py [--ork tests/data/whitetail.ork] [--reference tests/data/whitetail_openrocket.ork]
                                    [--tolerance 0.05]
The model is built from --ork only (geometry + vendored thrust curves); --reference supplies OpenRocket's time series.
Exit 0 when every simulation passes (max |relative error| <= tolerance, mass non-increasing during the burn, lower at
burnout than at launch, constant after burnout), else 1.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from orkcfd.io import load_ork  # noqa: E402
from orkcfd.model import COL_MASS, FlightSeries, OrkDocument, SimulationInfo  # noqa: E402
from orkcfd.physics.mass import MassModel  # noqa: E402
from orkcfd.physics.motors import find_motor  # noqa: E402

DEFAULT_ORK = REPO_ROOT / "tests" / "data" / "whitetail.ork"
DEFAULT_REFERENCE = REPO_ROOT / "tests" / "data" / "whitetail_openrocket.ork"
SAMPLED_ROWS = 24
MONOTONE_SLACK_KG = 1e-9


@dataclass(frozen=True)
class MassComparison:
    """Model vs reference mass at every reference time (NaN reference rows removed)."""

    time: np.ndarray
    ours: np.ndarray
    reference: np.ndarray
    burnout_time: float

    @property
    def relative_error(self) -> np.ndarray:
        return (self.ours - self.reference) / self.reference

    @property
    def max_error_index(self) -> int:
        return int(np.argmax(np.abs(self.relative_error)))


def compare_mass(model: MassModel, flight: FlightSeries) -> MassComparison:
    """Evaluate the model at every reference datapoint with a valid Mass value."""
    time, reference = flight.time, np.asarray(flight.column(COL_MASS), dtype=float)
    valid = np.isfinite(reference) & (reference > 0.0)
    time, reference = time[valid], reference[valid]
    return MassComparison(time, np.asarray(model.mass_at(time), dtype=float), reference, model.burnout_time)


def check_failures(comparison: MassComparison, tolerance: float) -> list[str]:
    """Human-readable reasons why the comparison fails (empty list = pass)."""
    failures = []
    max_error = float(np.max(np.abs(comparison.relative_error)))
    if max_error > tolerance:
        failures.append(f"max |relative error| {max_error:.4%} exceeds tolerance {tolerance:.4%}")
    burning = comparison.time <= comparison.burnout_time
    if np.any(np.diff(comparison.ours[burning]) > MONOTONE_SLACK_KG):
        failures.append("model mass increases during the burn")
    launch_mass, burnout_mass = comparison.ours[0], comparison.ours[burning][-1]
    if not burnout_mass < launch_mass:
        failures.append(f"burnout mass {burnout_mass:.5f} kg is not below launch mass {launch_mass:.5f} kg")
    coasting = comparison.ours[~burning]
    if coasting.size and np.ptp(coasting) > MONOTONE_SLACK_KG:
        failures.append("model mass changes after burnout")
    return failures


def table_indices(comparison: MassComparison) -> list[int]:
    """Rows evenly sampled over the whole flight and over the burn, plus launch, burnout and max-error rows."""
    count = comparison.time.size
    burnout = int(np.argmin(np.abs(comparison.time - comparison.burnout_time)))
    over_flight = np.linspace(0, count - 1, min(SAMPLED_ROWS, count)).round().astype(int)
    over_burn = np.linspace(0, burnout, min(SAMPLED_ROWS // 2, burnout + 1)).round().astype(int)
    return sorted({*over_flight.tolist(), *over_burn.tolist(), 0, burnout, comparison.max_error_index})


def print_table(comparison: MassComparison) -> None:
    print(f"{'t (s)':>9} {'OrkCFD (kg)':>12} {'OpenRocket (kg)':>16} {'rel. error':>11}  note")
    burnout = int(np.argmin(np.abs(comparison.time - comparison.burnout_time)))
    for index in table_indices(comparison):
        notes = [label for label, row in (("launch", 0), ("burnout", burnout), ("max error", comparison.max_error_index))
                 if row == index]
        print(f"{comparison.time[index]:9.3f} {comparison.ours[index]:12.5f} {comparison.reference[index]:16.5f} "
              f"{comparison.relative_error[index]:+11.4%}  {', '.join(notes)}")


def build_model(document: OrkDocument, simulation: SimulationInfo) -> MassModel:
    """MassModel for a simulation's motor configuration, thrust curves from the motor search directories."""
    motors = document.rocket.motors.get(simulation.config_id, ()) if simulation.config_id else ()
    curves = {motor.designation: find_motor(motor) for motor in motors}
    return MassModel(document.rocket, simulation.config_id, curves)


def reference_flight(reference: OrkDocument, index: int, simulation: SimulationInfo) -> FlightSeries | None:
    """Reference simulation with the same configuration (falls back to the same index)."""
    for candidate in reference.simulations:
        if candidate.config_id == simulation.config_id and candidate.flight is not None:
            return candidate.flight
    if index < len(reference.simulations):
        return reference.simulations[index].flight
    return None


def check_simulation(document: OrkDocument, reference: OrkDocument, index: int, tolerance: float) -> bool:
    simulation = document.simulations[index]
    print(f"\n=== {simulation.name} (config {simulation.config_id}) ===")
    flight = reference_flight(reference, index, simulation)
    if flight is None or not flight.has(COL_MASS):
        print("FAIL: reference has no Mass column for this simulation")
        return False
    model = build_model(document, simulation)
    comparison = compare_mass(model, flight)
    print(f"dry mass {model.dry_mass:.5f} kg, dry CG {model.dry_cg:.4f} m, model burnout {model.burnout_time:.3f} s, "
          f"reference burnout event {flight.burnout_time}, {comparison.time.size} compared points")
    print_table(comparison)
    failures = check_failures(comparison, tolerance)
    for failure in failures:
        print(f"FAIL: {failure}")
    print("PASS" if not failures else "FAILED")
    return not failures


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ork", type=Path, default=DEFAULT_ORK, help="design file the mass model is built from")
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE, help="OpenRocket-simulated file")
    parser.add_argument("--tolerance", type=float, default=0.05, help="max allowed |relative error|")
    args = parser.parse_args(argv)
    try:
        document, reference = load_ork(args.ork), load_ork(args.reference)
        if not document.simulations:
            print("FAIL: design file has no simulations")
            return 1
        results = [check_simulation(document, reference, i, args.tolerance) for i in range(len(document.simulations))]
    except Exception as error:  # noqa: BLE001 - any failure is a failed check for this script
        print(f"FAIL: {type(error).__name__}: {error}")
        return 1
    print(f"\nOverall: {'PASS' if all(results) else 'FAIL'} (tolerance {args.tolerance:.4%})")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
