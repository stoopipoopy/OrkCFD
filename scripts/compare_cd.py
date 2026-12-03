"""Compare OrkCFD's CFD drag coefficient with OpenRocket's over the ascent of one simulation (table + optional CSV).

Usage: python scripts/compare_cd.py [ORK=tests/data/whitetail_openrocket.ork] [--sim 0] [--mode 2d|3d] [--csv out.csv]
Exit 0 on success, 1 when OpenRocket's Cd is unavailable for the simulation or the analysis fails.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

from orkcfd.io import load_ork
from orkcfd.model import (
    COL_CD_BASE, COL_CD_FRICTION, COL_CD_PRESSURE, AnalysisSettings, CdSeries, FlightAnalysis,
)
from orkcfd.pipeline.analysis import analyze, openrocket_area_scale

DEFAULT_ORK = Path(__file__).resolve().parents[1] / "tests" / "data" / "whitetail_openrocket.ork"
TABLE_ROWS = 20
MIN_SUMMARY_MACH = 0.05     # samples slower than this are left out of the ascent mean/median
OR_COMPONENTS = {"Cd_OR_friction": COL_CD_FRICTION, "Cd_OR_pressure": COL_CD_PRESSURE, "Cd_OR_base": COL_CD_BASE}

DISCLOSURE = (
    "NOTE: both numbers are reduced-order estimates. Cd_CFD comes from OrkCFD's panel-method CFD with boundary-layer\n"
    "coupling (base wake modelled, not resolved); Cd_OR comes from OpenRocket's semi-empirical Barrowman-type model.\n"
    "delta_Cd = Cd_CFD - Cd_OR is a difference between two methods, not an error against the true drag.\n"
    "Both are based on the same reference area."
)


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("ork", nargs="?", default=str(DEFAULT_ORK), help="OpenRocket .ork file with simulation data")
    parser.add_argument("--sim", type=int, default=0, help="simulation index (default 0)")
    parser.add_argument("--mode", choices=("2d", "3d"), default="2d", help="CFD mode")
    parser.add_argument("--csv", type=Path, default=None, help="write every Cd sample to this CSV file")
    return parser.parse_args(argv)


def comparison_columns(analysis: FlightAnalysis) -> dict[str, np.ndarray]:
    """Ordered table columns: time, Mach, CFD Cd and parts, OpenRocket Cd and parts, differences."""
    cd: CdSeries = analysis.cd
    columns = {"t_s": cd.time, "Mach": cd.mach, "Cd_CFD": cd.cd_cfd, "Cd_CFD_friction": cd.cd_friction,
               "Cd_CFD_pressure": cd.cd_pressure, "Cd_CFD_base": cd.cd_base, "Cd_CFD_fins": cd.cd_fins,
               "Cd_OR": cd.cd_openrocket}
    flight = analysis.flight
    scale = openrocket_area_scale(flight, analysis.document.rocket.reference_area)
    for name, column in OR_COMPONENTS.items():
        if flight.has(column):
            columns[name] = np.asarray(flight.at(column, cd.time), dtype=float) * scale
    columns["delta_Cd"] = cd.difference
    columns["delta_%"] = cd.difference_percent
    return columns


def table_indices(count: int, rows: int = TABLE_ROWS) -> np.ndarray:
    """About `rows` evenly spaced sample indices."""
    return np.unique(np.round(np.linspace(0, count - 1, min(rows, count))).astype(int))


def format_row(values) -> str:
    return " ".join(f"{value:>16.5f}" if np.isfinite(value) else f"{'nan':>16}" for value in values)


def print_table(analysis: FlightAnalysis, columns: dict[str, np.ndarray]) -> None:
    rocket, cd = analysis.document.rocket, analysis.cd
    print(DISCLOSURE)
    print(f"\nRocket: {rocket.name}   simulation: {analysis.simulation_index}   mode: {analysis.mode.upper()}   "
          f"flight data: {analysis.flight_source_note}   A_ref = {rocket.reference_area:.6g} m^2")
    print(f"Ascent window: {analysis.ascent_window[0]:.3f} s to {analysis.ascent_window[1]:.3f} s, "
          f"{len(cd.time)} CFD Cd samples (table shows {len(table_indices(len(cd.time)))})\n")
    print(" ".join(f"{name:>16}" for name in columns))
    for index in table_indices(len(cd.time)):
        print(format_row([column[index] for column in columns.values()]))
    print_summary(columns)


def print_summary(columns: dict[str, np.ndarray]) -> None:
    """Mean and median over samples with Mach >= MIN_SUMMARY_MACH.

    Near launch and apogee the airspeed is tiny and both models' Cd blow up (OpenRocket reaches Cd ~ 100 on some
    designs), which would dominate a plain mean; those samples stay in the table and CSV but not in the summary.
    """
    used = np.asarray(columns["Mach"], dtype=float) >= MIN_SUMMARY_MACH
    names = [name for name in columns if name != "t_s"]
    print(f"\nAscent summary over {int(used.sum())} of {used.size} samples with Mach >= {MIN_SUMMARY_MACH:g} "
          f"(low-airspeed samples near launch/apogee excluded):")
    print(" " * 8 + " ".join(f"{name:>16}" for name in names))
    if not used.any():
        print("  (no samples above the Mach threshold)")
        return
    for label, statistic in (("mean", np.nanmean), ("median", np.nanmedian)):
        print(f"{label:<8}" + format_row([float(statistic(np.asarray(columns[n], dtype=float)[used])) for n in names]))


def write_csv(path: Path, columns: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(list(columns))
        for row in zip(*columns.values()):
            writer.writerow([f"{float(value):.8g}" for value in row])


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    document = load_ork(args.ork)
    analysis = analyze(document, args.sim, AnalysisSettings(mode=args.mode))
    if analysis.steady or analysis.cd.cd_openrocket is None:
        print(f"OpenRocket Cd unavailable for simulation {args.sim} of {args.ork} "
              f"({analysis.flight_source_note}); nothing to compare.")
        return 1
    columns = comparison_columns(analysis)
    print_table(analysis, columns)
    if args.csv is not None:
        write_csv(args.csv, columns)
        print(f"\nCSV written: {args.csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
