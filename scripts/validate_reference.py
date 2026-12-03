"""Validate the CFD solvers on the 6:1 prolate spheroid reference case (SPEC §5.3d).

Check A (gated): surface Cp vs Lamb's exact potential solution. Check B (gated): C_D vs Hoerner's
streamlined-body drag correlation (within 20 %). Prints the flat-plate baseline and the measured-data note as context.
Exit code 0 only if every gated check passes for every requested mode.

Usage:  python scripts/validate_reference.py [--modes 2d,3d]
"""

from __future__ import annotations

import argparse
import sys
import time

from orkcfd.cfd.reference_bodies import (
    CP_CHECK_RANGE, CP_TOLERANCE, DRAG_TOLERANCE, HOERNER_CD_SPEC_QUOTED, HOERNER_CITATION, LAMB_CITATION,
    MEASURED_DATA_NOTE, SCHLICHTING_CF_CITATION, ModeValidation, SpheroidCase, flat_plate_baseline_cd,
    hoerner_streamlined_cd, lamb_axial_coefficient, spheroid_wetted_area, turbulent_flat_plate_cf, validate_mode,
)

TIME_BUDGET_S = 120.0
ROW_FORMAT = "{:<5} {:>7} {:>11} {:>9} {:>12} {:>12} {:>10} {:>11} {:>9} {:>7}"
HEADER = ("mode", "panels", "max|dCp|", "Cp check", "C_D friction", "C_D pres+base", "C_D total",
          "vs Hoerner", "C_D check", "time s")


def print_case(case: SpheroidCase) -> None:
    flow = case.condition()
    print("Reference case: 6:1 prolate spheroid (closed tail, no modelled wake), ISA sea level")
    print(f"  fineness L/D = {case.fineness:g}, length L = {case.length:.4f} m, diameter D = {case.diameter:.4f} m")
    print(f"  rho = {flow.density:.4f} kg/m3, mu = {flow.dynamic_viscosity:.4e} Pa s, "
          f"a = {flow.speed_of_sound:.2f} m/s")
    print(f"  Mach = {case.mach:g}, V = {flow.velocity:.3f} m/s, Re_L = {case.reynolds_length:.3e}, "
          f"BL tripped at Re_s = {case.transition_reynolds:.0e}")
    print(f"  wetted area = {spheroid_wetted_area(case.length, case.fineness):.4f} m2, "
          f"Lamb k1 = {lamb_axial_coefficient(case.fineness):.5f}")


def print_references(case: SpheroidCase) -> None:
    cf = turbulent_flat_plate_cf(case.reynolds_length)
    formula_cd = hoerner_streamlined_cd(case.reynolds_length, case.fineness)
    baseline = flat_plate_baseline_cd(case.reynolds_length, case.fineness)
    print("\nReferences")
    print(f"  Check A: {LAMB_CITATION}")
    print(f"           max |Cp - Cp_Lamb| for {CP_CHECK_RANGE[0]} < x/L < {CP_CHECK_RANGE[1]}, "
          f"limit {CP_TOLERANCE['2d']} (2D) / {CP_TOLERANCE['3d']} (3D)")
    print(f"  Check B: {HOERNER_CITATION}")
    print("           correlation C_D = C_f [3 L/D + 4.5 (D/L)^0.5 + 21 (D/L)^2] on frontal area, "
          f"C_f = {cf:.5f} ({SCHLICHTING_CF_CITATION})")
    print(f"           evaluated here: C_D = {formula_cd:.4f}; {HOERNER_CD_SPEC_QUOTED:.4f} quoted in SPEC; "
          f"gate +/-{DRAG_TOLERANCE:.0%} of both")
    print(f"  Context: flat-plate baseline C_f * S_wet / A_front = {baseline:.4f} "
          f"({(baseline - formula_cd) / formula_cd:+.1%} vs the Hoerner correlation); Check B mainly exercises the boundary "
          "layer and the wetted-area integration")
    print(f"  Measured data: {MEASURED_DATA_NOTE}")
    print("  Optional blunt-base case: not run (base drag is empirical and no verified published measurement found)")


def format_row(result: ModeValidation) -> str:
    return ROW_FORMAT.format(
        result.mode.upper(), result.panel_count, f"{result.max_cp_error:.4f}",
        "PASS" if result.cp_passed else "FAIL", f"{result.cd_friction:.5f}", f"{result.cd_pressure:.5f}",
        f"{result.cd_total:.5f}", f"{result.cd_error:+.1%}", "PASS" if result.cd_passed else "FAIL",
        f"{result.seconds:.1f}")


def run_mode(mode: str, case: SpheroidCase) -> ModeValidation | None:
    """Validate one mode; a solver that fails to run counts as a failed check (reported, never hidden)."""
    try:
        return validate_mode(mode, case)
    except Exception as error:  # noqa: BLE001 - the script reports any solver failure as a failed check
        print(f"{mode.upper()}: solver failed: {type(error).__name__}: {error}")
        return None


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--modes", default="2d,3d", help="comma separated solver modes (default 2d,3d)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    modes = [m.strip().lower() for m in args.modes.split(",") if m.strip()]
    case = SpheroidCase()
    started = time.perf_counter()
    print_case(case)
    results = [run_mode(mode, case) for mode in modes]
    print_references(case)
    print("\nResults (C_D on frontal area; 'vs Hoerner' = relative difference to the evaluated Hoerner correlation)")
    print(ROW_FORMAT.format(*HEADER))
    for result in results:
        if result is not None:
            print(format_row(result))
    elapsed = time.perf_counter() - started
    passed = bool(results) and all(r is not None and r.passed for r in results)
    print(f"\nTotal time {elapsed:.1f} s (budget {TIME_BUDGET_S:.0f} s)")
    print("OVERALL: PASS" if passed else "OVERALL: FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
