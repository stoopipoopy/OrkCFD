"""Load .ork files and print their geometry summary and attached simulations (acceptance check for R1).

Usage: python scripts/check_load.py [files...]   (default: the four .ork files in tests/data)
Exit code 0 when every file loads, 1 on any error.
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from orkcfd.io import load_ork  # noqa: E402
from orkcfd.model.flight import OrkDocument, SimulationInfo  # noqa: E402

DEFAULT_FILES = [REPO_ROOT / "tests" / "data" / name
                 for name in ("whitetail.ork", "whitetail_openrocket.ork", "sound_rocket.ork", "flawed_rocket.ork")]


def describe_rocket(document: OrkDocument) -> list[str]:
    rocket = document.rocket
    counts = Counter(section.kind for section in rocket.sections)
    counts.update(component.kind for component in rocket.internals)
    counts["fin sets"] = len(rocket.fin_sets)
    return [
        f"Rocket: {rocket.name}",
        f"  length {rocket.length:.4f} m, max diameter {2 * rocket.max_radius:.4f} m",
        f"  reference area {rocket.reference_area:.6e} m^2 (type {rocket.reference_type})",
        "  components: " + ", ".join(f"{kind} x{count}" for kind, count in sorted(counts.items())),
        f"  unsupported: {', '.join(rocket.unsupported) if rocket.unsupported else 'none'}",
        f"  motor configurations: {len(rocket.motors)}",
    ]


def describe_simulation(document: OrkDocument, simulation: SimulationInfo) -> list[str]:
    motors = document.rocket.motors.get(simulation.config_id or "", ())
    motor_text = ", ".join(f"{m.manufacturer} {m.designation}" + (f" x{m.count}" if m.count > 1 else "")
                           for m in motors) or "no motor"
    flight = simulation.flight
    points = len(flight.time) if flight is not None else 0
    lines = [f"  Simulation: {simulation.name}",
             f"    motor {motor_text}; status {simulation.status or '-'}; "
             f"flight data {'yes' if flight is not None else 'no'} ({points} points)"]
    summary = simulation.summary
    if summary is not None:
        lines.append(f"    summary: max altitude {summary.max_altitude} m, max velocity {summary.max_velocity} m/s, "
                     f"max Mach {summary.max_mach}, time to apogee {summary.time_to_apogee} s")
    return lines


def check_file(path: Path) -> bool:
    print(f"== {path}")
    try:
        document = load_ork(path)
    except Exception as error:     # report any failure and continue with the next file
        print(f"  ERROR: {type(error).__name__}: {error}")
        return False
    for line in describe_rocket(document):
        print(line)
    print(f"  simulations: {len(document.simulations)}")
    for simulation in document.simulations:
        for line in describe_simulation(document, simulation):
            print(line)
    for warning in document.warnings:
        print(f"  warning: {warning}")
    return True


def main(argv: list[str]) -> int:
    if argv:
        paths = [Path(arg) for arg in argv]
    else:
        paths = [p for p in DEFAULT_FILES if p.exists()]
        for missing in sorted(set(DEFAULT_FILES) - set(paths)):
            print(f"(skipping default file not generated yet: {missing.name})")
    results = [check_file(path) for path in paths]
    return 0 if results and all(results) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
