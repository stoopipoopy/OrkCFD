"""Build the team-made test rockets from their hand-authored OpenRocket XML and check their design targets.

For every `tests/data/team_rockets/<name>.xml` this script zips the XML into an .ork archive, runs the OpenRocket
bridge (`python -m orkcfd.io.openrocket_bridge simulate SRC DST`) so the saved `tests/data/<name>.ork` contains
OpenRocket's own flight data (<databranch>), and then verifies the SPEC §5.1c targets from that flight data:

* sound_rocket : ascent stability margin 1.3-2.8 cal, rail exit >= 15 m/s, apogee after burnout;
* flawed_rocket: minimum ascent margin 0.3-0.8 cal after rod exit, rail exit < 15 m/s,
                 apogee after burnout and above 50 m, no tumbling / aborted simulation.

Usage (repo root):  python scripts/make_test_rockets.py [--check-only] [--out-dir tests/data] [names...]
Exit code 0 when every rocket was built (unless --check-only) and meets its targets, 1 otherwise.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = REPO_ROOT / "tests" / "data" / "team_rockets"
DEFAULT_OUT_DIR = REPO_ROOT / "tests" / "data"
ROCKET_NAMES = ("sound_rocket", "flawed_rocket")
ORK_XML_ENTRY = "rocket.ork"
BRIDGE_TIMEOUT_S = 300.0

# Stability margins at very low airspeed (pad, last second before apogee) are dominated by wind-induced angle of
# attack and are not meaningful; OpenRocket also writes placeholder values once the recovery device is out.
MIN_AIRSPEED_FOR_MARGIN = 10.0  # m/s
RAIL_EXIT_LIMIT = 15.0          # m/s, the RAIL_EXIT_SLOW threshold of the diagnostics
FAILURE_EVENTS = ("tumble", "simabort")


@dataclass(frozen=True)
class FlightMetrics:
    """Design-relevant numbers extracted from one OpenRocket databranch."""
    rail_exit_velocity: float   # Total velocity at the `launchrod` event, m/s
    min_ascent_margin: float    # min "Stability margin calibers" from rod exit to apogee / recovery deployment,
                                # counting only points with airspeed >= MIN_AIRSPEED_FOR_MARGIN
    max_ascent_margin: float
    burnout_time: float
    apogee_time: float
    apogee_altitude: float
    max_velocity: float
    launch_mass: float
    event_kinds: frozenset[str]


@dataclass(frozen=True)
class Target:
    """One named pass/fail requirement on a rocket's FlightMetrics."""
    label: str
    is_met: Callable[[FlightMetrics], bool]


def _flies_sensibly() -> list[Target]:
    return [
        Target("apogee after burnout", lambda m: m.apogee_time > m.burnout_time),
        Target("apogee > 50 m", lambda m: m.apogee_altitude > 50.0),
        Target("no tumbling / aborted simulation", lambda m: not m.event_kinds.intersection(FAILURE_EVENTS)),
    ]


TARGETS: dict[str, list[Target]] = {
    "sound_rocket": [
        Target("ascent margin within 1.3-2.8 cal",
               lambda m: 1.3 <= m.min_ascent_margin and m.max_ascent_margin <= 2.8),
        Target("rail exit >= 15 m/s", lambda m: m.rail_exit_velocity >= RAIL_EXIT_LIMIT),
        *_flies_sensibly(),
    ],
    "flawed_rocket": [
        Target("minimum ascent margin within 0.3-0.8 cal", lambda m: 0.3 <= m.min_ascent_margin <= 0.8),
        Target("rail exit < 15 m/s", lambda m: m.rail_exit_velocity < RAIL_EXIT_LIMIT),
        *_flies_sensibly(),
    ],
}


# ---------------------------------------------------------------------------------------------------------------
# Reading OpenRocket flight data (plain XML, independent of the orkcfd parser)
# ---------------------------------------------------------------------------------------------------------------

def read_ork_root(ork_path: Path) -> ET.Element:
    """Parse the XML document inside a zipped .ork file."""
    with zipfile.ZipFile(ork_path) as archive:
        return ET.fromstring(archive.read(ORK_XML_ENTRY))


def read_databranch(ork_path: Path) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Return (columns by OpenRocket name, first time of each event kind) of the first simulation's databranch."""
    branch = read_ork_root(ork_path).find("./simulations/simulation/flightdata/databranch")
    if branch is None:
        raise ValueError(f"{ork_path} contains no OpenRocket flight data (<databranch>)")
    names = branch.get("types", "").split(",")
    rows = [[float(value) for value in point.text.split(",")] for point in branch.findall("datapoint")]
    table = np.array(rows, dtype=float)
    columns = {name: table[:, index] for index, name in enumerate(names)}
    events: dict[str, float] = {}
    for event in branch.findall("event"):
        events.setdefault(event.get("type"), float(event.get("time")))
    return columns, events


def flight_metrics(ork_path: Path) -> FlightMetrics:
    """Extract the target-relevant FlightMetrics from a simulated .ork file."""
    columns, events = read_databranch(ork_path)
    time, velocity = columns["Time"], columns["Total velocity"]
    altitude, margin = columns["Altitude"], columns["Stability margin calibers"]
    rod_exit = events["launchrod"]
    apogee_time = events.get("apogee", float(time[np.nanargmax(altitude)]))
    ascent_end = min(apogee_time, events.get("recoverydevicedeployment", apogee_time))
    in_ascent = (time >= rod_exit) & (time <= ascent_end) & (velocity >= MIN_AIRSPEED_FOR_MARGIN)
    ascent_margin = margin[in_ascent & np.isfinite(margin)]
    return FlightMetrics(
        rail_exit_velocity=float(np.interp(rod_exit, time, velocity)),
        min_ascent_margin=float(ascent_margin.min()),
        max_ascent_margin=float(ascent_margin.max()),
        burnout_time=events.get("burnout", float("nan")),
        apogee_time=apogee_time,
        apogee_altitude=float(np.nanmax(altitude)),
        max_velocity=float(np.nanmax(velocity)),
        launch_mass=float(columns["Mass"][0]),
        event_kinds=frozenset(events),
    )


def target_failures(name: str, metrics: FlightMetrics) -> list[str]:
    """Labels of the targets of rocket `name` that `metrics` does not meet."""
    return [target.label for target in TARGETS[name] if not target.is_met(metrics)]


# ---------------------------------------------------------------------------------------------------------------
# Building
# ---------------------------------------------------------------------------------------------------------------

def zip_source(xml_path: Path, ork_path: Path) -> None:
    """Write `xml_path` as the single `rocket.ork` entry of a zip archive (OpenRocket's file layout)."""
    with zipfile.ZipFile(ork_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.write(xml_path, arcname=ORK_XML_ENTRY)


def build_rocket(name: str, out_dir: Path) -> Path:
    """Zip `team_rockets/<name>.xml` and let OpenRocket simulate it into `<out_dir>/<name>.ork`."""
    from orkcfd.io.openrocket_bridge import run_bridge  # noqa: PLC0415 (keeps --check-only free of the bridge)

    destination = out_dir / f"{name}.ork"
    with tempfile.TemporaryDirectory(prefix="orkcfd_team_") as scratch:
        source = Path(scratch) / f"{name}_source.ork"
        zip_source(SOURCE_DIR / f"{name}.xml", source)
        run_bridge(["simulate", str(source), str(destination)], cancel=None, timeout=BRIDGE_TIMEOUT_S)
    return destination


def describe(name: str, metrics: FlightMetrics, failures: Sequence[str]) -> str:
    """Human-readable report block for one rocket."""
    lines = [
        f"{name}: {'OK' if not failures else 'TARGETS MISSED'}",
        f"  launch mass          {metrics.launch_mass:8.3f} kg",
        f"  rail exit velocity   {metrics.rail_exit_velocity:8.2f} m/s",
        f"  ascent margin        {metrics.min_ascent_margin:8.2f} .. {metrics.max_ascent_margin:.2f} cal",
        f"  burnout / apogee     {metrics.burnout_time:8.2f} s / {metrics.apogee_time:.2f} s",
        f"  apogee altitude      {metrics.apogee_altitude:8.1f} m",
        f"  max velocity         {metrics.max_velocity:8.1f} m/s",
    ]
    lines += [f"  MISSED: {label}" for label in failures]
    return "\n".join(lines)


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="*", default=list(ROCKET_NAMES), choices=ROCKET_NAMES,
                        help="rockets to process (default: all)")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="where the .ork files are written")
    parser.add_argument("--check-only", action="store_true", help="only check the existing .ork files")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    all_ok = True
    for name in args.names:
        try:
            ork_path = args.out_dir / f"{name}.ork" if args.check_only else build_rocket(name, args.out_dir)
            metrics = flight_metrics(ork_path)
        except Exception as error:  # noqa: BLE001 (report any build/read failure per rocket and keep going)
            print(f"{name}: FAILED - {error}")
            all_ok = False
            continue
        failures = target_failures(name, metrics)
        print(describe(name, metrics, failures))
        all_ok = all_ok and not failures
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.path.insert(0, str(REPO_ROOT))
    sys.exit(main())
