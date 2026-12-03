"""Headless screenshot exporter: renders the real GUI window at chosen flight times and writes PNGs + summary.json.

Usage: python -m orkcfd.export ORK [--sim 0] [--modes 2d,3d] [--times auto|t1,t2,...]
       [--quantities speed,pressure] [--out docs/screenshots] [--size 1600x1000]
Exit code 0 only if every (mode, quantity) got at least MIN_TIMES distinct flight times.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, Sequence

import numpy as np

from orkcfd.cfd import SOLVERS
from orkcfd.model import COL_MACH, COL_VELOCITY, FlightAnalysis, FlightSeries
from orkcfd.viz import QUANTITIES

log = logging.getLogger(__name__)

MIN_TIMES = 3                     # acceptance: >= 3 flight times per (mode, quantity)
TIME_DECIMALS = 2                 # file names carry t with 2 decimals, so times are rounded to 0.01 s
APOGEE_MARGIN = 0.5               # s before apogee for the last automatic time
DEFAULT_MODES = ("2d", "3d")
DEFAULT_QUANTITIES = ("speed", "pressure")
DEFAULT_OUT = Path("docs") / "screenshots"
DEFAULT_SIZE = (1600, 1000)
SUMMARY_NAME = "summary.json"


class ExportWindow(Protocol):
    """The public MainWindow test seams (SPEC §5.5b) the exporter relies on."""

    def load_file(self, path) -> bool: ...
    def select_simulation(self, index: int) -> None: ...
    def set_mode(self, mode: str) -> None: ...
    def set_field_quantity(self, name: str) -> None: ...
    def run_analysis(self, blocking: bool = False) -> None: ...
    def current_analysis(self) -> FlightAnalysis | None: ...
    def last_error(self) -> str | None: ...
    def set_time(self, t: float) -> None: ...
    def save_screenshot(self, path) -> None: ...
    def resize(self, width: int, height: int) -> None: ...
    def show(self) -> None: ...


@dataclass(frozen=True)
class ExportOptions:
    """What to export; `times` None = automatic selection; `size` None = keep the window's current size."""

    ork: Path
    sim_index: int = 0
    modes: tuple[str, ...] = DEFAULT_MODES
    times: tuple[float, ...] | None = None
    quantities: tuple[str, ...] = DEFAULT_QUANTITIES
    out: Path = DEFAULT_OUT
    size: tuple[int, int] | None = DEFAULT_SIZE


@dataclass
class ModeReport:
    """Result of exporting one mode: the flight times rendered, image files and the JSON summary block."""

    mode: str
    times: list[float] = field(default_factory=list)      # empty in steady mode or on failure
    images: list[Path] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)

    @property
    def complete(self) -> bool:
        return len(set(self.times)) >= MIN_TIMES


@dataclass
class ExportReport:
    modes: list[ModeReport]

    @property
    def complete(self) -> bool:
        return bool(self.modes) and all(report.complete for report in self.modes)


# ----------------------------------------------------------------------------------------------- argument parsing

def parse_size(text: str) -> tuple[int, int]:
    """'1600x1000' -> (1600, 1000)."""
    try:
        width, height = (int(part) for part in text.lower().split("x"))
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"size must look like 1600x1000, got {text!r}") from error
    if width <= 0 or height <= 0:
        raise argparse.ArgumentTypeError(f"size must be positive, got {text!r}")
    return width, height


def parse_times(text: str) -> tuple[float, ...] | None:
    """'auto' -> None; '1.0,3.0' -> (1.0, 3.0)."""
    if text.strip().lower() == "auto":
        return None
    try:
        times = tuple(float(part) for part in text.split(",") if part.strip())
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"times must be 'auto' or comma-separated seconds, got {text!r}") from error
    if not all(math.isfinite(t) for t in times):
        raise argparse.ArgumentTypeError(f"times must be finite numbers of seconds, got {text!r}")
    return times


def _parse_list(text: str) -> tuple[str, ...]:
    return tuple(part.strip().lower() for part in text.split(",") if part.strip())


def parse_args(argv: Sequence[str] | None = None) -> ExportOptions:
    parser = argparse.ArgumentParser(prog="python -m orkcfd.export", description=__doc__.splitlines()[0])
    parser.add_argument("ork", type=Path, help="OpenRocket .ork file")
    parser.add_argument("--sim", type=int, default=0, help="simulation index (default 0)")
    parser.add_argument("--modes", type=_parse_list, default=DEFAULT_MODES, help="comma list of 2d,3d")
    parser.add_argument("--times", type=parse_times, default=None, help="'auto' or comma-separated times in s")
    parser.add_argument("--quantities", type=_parse_list, default=DEFAULT_QUANTITIES,
                        help="comma list of field quantities (speed, cp, pressure, mach)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output directory")
    parser.add_argument("--size", type=parse_size, default=DEFAULT_SIZE, help="window size WxH in pixels")
    args = parser.parse_args(argv)
    unknown = [mode for mode in args.modes if mode not in SOLVERS]
    if unknown:   # PowerShell turns an unquoted 2d,3d into "2,3" (2d is a numeric literal there)
        parser.error(f"unknown mode(s) {unknown}; expected {sorted(SOLVERS)} (in PowerShell quote the list: \"2d,3d\")")
    unknown = [name for name in args.quantities if name not in QUANTITIES]
    if unknown:
        parser.error(f"unknown quantity(ies) {unknown}; expected {list(QUANTITIES)}")
    return ExportOptions(ork=args.ork, sim_index=args.sim, modes=tuple(args.modes), times=args.times,
                         quantities=tuple(args.quantities), out=args.out, size=args.size)


# ----------------------------------------------------------------------------------------------- time selection

def distinct_times(times: Sequence[float]) -> list[float]:
    """Times rounded to the file-name resolution (TIME_DECIMALS), sorted, duplicates removed."""
    return sorted({round(float(t), TIME_DECIMALS) for t in times})


def time_of_max_mach(flight: FlightSeries, window: tuple[float, float]) -> float | None:
    """Time of maximum Mach (else maximum velocity) inside the window."""
    column = COL_MACH if flight.has(COL_MACH) else COL_VELOCITY if flight.has(COL_VELOCITY) else None
    if column is None:
        return None
    time = flight.time
    inside = (time >= window[0]) & (time <= window[1])
    values = np.where(inside, np.nan_to_num(flight.column(column), nan=-np.inf), -np.inf)
    return float(time[int(np.argmax(values))]) if inside.any() else None


def _event_candidates(flight: FlightSeries) -> list[float | None]:
    """0.5·burnout, burnout–apogee midpoint and apogee − margin (SPEC §5.5d)."""
    burnout, apogee = flight.burnout_time, flight.apogee_time
    coasting = burnout is not None and burnout < apogee
    return [0.5 * burnout if burnout is not None else None,
            0.5 * (burnout + apogee) if coasting else None,
            apogee - APOGEE_MARGIN]


def _fill_candidates(analysis: FlightAnalysis, window: tuple[float, float]) -> list[float]:
    """Evenly spaced keyframe times (first, last, middle, then the rest), then evenly spaced window times."""
    keyframe_times = [result.condition.time for result in analysis.keyframes]
    if keyframe_times:
        spread = np.unique(np.round(np.linspace(0, len(keyframe_times) - 1, MIN_TIMES)).astype(int))
        ordered = [keyframe_times[i] for i in spread] + keyframe_times
    else:
        ordered = []
    return ordered + list(np.linspace(window[0], window[1], MIN_TIMES + 2)[1:-1])


def auto_times(analysis: FlightAnalysis) -> list[float]:
    """Automatic screenshot times inside the ascent window; empty in steady mode."""
    window = analysis.ascent_window
    if analysis.flight is None or window is None:
        return []
    candidates = _event_candidates(analysis.flight) + [time_of_max_mach(analysis.flight, window)]
    inside = [t for t in candidates if t is not None and window[0] <= t <= window[1]]
    chosen = distinct_times(inside)
    for t in _fill_candidates(analysis, window):
        if len(chosen) >= MIN_TIMES:
            break
        if window[0] <= t <= window[1]:
            chosen = distinct_times(chosen + [t])
    return chosen


def select_times(analysis: FlightAnalysis, requested: tuple[float, ...] | None) -> list[float]:
    """Requested times (rounded, de-duplicated) or the automatic choice; steady mode has no flight times."""
    if analysis.steady:
        return []
    if requested is None:
        return auto_times(analysis)
    window = analysis.ascent_window
    for t in requested:
        if window is None or not window[0] <= t <= window[1]:
            log.warning("t = %.2f s is outside the simulated ascent window %s; the field will be greyed", t, window)
    return distinct_times(requested)


# ----------------------------------------------------------------------------------------------- summary

def _number(value: Any) -> float | None:
    """JSON-safe float (NaN/inf/None -> None)."""
    if value is None:
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def _openrocket_cd_at(analysis: FlightAnalysis, t: float) -> float | None:
    cd = analysis.cd
    if cd.cd_openrocket is None or len(cd.time) == 0:
        return None
    return float(np.interp(t, cd.time, cd.cd_openrocket))


def keyframe_summary(analysis: FlightAnalysis) -> list[dict[str, Any]]:
    """Per keyframe: time, Mach, CFD Cd (+ breakdown), OpenRocket Cd and the difference."""
    rows = []
    for result in analysis.keyframes:
        t, cd_cfd = result.condition.time, result.drag.cd_total
        cd_or = None if analysis.steady else _openrocket_cd_at(analysis, t)
        rows.append({
            "time": _number(t), "mach": _number(result.condition.mach), "velocity": _number(result.condition.velocity),
            "altitude": _number(result.condition.altitude), "cd_cfd": _number(cd_cfd),
            "cd_friction": _number(result.drag.cd_friction_body), "cd_pressure": _number(result.drag.cd_pressure_body),
            "cd_base": _number(result.drag.cd_base), "cd_fins": _number(result.drag.cd_fins),
            "cd_openrocket": _number(cd_or),
            "cd_difference": None if cd_or is None else _number(cd_cfd - cd_or),
            "cd_difference_percent": None if not cd_or else _number(100.0 * (cd_cfd - cd_or) / cd_or),
        })
    return rows


def _exported_points(analysis: FlightAnalysis, times: Sequence[float]) -> list[dict[str, Any]]:
    """Per exported time: flight Mach/velocity and the keyframe whose field is displayed."""
    points = []
    for t in times:
        keyframe = analysis.keyframe_at(t)
        flight = analysis.flight
        mach = flight.at(COL_MACH, t) if flight is not None and flight.has(COL_MACH) else None
        points.append({"time": t, "mach": _number(mach), "phase": analysis.phase_at(t),
                       "keyframe_time": None if keyframe is None else _number(keyframe.condition.time)})
    return points


def mode_summary(analysis: FlightAnalysis, times: Sequence[float], images: Sequence[Path]) -> dict[str, Any]:
    """JSON block for one mode (SPEC §5.5d: times, Mach, Cd CFD/OR/diff per keyframe, findings, flight source)."""
    window = analysis.ascent_window
    return {
        "mode": analysis.mode, "steady": analysis.steady, "flight_source": analysis.flight_source_note,
        "simulation_index": analysis.simulation_index,
        "ascent_window": None if window is None else [_number(window[0]), _number(window[1])],
        "exported_times": list(times), "exported_points": _exported_points(analysis, times),
        "images": [image.name for image in images],
        "keyframes": keyframe_summary(analysis),
        "findings": [{"code": f.code, "severity": f.severity.value, "title": f.title, "detail": f.detail,
                      "time": _number(f.time), "x": _number(f.x)} for f in analysis.findings],
    }


def write_summary(report: ExportReport, options: ExportOptions) -> Path:
    data = {
        "file": str(options.ork), "simulation_index": options.sim_index,
        "size": None if options.size is None else list(options.size),
        "quantities": list(options.quantities), "complete": report.complete, "min_times": MIN_TIMES,
        "modes": {mode_report.mode: mode_report.summary for mode_report in report.modes},
    }
    path = options.out / SUMMARY_NAME
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return path


# ----------------------------------------------------------------------------------------------- rendering

def image_name(stem: str, mode: str, quantity: str, t: float | None) -> str:
    """`{stem}_{mode}_{quantity}_t{t:06.2f}s.png`; steady results are labelled `_steady`."""
    label = "steady" if t is None else f"t{t:06.2f}s"
    return f"{stem}_{mode}_{quantity}_{label}.png"


def _process_events() -> None:
    from PySide6.QtWidgets import QApplication  # noqa: PLC0415 (Qt only needed when rendering)
    app = QApplication.instance()
    if app is not None:
        app.processEvents()


def fit_image_size(path: Path, size: tuple[int, int] | None) -> None:
    """Guarantee the PNG has exactly `size` pixels (fallback when the window could not be resized exactly)."""
    if size is None:
        return
    from PySide6.QtCore import Qt  # noqa: PLC0415
    from PySide6.QtGui import QImage  # noqa: PLC0415
    image = QImage(str(path))
    if (image.width(), image.height()) == tuple(size):
        return
    log.warning("window grab was %dx%d, rescaling to %dx%d", image.width(), image.height(), *size)
    image.scaled(size[0], size[1], Qt.AspectRatioMode.IgnoreAspectRatio,
                 Qt.TransformationMode.SmoothTransformation).save(str(path))


def capture(window: ExportWindow, path: Path, size: tuple[int, int] | None) -> Path:
    """Flush pending redraws, save a full-window grab and enforce the requested pixel size."""
    _process_events()
    window.save_screenshot(path)
    fit_image_size(path, size)
    return path


def _render_times(window: ExportWindow, options: ExportOptions, mode: str,
                  times: Sequence[float | None]) -> list[Path]:
    """One image per (time, quantity); `None` time = steady result."""
    images = []
    for t in times:
        if t is not None:
            window.set_time(t)
        for quantity in options.quantities:
            window.set_field_quantity(quantity)
            images.append(capture(window, options.out / image_name(options.ork.stem, mode, quantity, t), options.size))
    return images


def _run_mode(window: ExportWindow, mode: str) -> FlightAnalysis | None:
    """Blocking analysis in one mode; None (with the window's error logged) when it failed or was cancelled."""
    window.set_mode(mode)
    window.run_analysis(blocking=True)
    analysis = window.current_analysis()
    if analysis is None:
        log.error("analysis in %s mode produced no result: %s", mode, window.last_error())
    return analysis


def export_mode(window: ExportWindow, options: ExportOptions, mode: str) -> ModeReport:
    """Run the analysis for one mode and save its screenshots."""
    analysis = _run_mode(window, mode)
    if analysis is None:
        return ModeReport(mode, summary={"mode": mode, "error": window.last_error() or "no analysis result"})
    times = select_times(analysis, options.times)
    if analysis.steady:
        log.warning("%s: no flight data (%s); exporting one steady image per quantity", mode,
                    analysis.flight_source_note)
    images = _render_times(window, options, mode, times or ([None] if analysis.steady else []))
    log.info("%s: exported %d images at times %s", mode, len(images), times or "steady")
    return ModeReport(mode, times=times, images=images, summary=mode_summary(analysis, times, images))


def export_screenshots(window: ExportWindow, options: ExportOptions) -> ExportReport:
    """Export every mode from a window that already shows `options.ork` and the chosen simulation.

    Re-runs the analysis once per mode (the window's in-memory solution cache makes repeats cheap) and writes
    summary.json. Resizes the window only when `options.size` is set. Creates no QApplication (usable from the GUI).
    """
    options.out.mkdir(parents=True, exist_ok=True)
    if options.size is not None:
        window.resize(*options.size)
    report = ExportReport([export_mode(window, options, mode) for mode in options.modes])
    write_summary(report, options)
    return report


def prepare_window(window: ExportWindow, options: ExportOptions) -> str | None:
    """Show the window, load the file and select the simulation; returns an error message or None."""
    window.show()
    if window.load_file(options.ork) is False:
        return f"could not load {options.ork}: {window.last_error()}"
    try:
        window.select_simulation(options.sim_index)   # no-op for files without simulations (steady mode)
    except IndexError:
        return f"simulation index {options.sim_index} does not exist in {options.ork}"
    return None


# ----------------------------------------------------------------------------------------------- CLI

def _create_window():
    """QApplication (offscreen) + the real MainWindow."""
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    from PySide6.QtWidgets import QApplication  # noqa: PLC0415
    from orkcfd.gui.main_window import MainWindow, ensure_offscreen_fonts  # noqa: PLC0415
    ensure_offscreen_fonts()   # offscreen Qt on Windows needs a font dir, set before the font database loads
    app = QApplication.instance() or QApplication(sys.argv[:1])
    return app, MainWindow(frame_renderer=None)  # screenshots draw live; no background frames


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    options = parse_args(argv)
    if not options.ork.is_file():
        log.error("file not found: %s", options.ork)
        return 2
    app, window = _create_window()
    try:
        error = prepare_window(window, options)
        if error:
            log.error(error)
            return 2
        report = export_screenshots(window, options)
    finally:
        window.close()
        app.processEvents()
    for mode_report in report.modes:
        if not mode_report.complete:
            log.error("%s: only %d distinct flight time(s); %d required (steady mode or failed analysis)",
                      mode_report.mode, len(set(mode_report.times)), MIN_TIMES)
    log.info("summary written to %s", options.out / SUMMARY_NAME)
    return 0 if report.complete else 1


if __name__ == "__main__":
    sys.exit(main())
