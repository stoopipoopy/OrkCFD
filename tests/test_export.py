"""Tests for the headless screenshot exporter (orkcfd/export.py): argument parsing, time selection, naming,
summary.json and the export loop against a fake window that implements the MainWindow seams."""

from __future__ import annotations

import dataclasses
import json
import re
from pathlib import Path

import numpy as np
import pytest

from orkcfd import export
from orkcfd.export import ExportOptions

NAME_RE = re.compile(r"^(?P<stem>.+)_(?P<mode>2d|3d)_(?P<quantity>[a-z]+)_t(?P<time>\d{3}\.\d{2})s\.png$")


# ----------------------------------------------------------------------------------------------- fake window

class FakeWindow:
    """Implements the MainWindow seams used by the exporter with synthetic analyses (no GUI, no solver)."""

    def __init__(self, analyses: dict[str, object], loads: bool = True):
        self.analyses, self.loads = analyses, loads
        self.mode, self.quantity, self.time, self.size = "2d", "speed", 0.0, (640, 400)
        self.calls: list[tuple] = []

    def show(self):
        self.calls.append(("show",))

    def resize(self, width, height):
        self.size = (width, height)

    def load_file(self, path):
        self.calls.append(("load", Path(path)))
        return self.loads

    def last_error(self):
        return None if self.loads else "not an .ork file"

    def select_simulation(self, index):
        if index > 0:
            raise IndexError(index)

    def set_mode(self, mode):
        self.mode = mode

    def set_field_quantity(self, name):
        self.quantity = name

    def run_analysis(self, blocking=False):
        self.calls.append(("run", self.mode, blocking))

    def current_analysis(self):
        return self.analyses.get(self.mode)

    def set_time(self, t):
        self.time = t

    def save_screenshot(self, path):
        from PySide6.QtGui import QColor, QImage
        image = QImage(self.size[0] // 2, self.size[1] // 2, QImage.Format.Format_RGB32)  # forces the rescale path
        image.fill(QColor(int(self.time * 10) % 256, len(self.quantity) * 20, 100 if self.mode == "2d" else 200))
        assert image.save(str(path))


@pytest.fixture
def flight_analyses(make_analysis):
    return {"2d": make_analysis(mode="2d"), "3d": make_analysis(mode="3d")}


def _options(tmp_path, **changes) -> ExportOptions:
    base = ExportOptions(ork=Path("tests/data/whitetail_openrocket.ork"), out=tmp_path, size=(320, 200))
    return dataclasses.replace(base, **changes)


# ----------------------------------------------------------------------------------------------- parsing

def test_parse_size_and_times():
    assert export.parse_size("1600x1000") == (1600, 1000)
    assert export.parse_times("auto") is None
    assert export.parse_times("1.0, 3,6.5") == (1.0, 3.0, 6.5)
    for bad in ("1600", "0x10", "axb"):
        with pytest.raises(Exception):
            export.parse_size(bad)


def test_parse_args_defaults_and_overrides():
    defaults = export.parse_args(["rocket.ork"])
    assert defaults.modes == ("2d", "3d") and defaults.quantities == ("speed", "pressure")
    assert defaults.times is None and defaults.size == (1600, 1000) and defaults.sim_index == 0
    custom = export.parse_args(["r.ork", "--modes", "3d", "--times", "1,2,3", "--quantities", "cp",
                                "--size", "800x500", "--sim", "1", "--out", "shots"])
    assert custom.modes == ("3d",) and custom.times == (1.0, 2.0, 3.0) and custom.quantities == ("cp",)
    assert custom.size == (800, 500) and custom.sim_index == 1 and custom.out == Path("shots")
    with pytest.raises(SystemExit):
        export.parse_args(["r.ork", "--modes", "2,3"])   # what PowerShell makes of an unquoted 2d,3d


def test_image_name_follows_contract():
    name = export.image_name("whitetail", "3d", "pressure", 5.0)
    assert name == "whitetail_3d_pressure_t005.00s.png" and NAME_RE.match(name)
    assert export.image_name("nosims", "2d", "speed", None) == "nosims_2d_speed_steady.png"


# ----------------------------------------------------------------------------------------------- time selection

def test_auto_times_cover_boost_max_mach_coast_and_apogee(synthetic_analysis):
    times = export.auto_times(synthetic_analysis)
    window = synthetic_analysis.ascent_window
    flight = synthetic_analysis.flight
    assert len(times) >= 3 and times == sorted(set(times))
    assert all(window[0] <= t <= window[1] for t in times)
    assert min(abs(t - 0.5 * flight.burnout_time) for t in times) <= 0.01
    assert min(abs(t - (flight.apogee_time - 0.5)) for t in times) <= 0.01
    assert min(abs(t - flight.burnout_time) for t in times) <= 0.06   # synthetic max Mach is at burnout


def test_auto_times_fill_up_to_three_inside_a_short_window(synthetic_analysis):
    short = dataclasses.replace(synthetic_analysis, ascent_window=(1.0, 1.2))
    times = export.auto_times(short)
    assert len(times) == 3 and all(1.0 <= t <= 1.2 for t in times)


def test_auto_times_empty_in_steady_mode(steady_analysis):
    assert export.auto_times(steady_analysis) == []
    assert export.select_times(steady_analysis, (1.0, 2.0, 3.0)) == []


def test_explicit_times_are_rounded_and_deduplicated(synthetic_analysis):
    assert export.select_times(synthetic_analysis, (3.0, 1.0, 1.001, 6.0)) == [1.0, 3.0, 6.0]


# ----------------------------------------------------------------------------------------------- summary

def test_keyframe_summary_reports_cd_difference(synthetic_analysis):
    rows = export.keyframe_summary(synthetic_analysis)
    assert len(rows) == len(synthetic_analysis.keyframes)
    for row, result in zip(rows, synthetic_analysis.keyframes):
        expected_or = np.interp(result.condition.time, synthetic_analysis.cd.time, synthetic_analysis.cd.cd_openrocket)
        assert row["cd_cfd"] == pytest.approx(result.drag.cd_total)
        assert row["cd_openrocket"] == pytest.approx(expected_or)
        assert row["cd_difference"] == pytest.approx(result.drag.cd_total - expected_or)
    json.dumps(rows, allow_nan=False)


def test_steady_summary_has_no_openrocket_cd(steady_analysis):
    summary = export.mode_summary(steady_analysis, [], [])
    assert summary["steady"] is True and summary["keyframes"][0]["cd_openrocket"] is None
    json.dumps(summary, allow_nan=False)


# ----------------------------------------------------------------------------------------------- export loop

@pytest.mark.gui
def test_export_writes_every_time_quantity_and_mode(tmp_path, flight_analyses):
    window = FakeWindow(flight_analyses)
    options = _options(tmp_path)
    report = export.export_screenshots(window, options)
    assert report.complete
    names = sorted(p.name for p in tmp_path.glob("*.png"))
    found = {}
    for name in names:
        match = NAME_RE.match(name)
        assert match and match["stem"] == "whitetail_openrocket", name
        found.setdefault((match["mode"], match["quantity"]), set()).add(float(match["time"]))
    assert set(found) == {(m, q) for m in ("2d", "3d") for q in ("speed", "pressure")}
    for mode in ("2d", "3d"):
        assert found[(mode, "speed")] == found[(mode, "pressure")] and len(found[(mode, "speed")]) >= 3
    assert ("run", "2d", True) in window.calls and ("run", "3d", True) in window.calls
    from PySide6.QtGui import QImage
    assert all(QImage(str(p)).size().toTuple() == (320, 200) for p in tmp_path.glob("*.png"))

    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert summary["complete"] is True and set(summary["modes"]) == {"2d", "3d"}
    block = summary["modes"]["3d"]
    assert block["flight_source"] == "file data" and block["findings"][0]["code"] == "STABILITY_MARGINAL"
    assert len(block["exported_times"]) == len(found[("3d", "speed")])
    assert all(point["mach"] is not None for point in block["exported_points"])


@pytest.mark.gui
def test_steady_export_is_incomplete_but_renders_one_image_per_quantity(tmp_path, make_analysis):
    window = FakeWindow({"2d": make_analysis(steady=True)})
    report = export.export_screenshots(window, _options(tmp_path, ork=Path("nosims.ork"), modes=("2d",)))
    assert not report.complete
    assert sorted(p.name for p in tmp_path.glob("*.png")) == ["nosims_2d_pressure_steady.png",
                                                               "nosims_2d_speed_steady.png"]
    assert json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))["complete"] is False


def test_failed_analysis_is_reported_not_raised(tmp_path):
    report = export.export_screenshots(FakeWindow({}), _options(tmp_path, modes=("2d",)))
    assert not report.complete and report.modes[0].images == []
    assert "error" in json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))["modes"]["2d"]


def test_prepare_window_reports_load_and_simulation_errors(tmp_path, flight_analyses):
    assert export.prepare_window(FakeWindow(flight_analyses), _options(tmp_path)) is None
    assert "not an .ork file" in export.prepare_window(FakeWindow({}, loads=False), _options(tmp_path))
    assert "simulation index 3" in export.prepare_window(FakeWindow(flight_analyses), _options(tmp_path, sim_index=3))


def test_main_rejects_missing_file(tmp_path):
    assert export.main([str(tmp_path / "missing.ork"), "--out", str(tmp_path)]) == 2
