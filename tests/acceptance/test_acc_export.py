"""Acceptance: airflow visualization evidence via the headless exporter (ORIGINAL_REQUEST "Airflow visualization";
SPEC §10 row 6, §5.5d). Drives `python -m orkcfd.export` as a subprocess and inspects the PNGs + summary.json on disk.

File-name contract (SPEC §5.5d): `{stem}_{mode}_{quantity}_t{t:06.2f}s.png`.
"""
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

import pytest

from acc_helpers import (
    WHITETAIL, WHITETAIL_APOGEE_S, WHITETAIL_OR, make_no_simulation_ork, png_pixels, png_size, requires_openrocket, run_cli,
)

NAME_RE = re.compile(r"^(?P<stem>.+)_(?P<mode>2d|3d)_(?P<quantity>[a-z]+)_t(?P<time>\d{3}\.\d{2})s\.png$")
SIZE = (1600, 1000)


def _export(ork: Path, out: Path, *extra: str, timeout: float = 2400):
    return run_cli(["-m", "orkcfd.export", ork, "--out", out, *extra], timeout=timeout)


def _index(out: Path, stem: str):
    """{(mode, quantity): {time: path}} for every PNG matching the naming contract."""
    found = defaultdict(dict)
    for png in out.rglob("*.png"):
        match = NAME_RE.match(png.name)
        if match and match["stem"] == stem:
            found[(match["mode"], match["quantity"])][float(match["time"])] = png
    return found


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _keys(obj):
    if isinstance(obj, dict):
        for key, value in obj.items():
            yield str(key).lower()
            yield from _keys(value)
    elif isinstance(obj, list):
        for value in obj:
            yield from _keys(value)


# ---------------------------------------------------------------- main evidence run (whitetail + OR data, both modes)

@pytest.fixture(scope="module")
def evidence(tmp_path_factory):
    out = tmp_path_factory.mktemp("screenshots")
    result = _export(WHITETAIL_OR, out, "--modes", "2d,3d", "--times", "auto", "--size", f"{SIZE[0]}x{SIZE[1]}")
    return result, out, _index(out, WHITETAIL_OR.stem)


@pytest.mark.slow
@pytest.mark.gui
def test_export_exits_zero(evidence):
    result, _, _ = evidence
    assert result.returncode == 0, result.describe()


@pytest.mark.slow
@pytest.mark.gui
def test_export_three_or_more_times_per_mode_and_quantity(evidence):
    result, out, index = evidence
    for mode in ("2d", "3d"):
        for quantity in ("speed", "pressure"):
            times = index.get((mode, quantity), {})
            assert len(times) >= 3, f"{mode}/{quantity}: {sorted(times)} in {sorted(p.name for p in out.rglob('*.png'))}\n" + result.describe()


@pytest.mark.slow
@pytest.mark.gui
def test_export_same_times_for_both_quantities(evidence):
    _, _, index = evidence
    for mode in ("2d", "3d"):
        assert set(index[(mode, "speed")]) == set(index[(mode, "pressure")]), "every time must be exported for every quantity"


@pytest.mark.slow
@pytest.mark.gui
def test_export_times_inside_ascent_window(evidence):
    _, _, index = evidence
    for (mode, quantity), times in index.items():
        for t in times:
            assert 0.0 < t <= WHITETAIL_APOGEE_S + 0.01, f"{mode}/{quantity} time {t} outside launch..apogee"


@pytest.mark.slow
@pytest.mark.gui
def test_export_pngs_are_valid_full_window_and_not_blank(evidence):
    _, _, index = evidence
    for times in index.values():
        for png in times.values():
            assert png_size(png) == SIZE, f"{png.name}: {png_size(png)} != requested {SIZE}"
            pixels = png_pixels(png)[..., :3]
            assert float(pixels.std()) > 0.03, f"{png.name} looks blank"
            assert len({tuple(p) for p in pixels[::20, ::20].reshape(-1, 3).round(2).tolist()}) > 50, f"{png.name} has too few colours for a flow field"


@pytest.mark.slow
@pytest.mark.gui
def test_export_images_change_with_time_quantity_and_mode(evidence):
    _, _, index = evidence
    for key, times in index.items():
        digests = {_digest(p) for p in times.values()}
        assert len(digests) == len(times), f"{key}: identical images at different flight times"
    for mode in ("2d", "3d"):
        common = set(index[(mode, "speed")]) & set(index[(mode, "pressure")])
        for t in common:
            assert _digest(index[(mode, "speed")][t]) != _digest(index[(mode, "pressure")][t]), f"{mode} t={t}: speed == pressure image"
    all_2d = {_digest(p) for q in ("speed", "pressure") for p in index[("2d", q)].values()}
    all_3d = {_digest(p) for q in ("speed", "pressure") for p in index[("3d", q)].values()}
    assert not all_2d & all_3d, "2D and 3D images must differ"


@pytest.mark.slow
@pytest.mark.gui
def test_export_summary_json(evidence):
    _, out, index = evidence
    summaries = list(out.rglob("summary.json"))
    assert summaries, "summary.json not written"
    data = json.loads(summaries[0].read_text(encoding="utf-8"))
    keys = " ".join(_keys(data))
    for needle in ("time", "mach", "cd", "finding", "source"):
        assert needle in keys, f"summary.json lacks a '{needle}' field; keys: {keys[:500]}"
    text = json.dumps(data)
    for mode in ("2d", "3d"):
        assert mode in text.lower(), f"summary.json does not mention mode {mode}"


# ---------------------------------------------------------------- explicit times / quantity selection

@pytest.mark.slow
@pytest.mark.gui
def test_export_explicit_times_and_single_quantity(tmp_path):
    result = _export(WHITETAIL_OR, tmp_path, "--modes", "2d", "--times", "1.0,3.0,6.0", "--quantities", "speed", "--size", "800x500")
    assert result.returncode == 0, result.describe()
    index = _index(tmp_path, WHITETAIL_OR.stem)
    assert set(index) == {("2d", "speed")}, f"unexpected outputs {sorted(index)}"
    assert sorted(index[("2d", "speed")]) == [1.0, 3.0, 6.0]
    for png in index[("2d", "speed")].values():
        assert png_size(png) == (800, 500)


# ---------------------------------------------------------------- steady mode (no simulations) must exit 1 but still render

@pytest.mark.gui
def test_export_steady_mode_exits_one_with_one_image_per_quantity(tmp_path):
    ork = make_no_simulation_ork(tmp_path)
    out = tmp_path / "out"
    result = _export(ork, out, "--modes", "2d", "--times", "auto", timeout=900)
    assert result.returncode == 1, "steady mode yields < 3 times => exit 1\n" + result.describe()
    pngs = [p.name for p in out.rglob("*.png")]
    for quantity in ("speed", "pressure"):
        assert any(quantity in name for name in pngs), f"no steady {quantity} image in {pngs}\n" + result.describe()


# ---------------------------------------------------------------- original user file (needs OpenRocket re-simulation)

@pytest.mark.slow
@pytest.mark.gui
@pytest.mark.openrocket
@requires_openrocket
def test_export_original_whitetail_via_openrocket(tmp_path):
    result = _export(WHITETAIL, tmp_path, "--modes", "2d,3d", "--times", "auto")
    assert result.returncode == 0, result.describe()
    index = _index(tmp_path, WHITETAIL.stem)
    for mode in ("2d", "3d"):
        for quantity in ("speed", "pressure"):
            assert len(index.get((mode, quantity), {})) >= 3, f"{mode}/{quantity}: {sorted(index.get((mode, quantity), {}))}"
