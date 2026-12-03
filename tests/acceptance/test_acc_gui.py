"""Acceptance: desktop GUI smoke, offscreen (ORIGINAL_REQUEST R2/R3, "Airflow visualization", "Rocket information";
SPEC §10 row 7, §5.5b public test seams). Each scenario runs in its own Python subprocess so a Qt crash cannot take
down pytest; scenarios use only the public MainWindow seams frozen in SPEC §5.5b and the FlowResult contract (§4.3).
"""
import json
import os
import subprocess
import sys
import textwrap
import time

import pytest

from acc_helpers import REPO_ROOT, WHITETAIL, WHITETAIL_OR, make_no_simulation_ork, run_cli

pytestmark = pytest.mark.gui

PRELUDE = textwrap.dedent("""
    import json, os, sys
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication(sys.argv)
    from orkcfd.gui.main_window import MainWindow
    window = MainWindow()
    window.resize(1400, 900)
    window.show()
    app.processEvents()
    def emit(payload):
        print("RESULT:" + json.dumps(payload), flush=True)
""")


def _scenario(tmp_path, body: str, timeout: float):
    script = tmp_path / "scenario.py"
    script.write_text(PRELUDE + textwrap.dedent(body), encoding="utf-8")
    result = run_cli([script], timeout=timeout)
    lines = [l for l in result.stdout.splitlines() if l.startswith("RESULT:")]
    assert result.returncode == 0 and lines, result.describe()
    return json.loads(lines[-1][len("RESULT:"):])


def test_app_launches_with_whitetail_and_stays_open():
    """`python -m orkcfd tests/data/whitetail.ork` must open a window and keep running (no crash in the first 20 s)."""
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen", PYTHONIOENCODING="utf-8")
    proc = subprocess.Popen([sys.executable, "-m", "orkcfd", str(WHITETAIL)], cwd=REPO_ROOT, env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
    try:
        time.sleep(20)
        alive = proc.poll() is None
    finally:
        proc.kill()
        out, err = proc.communicate(timeout=30)
    assert alive, f"GUI exited early with code {proc.returncode}\n{out[-3000:]}\n{err[-3000:]}"


def test_steady_mode_for_file_without_simulations(tmp_path):
    ork = make_no_simulation_ork(tmp_path)
    shot = tmp_path / "steady.png"
    payload = _scenario(tmp_path, f"""
        window.load_file(r"{ork}")
        window.set_mode("2d")
        window.set_steady_condition(100.0, 0.0)
        window.run_analysis(blocking=True)
        analysis = window.current_analysis()
        window.save_screenshot(r"{shot}")
        emit({{"steady": analysis.steady, "keyframes": len(analysis.keyframes),
               "codes": [f.code for f in analysis.findings], "running": window.is_running()}})
    """, timeout=600)
    assert payload["steady"] is True
    assert payload["keyframes"] == 1
    assert "NO_SIMULATIONS" in payload["codes"], "steady mode must explain itself with a finding"
    assert payload["running"] is False
    assert shot.is_file() and shot.stat().st_size > 10_000


@pytest.mark.slow
def test_timeline_2d_flow_field_on_reference_file(tmp_path):
    shots = [tmp_path / f"t{i}.png" for i in range(3)]
    payload = _scenario(tmp_path, f"""
        window.load_file(r"{WHITETAIL_OR}")
        window.select_simulation(0)
        window.set_mode("2d")
        window.run_analysis(blocking=True)
        a = window.current_analysis()
        lo, hi = a.ascent_window
        times = [lo + (hi - lo) * f for f in (0.15, 0.5, 0.9)]
        window.set_field_quantity("pressure")
        for t, path in zip(times, {[str(s) for s in shots]!r}):
            window.set_time(t)
            app.processEvents()
            window.save_screenshot(path)
        kf = a.keyframes[0]
        emit({{"steady": a.steady, "mode": a.mode, "n_keyframes": len(a.keyframes),
               "window": [lo, hi], "has_or_cd": a.cd.cd_openrocket is not None, "n_cd": len(a.cd.time),
               "fields": [f.plane for f in kf.fields], "n_surfaces": len(kf.surfaces),
               "mass_first": float(a.mass.mass[0]), "mass_min": float(min(a.mass.mass)),
               "errors": [f.code for f in a.findings if str(getattr(f.severity, "value", f.severity)) == "error"],
               "running": window.is_running()}})
    """, timeout=900)
    assert payload["steady"] is False and payload["mode"] == "2d"
    assert payload["n_keyframes"] >= 3
    assert 0.0 <= payload["window"][0] < payload["window"][1] <= 11.967 + 0.01
    assert payload["has_or_cd"] and payload["n_cd"] >= 20, "Cd over the flight next to OpenRocket's"
    assert "meridional" in payload["fields"] and payload["n_surfaces"] >= 1
    assert payload["mass_min"] < payload["mass_first"], "motor mass loss must show in the mass series"
    assert payload["errors"] == [], f"whitetail must have no ERROR findings (SPEC §5.4c): {payload['errors']}"
    assert payload["running"] is False
    digests = {s.read_bytes() for s in shots}
    assert len(digests) == 3, "screenshots at different flight times must differ"


@pytest.mark.slow
def test_3d_mode_shows_fins_in_flow_field(tmp_path):
    """ORIGINAL_REQUEST: 'in 3D mode the fins appear in the flow field' — checked on the field data the GUI renders:
    the cross-flow slice and the meridional slice must contain solid cells outside the body tube radius (fins)."""
    payload = _scenario(tmp_path, f"""
        import numpy as np
        window.load_file(r"{WHITETAIL_OR}")
        window.select_simulation(0)
        window.set_mode("3d")
        window.run_analysis(blocking=True)
        a = window.current_analysis()
        kf = a.keyframes[len(a.keyframes) // 2]
        body_r = 0.028702
        report = {{}}
        for f in kf.fields:
            c1, c2 = np.meshgrid(f.coord1, f.coord2)
            radial = np.hypot(c1, c2) if f.plane == "cross" else np.abs(c2)
            report[f.plane] = int(np.count_nonzero(f.solid & (radial > body_r * 1.1)))
        window.set_time(kf.condition.time)
        app.processEvents()
        window.save_screenshot(r"{tmp_path / 'shot3d.png'}")
        emit({{"mode": a.mode, "n_keyframes": len(a.keyframes), "fin_cells": report,
               "has_mesh": kf.surface_mesh is not None and bool(np.any(kf.surface_mesh.is_fin)),
               "n_surfaces": len(kf.surfaces)}})
    """, timeout=1800)
    assert payload["mode"] == "3d" and payload["n_keyframes"] >= 3
    assert payload["fin_cells"].get("cross", 0) > 0, f"no fin cells in cross-flow slice: {payload}"
    assert payload["fin_cells"].get("meridional", 0) > 0, f"no fin cells in meridional slice: {payload}"
    assert payload["has_mesh"], "3D surface mesh must include fin panels"
    assert payload["n_surfaces"] >= 2, "3D reports through-fin and between-fin surface distributions"
    assert (tmp_path / "shot3d.png").is_file()
