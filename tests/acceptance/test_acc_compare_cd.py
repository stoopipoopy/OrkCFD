"""Acceptance: CFD Cd vs OpenRocket Cd with difference (ORIGINAL_REQUEST "Solver sanity" #2; SPEC §10 row 4, §5.4b,
§6 determinism). Drives `scripts/compare_cd.py` as a subprocess; marked slow (each run is a full flight analysis).
"""
import re

import pytest

from acc_helpers import WHITETAIL_APOGEE_S, WHITETAIL_OR, numeric_rows, read_csv_rows, run_cli

pytestmark = pytest.mark.slow


def _run(tmp_path, mode, name="cd.csv"):
    csv_path = tmp_path / f"{mode}_{name}"
    result = run_cli(["scripts/compare_cd.py", WHITETAIL_OR, "--mode", mode, "--csv", csv_path], timeout=1200)
    return result, csv_path


COMPONENT_TOKENS = {"friction", "fric", "pressure", "press", "base", "fins", "fin", "force", "pct", "percent", "delta", "diff"}


def _tokens(name):
    return set(re.split(r"[^a-z0-9%]+", name.lower())) - {""}


def _find_column(header, wanted):
    """First column whose name tokens include one of `wanted` and no component/difference token."""
    for index, name in enumerate(header):
        tokens = _tokens(name)
        if tokens & set(wanted) and not tokens & COMPONENT_TOKENS and "%" not in name:
            return index
    return None


def _assert_table_and_disclosure(result):
    assert result.returncode == 0, result.describe()
    assert re.search(r"reduced[- ]order", result.stdout, re.I), "reduced-order disclosure header missing\n" + result.describe()
    assert re.search(r"OpenRocket|\bOR\b", result.stdout), result.describe()
    assert re.search(r"Δ|delta|diff", result.stdout, re.I), "difference column missing\n" + result.describe()
    assert "%" in result.stdout, "difference in percent missing\n" + result.describe()
    assert len(numeric_rows(result.stdout, min_numbers=5)) >= 15, "expected ~20 table rows\n" + result.describe()


def _assert_csv(csv_path):
    assert csv_path.is_file(), "--csv output not written"
    header, rows = read_csv_rows(csv_path)
    assert len(rows) >= 15, f"CSV has only {len(rows)} rows"
    t_col = _find_column(header, {"t", "time"})
    times = [float(r[t_col if t_col is not None else 0]) for r in rows]
    assert all(0.0 <= t <= WHITETAIL_APOGEE_S + 0.05 for t in times), "Cd samples must lie in the ascent window"
    cfd = _find_column(header, {"cfd", "orkcfd"})
    ork = _find_column(header, {"or", "openrocket"})
    if cfd is not None and ork is not None and cfd != ork:
        for row in rows:
            cd_cfd, cd_or = float(row[cfd]), float(row[ork])
            assert 0.1 < cd_cfd < 2.0, f"implausible CFD Cd {cd_cfd}"
            assert 0.1 < cd_or < 2.0, f"implausible OpenRocket Cd {cd_or}"
    return header, rows


def test_compare_cd_2d(tmp_path):
    result, csv_path = _run(tmp_path, "2d")
    _assert_table_and_disclosure(result)
    _assert_csv(csv_path)


def test_compare_cd_3d(tmp_path):
    result, csv_path = _run(tmp_path, "3d")
    _assert_table_and_disclosure(result)
    _assert_csv(csv_path)


def test_compare_cd_2d_is_deterministic(tmp_path):
    """SPEC §6: CFD has no randomness — two fresh runs give identical CFD numbers."""
    first, csv_a = _run(tmp_path, "2d", "a.csv")
    second, csv_b = _run(tmp_path, "2d", "b.csv")
    assert first.returncode == 0 and second.returncode == 0, first.describe() + second.describe()
    assert read_csv_rows(csv_a) == read_csv_rows(csv_b)
