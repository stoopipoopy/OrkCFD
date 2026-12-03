"""Acceptance: honesty/disclosure and protected files (SPEC §0 method naming, §6 validity disclosure, §3 never-modified files)."""
import re

from acc_helpers import REPO_ROOT


def _readme() -> str:
    return (REPO_ROOT / "README.md").read_text(encoding="utf-8")


def test_readme_uses_exact_method_wording():
    text = _readme().lower()
    assert "panel-method cfd with boundary-layer coupling" in text
    assert "base wake modelled, not resolved" in text


def test_readme_does_not_claim_rans_or_euler_solver():
    text = _readme()
    for claim in re.findall(r"[^.\n]*\b(?:RANS|Euler solver|Navier[- ]Stokes solver)\b[^.\n]*", text):
        assert re.search(r"\bnot\b|\bno\b|isn't|instead", claim, re.I), f"README appears to claim a RANS/Euler solver: {claim!r}"


def test_readme_discloses_limitations_and_extension_points():
    text = _readme().lower()
    assert "apogee" in text, "flow simulated from launch to apogee only must be stated"
    assert "reduced-order" in text, "CFD-vs-OpenRocket Cd comparison must be disclosed as two reduced-order models"
    assert "how to add a feature" in text


def test_protected_files_present():
    assert (REPO_ROOT / "LICENSE").is_file()
    assert (REPO_ROOT / "assets" / "icon.svg").is_file()
