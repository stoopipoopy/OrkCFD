"""Analyze the team-made sound and flawed rockets (2D) and show that diagnostics tell them apart.

Usage: python scripts/check_diagnostics.py [--sound PATH] [--flawed PATH] [--mode 2d|3d]
Exit 0 iff the flawed rocket has STABILITY_LOW and at least one WARNING/ERROR code the sound rocket does not have.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from orkcfd.io import load_ork
from orkcfd.model import AnalysisSettings, Finding, Severity
from orkcfd.pipeline.analysis import analyze

DATA_DIR = Path(__file__).resolve().parents[1] / "tests" / "data"
SEVERITY_ORDER = {Severity.ERROR: 0, Severity.WARNING: 1, Severity.INFO: 2}
REQUIRED_FLAWED_CODE = "STABILITY_LOW"


def analyze_findings(label: str, path: Path, mode: str) -> list[Finding]:
    """Load and analyze the first simulation of a file, printing its findings sorted by severity."""
    document = load_ork(path)
    analysis = analyze(document, 0 if document.simulations else None, AnalysisSettings(mode=mode))
    findings = sorted(analysis.findings, key=lambda finding: SEVERITY_ORDER[finding.severity])
    print(f"\n=== {label} rocket: {document.rocket.name} ({path.name}) — {analysis.flight_source_note} ===")
    for finding in findings:
        when = f" t={finding.time:.2f}s" if finding.time is not None else ""
        print(f"  [{finding.severity.value.upper():7}] {finding.code}{when}: {finding.title} — {finding.detail}")
    if not findings:
        print("  (no findings)")
    return findings


def serious_codes(findings: list[Finding]) -> set[str]:
    return {finding.code for finding in findings if finding.severity in (Severity.ERROR, Severity.WARNING)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sound", type=Path, default=DATA_DIR / "sound_rocket.ork")
    parser.add_argument("--flawed", type=Path, default=DATA_DIR / "flawed_rocket.ork")
    parser.add_argument("--mode", choices=("2d", "3d"), default="2d")
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(errors="replace")   # finding texts contain non-ASCII (°, —) on legacy consoles
    sound = analyze_findings("Sound", args.sound, args.mode)
    flawed = analyze_findings("Flawed", args.flawed, args.mode)
    flawed_codes = {finding.code for finding in flawed}
    only_flawed = sorted(serious_codes(flawed) - serious_codes(sound))
    print(f"\nWARNING/ERROR codes reported for the flawed rocket but not the sound rocket: {only_flawed or 'none'}")
    passed = REQUIRED_FLAWED_CODE in flawed_codes and bool(only_flawed)
    print(f"{REQUIRED_FLAWED_CODE} in flawed: {REQUIRED_FLAWED_CODE in flawed_codes} -> {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
