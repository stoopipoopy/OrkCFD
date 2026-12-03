"""Shared helpers for the black-box acceptance tests (SPEC §10): subprocess runner, paths, PNG/CSV readers.

These tests deliberately know nothing about OrkCFD internals: they drive the documented command-line entrypoints
and inspect exit codes, stdout and files written to disk. Only the public seams frozen in SPEC §4.6/§5.5b are
used where a CLI does not exist (GUI smoke).
"""
from __future__ import annotations

import csv
import glob
import importlib.util
import os
import re
import struct
import subprocess
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "tests" / "data"
WHITETAIL = DATA_DIR / "whitetail.ork"
WHITETAIL_OR = DATA_DIR / "whitetail_openrocket.ork"
SOUND = DATA_DIR / "sound_rocket.ork"
FLAWED = DATA_DIR / "flawed_rocket.ork"
USER_SAMPLE = Path(
    r"C:\Users\anoth\.t3\userdata\attachments"
    r"\8c6e0f2d-a8ae-4713-9e82-db20c388ee5c-39e49e05-5323-4b44-9019-de79057b934b-ork.ork"
)

# Reference numbers from SPEC §1.3 (OpenRocket 24.12 re-simulation of whitetail Sim 1).
WHITETAIL_APOGEE_S = 11.967
WHITETAIL_BURNOUT_S = 2.072
HOERNER_CD = 0.0617

FLOAT_RE = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?")


def openrocket_available() -> bool:
    """Black-box mirror of SPEC §5.1b discovery: env override or default install path, plus jpype importable."""
    if importlib.util.find_spec("jpype") is None:
        return False
    jar = os.environ.get("ORKCFD_OPENROCKET_JAR")
    if jar:
        return Path(jar).is_file()
    return bool(glob.glob(r"C:\Program Files\OpenRocket\jar\OpenRocket-*.jar"))


requires_openrocket = pytest.mark.skipif(not openrocket_available(), reason="OpenRocket 24.12+ / JPype not available")


@dataclass
class CliResult:
    returncode: int
    stdout: str
    stderr: str

    @property
    def output(self) -> str:
        return self.stdout + "\n" + self.stderr

    def describe(self) -> str:
        return f"exit={self.returncode}\n--- stdout (tail) ---\n{self.stdout[-4000:]}\n--- stderr (tail) ---\n{self.stderr[-4000:]}"


def run_cli(args: list[str], timeout: float = 600.0, env_extra: dict | None = None) -> CliResult:
    """Run `python <args>` from the repo root with the interpreter running pytest (the project venv)."""
    env = dict(os.environ)
    env.setdefault("QT_QPA_PLATFORM", "offscreen")
    env.setdefault("MPLBACKEND", "Agg")
    env["PYTHONIOENCODING"] = "utf-8"
    if env_extra:
        env.update(env_extra)
    proc = subprocess.run(
        [sys.executable, *[str(a) for a in args]],
        cwd=REPO_ROOT, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=timeout,
    )
    return CliResult(proc.returncode, proc.stdout, proc.stderr)


def numeric_rows(text: str, min_numbers: int) -> list[list[float]]:
    """Lines of `text` containing at least `min_numbers` numbers (table rows), as float lists."""
    rows = []
    for line in text.splitlines():
        numbers = FLOAT_RE.findall(line)
        if len(numbers) >= min_numbers:
            rows.append([float(n) for n in numbers])
    return rows


def png_size(path: Path) -> tuple[int, int]:
    """(width, height) from the PNG IHDR chunk; asserts the PNG signature."""
    head = path.read_bytes()[:24]
    assert head[:8] == b"\x89PNG\r\n\x1a\n", f"{path.name} is not a PNG"
    return struct.unpack(">II", head[16:24])


def png_pixels(path: Path):
    """Decoded RGB(A) pixel array (uses matplotlib, a declared runtime dependency)."""
    import matplotlib.image as mpimg
    return mpimg.imread(str(path))


def read_csv_rows(path: Path) -> tuple[list[str], list[list[str]]]:
    with open(path, newline="", encoding="utf-8") as handle:
        rows = [r for r in csv.reader(handle) if r]
    return rows[0], rows[1:]


def ork_xml(path: Path) -> str:
    """Raw XML of a zipped .ork (used to derive independent reference values, not to test the parser)."""
    with zipfile.ZipFile(path) as archive:
        name = "rocket.ork" if "rocket.ork" in archive.namelist() else archive.namelist()[0]
        return archive.read(name).decode("utf-8")


def write_ork(path: Path, xml: str) -> Path:
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("rocket.ork", xml)
    return path


def make_no_simulation_ork(directory: Path) -> Path:
    """whitetail geometry with the <simulations> block removed (forces steady mode regardless of OpenRocket)."""
    xml = re.sub(r"<simulations>.*?</simulations>", "", ork_xml(WHITETAIL), flags=re.S)
    return write_ork(directory / "nosims.ork", xml)


def make_corrupt_ork(directory: Path) -> Path:
    path = directory / "corrupt.ork"
    path.write_bytes(b"PK\x03\x04 this is not really a zip archive" + bytes(range(64)))
    return path


def databranch_column(xml: str, column: str, branch_index: int = 0) -> tuple[list[float], list[float]]:
    """(time, values) of one column of the n-th <databranch> in raw OR XML (independent reference reader)."""
    branches = re.findall(r"<databranch\b([^>]*)>(.*?)</databranch>", xml, flags=re.S)
    attrs, body = branches[branch_index]
    types = re.search(r'types="([^"]*)"', attrs).group(1).split(",")
    t_idx, c_idx = types.index("Time"), types.index(column)
    times, values = [], []
    for point in re.findall(r"<datapoint>(.*?)</datapoint>", body):
        fields = point.split(",")
        times.append(float(fields[t_idx]))
        values.append(float(fields[c_idx]))
    return times, values
