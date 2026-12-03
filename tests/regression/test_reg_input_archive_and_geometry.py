"""Regression (Gate 2, shard C-INPUT): malformed .ork input must be reported clearly, never crash (SPEC 5.1a / 6.13).

Reproduced failures this file pins down:
1. A zip whose rocket.ork entry is flagged encrypted (RuntimeError) or uses an unsupported compression method such as
   deflate64 (NotImplementedError) escaped `load_ork` instead of raising OrkFormatError, so the GUI's
   `load_file` (which catches ValueError/OSError) showed no error box and the exception propagated.
2. Non-finite geometry (body length NaN / Infinity) loaded silently and then crashed the analysis with
   "cannot convert float NaN to integer" / "Number of samples, -9223372036854775804, must be non-negative".
3. A rocket whose radii are all "auto" with nothing to resolve them loaded with radius 0 and the analysis died with
   ZeroDivisionError in the Barrowman fin term.
4. A flight-data branch missing a required column (no "Time", or only "Time") made the analysis raise
   KeyError("flight data has no column ...") instead of falling back (steady mode / re-simulation).

The contract checked: either `load_ork` rejects the file with OrkFormatError (a ValueError with a readable message),
or the 2D analysis completes without raising.
"""

from __future__ import annotations

import gzip
import io
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from orkcfd.io import OrkFormatError, load_ork

_STAGE = "rocket/subcomponents/stage/subcomponents"


def _base_xml(path: Path) -> bytes:
    raw = path.read_bytes()
    if raw[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            name = next(n for n in archive.namelist() if n.lower().endswith(".ork"))
            return archive.read(name)
    if raw[:2] == b"\x1f\x8b":
        return gzip.decompress(raw)
    return raw


def _zipped(xml: bytes) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("rocket.ork", xml)
    return buf.getvalue()


def _write(tmp_path: Path, name: str, data: bytes) -> Path:
    target = tmp_path / f"{name}.ork"
    target.write_bytes(data)
    return target


def _mutated(base: bytes, mutate) -> bytes:
    root = ET.fromstring(base)
    mutate(root)
    return _zipped(ET.tostring(root, encoding="utf-8", xml_declaration=True))


def _set(element, tag: str, text: str) -> None:
    child = element.find(tag)
    if child is None:
        child = ET.SubElement(element, tag)
    child.text = text


def _encrypted_flag(xml: bytes) -> bytes:
    data = bytearray(_zipped(xml))
    data[6] |= 1  # local header general-purpose flag: encrypted
    cd = data.find(b"PK\x01\x02")
    data[cd + 8] |= 1  # central directory flag
    return bytes(data)


def _deflate64(xml: bytes) -> bytes:
    data = bytearray(_zipped(xml))
    data[8] = 9  # local header compression method 9 (deflate64, unsupported by zipfile)
    cd = data.find(b"PK\x01\x02")
    data[cd + 10] = 9
    return bytes(data)


@pytest.fixture(scope="module")
def base_xml(whitetail_openrocket_path) -> bytes:
    return _base_xml(whitetail_openrocket_path)


# ---------------------------------------------------------------- 1. archive variants


@pytest.mark.parametrize("variant", ["encrypted_flag", "deflate64"])
def test_unreadable_zip_entry_is_an_ork_format_error(tmp_path, base_xml, variant):
    data = {"encrypted_flag": _encrypted_flag, "deflate64": _deflate64}[variant](base_xml)
    path = _write(tmp_path, variant, data)
    with pytest.raises(OrkFormatError) as excinfo:
        load_ork(path)
    assert str(excinfo.value).strip()


def test_corrupt_lzma_zip_entry_is_an_ork_format_error(tmp_path, base_xml):
    """Round 2: a stored entry relabelled as LZMA (method 14) raised lzma.LZMAError out of load_ork."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as archive:
        archive.writestr("rocket.ork", base_xml)
    data = bytearray(buf.getvalue())
    data[8] = 14
    cd = data.find(b"PK\x01\x02")
    data[cd + 10] = 14
    path = _write(tmp_path, "lzma_garbage", bytes(data))
    with pytest.raises(OrkFormatError):
        load_ork(path)


@pytest.mark.gui
def test_gui_reports_encrypted_zip_instead_of_raising(tmp_path, base_xml):
    QtWidgets = pytest.importorskip("PySide6.QtWidgets")
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from orkcfd.gui.main_window import MainWindow

    path = _write(tmp_path, "encrypted_flag", _encrypted_flag(base_xml))
    window = MainWindow()
    try:
        assert window.load_file(path) is False
        assert window.last_error()
    finally:
        window.close()
        window.deleteLater()


# ---------------------------------------------------------------- 2-4. load or analyze, never crash


def _no_time(branch) -> None:
    types = branch.get("types").split(",")
    idx = types.index("Time")
    branch.set("types", ",".join(t for i, t in enumerate(types) if i != idx))
    for point in branch.findall("datapoint"):
        fields = point.text.split(",")
        del fields[idx]
        point.text = ",".join(fields)


def _time_only(branch) -> None:
    idx = branch.get("types").split(",").index("Time")
    branch.set("types", "Time")
    for point in branch.findall("datapoint"):
        point.text = point.text.split(",")[idx]


def _each_branch(fn):
    def mutate(root):
        for branch in root.findall("simulations/simulation/flightdata/databranch"):
            fn(branch)
    return mutate


def _all_auto_radius(root) -> None:
    _set(root.find(f"{_STAGE}/bodytube"), "radius", "auto")
    _set(root.find(f"{_STAGE}/nosecone"), "aftradius", "auto")


_VARIANTS = {
    "body_length_nan": lambda r: _set(r.find(f"{_STAGE}/bodytube"), "length", "NaN"),
    "body_length_inf": lambda r: _set(r.find(f"{_STAGE}/bodytube"), "length", "Infinity"),
    "all_radii_auto": _all_auto_radius,
    "flight_data_no_time_column": _each_branch(_no_time),
    "flight_data_time_only": _each_branch(_time_only),
}


@pytest.mark.slow
@pytest.mark.parametrize("variant", sorted(_VARIANTS))
def test_malformed_values_are_rejected_or_analysed(tmp_path, base_xml, variant):
    from orkcfd.model.analysis import AnalysisSettings
    from orkcfd.pipeline.analysis import analyze

    path = _write(tmp_path, variant, _mutated(base_xml, _VARIANTS[variant]))
    try:
        document = load_ork(path)
    except OrkFormatError as error:
        assert str(error).strip()
        return
    settings = AnalysisSettings(mode="2d", keyframes_2d=3, cd_points=20, flight_source="file")
    result = analyze(document, 0 if document.simulations else None, settings)
    assert result is not None
