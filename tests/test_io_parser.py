"""Tests for the .ork parser (orkcfd.io): whitetail geometry/simulations, archive variants and robustness."""

from __future__ import annotations

import gzip
import math
import re
import subprocess
import sys
import zipfile

import numpy as np
import pytest

from orkcfd.io import OrkFormatError, load_ork
from orkcfd.io import ork_archive
from orkcfd.model.geometry import NoseShape

from conftest import REPO_ROOT, WHITETAIL_ORK

HP_CONFIG = "ea5074d9-b588-4470-a581-23d5855f3314"
DMS_CONFIG = "6e155c4d-053f-4fcc-a642-e3c45abc1ee7"


def whitetail_xml() -> str:
    with zipfile.ZipFile(WHITETAIL_ORK) as archive:
        return archive.read("rocket.ork").decode("utf-8")


def write_zip(path, xml: str):
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("rocket.ork", xml)
    return path


def edited_whitetail(tmp_path, pattern: str, replacement: str, name: str = "edited.ork"):
    xml, count = re.subn(pattern, replacement, whitetail_xml(), count=1, flags=re.S)
    assert count == 1, f"pattern {pattern!r} not found in whitetail XML"
    return write_zip(tmp_path / name, xml)


@pytest.fixture(scope="module")
def whitetail():
    return load_ork(WHITETAIL_ORK)


# ---- whitetail ------------------------------------------------------------------------------------------

def test_whitetail_body_sections(whitetail):
    rocket = whitetail.rocket
    assert rocket.name == "Whitetail"
    nose, tube = rocket.sections
    assert (nose.kind, tube.kind) == ("nosecone", "bodytube")
    assert nose.shape is NoseShape.OGIVE and nose.shape_param == pytest.approx(1.0)
    assert nose.r_fore == 0.0 and nose.r_aft == pytest.approx(0.028702)
    assert nose.mass_override == pytest.approx(0.108)
    assert nose.aft_shoulder.radius == pytest.approx(0.0272) and nose.aft_shoulder.capped
    assert tube.x_start == pytest.approx(0.15)
    assert rocket.length == pytest.approx(1.0136, abs=1e-4)
    assert rocket.reference_type == "maximum"
    assert rocket.reference_area == pytest.approx(0.0025880591, abs=1e-8)


def test_whitetail_fins(whitetail):
    (fins,) = whitetail.rocket.fin_sets
    assert fins.count == 4 and len(fins.points) == 11
    assert fins.x_root_le == pytest.approx(1.0136 - 0.25128 - 0.005, abs=1e-4)
    assert fins.root_chord == pytest.approx(0.25128, abs=1e-5)
    assert fins.span == pytest.approx(0.07066, abs=1e-5)
    assert fins.thickness == pytest.approx(0.005) and fins.cross_section == "square"
    assert fins.material.name == "Plywood (birch)" and fins.material.density == pytest.approx(630.0)
    assert fins.fillet_radius == pytest.approx(0.02) and fins.fillet_material.density == pytest.approx(170.0)
    assert (fins.tab_height, fins.tab_length) == pytest.approx((0.013, 0.12))
    assert fins.body_radius == pytest.approx(0.028702)


def test_whitetail_internals_raw_dimensions(whitetail):
    internals = whitetail.rocket.internals
    kinds = [c.kind for c in internals]
    assert kinds.count("centeringring") == 3
    for kind in ("innertube", "streamer", "shockcord", "parachute", "railbutton", "masscomponent"):
        assert kind in kinds
    by_kind = {c.kind: c for c in internals}
    assert by_kind["innertube"].x_start == pytest.approx(1.0136 - 0.23)
    assert by_kind["parachute"].params == {"diameter": pytest.approx(0.7112), "line_count": 8.0,
                                           "line_length": pytest.approx(0.7112)}
    assert by_kind["parachute"].line_material.kind == "line"
    assert by_kind["railbutton"].instance_count == 2 and by_kind["railbutton"].is_external
    assert by_kind["railbutton"].mass_override == pytest.approx(0.00202)
    assert by_kind["masscomponent"].params["mass"] == pytest.approx(0.018)
    assert not any(hasattr(c, "mass") for c in internals), "parser must not compute masses"


def test_whitetail_auto_ring_radii(whitetail):
    rings = [c for c in whitetail.rocket.internals if c.kind == "centeringring"]
    for ring in rings:
        assert ring.radius_outer == pytest.approx(0.028702 - 0.001524)
    inner = sorted(ring.radius_inner for ring in rings)
    assert inner == pytest.approx([0.015367, 0.015367, 0.0185])


def test_whitetail_motor_configurations(whitetail):
    motors = whitetail.rocket.motors
    assert set(motors) == {HP_CONFIG, DMS_CONFIG}
    assert whitetail.rocket.default_config_id == HP_CONFIG
    (hp,) = motors[HP_CONFIG]
    assert (hp.manufacturer, hp.designation, hp.count) == ("AeroTech", "HP-H135W", 1)
    assert hp.x_aft == pytest.approx(1.0236) and hp.delay == pytest.approx(12.0)
    assert motors[DMS_CONFIG][0].designation == "H100W_DMS"


def test_whitetail_simulations(whitetail):
    sims = whitetail.simulations
    assert [s.name for s in sims] == ["Simulation 1", "Simulation 2"]
    assert [s.config_id for s in sims] == [HP_CONFIG, DMS_CONFIG]
    assert all(s.flight is None and s.status == "notsimulated" for s in sims)
    conditions = sims[0].conditions
    assert conditions.rod_length == pytest.approx(1.0)
    assert conditions.rod_direction == pytest.approx(math.pi / 2)
    assert conditions.wind_direction == pytest.approx(math.pi / 2)
    assert sims[0].summary.max_velocity == pytest.approx(231.059)
    assert sims[0].summary.time_to_apogee == pytest.approx(11.967)
    assert whitetail.warnings == [] and whitetail.rocket.unsupported == ()


def test_document_hash_matches_file(whitetail):
    import hashlib
    assert whitetail.sha256 == hashlib.sha256(WHITETAIL_ORK.read_bytes()).hexdigest()


# ---- archive variants and errors --------------------------------------------------------------------------

def test_gzip_and_plain_xml_variants(tmp_path, whitetail):
    xml = whitetail_xml()
    gz_path = tmp_path / "gz.ork"
    gz_path.write_bytes(gzip.compress(xml.encode("utf-8")))
    plain_path = tmp_path / "plain.ork"
    plain_path.write_text(xml, encoding="utf-8")
    for path in (gz_path, plain_path):
        document = load_ork(path)
        assert document.rocket.geometry_key() == whitetail.rocket.geometry_key()
        assert len(document.simulations) == 2


@pytest.mark.parametrize("content", [
    b"PK\x03\x04 this is not really a zip archive" + bytes(range(64)),
    b"\x1f\x8b\x08 broken gzip",
    b"<openrocket><rocket>",
    b"<html></html>",
    b"just some text",
], ids=["zip", "gzip", "truncated-xml", "not-openrocket", "text"])
def test_corrupt_files_raise_ork_format_error(tmp_path, content):
    path = tmp_path / "bad.ork"
    path.write_bytes(content)
    with pytest.raises(OrkFormatError) as info:
        load_ork(path)
    assert isinstance(info.value, ValueError) and "bad.ork" in str(info.value)


def test_missing_file_raises_ork_format_error(tmp_path):
    with pytest.raises(OrkFormatError):
        load_ork(tmp_path / "does_not_exist.ork")


def test_decompressed_size_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(ork_archive, "MAX_XML_BYTES", 1000)
    with pytest.raises(OrkFormatError, match="refusing"):
        load_ork(WHITETAIL_ORK)


# ---- robustness of the XML interpretation ----------------------------------------------------------------

def test_unknown_component_becomes_warning(tmp_path):
    path = edited_whitetail(tmp_path, r"(<streamer>)", r"<podset><name>Side pods</name></podset>\1")
    document = load_ork(path)
    assert document.rocket.unsupported == ("podset 'Side pods'",)
    assert any("Side pods" in w for w in document.warnings)


def test_file_without_simulations(tmp_path):
    path = edited_whitetail(tmp_path, r"<simulations>.*?</simulations>", "")
    document = load_ork(path)
    assert document.simulations == [] and document.rocket.name == "Whitetail"


def test_empty_config_id_gives_none(tmp_path):
    path = edited_whitetail(tmp_path, r"<configid>[^<]*</configid>", "<configid></configid>")
    assert load_ork(path).simulations[0].config_id is None


def test_databranch_becomes_flight_series(tmp_path):
    branch = ('<databranch name="Sustainer" types="Time,Altitude,Total velocity,Mass">'
              '<event time="0.0" type="launch" source="Whitetail"/>'
              '<event time="2.0" type="burnout" source="Whitetail"/>'
              '<datapoint>0,0,0,0.74</datapoint><datapoint>1,50,90,NaN</datapoint>'
              '<datapoint>1,55,95,0.70</datapoint><datapoint>2,150,200</datapoint>'
              '<datapoint>2,150,200,0.66</datapoint></databranch>'
              '<databranch name="Booster" types="Time"><datapoint>0</datapoint></databranch>')
    path = edited_whitetail(tmp_path, r"(<flightdata [^>]*>)", r"\1" + branch)
    document = load_ork(path)
    flight = document.simulations[0].flight
    assert flight.source == "file"
    np.testing.assert_allclose(flight.time, [0.0, 1.0, 2.0])     # duplicate t=1 keeps the last row
    assert flight.at("Total velocity", 1.0) == pytest.approx(95.0)
    assert flight.burnout_time == pytest.approx(2.0)
    assert any("malformed" in w for w in document.warnings)
    assert any("extra data branch" in w for w in document.warnings)
    assert document.simulations[1].flight is None


def test_trapezoid_and_elliptical_fins(tmp_path):
    trapezoid = ("<trapezoidfinset><name>Trap</name><fincount>3</fincount><rotation>30.0</rotation>"
                 "<axialoffset method=\"bottom\">0.0</axialoffset><thickness>0.003</thickness>"
                 "<crosssection>rounded</crosssection><cant>1.0</cant><rootchord>0.1</rootchord>"
                 "<tipchord>0.05</tipchord><height>0.06</height><sweeplength>0.04</sweeplength></trapezoidfinset>"
                 "<ellipticalfinset><name>Ell</name><instancecount>4</instancecount>"
                 "<axialoffset method=\"top\">0.1</axialoffset><rootchord>0.08</rootchord>"
                 "<height>0.05</height></ellipticalfinset>")
    path = edited_whitetail(tmp_path, r"(<streamer>)", trapezoid + r"\1")
    trap, ellipse = load_ork(path).rocket.fin_sets[:2]
    assert trap.points == ((0.0, 0.0), (0.04, 0.06), (0.09, 0.06), (0.1, 0.0))
    assert trap.count == 3 and trap.cross_section == "rounded"
    assert trap.base_angle == pytest.approx(math.radians(30.0)) and trap.cant == pytest.approx(math.radians(1.0))
    assert trap.x_root_le == pytest.approx(1.0136 - 0.1)
    assert len(ellipse.points) == 17 and ellipse.count == 4
    assert ellipse.span == pytest.approx(0.05) and ellipse.root_chord == pytest.approx(0.08)
    assert ellipse.planform_area == pytest.approx(math.pi * 0.04 * 0.05 / 2, rel=0.03)
    assert ellipse.x_root_le == pytest.approx(0.25)


def test_auto_transition_and_tube_radii(tmp_path):
    tail = ("</bodytube><transition><name>Boattail</name><length>0.05</length><shape>conical</shape>"
            "<foreradius>auto</foreradius><aftradius>0.02</aftradius></transition>"
            "<bodytube><name>Tail tube</name><length>0.1</length><radius>auto</radius>")
    path = edited_whitetail(tmp_path, r"</bodytube>", tail + "</bodytube>")
    document = load_ork(path)
    boattail, tail_tube = document.rocket.sections[2:]
    assert boattail.r_fore == pytest.approx(0.028702) and boattail.r_aft == pytest.approx(0.02)
    assert boattail.x_start == pytest.approx(1.0136)
    assert tail_tube.r_fore == tail_tube.r_aft == pytest.approx(0.02)
    assert document.rocket.length == pytest.approx(1.1636)


def test_cluster_count_adds_warning(tmp_path):
    path = edited_whitetail(tmp_path, r"<clusterconfiguration>single", "<clusterconfiguration>3-row")
    document = load_ork(path)
    assert all(m.count == 3 for refs in document.rocket.motors.values() for m in refs)
    assert any("motor cluster" in w for w in document.warnings)


def test_reference_type_custom(tmp_path):
    path = edited_whitetail(tmp_path, r"<referencetype>maximum</referencetype>",
                            "<referencetype>custom</referencetype><customreference>0.05</customreference>")
    rocket = load_ork(path).rocket
    assert rocket.reference_type == "custom" and rocket.custom_reference_length == pytest.approx(0.05)


# ---- script -----------------------------------------------------------------------------------------------

def test_check_load_script_lists_simulations():
    result = subprocess.run([sys.executable, "scripts/check_load.py", str(WHITETAIL_ORK)], cwd=REPO_ROOT,
                            capture_output=True, text=True, encoding="utf-8", timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    for text in ("Whitetail", "Simulation 1", "Simulation 2", "HP-H135W", "H100W_DMS"):
        assert text in result.stdout


def test_check_load_script_fails_on_corrupt_file(tmp_path):
    bad = tmp_path / "bad.ork"
    bad.write_bytes(b"PK\x03\x04 garbage")
    result = subprocess.run([sys.executable, "scripts/check_load.py", str(bad)], cwd=REPO_ROOT,
                            capture_output=True, text=True, encoding="utf-8", timeout=120)
    assert result.returncode == 1


# ---- malformed input regressions (Gate 2) ------------------------------------------------------------------

def _zip_with_method_or_flag(tmp_path, offset_local: int, offset_central: int, value: int, set_bit: bool):
    data = bytearray(write_zip(tmp_path / "base.ork", whitetail_xml()).read_bytes())
    central = data.find(b"PK\x01\x02")
    for position in (offset_local, central + offset_central):
        data[position] = data[position] | value if set_bit else value
    path = tmp_path / "variant.ork"
    path.write_bytes(bytes(data))
    return path


def test_encrypted_zip_entry_is_ork_format_error(tmp_path):
    path = _zip_with_method_or_flag(tmp_path, 6, 8, 1, set_bit=True)
    with pytest.raises(OrkFormatError, match="unsupported zip feature"):
        load_ork(path)


def test_deflate64_zip_entry_is_ork_format_error(tmp_path):
    path = _zip_with_method_or_flag(tmp_path, 8, 10, 9, set_bit=False)
    with pytest.raises(OrkFormatError):
        load_ork(path)


@pytest.mark.parametrize("value", ["NaN", "Infinity", "-0.5"])
def test_non_finite_or_negative_body_length_rejected(tmp_path, value):
    path = edited_whitetail(tmp_path, r"<length>0\.8635999999999999</length>", f"<length>{value}</length>")
    with pytest.raises(OrkFormatError):
        load_ork(path)


def test_all_auto_radii_rejected(tmp_path):
    xml = re.sub(r"<radius>[^<]*</radius>", "<radius>auto</radius>", whitetail_xml(), count=1)
    xml = re.sub(r"<aftradius>[^<]*</aftradius>", "<aftradius>auto</aftradius>", xml, count=1)
    with pytest.raises(OrkFormatError, match="auto"):
        load_ork(write_zip(tmp_path / "all_auto.ork", xml))


@pytest.mark.parametrize("types", ["Altitude,Total velocity", "Time"])
def test_databranch_without_required_columns_is_no_flight(tmp_path, types):
    width = len(types.split(","))
    branch = (f'<databranch name="Sustainer" types="{types}">'
              + "".join(f"<datapoint>{','.join(['1'] * width)}</datapoint>" for _ in range(3)) + "</databranch>")
    path = edited_whitetail(tmp_path, r"(<flightdata [^>]*>)", r"\1" + branch)
    document = load_ork(path)
    assert document.simulations[0].flight is None
    assert any("missing column" in w for w in document.warnings)



def test_corrupt_lzma_zip_entry_is_ork_format_error(tmp_path):
    path = tmp_path / "lzma.ork"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_LZMA) as archive:
        archive.writestr("rocket.ork", whitetail_xml())
    data = bytearray(path.read_bytes())
    for position in range(40, 200):     # scramble the compressed stream behind the 30+10-byte local header
        data[position] ^= 0x5A
    path.write_bytes(bytes(data))
    with pytest.raises(OrkFormatError):
        load_ork(path)


@pytest.mark.parametrize("value", ["NaN", "Infinity"])
def test_non_finite_fin_axial_offset_rejected(tmp_path, value):
    path = edited_whitetail(tmp_path, r"(<freeformfinset>.*?<axialoffset[^>]*>)[^<]*", r"\g<1>" + value)
    with pytest.raises(OrkFormatError, match="non-finite <axialoffset>"):
        load_ork(path)
