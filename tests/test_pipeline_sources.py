"""Tests for the flight and motor sources (M4a): every resolve_flight branch, curve auto-export, cancellation.

The OpenRocket bridge is replaced by fakes (no JVM needed); the cancellation test runs a real dummy subprocess.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import pytest

from orkcfd.io.openrocket_bridge import BridgeError, run_subprocess
from orkcfd.model import AnalysisCancelled, MotorRef, Rocket, Severity
from orkcfd.pipeline import flight_source, motor_source
from orkcfd.pipeline.flight_source import NOTE_FILE, NOTE_OPENROCKET, resolve_flight
from orkcfd.pipeline.motor_source import curves_for

FAKE_INSTALL = (Path("OpenRocket-24.12.jar"), Path("jvm.dll"))
FAKE_ENG = """; test curve written by the fake bridge
Z999 29 216 12 0.082 0.212 TestCo
0.05 100.0
1.0 100.0
1.1 0.0
"""


class FakeBridge:
    """Stands in for find_openrocket/run_bridge/load_ork; records every bridge call."""

    def __init__(self, simulated_document=None, error: Exception | None = None, eng_text: str = FAKE_ENG):
        self.calls: list[list[str]] = []
        self.simulated_document = simulated_document
        self.error = error
        self.eng_text = eng_text

    def run_bridge(self, args, cancel, timeout=180.0):
        self.calls.append(list(args))
        if self.error is not None:
            raise self.error
        if args[0] == "simulate":
            Path(args[2]).write_bytes(b"PK fake simulated ork")
        elif args[0] == "motors":
            (Path(args[2]) / "TestCo_Z999.eng").write_text(self.eng_text)

    def load_ork(self, path):
        assert Path(path).exists(), "resolve_flight must load the file the bridge wrote"
        return self.simulated_document


@pytest.fixture(autouse=True)
def _fresh_memo():
    flight_source.clear_memo()
    yield
    flight_source.clear_memo()


def install_bridge(monkeypatch, bridge: FakeBridge | None) -> None:
    """Patch both source modules: `None` means OpenRocket is not installed."""
    for module in (flight_source, motor_source):
        monkeypatch.setattr(module, "find_openrocket", lambda: FAKE_INSTALL if bridge else None)
        if bridge is not None:
            monkeypatch.setattr(module, "run_bridge", bridge.run_bridge)
    if bridge is not None:
        monkeypatch.setattr(flight_source, "load_ork", bridge.load_ork)


def codes(findings) -> list[str]:
    return [finding.code for finding in findings]


# ---------------------------------------------------------------------------------------------------------------
# resolve_flight decision branches
# ---------------------------------------------------------------------------------------------------------------

def test_no_simulations_gives_steady_info(make_document, monkeypatch):
    install_bridge(monkeypatch, None)
    document = make_document()
    document.simulations.clear()
    resolution = resolve_flight(document, None, steady_velocity=80.0)
    assert resolution.flight is None and resolution.steady
    assert codes(resolution.findings) == ["NO_SIMULATIONS"]
    assert resolution.findings[0].severity is Severity.INFO
    assert "80 m/s" in resolution.findings[0].detail and "80 m/s" in resolution.note


def test_sim_index_none_is_treated_as_no_simulation(make_document):
    assert codes(resolve_flight(make_document(), None).findings) == ["NO_SIMULATIONS"]


@pytest.mark.parametrize("variant", ["no_config", "config_without_motors"])
def test_simulation_without_motor_warns(make_document, make_rocket, monkeypatch, variant):
    bridge = FakeBridge()
    install_bridge(monkeypatch, bridge)
    document = make_document(rocket=make_rocket(with_motor=False), flight=None)
    if variant == "config_without_motors":
        document.simulations[0].config_id = "empty-config"
    resolution = resolve_flight(document, 0)
    assert resolution.flight is None
    assert codes(resolution.findings) == ["NO_MOTOR"]
    assert resolution.findings[0].severity is Severity.WARNING
    assert bridge.calls == []


def test_file_data_is_used_without_bridge(make_document, monkeypatch):
    bridge = FakeBridge()
    install_bridge(monkeypatch, bridge)
    document = make_document()
    resolution = resolve_flight(document, 0, "auto")
    assert resolution.flight is document.simulations[0].flight
    assert resolution.note == NOTE_FILE and resolution.findings == []
    assert bridge.calls == []


def test_bridge_resimulates_when_file_has_no_data(make_document, make_flight, monkeypatch):
    simulated = make_document(flight=make_flight(burnout_time=1.5))
    bridge = FakeBridge(simulated_document=simulated)
    install_bridge(monkeypatch, bridge)
    messages = []
    document = make_document(flight=None)
    resolution = resolve_flight(document, 0, "auto", progress=lambda f, text: messages.append(text))
    assert resolution.flight is not None and resolution.flight.source == "openrocket"
    assert resolution.flight.burnout_time == pytest.approx(1.5)
    assert resolution.note == NOTE_OPENROCKET and resolution.findings == []
    assert bridge.calls[0][:2] == ["simulate", str(document.path)]
    assert not Path(bridge.calls[0][2]).parent.exists(), "bridge temp files must be deleted"
    assert flight_source.SIMULATE_MESSAGE in messages


def test_bridge_output_is_memoised_by_file_hash(make_document, monkeypatch):
    bridge = FakeBridge(simulated_document=make_document())
    install_bridge(monkeypatch, bridge)
    document = make_document(flight=None)
    first = resolve_flight(document, 0)
    second = resolve_flight(document, 0)
    assert len(bridge.calls) == 1
    assert second.flight is first.flight


def test_openrocket_preference_overrides_file_data(make_document, make_flight, monkeypatch):
    bridge = FakeBridge(simulated_document=make_document(flight=make_flight(burnout_time=1.2)))
    install_bridge(monkeypatch, bridge)
    resolution = resolve_flight(make_document(), 0, "openrocket")
    assert resolution.note == NOTE_OPENROCKET and resolution.flight.burnout_time == pytest.approx(1.2)


def test_no_openrocket_falls_back_to_steady(make_document, monkeypatch):
    install_bridge(monkeypatch, None)
    resolution = resolve_flight(make_document(flight=None), 0, steady_velocity=120.0)
    assert resolution.flight is None
    assert codes(resolution.findings) == ["NO_FLIGHT_DATA"]
    detail = resolution.findings[0].detail
    assert "OpenRocket was not found" in detail and "120 m/s" in detail and "OpenRocket 24.12+" in detail


def test_file_preference_never_runs_bridge(make_document, monkeypatch):
    bridge = FakeBridge(simulated_document=make_document())
    install_bridge(monkeypatch, bridge)
    resolution = resolve_flight(make_document(flight=None), 0, "file")
    assert resolution.flight is None and codes(resolution.findings) == ["NO_FLIGHT_DATA"]
    assert bridge.calls == []


def test_bridge_failure_warns_and_falls_back(make_document, monkeypatch):
    bridge = FakeBridge(error=BridgeError("timeout after 180 s"))
    install_bridge(monkeypatch, bridge)
    resolution = resolve_flight(make_document(flight=None), 0)
    assert resolution.flight is None
    assert codes(resolution.findings) == ["OPENROCKET_FAILED", "NO_FLIGHT_DATA"]
    assert resolution.findings[0].severity is Severity.WARNING
    assert "timeout after 180 s" in resolution.findings[0].detail


def test_bridge_without_data_for_that_simulation_fails_gracefully(make_document, monkeypatch):
    bridge = FakeBridge(simulated_document=make_document(flight=None))
    install_bridge(monkeypatch, bridge)
    resolution = resolve_flight(make_document(flight=None), 0)
    assert codes(resolution.findings) == ["OPENROCKET_FAILED", "NO_FLIGHT_DATA"]


# ---------------------------------------------------------------------------------------------------------------
# curves_for
# ---------------------------------------------------------------------------------------------------------------

def rocket_with_motor(make_rocket, designation: str, manufacturer: str) -> Rocket:
    base = make_rocket()
    config_id = base.default_config_id
    template = base.motors[config_id][0]
    motor = MotorRef(config_id=config_id, manufacturer=manufacturer, designation=designation,
                     diameter=template.diameter, length=template.length, delay=template.delay,
                     x_aft=template.x_aft, ignition_delay=0.0)
    return Rocket(name=base.name, sections=base.sections, fin_sets=base.fin_sets, internals=base.internals,
                  motors={config_id: (motor,)}, default_config_id=config_id, unsupported=())


def test_curves_auto_exported_by_bridge(make_document, make_rocket, monkeypatch, tmp_path):
    bridge = FakeBridge()
    install_bridge(monkeypatch, bridge)
    document = make_document(rocket=rocket_with_motor(make_rocket, "Z999", "TestCo"))
    curves, findings = curves_for(document, document.rocket.default_config_id, motor_dir=tmp_path / "motors")
    assert findings == []
    assert set(curves) == {"Z999"}
    assert bridge.calls == [["motors", str(document.path), str(tmp_path / "motors")]]


def test_missing_curve_without_openrocket_is_error(make_document, make_rocket, monkeypatch, tmp_path):
    install_bridge(monkeypatch, None)
    document = make_document(rocket=rocket_with_motor(make_rocket, "Z999", "TestCo"))
    curves, findings = curves_for(document, document.rocket.default_config_id, motor_dir=tmp_path)
    assert curves == {}
    assert codes(findings) == ["MOTOR_CURVE_MISSING"]
    assert findings[0].severity is Severity.ERROR
    assert "Z999" in findings[0].detail and str(tmp_path) in findings[0].detail


def test_failed_export_still_reports_missing_curve(make_document, make_rocket, monkeypatch, tmp_path):
    install_bridge(monkeypatch, FakeBridge(error=BridgeError("exit code 3")))
    document = make_document(rocket=rocket_with_motor(make_rocket, "Z999", "TestCo"))
    _, findings = curves_for(document, document.rocket.default_config_id, motor_dir=tmp_path)
    assert codes(findings) == ["MOTOR_CURVE_MISSING"] and "exit code 3" in findings[0].detail


def test_bundled_curve_needs_no_bridge(make_document, monkeypatch, tmp_path):
    bridge = FakeBridge()
    install_bridge(monkeypatch, bridge)
    document = make_document()                       # AeroTech HP-H135W ships in orkcfd/data/motors
    curves, findings = curves_for(document, document.rocket.default_config_id, motor_dir=tmp_path)
    assert findings == [] and set(curves) == {"HP-H135W"}
    assert bridge.calls == []


def test_no_configuration_gives_no_curves(make_document, monkeypatch, tmp_path):
    install_bridge(monkeypatch, None)
    assert curves_for(make_document(), None, motor_dir=tmp_path) == ({}, [])


# ---------------------------------------------------------------------------------------------------------------
# Cancellation kills the bridge subprocess and propagates AnalysisCancelled
# ---------------------------------------------------------------------------------------------------------------

class SubprocessBridge:
    """Fake bridge that runs a long-lived dummy command through the real cancellable subprocess runner."""

    def __init__(self):
        self.process: subprocess.Popen | None = None

    def run_bridge(self, args, cancel, timeout=180.0):
        real_popen = subprocess.Popen

        def recording_popen(*popen_args, **popen_kwargs):
            self.process = real_popen(*popen_args, **popen_kwargs)
            return self.process

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(subprocess, "Popen", recording_popen)
            run_subprocess([sys.executable, "-c", "import time; time.sleep(60)"], cancel, timeout)


def _cancel_after(seconds: float):
    deadline = time.monotonic() + seconds
    return lambda: time.monotonic() > deadline


def test_cancel_during_resimulation_kills_subprocess(make_document, monkeypatch):
    bridge = SubprocessBridge()
    install_bridge(monkeypatch, None)
    monkeypatch.setattr(flight_source, "find_openrocket", lambda: FAKE_INSTALL)
    monkeypatch.setattr(flight_source, "run_bridge", bridge.run_bridge)
    document = make_document(flight=None)
    started = time.monotonic()
    with pytest.raises(AnalysisCancelled):
        resolve_flight(document, 0, cancel=_cancel_after(0.3))
    assert time.monotonic() - started < 5.0
    assert bridge.process.poll() is not None, "bridge subprocess must not outlive the cancel"
    assert flight_source._openrocket_memo.get(document.sha256) is None


def test_cancel_during_motor_export_propagates(make_document, make_rocket, monkeypatch, tmp_path):
    bridge = SubprocessBridge()
    monkeypatch.setattr(motor_source, "find_openrocket", lambda: FAKE_INSTALL)
    monkeypatch.setattr(motor_source, "run_bridge", bridge.run_bridge)
    document = make_document(rocket=rocket_with_motor(make_rocket, "Z999", "TestCo"))
    with pytest.raises(AnalysisCancelled):
        curves_for(document, document.rocket.default_config_id, cancel=_cancel_after(0.3), motor_dir=tmp_path)
    assert bridge.process.poll() is not None
