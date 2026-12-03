"""GUI shell tests (offscreen Qt): loading, mode toggle, timeline, run ids / stale discard, cancel and safe close.

The analysis pipeline and the loader are replaced by fakes built from the M0 synthetic factories, so these tests
exercise only the window and its worker bookkeeping; one test uses the real parser on whitetail.ork.
"""

from __future__ import annotations

import subprocess
import sys
import threading
import time

import pytest

pytestmark = pytest.mark.gui

QtWidgets = pytest.importorskip("PySide6.QtWidgets")

from PySide6.QtGui import QImage  # noqa: E402

from orkcfd.model import AnalysisCancelled  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def process_until(qapp, condition, timeout: float = 10.0) -> bool:
    """Process Qt events until `condition()` is true or the timeout expires."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        qapp.processEvents()
        if condition():
            return True
        time.sleep(0.01)
    qapp.processEvents()
    return condition()


class FakeAnalyze:
    """Stand-in for `pipeline.analysis.analyze` with controllable blocking, cancel handling and failure."""

    def __init__(self, make_analysis, *, block=False, honour_cancel=True, error=None):
        self.make_analysis = make_analysis
        self.release = threading.Event()
        if not block:
            self.release.set()
        self.honour_cancel = honour_cancel
        self.error = error
        self.calls: list[tuple] = []
        self.started = threading.Event()

    def __call__(self, document, sim_index, settings, progress=None, cancel=None, cache=None):
        self.calls.append((sim_index, settings.mode))
        self.started.set()
        progress(0.5, "fake analysis running")
        while not self.release.wait(0.01):
            if self.honour_cancel and cancel():
                raise AnalysisCancelled()
        if self.error:
            raise RuntimeError(self.error)
        analysis = self.make_analysis(mode=settings.mode, steady=document.simulations[sim_index].flight is None
                                      if sim_index is not None else True)
        analysis.flight_source_note = f"fake call {len(self.calls)}"
        return analysis


@pytest.fixture
def make_window(qapp, make_document):
    windows = []

    def factory(analyze, document=None):
        from orkcfd.gui.main_window import MainWindow

        doc = document or make_document()
        window = MainWindow(analyze=analyze, loader=lambda _path: doc, frame_renderer=None)
        window.resize(1000, 700)
        window.show()
        qapp.processEvents()
        windows.append(window)
        return window

    yield factory
    for window in windows:
        window.cancel_analysis()
        window.close()
        process_until(qapp, lambda: not window.is_running(), timeout=10)


def test_load_run_and_screenshot_exact_size(qapp, make_window, make_analysis, tmp_path):
    fake = FakeAnalyze(make_analysis)
    window = make_window(fake)
    assert window.load_file("synthetic.ork")
    window.run_analysis(blocking=True)
    analysis = window.current_analysis()
    assert analysis is not None and not analysis.steady
    assert not window.is_running() and window.last_error() is None
    assert window.timeline.isVisible()
    assert window.flow_view.shown_request() is not None, "the flow field must be drawn after a run"
    window.resize(800, 500)
    qapp.processEvents()
    shot = tmp_path / "shot.png"
    assert window.save_screenshot(shot)
    image = QImage(str(shot))
    assert (image.width(), image.height()) == (800, 500)


def test_mode_toggle_keeps_one_result_per_mode(qapp, make_window, make_analysis):
    fake = FakeAnalyze(make_analysis)
    window = make_window(fake)
    window.load_file("synthetic.ork")
    window.run_analysis(blocking=True)
    first = window.current_analysis()
    window.set_mode("3d")
    assert window.current_analysis() is None, "a 2D result must not be shown as the 3D result"
    window.run_analysis(blocking=True)
    assert window.current_analysis().mode == "3d"
    assert window.flow_view.shown_request().result.mode == "3d"
    window.set_mode("2d")
    assert window.current_analysis() is first
    window.run_analysis(blocking=True)
    assert fake.calls == [(0, "2d"), (0, "3d")], "stored results are reused, not recomputed"
    with pytest.raises(ValueError):
        window.set_mode("4d")


def test_timeline_and_quantity_seams(qapp, make_window, make_analysis):
    window = make_window(FakeAnalyze(make_analysis))
    window.load_file("synthetic.ork")
    window.run_analysis(blocking=True)
    lo, hi = window.current_analysis().ascent_window
    for quantity in ("speed", "cp", "pressure", "mach"):
        window.set_field_quantity(quantity)
    window.set_time((lo + hi) / 2)
    assert window.current_time() == pytest.approx((lo + hi) / 2)
    shown = window.flow_view.shown_request()
    assert shown is not None and shown.quantity == "mach"
    assert shown.display is not None and shown.display.time == pytest.approx((lo + hi) / 2), "rescaled to slider time"
    assert "phase: " in window.timeline.readout()
    for panel in window.panels:
        assert panel.time == pytest.approx((lo + hi) / 2)
    window.set_time(hi + 5.0)  # descent: nearest keyframe shown greyed (display None)
    shown = window.flow_view.shown_request()
    assert shown is not None and shown.display is None
    with pytest.raises(ValueError):
        window.set_field_quantity("vorticity")


def test_stale_result_is_discarded(qapp, make_window, make_analysis):
    fake = FakeAnalyze(make_analysis, block=True, honour_cancel=False)
    window = make_window(fake)
    window.load_file("synthetic.ork")
    window.run_analysis()
    assert fake.started.wait(5)
    window.set_mode("3d")  # cancels the 2D run (which ignores cancel) and queues a 3D run
    assert window.is_running()
    fake.release.set()
    assert process_until(qapp, lambda: not window.is_running())
    assert fake.calls == [(0, "2d"), (0, "3d")], "never two workers at once; the queued run starts afterwards"
    assert window.current_analysis().mode == "3d"
    window.set_mode("2d")
    assert window.current_analysis() is None, "the superseded 2D run's result must be discarded"


def test_switching_to_stored_result_while_busy_shows_it_without_recompute(qapp, make_window, make_analysis):
    fake = FakeAnalyze(make_analysis)
    window = make_window(fake)
    window.load_file("synthetic.ork")
    window.run_analysis(blocking=True)
    stored_2d = window.current_analysis()
    fake.release.clear()
    window.set_mode("3d")
    window.run_analysis()
    assert fake.started.wait(5) and window.is_running()
    window.set_mode("2d")  # stored: show it immediately, keep the 3D job running
    assert window.flow_view.shown_request().result.mode == "2d"
    assert window.current_analysis() is stored_2d
    window.run_analysis()  # stored result: must not cancel the running 3D job
    fake.release.set()
    assert process_until(qapp, lambda: not window.is_running())
    assert fake.calls == [(0, "2d"), (0, "3d")]
    window.set_mode("3d")
    assert window.current_analysis() is not None and window.current_analysis().mode == "3d"


def test_non_finite_time_is_ignored_and_play_stays_in_ascent(qapp, make_window, make_analysis):
    window = make_window(FakeAnalyze(make_analysis))
    window.load_file("synthetic.ork")
    window.run_analysis(blocking=True)
    lo, hi = window.current_analysis().ascent_window
    window.set_time((lo + hi) / 2)
    for bad in (float("nan"), float("inf"), float("-inf")):
        window.set_time(bad)
        window.timeline.set_time(bad)
    assert window.current_time() == pytest.approx((lo + hi) / 2)
    start, end = window.timeline.play_window()
    assert start == pytest.approx(lo, abs=0.05) and end == pytest.approx(hi, abs=0.05)
    window.set_time(hi + 3.0)  # in the descent: Play restarts at the ascent start and stops at its end
    window.timeline._play_button.setChecked(True)
    assert process_until(qapp, lambda: window.current_time() == pytest.approx(lo, abs=0.05))
    for _ in range(5000):  # drive playback ticks directly instead of waiting for the timer
        if not window.timeline._play_button.isChecked():
            break
        window.timeline._advance()
    assert not window.timeline._play_button.isChecked(), "Play stops at the end of the ascent window"
    assert process_until(qapp, lambda: window.current_time() == pytest.approx(hi, abs=0.05))


def test_any_loader_exception_is_reported(qapp, make_analysis):
    from orkcfd.gui.main_window import MainWindow

    def broken_loader(_path):
        raise RuntimeError("password-protected archive")

    window = MainWindow(analyze=FakeAnalyze(make_analysis), loader=broken_loader, frame_renderer=None)
    try:
        assert window.load_file("encrypted.ork") is False
        assert "password-protected archive" in window.last_error()
        assert window.current_document() is None
    finally:
        window.close()


def test_run_controller_ignores_signals_with_stale_run_id(qapp):
    from orkcfd.gui.worker import RunController, RunJob

    controller = RunController()
    received = []
    controller.succeeded.connect(lambda key, result: received.append((key, result)))
    controller.progress.connect(lambda fraction, text: received.append(text))
    controller.request_run(lambda: RunJob(key="k", work=lambda progress, cancel: "result"))
    controller.wait_until_idle()
    assert received == [("k", "result")]
    controller._on_progress(999, 0.5, "stale progress")
    controller._on_finished(999, "stale result")
    assert received == [("k", "result")], "signals carrying an old run id must be dropped"


def test_event_tick_labels_never_overlap_and_prefer_burnout_apogee():
    from orkcfd.gui.timeline import place_labels

    crowded = [("liftoff", 10.0, 30.0), ("launchrod", 12.0, 20.0), ("burnout", 15.0, 40.0),
               ("apogee", 300.0, 36.0), ("ejectioncharge", 302.0, 44.0), ("groundhit", 600.0, 36.0)]
    accepted = place_labels(crowded)
    assert [crowded[i][0] for i in accepted] == ["burnout", "apogee", "groundhit"]
    spans = sorted((crowded[i][1] - crowded[i][2] / 2, crowded[i][1] + crowded[i][2] / 2) for i in accepted)
    assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:]))
    spread = [("liftoff", 0.0, 30.0), ("burnout", 100.0, 40.0), ("apogee", 300.0, 36.0)]
    assert place_labels(spread) == [0, 1, 2], "labels that fit are all kept"


def test_cancel_mid_run_returns_control(qapp, make_window, make_analysis):
    fake = FakeAnalyze(make_analysis, block=True)
    window = make_window(fake)
    window.load_file("synthetic.ork")
    window.run_analysis()
    assert fake.started.wait(5) and window.is_running()
    started = time.monotonic()
    window.cancel_analysis()
    assert process_until(qapp, lambda: not window.is_running(), timeout=2.0)
    assert time.monotonic() - started < 2.0
    assert window.current_analysis() is None
    assert window._run_button.isEnabled() and not window._cancel_button.isEnabled()


def test_failure_is_reported_and_window_stays_usable(qapp, make_window, make_analysis):
    fake = FakeAnalyze(make_analysis, error="solver exploded")
    window = make_window(fake)
    window.load_file("synthetic.ork")
    window.run_analysis(blocking=True)
    assert "solver exploded" in (window.last_error() or "")
    assert window.current_analysis() is None and not window.is_running()
    fake.error = None
    window.run_analysis(blocking=True)
    assert window.current_analysis() is not None


def test_close_mid_run_waits_for_worker(qapp, make_window, make_analysis):
    fake = FakeAnalyze(make_analysis, block=True)
    window = make_window(fake)
    window.load_file("synthetic.ork")
    window.run_analysis()
    assert fake.started.wait(5)
    assert window.close() is True
    assert process_until(qapp, lambda: not window.is_running(), timeout=5)


def test_close_with_unresponsive_worker_hides_then_closes(qapp, make_window, make_analysis):
    fake = FakeAnalyze(make_analysis, block=True, honour_cancel=False)
    window = make_window(fake)
    window.CLOSE_WAIT_MS = 100
    window.load_file("synthetic.ork")
    window.run_analysis()
    assert fake.started.wait(5)
    assert window.close() is False, "close must be deferred while the worker thread is still running"
    assert window.isHidden() and window.is_running()
    fake.release.set()
    assert process_until(qapp, lambda: not window.is_running(), timeout=5)
    assert window.isHidden()


def test_steady_document_without_simulations(qapp, make_window, make_analysis, make_document, make_rocket):
    document = make_document(make_rocket())
    document.simulations.clear()
    fake = FakeAnalyze(make_analysis)
    window = make_window(fake, document=document)
    window.load_file("nosims.ork")
    window.select_simulation(0)  # no-op without simulations
    window.set_steady_condition(80.0, 100.0)
    window.run_analysis(blocking=True)
    assert window.current_analysis().steady
    assert not window.timeline.isVisible()


def test_real_whitetail_loads_and_lists_simulations(qapp, whitetail_path, tmp_path):
    pytest.importorskip("orkcfd.io")
    from orkcfd.gui.main_window import MainWindow

    window = MainWindow(frame_renderer=None)
    try:
        assert window.load_file(whitetail_path)
        assert len(window.current_document().simulations) == 2
        window.select_simulation(1)
        with pytest.raises(IndexError):
            window.select_simulation(5)
        bad = tmp_path / "bad.ork"
        bad.write_bytes(b"not an ork file")
        assert window.load_file(bad) is False and window.last_error()
    finally:
        window.close()


def test_module_entry_point_help(repo_root):
    result = subprocess.run([sys.executable, "-m", "orkcfd", "--help"], cwd=repo_root, capture_output=True,
                            text=True, timeout=60)
    assert result.returncode == 0 and "orkcfd" in result.stdout
