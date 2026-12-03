"""Pre-rendered playback frames: off-screen rendering, the background frame cache and the window using it."""

from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor

import pytest

pytestmark = pytest.mark.gui

QtWidgets = pytest.importorskip("PySide6.QtWidgets")

from PySide6.QtGui import QImage  # noqa: E402

from orkcfd.gui import frame_cache  # noqa: E402
from orkcfd.gui.frame_cache import FrameCache, thread_pool  # noqa: E402
from orkcfd.viz import FrameStyle, frame_times, render_png  # noqa: E402

FRAMES = 6
STYLE = FrameStyle(quantity="pressure", zoom="full", scale=None, size_inches=(4.0, 3.0), dpi=50.0)


@pytest.fixture(scope="module")
def qapp():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture(autouse=True)
def few_frames(monkeypatch):
    monkeypatch.setattr(frame_cache, "FRAME_COUNT", FRAMES)


def process_until(qapp, condition, timeout: float = 30.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        qapp.processEvents()
        if condition():
            return True
        time.sleep(0.01)
    return condition()


def test_render_png_has_the_requested_pixel_size(synthetic_analysis):
    t = sum(synthetic_analysis.ascent_window) / 2
    image = QImage.fromData(render_png(synthetic_analysis, t, STYLE), "PNG")
    assert (image.width(), image.height()) == (200, 150)


def test_frame_times_cover_the_ascent_and_none_when_steady(synthetic_analysis, steady_analysis):
    times = frame_times(synthetic_analysis, 5)
    assert times[0] == pytest.approx(synthetic_analysis.ascent_window[0])
    assert times[-1] == pytest.approx(synthetic_analysis.ascent_window[1])
    assert len(frame_times(steady_analysis, 5)) == 0


def test_cache_builds_every_frame_in_the_background(qapp, synthetic_analysis):
    cache = FrameCache(thread_pool)
    reports = []
    cache.progress.connect(lambda done, total: reports.append((done, total)))
    cache.build(synthetic_analysis, STYLE)
    assert cache.total() == FRAMES
    assert process_until(qapp, lambda: cache.done() == FRAMES)
    assert reports[0] == (0, FRAMES) and reports[-1] == (FRAMES, FRAMES)
    start, end = synthetic_analysis.ascent_window
    assert cache.frame_at((start + end) / 2) is not None
    assert cache.frame_at(end + 10.0) is None, "descent times are drawn live (greyed), not from the cache"
    cache.build(synthetic_analysis, STYLE)
    assert cache.done() == FRAMES, "asking for the same frames again keeps them"
    cache.clear()


def test_a_new_style_or_steady_result_replaces_the_frames(qapp, synthetic_analysis, steady_analysis):
    cache = FrameCache(thread_pool)
    cache.build(synthetic_analysis, STYLE)
    assert process_until(qapp, lambda: cache.done() == FRAMES)
    cache.build(synthetic_analysis, FrameStyle("speed", "full", None, (4.0, 3.0), 50.0))
    assert cache.done() < FRAMES, "different quantity: frames are rebuilt"
    cache.build(steady_analysis, STYLE)
    assert cache.total() == 0 and cache.frame_at(0.0) is None
    cache.clear()


def test_process_pool_renders_frames(synthetic_analysis):
    """The real default executor: the analysis and style must survive pickling into worker processes."""
    t = sum(synthetic_analysis.ascent_window) / 2
    with ProcessPoolExecutor(1, initializer=frame_cache._init_worker, initargs=(synthetic_analysis,)) as pool:
        data = pool.submit(frame_cache._render_in_worker, t, STYLE).result(timeout=120)
    assert QImage.fromData(data, "PNG").width() == 200


@pytest.fixture
def smooth_window(qapp, make_document, make_analysis):
    from orkcfd.gui.main_window import MainWindow

    document = make_document()
    window = MainWindow(analyze=lambda *args, **kwargs: make_analysis(), loader=lambda _path: document,
                        frame_renderer=thread_pool)
    window.resize(1000, 700)
    window.show()
    qapp.processEvents()
    yield window
    window.close()


def test_window_shows_cached_frames_without_redrawing(qapp, smooth_window, monkeypatch):
    window = smooth_window
    window.load_file("synthetic.ork")
    window.run_analysis(blocking=True)
    assert process_until(qapp, lambda: window._frames.done() == FRAMES)
    live_draws = []
    monkeypatch.setattr(window.flow_view.figure, "clear", lambda *a, **k: live_draws.append(1))
    start, end = window.current_analysis().ascent_window
    for i in range(10):
        window.timeline.time_changed.emit(start + (end - start) * i / 9)  # what a slider drag / Play tick sends
    assert window.flow_view.showing_frame()
    assert live_draws == [], "scrubbing over cached frames must not redraw with matplotlib"
    assert window.current_time() == pytest.approx(end)
    assert process_until(qapp, lambda: all(panel.time == pytest.approx(end) for panel in window.panels),
                         timeout=5), "the analysis tabs catch up shortly after"
    assert "ready" in window._frames_status.text()


def test_changing_quantity_or_turning_smooth_off_draws_live(qapp, smooth_window):
    window = smooth_window
    window.load_file("synthetic.ork")
    window.run_analysis(blocking=True)
    assert process_until(qapp, lambda: window._frames.done() == FRAMES)
    window.set_field_quantity("mach")
    assert not window.flow_view.showing_frame(), "new quantity: drawn live until its frames are ready"
    assert window._frames.done() < FRAMES
    window._smooth_box.setChecked(False)
    assert window._frames.total() == 0 and not window.flow_view.showing_frame()
    assert window.flow_view.shown_request().quantity == "mach"
