"""Tests for the GUI analysis panels (M5c): every panel renders synthetic analyses and None; diagnostics emit times."""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.gui

QtWidgets = pytest.importorskip("PySide6.QtWidgets")
from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402

from orkcfd.gui import panels  # noqa: E402
from orkcfd.info_items import INFO_ITEMS  # noqa: E402
from orkcfd.model import Finding, Severity  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def show_panel(qapp):
    """Create a panel class, show it offscreen and close it after the test."""
    created = []

    def _make(panel_class):
        panel = panel_class()
        panel.resize(600, 450)
        panel.show()
        qapp.processEvents()
        created.append(panel)
        return panel

    yield _make
    for panel in created:
        panel.close()
        panel.deleteLater()
    qapp.processEvents()


def figure_texts(panel) -> str:
    return " ".join(text.get_text() for text in panel.figure.texts)


def test_registry_lists_all_panels_in_tab_order():
    assert panels.PANEL_CLASSES == [panels.DragPanel, panels.SurfacePanel, panels.MassPanel,
                                    panels.DiagnosticsPanel, panels.InfoPanel]
    titles = [panel_class.title for panel_class in panels.PANEL_CLASSES]
    assert all(issubclass(cls, panels.AnalysisPanel) for cls in panels.PANEL_CLASSES)
    assert len(set(titles)) == len(titles)


@pytest.mark.parametrize("panel_class", panels.PANEL_CLASSES)
@pytest.mark.parametrize("kind", ["flight_2d", "flight_3d", "steady"])
def test_each_panel_renders_analysis_and_none(show_panel, qapp, make_analysis, panel_class, kind):
    analysis = make_analysis(steady=kind == "steady", mode="3d" if kind == "flight_3d" else "2d")
    panel = show_panel(panel_class)
    panel.show_analysis(analysis)
    for t in (0.0, 1.0, 5.0, 30.0):
        panel.set_time(t)
        qapp.processEvents()
    panel.show_analysis(None)
    panel.set_time(2.0)
    qapp.processEvents()
    if isinstance(panel, panels.FigurePanel):
        assert panels.NO_ANALYSIS_TEXT in figure_texts(panel)


@pytest.mark.parametrize("panel_class", [panels.DragPanel, panels.SurfacePanel, panels.MassPanel])
def test_figure_panels_draw_axes(show_panel, synthetic_analysis, panel_class):
    panel = show_panel(panel_class)
    panel.set_time(1.0)
    panel.show_analysis(synthetic_analysis)
    assert panel.figure.axes, "a plot must be drawn for a flight analysis"


def test_hidden_figure_panel_redraws_when_shown(qapp, synthetic_analysis):
    panel = panels.DragPanel()
    panel.show_analysis(synthetic_analysis)
    assert not panel.figure.axes, "hidden tabs defer drawing"
    panel.show()
    qapp.processEvents()
    assert panel.figure.axes
    panel.close()


def test_surface_panel_outside_ascent_shows_overlay(show_panel, synthetic_analysis):
    panel = show_panel(panels.SurfacePanel)
    panel.show_analysis(synthetic_analysis)
    panel.set_time(synthetic_analysis.flight.time[-1])
    assert panels.OUTSIDE_ASCENT_TEXT in figure_texts(panel)
    panel.set_time(1.0)
    assert panel.figure.axes


def test_mass_panel_without_mass_series_explains_reason(show_panel, make_analysis):
    analysis = make_analysis()
    analysis.mass = None
    analysis.findings.append(Finding("MOTOR_CURVE_MISSING", Severity.ERROR, "Motor curve missing", "HP-H135W"))
    panel = show_panel(panels.MassPanel)
    panel.show_analysis(analysis)
    assert "mass model unavailable: Motor curve missing" in figure_texts(panel)


def test_diagnostics_sorted_and_coloured_by_severity(show_panel, synthetic_analysis):
    panel = show_panel(panels.DiagnosticsPanel)
    panel.show_analysis(synthetic_analysis)
    items = [panel.list_widget.item(row) for row in range(panel.list_widget.count())]
    severities = [item.data(Qt.ItemDataRole.UserRole).severity for item in items]
    assert severities == [Severity.ERROR, Severity.WARNING, Severity.INFO]
    colours = {item.foreground().color().name() for item in items}
    assert len(colours) == 3


def test_diagnostics_empty_and_none_states(show_panel, make_analysis):
    analysis = make_analysis()
    analysis.findings.clear()
    panel = show_panel(panels.DiagnosticsPanel)
    panel.show_analysis(analysis)
    assert "No design problems" in panel.list_widget.item(0).text()
    panel.show_analysis(None)
    assert panel.list_widget.item(0).text() == panels.NO_ANALYSIS_TEXT


def test_diagnostics_click_emits_time_requested(show_panel, qapp, synthetic_analysis):
    panel = show_panel(panels.DiagnosticsPanel)
    panel.show_analysis(synthetic_analysis)
    requested = []
    panel.time_requested.connect(requested.append)
    for row in range(panel.list_widget.count()):
        item = panel.list_widget.item(row)
        rect = panel.list_widget.visualItemRect(item)
        QTest.mouseClick(panel.list_widget.viewport(), Qt.MouseButton.LeftButton, pos=rect.center())
        qapp.processEvents()
    assert requested == [2.0, 0.2], "timed findings emit their time in display order; untimed ones emit nothing"


def test_info_panel_lists_every_info_item(show_panel, synthetic_analysis, steady_analysis):
    panel = show_panel(panels.InfoPanel)
    for analysis in (synthetic_analysis, steady_analysis, None):
        panel.show_analysis(analysis)
        assert panel.table.rowCount() == len(INFO_ITEMS)
        labels = [panel.table.item(row, 0).text() for row in range(len(INFO_ITEMS))]
        values = [panel.table.item(row, 1).text() for row in range(len(INFO_ITEMS))]
        assert labels == [item.label for item in INFO_ITEMS]
        assert all(values)
    assert all(panel.table.item(row, 1).text() == panels.NOT_APPLICABLE for row in range(len(INFO_ITEMS)))


def test_info_panel_survives_failing_item(show_panel, synthetic_analysis, monkeypatch):
    broken = type(INFO_ITEMS[0])(label="Broken", compute=lambda analysis: 1 / 0)
    monkeypatch.setattr(panels, "INFO_ITEMS", [broken, *INFO_ITEMS])
    panel = panels.InfoPanel()
    panel.show_analysis(synthetic_analysis)
    assert panel.table.item(0, 1).text() == panels.NOT_APPLICABLE
    panel.close()
