"""Diagnostic interpretation, matching scales and stale-map regression (r3 §15.2 [r3-D9])."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
import pytest
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QFont, QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QAbstractSlider, QApplication, QLabel

from iris_gui.diagnostics import BY_PATH, DIAGNOSTIC_MAPS, MISSING_RGB, VIRIDIS, numeric_display, render_diagnostic
from iris_gui.main_window import MainWindow
from iris_testkit.gui_gallery import build_gallery_package


@pytest.mark.parametrize("values", [
    [[-1., 0., 0.5, 1., 100., np.nan, np.inf]],
    [[0., 0., 0.]],
    [[np.nan, np.nan]],
    [[0., 1e-12, 5e-12]],
])
def test_numeric_colors_match_previous_transform_without_mutating_map(values):
    arr = np.asarray(values, np.float32)
    before = arr.tobytes()
    shown = numeric_display(arr)
    finite = np.isfinite(arr)
    if finite.any():
        lo, hi = np.percentile(arr[finite], 1), np.percentile(arr[finite], 99)
        indices = np.zeros(arr.shape, np.uint8)
        indices[finite] = np.clip((arr[finite] - lo) / max(hi - lo, 1e-9) * 255, 0, 255).astype(np.uint8)
        oracle = cv2.applyColorMap(indices, cv2.COLORMAP_VIRIDIS)[..., ::-1]
        oracle[~finite] = MISSING_RGB
        assert (shown.low, shown.high) == (lo, hi)
    else:
        oracle = np.full(arr.shape + (3,), MISSING_RGB, np.uint8)
        assert shown.low is None and shown.high is None
    assert np.array_equal(shown.rgb, oracle)
    assert arr.tobytes() == before


@pytest.mark.parametrize("spec", [s for s in DIAGNOSTIC_MAPS if s.categories], ids=lambda s: s.name)
def test_categories_keep_distinct_colors_even_when_constant_or_rare(spec):
    for category in spec.categories:
        arr = np.full((100, 100), category.value, np.uint8)
        assert tuple(render_diagnostic(spec, arr).rgb[0, 0]) == category.rgb
        for other in spec.categories:
            arr[0, 0] = other.value
            shown = render_diagnostic(spec, arr)
            assert tuple(shown.rgb[0, 0]) == other.rgb
            if other.value != category.value:
                assert not np.array_equal(shown.rgb[0, 0], shown.rgb[1, 1])


@pytest.fixture(scope="module")
def package(tmp_path_factory):
    return build_gallery_package(tmp_path_factory.mktemp("diagnostics"))[0]


@pytest.fixture
def window(package):
    app = QApplication.instance() or QApplication([])
    w = MainWindow()
    w._quiet = True
    w.load_package(str(package))
    w.tabs.setCurrentWidget(w.diag_tab)
    w.show()
    for _ in range(8):
        app.processEvents()
    yield w
    w.close()
    app.processEvents()


def legend_text(window):
    return "\n".join(label.text() for label in window.diag_legend.findChildren(QLabel) if label.isVisibleTo(window.diag_legend))


def settle():
    for _ in range(20):
        QApplication.processEvents()


def assert_map_fitted(canvas):
    shown = canvas.mapFromScene(canvas.sceneRect()).boundingRect()
    viewport = canvas.viewport().rect()
    assert viewport.adjusted(-1, -1, 1, 1).contains(shown), (shown, viewport)
    assert min(viewport.width() - shown.width(), viewport.height() - shown.height()) <= 8, (shown, viewport)


@pytest.mark.parametrize("size", [(1600, 950), (900, 480)])
@pytest.mark.parametrize("rotation", [0, 90])
def test_first_diagnostics_visit_fits_after_hidden_load_and_layout(package, size, rotation, monkeypatch):
    monkeypatch.setattr("iris_gui.run_model.RunModel.display_rotation", property(lambda self: rotation))
    app = QApplication.instance() or QApplication([])
    w = MainWindow()
    w._quiet = True
    try:
        w.resize(*size)
        w.show()
        settle()
        w.load_package(str(package))
        assert w.tabs.currentWidget() is not w.diag_tab
        settle()
        w.tabs.setCurrentWidget(w.diag_tab)
        settle()
        assert w.diag_box.currentData() == "maps/appearance_spread.npy"
        assert_map_fitted(w.diag_canvas)
        # A different legend changes the available canvas height after the choice signal.
        w.diag_box.setCurrentIndex(w.diag_box.findData("maps/consensus_sample_count.npy"))
        settle()
        assert_map_fitted(w.diag_canvas)
    finally:
        w.close()
        app.processEvents()


def test_manual_diagnostic_view_survives_reflow_and_fits_on_tab_return(window):
    canvas = window.diag_canvas
    window.resize(1600, 950)
    settle()
    assert_map_fitted(canvas)
    point = canvas.viewport().rect().center()
    for _ in range(4):
        wheel = QWheelEvent(QPointF(point), QPointF(canvas.viewport().mapToGlobal(point)), QPoint(), QPoint(0, 120),
                            Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False)
        QApplication.sendEvent(canvas.viewport(), wheel)
    settle()
    bar = canvas.horizontalScrollBar()
    before_pan = bar.value()
    bar.triggerAction(QAbstractSlider.SliderAction.SliderSingleStepAdd)
    assert bar.value() != before_pan
    transform = canvas.transform()
    center = canvas.mapToScene(canvas.viewport().rect().center())
    window.resize(900, 480)
    settle()
    assert canvas.transform() == transform
    current = canvas.mapToScene(canvas.viewport().rect().center())
    # Integer scrollbar coordinates round during successive responsive-layout changes.
    assert current.x() == pytest.approx(center.x(), abs=2)
    assert current.y() == pytest.approx(center.y(), abs=2)
    # IRIS-080: revisiting a tab now explicitly requests Fit, unlike a resize.
    window.tabs.setCurrentWidget(window.preview_tab)
    settle()
    window.tabs.setCurrentWidget(window.diag_tab)
    settle()
    assert_map_fitted(canvas)
    window.diag_box.setCurrentIndex(window.diag_box.findData("maps/consensus_sample_count.npy"))
    settle()
    assert_map_fitted(canvas)
    window.tabs.setCurrentWidget(window.preview_tab)
    window.load_package(str(window.model.root))
    settle()
    window.tabs.setCurrentWidget(window.diag_tab)
    settle()
    assert_map_fitted(canvas)


def test_every_menu_choice_explains_map_and_updates_legend(window, monkeypatch):
    # The genuine gallery package predates the optional score/status maps. Supply only those
    # missing display arrays in memory; this does not manufacture a verified scientific package.
    arrays = {spec.path: window.model.map(spec.path) for spec in DIAGNOSTIC_MAPS}
    for spec in DIAGNOSTIC_MAPS:
        if arrays[spec.path] is None:
            arrays[spec.path] = np.array([[c.value for c in spec.categories]] if spec.categories else [[0., 1., 2.]])
    monkeypatch.setattr(window.model, "map", arrays.get)
    for i, spec in enumerate(DIAGNOSTIC_MAPS):
        window.diag_box.setCurrentIndex(i)
        assert window.diag_box.itemText(i) == spec.menu_text
        assert ": " in spec.menu_text
        assert window.diag_description.text() == spec.guide
        assert spec.menu_text not in window.diag_description.text()
        assert window.diag_box.accessibleDescription() == spec.menu_text
        text = legend_text(window)
        if spec.categories:
            assert "Category key" in text
            assert all(c.label in text for c in spec.categories)
            assert not window.diag_legend.bar.isVisible()
        else:
            # Some genuine gallery maps have no values; their explanation must still be explicit.
            assert "Color scale" in text or "No finite values" in text or "unavailable" in text


def test_scale_reports_actual_range_clipping_missing_and_units(window, monkeypatch):
    arr = np.arange(101, dtype=np.float32).reshape(1, 101)
    arr[0, 50] = np.nan
    monkeypatch.setattr(window.model, "map", lambda _path: arr)
    window.diag_box.setCurrentIndex(window.diag_box.findData("maps/selection_margin.npy"))
    assert "≤ 0.99" in window.diag_legend.low.text()
    assert "≥ 99.01" in window.diag_legend.high.text()
    assert "score units" in legend_text(window)
    assert "1st–99th percentiles" in window.diag_legend.note.toolTip()
    assert window.diag_legend.note.accessibleDescription() == window.diag_legend.note.toolTip()
    assert "Full range: 0 to 100" in legend_text(window)
    assert "Fewer than two eligible scored sources" in window.diag_legend.key_layout.itemAt(0).widget().toolTip()
    bar = window.diag_legend.bar.pixmap().toImage()
    assert bar.pixelColor(0, 0).getRgb()[:3] == tuple(VIRIDIS[0])
    assert bar.pixelColor(255, 0).getRgb()[:3] == tuple(VIRIDIS[-1])


@pytest.mark.parametrize("arr, expected", [
    (np.full((2, 2), 3, np.float32), "All finite pixels = 3"),
    (np.full((2, 2), np.nan, np.float32), "No finite values"),
    (np.pad(np.ones((1, 1), np.float32), ((0, 99), (0, 99))), "Nearly uniform display scale"),
])
def test_constant_undefined_and_collapsed_ranges_do_not_show_misleading_ramp(window, monkeypatch, arr, expected):
    monkeypatch.setattr(window.model, "map", lambda _path: arr)
    window.diag_box.setCurrentIndex(0)
    window._show_diag()
    assert expected in legend_text(window)
    assert not window.diag_legend.bar.isVisible()


def test_missing_map_clears_previous_image_and_scale(window, monkeypatch):
    assert not window.diag_canvas._base.pixmap().isNull()
    monkeypatch.setattr(window.model, "map", lambda _path: None)
    window.diag_box.setCurrentIndex(4)
    assert window.diag_canvas._base.pixmap().isNull()
    assert "unavailable" in legend_text(window)
    assert not window.diag_legend.bar.isVisible()


def test_popup_wraps_and_remains_keyboard_selectable_at_compact_size(window):
    window.resize(900, 480)
    for _ in range(12):
        QApplication.processEvents()
    box = window.diag_box
    window.design_host.ensureWidgetVisible(box)
    box.setFocus()
    box.showPopup()
    QTest.qWait(40)
    view = box.view()
    assert view.wordWrap() and view.textElideMode() == Qt.TextElideMode.ElideNone
    assert view.window().width() <= window.screen().availableGeometry().width()
    assert view.window().height() <= sum(view.sizeHintForRow(i) for i in range(box.count())) + 12
    assert max(view.sizeHintForRow(i) for i in range(box.count())) > box.fontMetrics().height() * 2
    QTest.keyClick(view, Qt.Key.Key_Down)
    QTest.keyClick(view, Qt.Key.Key_Return)
    assert box.currentIndex() == 1 and BY_PATH[box.currentData()].guide in window.diag_description.text()
    assert window.width() == 900


def test_enlarged_diagnostics_scroll_instead_of_clipping_reading_guide(window, monkeypatch):
    app = QApplication.instance()
    original = QFont(app.font())
    larger = QFont(original)
    larger.setPointSizeF(max(11, original.pointSizeF()) * 1.5)
    monkeypatch.setattr(window.model, "map", lambda _path: np.arange(100, dtype=np.float32).reshape(10, 10))
    try:
        app.setFont(larger)
        window.diag_box.setCurrentIndex(4)
        for width, height in ((1600, 950), (900, 480)):
            window.resize(width, height)
            for _ in range(20):
                app.processEvents()
            for label in [window.diag_description, *window.diag_legend.findChildren(QLabel)]:
                if label.isVisibleTo(window.diag_tab) and label.text() and label.wordWrap():
                    assert label.height() >= label.heightForWidth(label.width()), label.text()
            assert window.design_host.horizontalScrollBar().maximum() == 0
            assert window.diag_canvas.height() >= 240
            assert_map_fitted(window.diag_canvas)
    finally:
        app.setFont(original)
