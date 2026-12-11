"""IRIS-082: workflow navigation is presentation, with reachable actions and preserved data."""

import hashlib
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLabel, QToolButton

from iris_gui.main_window import MainWindow
from iris_gui.theme import ensure_theme
from iris_testkit.gui_gallery import build_gallery_package


def settle():
    for _ in range(16):
        QApplication.processEvents()


@pytest.fixture
def window():
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    window._quiet = True
    window.resize(1600, 900)
    window.show()
    settle()
    yield window
    window.close()
    app.processEvents()


@pytest.fixture(scope="module")
def package(tmp_path_factory):
    return build_gallery_package(tmp_path_factory.mktemp("workflow"))[0]


def test_startup_guides_run_and_past_results_open_from_results(window):
    assert window.workflow.tab_bar.count() == 1
    assert window.tabs.currentWidget() is window.preview_tab
    assert window.preview_welcome.isVisible()
    assert not window.preview_canvas.isVisible() and not window.source_panel.isVisible()
    assert window.open_package_btn.isVisible() and window.run_btn.isVisible()
    assert not window.export_btn.isEnabled()
    bar = window.workflow.tab_bar
    assert [bar.tabText(i) for i in range(bar.count())] == ["Run && Results"]
    assert bar.parentWidget() is window.run_panel
    assert bar.geometry().bottom() < window.left_panel.geometry().top()
    bar.setFocus()
    QTest.keyClick(bar, Qt.Key.Key_Right)
    settle()
    assert bar.currentIndex() == 0
    assert window.open_package_btn.isVisible() and window.run_btn.isVisible()


def test_image_tabs_return_from_gds_and_restore_attached_workflow(window, package, monkeypatch):
    window.load_package(str(package))
    window.tabs.setCurrentWidget(window.gds_tab)
    settle()
    calls = []
    monkeypatch.setattr(window.client, "start", lambda *a, **kw: calls.append((a, kw)))
    bar = window.workflow.tab_bar
    assert not bar.isVisible() and not window.run_panel.isVisible()
    image_bar = window.tabs.tabBar()
    QTest.mouseClick(image_bar, Qt.MouseButton.LeftButton,
                     pos=image_bar.tabRect(window.tabs.indexOf(window.preview_tab)).center())
    settle()
    assert window.run_panel.isVisible() and bar.isVisible()
    QTest.mouseClick(bar, Qt.MouseButton.LeftButton, pos=bar.tabRect(0).center())
    settle()
    assert window.tabs.currentWidget() is window.preview_tab
    assert window.open_package_btn.isVisible()
    assert not calls


def test_single_wordmark_is_in_the_menu_bar_top_right(window):
    wordmarks = [label for label in window.findChildren(QLabel) if label.text() == "IRIS FUSION"]
    assert not wordmarks
    assert not window.branding.pixmap().isNull()
    assert window.branding.accessibleName() == "Crossbar Inc."
    from iris_gui.branding import ASSETS
    assert hashlib.sha256((ASSETS / "crossbar.png").read_bytes()).hexdigest() == (
        "ffd0597e74f5ce5480b0c14bcfc2464f14bbd209060dec656646f79abfd76a1c")
    assert window.menuBar().cornerWidget(Qt.Corner.TopRightCorner) is window.branding
    assert window.branding.isVisible() and window.branding.mapTo(window, QPoint()).x() > window.width() / 2
    assert not any(label.text() in {"IRIS Fusion", "Image fusion & inspection"} for label in window.findChildren(QLabel))


def test_menu_and_helpers_use_readable_inherited_fonts(window):
    assert window.font().pointSizeF() >= 12
    assert window.menuBar().font().pointSizeF() == window.font().pointSizeF()
    assert window.menuBar().actions()[0].menu().font().pointSizeF() == window.font().pointSizeF()
    hint = window.source_path
    assert not any(label.text() == "Choose a recording or a collection of PNG images." for label in window.findChildren(QLabel))
    assert hint.font().pointSizeF() >= 11
    assert window.source_panel.info.font().pointSizeF() == window.font().pointSizeF() - 1
    assert len({control.height() for control in window.gds_tab._height_controls}) == 1
    original = window.font()
    enlarged = window.font()
    enlarged.setPointSizeF(18)
    try:
        window.setFont(enlarged)
        settle()
        assert window.menuBar().font().pointSizeF() == 18
        assert window.menuBar().actions()[0].menu().font().pointSizeF() == 18
        assert hint.font().pointSizeF() == 17
        assert window.source_panel.info.font().pointSizeF() == 17
        heights = {control.height() for control in window.gds_tab._height_controls}
        assert len(heights) == 1 and min(heights) >= window.gds_tab.x_offset.sizeHint().height()
    finally:
        window.setFont(original)
        settle()


def test_review_navigation_preserves_image_state_and_files(window, package, monkeypatch):
    before = {p.relative_to(package): hashlib.sha256(p.read_bytes()).hexdigest() for p in package.rglob("*") if p.is_file()}
    window.load_package(str(package))
    settle()
    assert window.status_box.isVisible()
    tab = window.product_tabs["best_region"]
    window.tabs.setCurrentWidget(tab)
    settle()
    window._clicked("best_region", 150, 100)
    tab.canvas.native()
    tab.canvas.scale(2, 2)
    tab.adjust.controls.set_values({"gamma": 1.75})
    transform, selection = tab.canvas.transform(), window.source_panel.xy
    submissions = []
    monkeypatch.setattr(window.client, "start", lambda *a, **kw: submissions.append((a, kw)))
    for value in (0, 9999, 0, 9999):
        window.left_panel.verticalScrollBar().setValue(value)
        bar = window.workflow.tab_bar
        QTest.mouseClick(bar, Qt.MouseButton.LeftButton, pos=bar.tabRect(0).center())
        settle()
        assert window.source_panel.xy == selection and tab.canvas.transform() == transform
        assert tab.adjust.controls.gamma.value() == 1.75
    assert not submissions
    assert before == {p.relative_to(package): hashlib.sha256(p.read_bytes()).hexdigest() for p in package.rglob("*") if p.is_file()}


def test_footer_stays_outside_scrolling_form_and_compact_uses_outer_scroll(window):
    window.set_output("C:/Synthetic/" + "a-long-result-destination/" * 12)
    settle()
    assert window.run_btn.mapTo(window, QPoint()).y() + window.run_btn.height() <= window.height()
    before = window.run_btn.mapTo(window, QPoint())
    window.left_panel.verticalScrollBar().setValue(window.left_panel.verticalScrollBar().maximum())
    settle()
    assert window.run_btn.mapTo(window, QPoint()) == before
    window.resize(900, 480)
    settle()
    assert window.width() == 900 and window.height() == 480
    assert window.left_panel.verticalScrollBar().maximum() == 0
    assert window.design_host.verticalScrollBar().maximum() > 0
    window.design_host.ensureWidgetVisible(window.run_btn)
    settle()
    pos = window.run_btn.mapTo(window.design_host.viewport(), QPoint())
    assert 0 <= pos.y() < window.design_host.viewport().height()


def test_gds_controls_stay_visible_without_changing_parameters_or_starting_jobs(window, monkeypatch):
    tab = window.gds_tab
    window.tabs.setCurrentWidget(tab)
    settle()
    assert tab.placement_tools.isVisible() and tab.appearance_tools.isVisible()
    assert tab.canvases[0].viewport().height() >= 240
    calls = []
    monkeypatch.setattr(tab.jobs, "submit", lambda *a, **kw: calls.append((a, kw)))
    values = tab.x_offset.value(), tab.rotation.value(), tab.size_percent.value(), tab.opacity.value()
    for width in (1100, 1440, 1600):
        window.resize(width, 900)
        settle()
        assert all(control.isVisible() for control in (tab.x_offset, tab.y_offset, tab.rotation,
                   tab.size_percent, tab.flip, tab.flip_vertical, tab.reset_layout_button, tab.layer, tab.opacity))
    assert values == (tab.x_offset.value(), tab.rotation.value(), tab.size_percent.value(), tab.opacity.value())
    assert not calls


def test_window_theme_has_native_high_contrast_fallback(window, monkeypatch):
    theme = ensure_theme()
    palette = QApplication.palette()
    for mode in ("light", "dark", "high-contrast", "light"):
        monkeypatch.setattr(theme, "appearance", lambda m=mode: m)
        theme.refresh()
        settle()
        assert QApplication.palette() == palette
        assert bool(window.styleSheet()) == (mode != "high-contrast")
        assert bool(window.gds_tab.styleSheet()) == (mode != "high-contrast")
        for menu in (window.menuBar(), window.menuBar().actions()[0].menu()):
            assert bool(menu.styleSheet()) == (mode != "high-contrast")
            assert menu.font().pointSizeF() == window.font().pointSizeF()
        assert window.workflow.tab_bar.count() == 1


def test_tool_groups_use_available_width_and_wrap_only_when_constrained(window, package):
    window.load_package(str(package))
    tab = window.product_tabs["best_region"]
    window.tabs.setCurrentWidget(tab)
    settle()
    for button in (tab.compare, tab.unprocessed):
        assert button.width() >= button.sizeHint().width()
        assert button.height() <= max(36, button.fontMetrics().height() + 12)
    for width in (1600, 900):
        window.resize(width, 900)
        settle()
        for control in (tab.compare, tab.unprocessed, tab.overlay):
            parent = control.parentWidget()
            assert parent.rect().contains(control.geometry())
            assert control.height() >= control.heightForWidth(control.width())


@pytest.mark.parametrize("font_scope", ["application", "window"])
def test_large_text_tab_overflow_keeps_native_arrows_and_pointer_navigation(window, monkeypatch, font_scope):
    theme = ensure_theme()
    monkeypatch.setattr(theme, "appearance", lambda: "light")
    theme.refresh()
    font_owner = QApplication.instance() if font_scope == "application" else window
    original = font_owner.font()
    font = font_owner.font()
    font.setPointSizeF(17)
    try:
        # Both OS/application font changes and window-local changes must reach
        # styled descendants; otherwise the tab bar silently remains at 11 pt.
        font_owner.setFont(font)
        window.resize(900, 600)
        window.tabs.setCurrentWidget(window.diag_tab)
        settle()
        bar = window.tabs.tabBar()
        assert window.width() == 900
        assert window.font().pointSizeF() == bar.font().pointSizeF() == 17
        assert sum(bar.tabRect(i).width() for i in range(bar.count())) > bar.width()
        arrows = [b for b in bar.findChildren(QToolButton) if b.isVisible() and b.isEnabled()]
        assert arrows
        assert all(b.objectName() not in {"irisDisclosure", "overlaySwatch"} for b in arrows)
        before = bar.tabRect(0).x()
        left = next(b for b in arrows if b.arrowType() == Qt.ArrowType.LeftArrow)
        QTest.mouseClick(left, Qt.MouseButton.LeftButton)
        settle()
        assert bar.tabRect(0).x() > before
    finally:
        font_owner.setFont(original)
        settle()
