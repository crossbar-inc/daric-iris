"""IRIS-040 DP-02: deterministic budgets, persistent reflow and editing preservation."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from iris_gui.layout_policy import Budget, Placement, choose_placement
from iris_gui.main_window import MainWindow
from iris_testkit.gui_gallery import build_gallery_package


def settle(app):
    for _ in range(12):
        app.processEvents()


def test_width_budgets_shrink_immediately_and_expand_with_spare_room():
    b = Budget()
    wide = b.run + b.inspector + b.canvas + 2 * b.gap
    assert choose_placement(wide, 900, False).mode == "wide"
    smaller = choose_placement(wide - 1, 900, False, Placement("wide", False, False))
    assert smaller.mode == "balanced"
    assert choose_placement(wide + 23, 900, False, smaller).mode == "balanced"
    assert choose_placement(wide + 24, 900, False, smaller).mode == "wide"
    assert choose_placement(900, 480, True).scroll_forms
    assert choose_placement(1600, 480, False).scroll_forms  # independent height fallback
    assert choose_placement(900, 900, True).adjust_below


@pytest.fixture(scope="module")
def package(tmp_path_factory):
    return build_gallery_package(tmp_path_factory.mktemp("reflow"))[0]


@pytest.fixture
def window(package, monkeypatch):
    app = QApplication.instance() or QApplication([])
    w = MainWindow()
    w._quiet = True
    w.load_package(str(package))
    w.show()
    settle(app)
    yield w
    w.close()
    settle(app)


def test_reflow_preserves_product_view_settings_coordinates_and_transform(window, monkeypatch):
    app = QApplication.instance()
    tab = window.product_tabs["consensus"]
    window.select_product(tab.name)
    tab.adjust_btn.setChecked(True)
    tab.adjust.controls.set_values({"gamma": 1.75})
    window._clicked("consensus", 150, 100)
    tab.canvas.native()
    tab.canvas.scale(2, 2)
    settle(app)
    matrix = tab.canvas.transform()
    selected = window.source_panel.xy
    params = tab.adjust.params()
    identity = id(tab)
    changes = []
    monkeypatch.setattr(window, "_adj_changed", lambda key: changes.append(key))
    for width, height in ((1600, 900), (1280, 720), (900, 480), (1600, 900), (900, 480)):
        window.resize(width, height)
        settle(app)
        assert window.width() == width and window.height() == height
        assert window.consensus_panel.current_panel is tab and id(tab) == identity
        assert tab.adjust.params() == params and window.source_panel.xy == selected
        assert tab.canvas.transform() == matrix and tab.canvas.marked == selected
        assert tab.canvas.viewport().height() >= 240
    assert not changes
    assert window.left_panel.verticalScrollBar().maximum() == 0
    assert tab.adjust.scroll.verticalScrollBar().maximum() == 0
    assert window.design_host.verticalScrollBar().maximum() > 0


def test_uncommitted_numeric_edit_is_not_committed_by_reflow(window, monkeypatch):
    app = QApplication.instance()
    tab = window.product_tabs["consensus"]
    window.select_product(tab.name)
    tab.adjust_btn.setChecked(True)
    window.resize(1800, 900)
    settle(app)
    edit = tab.adjust.controls.gamma.box
    edit.setFocus()
    edit.lineEdit().selectAll()
    changes = []
    monkeypatch.setattr(window, "_adj_changed", lambda key: changes.append(key))
    QTest.keyClicks(edit.lineEdit(), "1.75")
    before = edit.value()
    old_mode = window.design_host.placement
    window.resize(900, 480)
    settle(app)
    assert edit.hasFocus() and edit.value() == before and not changes
    assert window.design_host.placement == old_mode
    QTest.keyClick(edit.lineEdit(), Qt.Key.Key_Return)
    QTest.qWait(100)
    settle(app)
    assert edit.value() == 1.75 and len(changes) == 1
    assert window.design_host.placement.mode == "compact"


def test_hidden_expanded_adjust_does_not_determine_visible_page_height(window):
    app = QApplication.instance()
    ref = window.product_tabs["consensus"]
    window.select_product(ref.name)
    ref.adjust_btn.setChecked(True)
    ref.adjust.controls.set_values({"gamma": 4, "clahe": {"clip_limit": 4, "tile_px": 512},
                                    "unsharp": {"amount": 4, "sigma": 8, "threshold": 0.05}, "advanced": True})
    window.resize(900, 480)
    settle(app)
    expanded_height = window.tabs.minimumHeight()
    window.tabs.setCurrentWidget(window.product_tabs["best_region"])
    settle(app)
    assert window.tabs.minimumHeight() < expanded_height
    assert ref.adjust.controls.advanced.isChecked()


def test_comparison_release_and_flicker_survive_reflow_without_package_writes(window):
    import hashlib

    app = QApplication.instance()
    tab = window.product_tabs["best_region"]
    window.tabs.setCurrentWidget(tab)
    window.resize(1800, 900)
    settle(app)
    original = {p.relative_to(window.model.root): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in window.model.root.rglob("*") if p.is_file()}
    mode = window.design_host.placement
    tab.compare.setFocus()
    QTest.keyPress(tab.compare, Qt.Key.Key_Space)
    window.resize(900, 480)
    settle(app)
    assert tab.compare.isDown() and window.design_host.placement == mode
    QTest.keyRelease(tab.compare, Qt.Key.Key_Space)
    QTest.qWait(100)
    settle(app)
    assert not tab.compare.isDown() and window.design_host.placement.mode == "compact"
    window.source_panel.flicker.setChecked(True)
    window.resize(1600, 900)
    settle(app)
    assert window.source_panel.timer.isActive() and window.source_panel.timer.interval() == 600
    window.source_panel.flicker.setChecked(False)
    assert original == {p.relative_to(window.model.root): hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in window.model.root.rglob("*") if p.is_file()}
