"""Consensus mode navigation must retain each stored product's identity and view state (r3-D10)."""

import os
import shutil

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtCore import QRect, Qt
from PySide6.QtGui import QFont
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QHBoxLayout, QLabel

from iris_core.enhance import ViewParams, create_view
from iris_core.hashing import file_sha256
from iris_gui.consensus_modes import consensus_modes, product_title
from iris_gui.main_window import MainWindow
from iris_testkit.gui_gallery import build_gallery_package

from .test_gui_adjust import _shown, _wait


@pytest.fixture(scope="module")
def package(tmp_path_factory):
    return build_gallery_package(tmp_path_factory.mktemp("consensus-modes"))[0]


@pytest.fixture
def window(package, tmp_path):
    app = QApplication.instance() or QApplication([])
    root = tmp_path / "package"
    shutil.copytree(package, root)
    create_view(root, "group_consensus_g1", ViewParams(gamma=1.4))
    w = MainWindow()
    w._quiet = True
    w.load_package(str(root))
    w.show()
    yield w
    w.close()
    app.processEvents()


def settle():
    for _ in range(15):
        QApplication.processEvents()


def hashes(root):
    return {p.relative_to(root): file_sha256(p) for p in root.rglob("*") if p.is_file()}


def test_sparse_group_ids_become_stable_alternative_numbers():
    products = {"g9": {"name": "g9", "appearance_group": 9, "group_slots": [1, 2, 3]},
                "g4": {"name": "g4", "appearance_group": 4, "group_slots": [4, 5, 6, 7]}}
    modes = consensus_modes(products)
    assert [m.product for m in modes] == ["consensus", "g4", "g9"]
    assert modes[1].menu == "Alternative 1: 4 similar-looking frames"
    assert product_title(products, "g9") == "Consensus — Alternative 2"
    assert all("Group" not in m.menu for m in modes)


def test_initial_labels_diagnostics_default_and_copy(window):
    assert (window.std.text(), window.deep.text()) == ("Standard", "Deep")
    assert "Reference" not in [window.tabs.tabText(i) for i in range(window.tabs.count())]
    assert not hasattr(window.consensus_panel, "description")
    assert window.diag_box.currentIndex() == 0
    assert window.diag_box.currentData() == "maps/appearance_spread.npy"
    from iris_gui.diagnostics import BY_PATH
    assert window.diag_description.text() == BY_PATH[window.diag_box.currentData()].guide
    assert "DN" in window.diag_legend.title.text()
    text = " ".join(label.text() for label in window.findChildren(QLabel))
    assert not any(phrase in text for phrase in ("structure is real", "not evidence", "Provenance is exact"))


@pytest.mark.parametrize("budget", ["standard", "deep"])
def test_keyboard_modes_route_images_pixel_lookup_and_comparison_without_writes(window, budget):
    (window.deep if budget == "deep" else window.std).setChecked(True)
    before = hashes(window.model.root)
    window.select_product("consensus")
    box = window.consensus_panel.mode_box
    assert box.count() == 3
    for i in range(3):
        if i:
            box.setFocus()
            QTest.keyClick(box, Qt.Key.Key_Down)
        settle()
        product = box.currentData()
        tab = window.consensus_panel.current_panel
        assert tab is window.product_tabs[product] and tab.isVisible()
        assert not tab.badge.isVisibleTo(tab)
        assert np.array_equal(_shown(tab.canvas), window.model.image(product))
        window._clicked(product, 150, 100)
        lookup = window.model.lookup(product, 150, 100)
        assert lookup.valid and lookup.value == lookup.source_value
        assert window.source_panel.frame_box.currentData() == lookup.slot
        assert product_title(window.model.products, product) in window.source_panel.info.toPlainText()
        window._hold_compare(product, True)
        assert np.array_equal(_shown(tab.canvas), window.model.image("reference"))
        window._hold_compare(product, False)
        assert np.array_equal(_shown(tab.canvas), window.model.image(product))
    assert before == hashes(window.model.root)


def test_switching_preserves_saved_view_adjust_overlay_and_updates_inspector(window):
    before = hashes(window.model.root)
    window.select_product("group_consensus_g1")
    alternative = window.consensus_panel.current_panel
    alternative.view_box.setCurrentIndex(1)  # genuine saved derivative with the alternative's parent
    assert _wait(lambda: alternative.view is not None)
    assert alternative.badge.isVisibleTo(alternative) and "Processed" in alternative.badge.text()
    saved = _shown(alternative.canvas)
    saved_id = alternative.view_box.currentData()
    params = alternative.adjust.params()
    alternative.overlay.setChecked(True)
    window._clicked(alternative.name, 150, 100)
    window.select_product("consensus")
    default = window.consensus_panel.current_panel
    default.adjust_btn.setChecked(True)
    default.adjust.controls.gamma_on.setChecked(True)
    default.adjust.controls.gamma.setValue(1.8)
    assert _wait(lambda: default.view is not None)
    assert default.badge.isVisibleTo(default) and "Processed" in default.badge.text()
    default_params = default.adjust.params()
    window.select_product(alternative.name)
    assert alternative.view_box.currentData() == saved_id and alternative.adjust.params() == params
    assert np.array_equal(_shown(alternative.canvas), saved) and alternative.overlay.isChecked()
    assert "Consensus — Alternative 2" in window.source_panel.info.toPlainText()
    window._hold_unprocessed(alternative.name, True)
    assert np.array_equal(_shown(alternative.canvas), window.model.image(alternative.name))
    window._hold_unprocessed(alternative.name, False)
    assert np.array_equal(_shown(alternative.canvas), saved)
    window.select_product("consensus")
    assert default.adjust.params() == default_params and default.adjust_btn.isChecked()
    assert default.view_box.currentText() == "Adjusted — not saved"
    assert before == hashes(window.model.root)
    window.load_package(str(window.model.root))
    assert window.consensus_panel.mode_box.currentData() == "consensus"
    assert window.consensus_panel.current_panel.view_box.currentData() == ""
    assert not window.consensus_panel.current_panel.badge.isVisibleTo(window.consensus_panel.current_panel)


def test_enlarged_mode_popup_fits_full_labels_and_stays_on_screen(window):
    box = window.consensus_panel.mode_box
    larger = QFont(box.font())
    larger.setPointSizeF(18)
    box.setFont(larger)
    window.select_product("consensus")
    window.resize(900, 480)
    settle()
    window.design_host.ensureWidgetVisible(box)
    box.showPopup()
    QTest.qWait(80)
    view = box.view()
    assert view.wordWrap() and view.textElideMode() == Qt.TextElideMode.ElideNone
    for i in range(box.count()):
        needed = box.fontMetrics().boundingRect(QRect(0, 0, view.viewport().width() - 24, 10000),
                                                Qt.TextFlag.TextWordWrap, box.itemText(i)).height()
        assert view.sizeHintForRow(i) >= needed + 16
    assert window.screen().availableGeometry().contains(box.view().window().geometry())
    QTest.keyClick(box.view(), Qt.Key.Key_Down)
    QTest.keyClick(box.view(), Qt.Key.Key_Return)
    assert box.currentData() == "group_consensus_g0"


@pytest.mark.parametrize("scale", [1., 1.5])
def test_consensus_host_reflows_active_adjust_and_keeps_mode_chooser_reachable(window, scale):
    app = QApplication.instance()
    original = QFont(app.font())
    larger = QFont(original)
    larger.setPointSizeF(max(11, original.pointSizeF()) * scale)
    try:
        app.setFont(larger)
        for product in ("consensus", "group_consensus_g1"):
            window.select_product(product)
            tab = window.consensus_panel.current_panel
            tab.adjust_btn.setChecked(True)
            for width, height in ((1600, 950), (900, 480)):
                window.resize(width, height)
                settle()
                panel = window.consensus_panel
                assert not hasattr(panel, "description")
                assert window.width() == width and window.design_host.horizontalScrollBar().maximum() == 0
                assert tab.canvas.viewport().height() >= 240
                below = window.design_host.placement.adjust_below
                assert tab.body.direction() == (QHBoxLayout.Direction.TopToBottom if below
                                                else QHBoxLayout.Direction.LeftToRight)
                if width == 900:
                    assert below and tab.adjust.scroll.verticalScrollBar().maximum() == 0
                window.design_host.ensureWidgetVisible(panel.mode_box)
                assert panel.mode_box.isVisible()
    finally:
        app.setFont(original)
