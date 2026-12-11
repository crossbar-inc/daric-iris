"""IRIS-040 DP-04: short dialogs, extrema, unchanged constraints and reachable actions."""

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import QPoint
from PySide6.QtGui import QFontDatabase, QFontMetricsF
from PySide6.QtWidgets import QApplication, QPushButton, QStyle, QStyleOptionFrame

from iris_gui.advanced import AdvancedPanel
from iris_gui.viewing_aid import AdjustPanel


def settle(app):
    for _ in range(10):
        app.processEvents()


@pytest.fixture(scope="module", autouse=True)
def reference_font():
    app = QApplication.instance() or QApplication([])
    font_id = -1
    # Windows' offscreen plugin starts with no fonts at all: every missing glyph is a square
    # one em wide, so it cannot represent the reference typography or meaningful fit checks.
    if not QFontDatabase.families():
        path = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts/segoeui.ttf"
        assert path.is_file(), "geometry tests require a real reference font"
        font_id = QFontDatabase.addApplicationFont(str(path))
        assert font_id >= 0
    yield app
    if font_id >= 0:
        QFontDatabase.removeApplicationFont(font_id)


@pytest.mark.parametrize("font_size", [11.25, 16.875])
def test_advanced_extrema_actions_and_constraints_fit_a_short_dialog(font_size):
    app = QApplication.instance() or QApplication([])
    panel = AdvancedPanel()
    font = panel.font()
    font.setPointSizeF(font_size)
    panel.setFont(font)
    panel.load([{"ordinal": 1, "time_ms": 1000, "role": "reference"}], 1, (12000, 1000), None, None)
    panel.set_roi([0, 0, 12000, 1000], 1)
    panel.time_on.setChecked(True)
    panel.t1.setValue(1e7)
    expected = {"roi": [0, 0, 12000, 1000], "roi_frame": 1, "time_interval_ms": [1000.0, 1e10]}
    panel.show()
    for width in (900, 460, 900):
        panel.resize(width, 480)
        settle(app)
        assert panel.size().toTuple() == (width, 480)
        assert panel.constraints() == expected
        assert panel.scroll.horizontalScrollBar().maximum() == 0
        assert panel.scroll.verticalScrollBar().maximum() > 0
        for spin in [*panel.roi, panel.t0, panel.t1]:
            option = QStyleOptionFrame()
            spin.lineEdit().initStyleOption(option)
            inner = spin.lineEdit().style().subElementRect(QStyle.SubElement.SE_LineEditContents, option, spin.lineEdit())
            assert QFontMetricsF(spin.font(), spin).horizontalAdvance(spin.text()) <= inner.width() - 4
        for button in panel.findChildren(QPushButton):
            if button.text() in ("Rerun with constraints", "Clear (fully automatic)", "Close"):
                assert button.mapTo(panel, QPoint(0, button.height())).y() <= panel.height()
    submitted = []
    panel.rerun_requested.connect(submitted.append)
    buttons = {b.text(): b for b in panel.findChildren(QPushButton)}
    buttons["Rerun with constraints"].click()
    assert submitted == [expected]
    buttons["Clear (fully automatic)"].click()
    assert panel.constraints() == {} and submitted == [expected]
    buttons["Close"].click()
    assert not panel.isVisible() and submitted == [expected]


def test_adjust_activity_and_actions_stay_outside_the_settings_scroller():
    app = QApplication.instance() or QApplication([])
    panel = AdjustPanel()
    panel.controls.set_values({"gamma": 4, "clahe": {"clip_limit": 4, "tile_px": 512},
                               "unsharp": {"amount": 4, "sigma": 8, "threshold": 0.05}, "advanced": True})
    panel.show_activity("Preview: working on generated data", 2, 6)
    panel.set_status("This preview is unsaved; source samples remain unchanged.", warning=True)
    panel.resize(360, 480)
    panel.show()
    settle(app)
    assert panel.scroll.verticalScrollBar().maximum() > 0
    assert panel.activity.parentWidget() is panel and panel.save_btn.parentWidget() is panel
    assert panel.activity.geometry().bottom() < panel.scroll.geometry().top()
    assert panel.save_btn.geometry().top() > panel.scroll.geometry().bottom()
    assert panel.status.geometry().bottom() < panel.height()
    before = panel.params()
    panel.scroll.verticalScrollBar().setValue(panel.scroll.verticalScrollBar().maximum())
    settle(app)
    assert panel.params() == before and panel.activity.isVisible() and panel.save_btn.isVisible()
    panel.close()
