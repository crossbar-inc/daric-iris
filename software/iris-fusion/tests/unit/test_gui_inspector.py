"""Pixel inspector, flicker and layout fit (r3 §15.1, §15.2; owner feedback round 2, 2026-10-06).

The owner found the inspector and "Flicker through sources" blank: both stay empty until a pixel is chosen, and nothing
said so. The inspector now starts on the valid pixel nearest the centre of the composite, a real mouse click on an image
tab moves it, and flicker steps the original-frame view through every source at that spot. Layout checks: the window
fits a 1280-px-wide screen and the ROI fields of the advanced dialog show five-digit coordinates whole.
"""

import os
import subprocess
import sys
import time

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from iris_core.orchestrator import run_auto  # noqa: E402
from iris_testkit.chipclip import black, chip_frames, write_clip  # noqa: E402

SHIFTS = [(0, 0), (3, -2), (-4, 1), (2, 3), (-1, -4), (5, 2)]


@pytest.fixture(scope="module")
def pkg(tmp_path_factory):
    d = tmp_path_factory.mktemp("inspector")
    clip = write_clip(d / "chip.mp4", [black()] + chip_frames(SHIFTS, gains=[1.0, 0.9, 1.1, 0.95, 1.05, 0.85]))
    res = run_auto(clip, d / "auto")
    assert res.status["job_status"] == "complete"
    return res.path


@pytest.fixture
def window(monkeypatch, tmp_path):
    from PySide6.QtWidgets import QApplication

    import iris_gui.main_window as mw

    app = QApplication.instance() or QApplication([])
    for name in ("information", "warning", "critical"):
        monkeypatch.setattr(mw.QMessageBox, name, staticmethod(lambda *a, **k: None))
    win = mw.MainWindow()
    win._quiet = True
    win.set_output(str(tmp_path / "gui_out"))
    win.resize(1600, 950)
    win.show()
    app.processEvents()
    yield win
    win.close()
    app.processEvents()


def _crop(panel) -> bytes:
    img = panel.canvas._base.pixmap().toImage()
    return bytes(img.constBits())


def test_inspector_starts_on_the_centre_pixel(window, pkg):
    panel = window.source_panel
    assert "Click a pixel" in panel.info.toPlainText()  # before a package: says what to do, not blank
    window.load_package(str(pkg))
    text = panel.info.toPlainText()
    assert "Showing the centre of the image" in text and "Best-region composite, pixel" in text
    sm = window.model.slot_map("best_region")
    x, y = panel.xy
    assert sm[y, x] != 65535  # a valid pixel near the centre
    lk = window.model.lookup("best_region", x, y)
    assert f"({lk.source_x}, {lk.source_y})" in text and "Margin over next-best source" in text and "Local support" in text
    assert not panel.canvas._base.pixmap().isNull()  # the original-frame crop is drawn
    assert panel.frame_box.currentData() == lk.slot  # showing the frame that supplied the pixel


def test_a_mouse_click_on_an_image_tab_moves_the_inspector(window, pkg):
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    window.load_package(str(pkg))
    tab = window.product_tabs["consensus"]
    window.select_product("consensus")
    QApplication.processEvents()
    tab.canvas.fit()
    QApplication.processEvents()
    sm = window.model.slot_map("consensus")
    ys, xs = np.nonzero(sm != 65535)
    i = len(xs) // 3
    x, y = int(xs[i]), int(ys[i])
    p = tab.canvas.mapFromScene(QPointF(x + 0.5, y + 0.5))
    QTest.mouseClick(tab.canvas.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(p.x(), p.y()))
    QApplication.processEvents()
    cx, cy = window.source_panel.xy
    assert abs(cx - x) <= 2 and abs(cy - y) <= 2  # the clicked pixel (within the fitted zoom's rounding)
    text = window.source_panel.info.toPlainText()
    assert f"Consensus — Default, pixel ({cx}, {cy})" in text and "Showing the centre" not in text
    lk = window.model.lookup("consensus", cx, cy)
    assert f"({lk.source_x}, {lk.source_y})" in text  # the supplying frame's own coordinate
    assert window.source_panel.frame_box.currentData() == lk.slot


def _gray(pixmap) -> np.ndarray:
    from PySide6.QtGui import QImage

    img = pixmap.toImage().convertToFormat(QImage.Format.Format_Grayscale8)
    w, h, bpl = img.width(), img.height(), img.bytesPerLine()
    return np.frombuffer(img.constBits(), np.uint8, h * bpl).reshape(h, bpl)[:, :w].copy()


def test_a_click_marks_the_selected_pixel_on_every_image(window, pkg):
    """Owner feedback round 3: a click must show which pixel is selected, and the inspector must say it is one pixel and
    which area its original-frame picture shows."""
    from PySide6.QtCore import QPoint, QPointF, QRectF, Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    from iris_gui.main_window import CONTEXT_RADIUS

    window.load_package(str(pkg))
    assert window.product_tabs["best_region"].canvas.marked == window.source_panel.xy  # the centre pixel, from the start
    tab = window.product_tabs["consensus"]
    window.select_product("consensus")
    QApplication.processEvents()
    tab.canvas.fit()
    QApplication.processEvents()
    sm = window.model.slot_map("consensus")
    ys, xs = np.nonzero(sm != 65535)
    i = len(xs) // 4
    p = tab.canvas.mapFromScene(QPointF(int(xs[i]) + 0.5, int(ys[i]) + 0.5))
    QTest.mouseClick(tab.canvas.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(p.x(), p.y()))
    QApplication.processEvents()
    cx, cy = window.source_panel.xy
    assert all(c.marked == (cx, cy) for c in window._output_canvases())  # every image tab, enhancements, processed
    _halo, cross, px, square = tab.canvas._marker
    r = CONTEXT_RADIUS
    assert cross.isVisible() and px.isVisible() and px.rect() == QRectF(cx, cy, 1, 1)  # exactly one pixel
    assert square.isVisible() and square.rect() == QRectF(cx - r, cy - r, 2 * r + 1, 2 * r + 1)
    text = window.source_panel.info.toPlainText()
    assert "Selected pixel" in text and "magenta cross" in text
    sp = window.source_panel
    lk = window.model.lookup("consensus", cx, cy)
    assert f"{2 * r + 1} × {2 * r + 1} source pixels" in sp.caption.text()
    assert "dashed square" in sp.caption.toolTip()
    mx, my = sp.canvas.marked  # the marker in the original-frame picture sits on the supplying sample
    assert _gray(sp.canvas._base.pixmap())[my, mx] == lk.source_value == lk.value
    window._clicked("consensus", window.model.geometry["width"] + 5, 0)  # outside the output field: no marker
    assert tab.canvas.marked is None and not cross.isVisible()


def test_flicker_steps_through_every_source(window, pkg):
    from PySide6.QtWidgets import QApplication

    window.load_package(str(pkg))
    panel = window.source_panel
    n = panel.frame_box.count()
    assert n >= 3
    seen, crops = {panel.frame_box.currentIndex()}, {_crop(panel)}
    panel.flicker.setChecked(True)
    assert panel.timer.isActive()
    t0 = time.time()
    while len(seen) < n and time.time() - t0 < 20:  # about 0.6 s per step
        QApplication.processEvents()
        time.sleep(0.02)
        if panel.frame_box.currentIndex() not in seen:
            seen.add(panel.frame_box.currentIndex())
            crops.add(_crop(panel))
    panel.flicker.setChecked(False)
    assert not panel.timer.isActive()
    assert len(seen) == n  # every source frame was shown at the same spot
    assert len(crops) > 1  # and the original-frame view changed with it


@pytest.mark.skipif(sys.platform != "win32", reason="measured with the Windows platform's own fonts")
def test_window_fits_a_1280_px_screen(tmp_path):
    """Measured on the real Windows platform (never shown), because the offscreen test platform has no font database
    and its fallback font is far wider than Segoe UI."""
    code = ("import sys\n"
            "from PySide6.QtCore import QSettings, Qt\n"
            "from PySide6.QtWidgets import QApplication\n"
            "QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, sys.argv[1])\n"
            "app = QApplication([])\n"
            "from iris_gui.main_window import MainWindow\n"
            "w = MainWindow()\n"
            "w.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)\n"
            "w.show()\n"
            "app.processEvents()\n"
            "print(w.minimumSizeHint().width())\n")
    env = {k: v for k, v in os.environ.items() if k != "QT_QPA_PLATFORM"}
    r = subprocess.run([sys.executable, "-c", code, str(tmp_path)], capture_output=True, text=True, env=env, timeout=180)
    assert r.returncode == 0, r.stderr[-800:]
    assert int(r.stdout.strip().splitlines()[-1]) <= 1280


def test_roi_fields_show_five_digit_coordinates(tmp_path):
    from PySide6.QtWidgets import QApplication, QLineEdit

    from iris_gui.advanced import AdvancedPanel

    app = QApplication.instance() or QApplication([])
    dlg = AdvancedPanel()
    frames = [{"ordinal": i, "time_ms": 500.0 * i, "role": "source"} for i in range(4)]
    dlg.load(frames, 1, (7680, 4320), [118, 38, 7654, 4300], None)
    for s, v in zip(dlg.roi, (7000, 4000, 7680, 4320), strict=True):  # the largest frames a build accepts
        s.setValue(v)
    dlg.show()
    app.processEvents()
    try:
        for s in dlg.roi:
            edit = s.findChild(QLineEdit)
            assert edit.width() >= edit.fontMetrics().horizontalAdvance("88888") + 4, (s.value(), edit.width())
    finally:
        dlg.close()
        app.processEvents()


def test_tests_never_write_the_users_application_settings(window, _isolated_app_settings):
    from pathlib import Path

    assert _isolated_app_settings is not None
    assert Path(window.settings.fileName()).is_relative_to(_isolated_app_settings)


def test_long_paths_wrap_instead_of_widening_the_run_panel(window, tmp_path):
    long_dir = tmp_path / ("a_very_long_folder_name_without_any_spaces_" * 3) / "out"
    window.set_output(str(long_dir))
    assert window.output_label.toolTip() == str(long_dir)
    assert window.output_label.accessibleDescription() == str(long_dir)
    assert len(window.output_label.text()) < len(str(long_dir))
    assert window.output_label.minimumSizeHint().width() < 300  # it can wrap at the path separators
