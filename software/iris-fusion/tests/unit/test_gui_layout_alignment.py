"""Experimental workbench: real worker round trip, controls and source-only comparison."""

import os
import time

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from .test_layout_alignment import _points, reference_png  # noqa: E402
from .test_package_verify import _build  # noqa: E402


def test_alignment_gui_worker_reopen_and_display_controls(tmp_path):
    from PySide6.QtWidgets import QApplication

    from iris_gui.layout_alignment import AlignmentWindow

    app = QApplication.instance() or QApplication([])
    run, report = _build(tmp_path)
    assert report["passed"]
    ref = reference_png(tmp_path / "ref.png")
    win = AlignmentWindow()
    win.show()
    win.run.setText(str(run))
    win.reference.setText(str(ref))
    win.output.setText(str(tmp_path / "sessions"))
    win.mode.setCurrentText("landmarks")
    assert not win.pose["scale"].isEnabled()
    for point in _points():
        win.add_row()
        for col, value in enumerate((point.name, *point.reference, *point.source, point.role)):
            win.table.item(win.table.rowCount()-1, col).setText(str(value))
    try:
        win.start_alignment()
        end = time.monotonic()+60
        while win.client.running and time.monotonic() < end:
            app.processEvents()
            time.sleep(.03)
        assert win.record is not None, win.details.toPlainText()
        assert win.record["solution"]["status"] == "provisional_landmark_support"
        assert "Held-out: 2 points, RMS 0.00 px, max 0.00 px" in win.metrics.text()
        assert win.table.item(5, 6).text() == "0.000"
        assert not win.pose["scale"].isEnabled()
        saved = win.session_path
        pix = win.right._base.pixmap()
        assert (pix.width(), pix.height()) == (70, 58)
        win.opacity.setValue(25)
        assert win.right._overlays["reference"].opacity() == .25
        win.display_mode.setCurrentIndex(2)
        assert not win.right._overlays["reference"].isVisible()
        win.rotation.setCurrentIndex(1)
        assert "older preview" in win.status.text()
        win.open_session(str(saved))
        while win.client.running and time.monotonic() < end:
            app.processEvents()
            time.sleep(.03)
        assert win.rotation.currentText() == "0"
        assert "PROVISIONAL LANDMARK SUPPORT" in win.status.text()
        win._reference_click(10, 15)
        win._source_click(20, 25)
        assert win.settings()["landmarks"][-1]["reference"] == [10, 15]
        assert win.settings()["landmarks"][-1]["source"] == [20, 25]
    finally:
        win.close()
        app.processEvents()
