"""Regression for fixed-size cursor dirty regions under zoom (no forced grab/repaint)."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtGui import QRegion, QTransform
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from iris_gui.gds_overlay import LinkedCanvas


@pytest.mark.parametrize("zoom", [0.5, 2, 8, 32])
def test_cursor_move_and_hide_repaint_old_screen_footprint(zoom):
    class Canvas(LinkedCanvas):
        def paintEvent(self, event):  # noqa: N802
            self.painted |= event.region()
            super().paintEvent(event)

    app = QApplication.instance() or QApplication([])
    canvas = Canvas()
    canvas.painted = QRegion()
    canvas.resize(420, 360)
    canvas.set_image(np.full((1000, 1000), 110, np.uint8))
    canvas.show()
    canvas.setTransform(QTransform.fromScale(zoom, zoom))
    canvas.centerOn(500, 500)
    QTest.qWait(40)
    try:
        for x, y in [(500, 500), (508, 502), (498, 504), (None, None)]:
            old = QRegion()
            if canvas.marked is not None:
                for item in canvas._marker:
                    if item.isVisible():
                        rect = item.deviceTransform(canvas.viewportTransform()).mapRect(item.boundingRect())
                        old |= QRegion(rect.toAlignedRect().intersected(canvas.viewport().rect()))
            canvas.painted = QRegion()
            canvas.set_marker(x, y)
            QTest.qWait(40)
            app.processEvents()
            assert old.subtracted(canvas.painted).isEmpty(), (zoom, old.boundingRect(), canvas.painted.boundingRect())
            # The regression mechanism: no transformed minimal-region clipping is
            # allowed to omit any previous crosshair fragments.
            assert QRegion(canvas.viewport().rect()).subtracted(canvas.painted).isEmpty()
    finally:
        canvas.close()
