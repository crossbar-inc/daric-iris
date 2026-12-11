"""Inspection UI: real background verification, linked views and parent-aware switching."""

import os
import threading
import time

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from .test_gds_inspection import descriptor, inspection_data  # noqa: E402, F401


def wait(app, tab, seconds=30):
    end = time.monotonic() + seconds
    while (tab.jobs.busy or tab._render_timer.isActive() or tab._actions) and time.monotonic() < end:
        app.processEvents()
        time.sleep(.01)
    app.processEvents()
    assert not tab.jobs.busy and not tab._render_timer.isActive(), tab.status.text()


def test_expanded_panels_preserve_pixels_overlays_and_linked_views(inspection_data, tmp_path):  # noqa: F811
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QPushButton

    from iris_gui.canvas import InspectionCanvas
    from iris_gui.gds_overlay import GdsOverlayTab

    app = QApplication.instance() or QApplication([])
    tab = GdsOverlayTab(state_root=tmp_path / "expanded-state")
    tab.resize(1300, 900)
    tab.show()
    try:
        assert all(not button.isEnabled() for button in tab.expand_buttons)
        tab.set_run(inspection_data[1])
        wait(app, tab)
        tab.load_reference(inspection_data[2])
        wait(app, tab)
        assert tab.line_width.currentData() == 3
        assert tab.reset_layout_button.parentWidget() is tab.save_default_button.parentWidget()
        alignment = tab.alignment
        pixels, valid = tab.image.pixels.copy(), tab.image.valid.copy()
        originals = [tab._view_state(canvas) for canvas in tab.canvases]
        for index, button in enumerate(tab.expand_buttons):
            assert button.isEnabled() and not button.icon().isNull() and button.accessibleName().startswith("Expand")
            assert button.text() == "Expand" and button.toolButtonStyle() == Qt.ToolButtonStyle.ToolButtonTextBesideIcon
            assert "Esc or Close" in button.toolTip()
            button.click()
            app.processEvents()
            dialog = tab._expanded_dialog
            assert dialog is not None and dialog.isMaximized()
            expanded = dialog.findChild(InspectionCanvas)
            QTest.qWait(50)  # Native Windows completes maximization after the initial show event.
            expected = min(expanded.viewport().width() / tab.image.pixels.shape[1],
                           expanded.viewport().height() / tab.image.pixels.shape[0])
            assert .95 < expanded.zoom_factor() / expected <= 1
            source = tab.canvases[index]
            assert expanded._base.pixmap().toImage() == source._base.pixmap().toImage()
            assert expanded._overlays.keys() == source._overlays.keys()
            for name, overlay in source._overlays.items():
                actual = expanded._overlays[name]
                assert actual.pixmap().toImage() == overlay.pixmap().toImage()
                assert actual.isVisible() == overlay.isVisible() and actual.opacity() == overlay.opacity()
            buttons = {b.text(): b for b in dialog.findChildren(QPushButton)}
            buttons["100%"].click()
            assert expanded.transform().m11() == 1
            dialog.showNormal()
            dialog.resize(700, 550)
            QTest.qWait(50)
            assert expanded.transform().m11() == 1
            buttons["Fit"].click()
            if index == 1:
                QTest.keyClick(dialog, Qt.Key.Key_Escape)
            else:
                buttons["Close"].click()
            app.processEvents()
            assert tab._expanded_dialog is None
            assert [tab._view_state(canvas) for canvas in tab.canvases] == originals
        np.testing.assert_array_equal(tab.image.pixels, pixels)
        np.testing.assert_array_equal(tab.image.valid, valid)
        assert tab.alignment == alignment
    finally:
        tab.shutdown()
        tab.close()


def test_full_circle_rotation_flips_typing_and_saved_default(inspection_data, tmp_path):  # noqa: F811
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    from iris_core import gds_inspection as gi
    from iris_core import inspection_workspace as ws
    from iris_gui.gds_overlay import GdsOverlayTab

    app = QApplication.instance() or QApplication([])
    state = tmp_path / "rotation-memory"
    tab = GdsOverlayTab(state_root=state)
    tab.show()
    try:
        tab.set_run(inspection_data[1])
        wait(app, tab)
        tab.load_reference(inspection_data[2])
        wait(app, tab)
        tab._apply_pose(gi.Pose(angle=-90, scale=.82, tx=7, ty=-9))
        assert tab.rotation.value() == 270
        assert (tab.rotation.minimum(), tab.rotation.maximum()) == (0, 360)
        original_image, original_valid = tab.image.pixels.copy(), tab.image.valid.copy()
        shape = tab.reference.masks[0].shape
        h, w = shape
        center = np.array([(w-1)/2, (h-1)/2, 1])
        origin = tab.alignment.pose.matrix(w, h) @ center
        for target, button in ((300, tab.flip), (360, tab.flip_vertical), (0, tab.flip), (270, tab.flip_vertical)):
            tab.rotation.setFocus()
            tab.rotation.selectAll()
            QTest.keyClicks(tab.rotation, str(target))
            QTest.keyClick(tab.rotation, Qt.Key.Key_Return)
            assert tab.rotation.value() == target
            before = tab.alignment.pose.matrix(w, h)
            button.click()
            assert tab.rotation.value() == target
            flipped = tab.alignment.pose.matrix(w, h)
            assert not np.allclose(before, flipped)
            # A +90-degree control edit always turns the existing screen vector clockwise.
            tab.rotation.setValue((target + 90) % 360)
            old_vector = (flipped @ [0, 0, 1] - origin)[:2]
            new_vector = (tab.alignment.pose.matrix(w, h) @ [0, 0, 1] - origin)[:2]
            np.testing.assert_allclose(new_vector, [-old_vector[1], old_vector[0]], atol=1e-8)
            np.testing.assert_allclose(tab.alignment.pose.matrix(w, h) @ center, origin, atol=1e-8)
        tab.rotation.setValue(360)
        tab.rotation.stepUp()
        assert tab.rotation.value() == 0
        tab.rotation.stepDown()
        assert tab.rotation.value() == 360
        tab.flip.click()
        tab.size_percent.setValue(104)
        tab.x_offset.setValue(7.25)
        assert tab.rotation.value() == 360
        wait(app, tab)
        np.testing.assert_array_equal(tab.image.pixels, original_image)
        np.testing.assert_array_equal(tab.image.valid, original_valid)
        expected = tab.alignment
        tab.save_default_button.click()
    finally:
        tab.shutdown()
        tab.close()
    reopened = GdsOverlayTab(state_root=state)
    reopened.show()
    try:
        reopened.set_run(inspection_data[1])
        wait(app, reopened)
        np.testing.assert_allclose(reopened.alignment.pose.matrix(w, h), expected.pose.matrix(w, h), atol=1e-10)
        assert reopened.rotation.value() == 360
        reopened.select_image(reopened.scan.choices[-1])
        wait(app, reopened)
        assert reopened.rotation.value() == 360
        assert ws.rotation_degrees(reopened.alignment.pose) == 360
        # The next edit after restore still uses the saved user angle, not decomposition.
        matrix = reopened.alignment.pose.matrix(w, h)
        origin = matrix @ center
        reopened.rotation.setValue(90)
        old_vector = (matrix @ [0, 0, 1] - origin)[:2]
        np.testing.assert_allclose((reopened.alignment.pose.matrix(w, h) @ [0, 0, 1] - origin)[:2],
                                   [-old_vector[1], old_vector[0]], atol=1e-8)
    finally:
        reopened.shutdown()
        reopened.close()


def test_manual_layout_default_reset_and_image_switch(inspection_data, tmp_path, monkeypatch):  # noqa: F811
    from PySide6.QtWidgets import QApplication

    from iris_core import gds_auto_alignment as auto
    from iris_gui.gds_overlay import GdsOverlayTab
    app = QApplication.instance() or QApplication([])
    tab = GdsOverlayTab(state_root=tmp_path / "memory")
    tab.show()
    monkeypatch.setattr(auto, "estimate", lambda *a, **k: pytest.fail("Automatic alignment must never run"))
    try:
        tab.set_run(inspection_data[1])
        wait(app, tab)
        tab.load_reference(inspection_data[2])
        wait(app, tab)
        initial = tab.alignment
        assert tab.auto_align_button.isEnabled()
        assert not any(hasattr(tab, key) for key in ("help_button", "adjust_button"))
        assert not tab.adjust_panel.isHidden() and tab.canvases[1].adjust_layout
        tab.rotation.setValue(270)
        tab.flip.click()
        tab.x_offset.setValue(15)
        tab.reset_layout_button.click()
        wait(app, tab)
        assert tab.alignment == initial
        tab.rotation.setValue(300)
        tab.flip_vertical.click()
        tab.x_offset.setValue(15)
        tab.save_default_button.click()
        tab.memory.wait()
        tab.memory.poll()
        expected = tab.alignment
        tab.load_reference(inspection_data[2])
        wait(app, tab)
        h, w = tab.reference.masks[0].shape
        np.testing.assert_allclose(tab.alignment.pose.matrix(w,h), expected.pose.matrix(w,h))
        tab.x_offset.setValue(8)
        tab.reset_layout_button.click()
        assert tab.x_offset.value() == 15 and tab.rotation.value() == 300
        tab.select_image(tab.scan.choices[-1])
        wait(app, tab)
        assert tab.x_offset.value() == 15 and tab.rotation.value() == 300
    finally:
        tab.shutdown()
        tab.close()


@pytest.mark.parametrize("stop", ["timeout", "cancel", "scan_change"])
def test_auto_selection_stale_completion_cannot_replace_view(inspection_data, tmp_path, monkeypatch, stop):  # noqa: F811
    from PySide6.QtWidgets import QApplication

    from iris_core import gds_inspection as gi
    from iris_gui.gds_overlay import GdsOverlayTab

    app = QApplication.instance() or QApplication([])
    tab = GdsOverlayTab(state_root=tmp_path / "memory")
    tab.show()
    release, started = threading.Event(), threading.Event()
    original = gi.load_reference

    def delayed(*args, **kwargs):
        started.set()
        assert release.wait(5)
        # Deliberately ignore cancellation to test GUI generation invalidation as well.
        return original(args[0])

    try:
        tab.set_run(inspection_data[1])
        wait(app, tab)
        tab.load_reference(inspection_data[2])
        wait(app, tab)
        previous = tab.reference, tab.projection, tab.alignment
        monkeypatch.setattr(gi, "load_reference", delayed)
        if stop == "timeout":
            monkeypatch.setattr("iris_gui.gds_overlay.LAYOUT_LOAD_SECONDS", .1)
        begin = time.monotonic()
        tab.load_reference(inspection_data[2])
        assert started.wait(2)
        if stop == "cancel":
            tab.cancel()
        elif stop == "scan_change":
            tab.set_run(inspection_data[1])
        else:
            wait(app, tab, seconds=2)
            assert time.monotonic() - begin < 1
            assert "10 seconds" in tab.status.text()
        if stop != "scan_change":
            assert (tab.reference, tab.projection, tab.alignment) == previous
        release.set()
        monkeypatch.setattr(gi, "load_reference", original)
        wait(app, tab)
        if stop != "scan_change":
            assert (tab.reference, tab.projection, tab.alignment) == previous
        assert not tab._selection_timer.isActive()
    finally:
        release.set()
        tab.shutdown()
        tab.close()


def test_layout_loaded_before_scan_aligns_once_and_unknown_is_visible(inspection_data, tmp_path, monkeypatch):  # noqa: F811
    from PySide6.QtWidgets import QApplication

    from iris_core import gds_auto_alignment as auto
    from iris_core import gds_inspection as gi
    from iris_core import inspection_workspace as ws
    from iris_gui.gds_overlay import GdsOverlayTab

    app = QApplication.instance() or QApplication([])
    tab = GdsOverlayTab(state_root=tmp_path / "memory")
    tab.show()
    calls = []

    def unknown(scan, reference, image, **kwargs):
        calls.append(image)
        initial = ws.initial_placement(scan, reference)
        return auto.Estimate(gi.Alignment(initial.pose, "Auto alignment unavailable: weak feature match. Approximate fit."),
                             False, 0, 100, .5, "weak feature match")

    monkeypatch.setattr(auto, "estimate", unknown)
    try:
        tab.load_reference(inspection_data[2])
        wait(app, tab)
        assert not calls and tab.reference is not None
        tab.set_run(inspection_data[1])
        wait(app, tab)
        assert not calls and not hasattr(tab, "alignment_label")
        assert tab.identity.isHidden()
        assert tab.x_offset.isEnabled() and tab.rotation.isEnabled() and tab.size_percent.isEnabled()
    finally:
        tab.shutdown()
        tab.close()


def test_three_panel_workflow_grid_controls_and_reopen(inspection_data, tmp_path, monkeypatch):  # noqa: F811
    from PySide6.QtCore import QPointF
    from PySide6.QtWidgets import QApplication

    from iris_core import gds_inspection as gi
    from iris_gui.gds_overlay import GdsOverlayTab

    app = QApplication.instance() or QApplication([])
    tab = GdsOverlayTab(state_root=tmp_path / "memory")
    tab.output_root = tmp_path / "bases"
    tab.resize(1500, 850)
    tab.show()
    calls = []
    original = gi.open_reference

    def record(*args, **kwargs):
        calls.append(threading.get_ident())
        return original(*args, **kwargs)

    monkeypatch.setattr(gi, "open_reference", record)
    try:
        tab.set_run(inspection_data[1])
        wait(app, tab)
        assert tab.scan is not None and tab.image is not None, tab.status.text()
        tab.load_reference(inspection_data[2])
        wait(app, tab)
        assert tab.reference is not None and tab.projection is not None, tab.status.text()
        assert calls[0] != threading.get_ident()
        assert "layout" not in tab.canvases[0]._overlays
        assert tab.image_box.count() == 4
        assert tab.image_box.itemText(0) == "Raw best-region composite"
        assert tab.auto_align_button.isEnabled()
        assert not any(hasattr(tab, name) for name in ("help_button", "adjust_button"))
        assert not tab.adjust_panel.isHidden() and tab.canvases[1].adjust_layout
        tab._apply_pose(gi.Pose(tx=8, ty=-25))
        wait(app, tab)
        before = tab.projection.layout.copy()
        assert np.count_nonzero(before) > 0
        outline = tab.projection.rgba.copy()
        tab.outline.setChecked(False)
        wait(app, tab)
        np.testing.assert_array_equal(tab.projection.layout, before)
        assert not np.array_equal(tab.projection.rgba, outline)
        tab.outline.setChecked(True)
        wait(app, tab)
        np.testing.assert_array_equal(tab.projection.rgba, outline)
        tab._cursor(24, 21)
        for index in (1, 2, 0):
            tab.image_box.setCurrentIndex(index)
            wait(app, tab)
            assert tab.alignment.pose.tx == 8
            np.testing.assert_array_equal(tab.projection.layout, before)
            assert f"= {int(tab.image.pixels[21, 24])} •" in tab.cursor_label.text()
        tab.refresh_images()
        wait(app, tab)
        assert tab.image_box.count() == 4 and tab.alignment.pose.tx == 8
        assert tab.image_box.currentData() == tab.image.choice
        assert len(calls) == 1  # switching images never reopens/rerenders the prepared GDS pack
        tab.layer.setCurrentIndex(0)
        tab.outline.setChecked(False)
        tab.opacity.setValue(23)
        wait(app, tab)
        assert tab.canvases[2]._overlays["layout"].opacity() == .23
        assert not np.array_equal(before, tab.projection.layout)
        tab.native()
        assert all(c.zoom_factor() == 1 for c in tab.canvases)
        tab._cursor(24, 21)
        assert all(c.marked == (24, 21) for c in tab.canvases)
        assert "Run grid (24.000, 21.000)" in tab.cursor_label.text()
        # Large zoom permits real panning even on the small synthetic image.
        tab.canvases[0].scale(20, 20)
        tab.canvases[0].centerOn(QPointF(35, 29))
        tab.splitter.setSizes([350, 500, 650])
        app.processEvents()
        tab._sync(tab.canvases[0])
        centers = [c.mapToScene(c.viewport().rect().center()) for c in tab.canvases]
        assert max(abs(c.x() - centers[0].x()) for c in centers) <= .1
        assert max(abs(c.y() - centers[0].y()) for c in centers) <= .1
        path = tmp_path / "session.json"
        tab.save_session(path)
        wait(app, tab)
        tab._apply_pose(gi.Pose(tx=2, ty=-25))
        wait(app, tab)
        tab.load_alignment(path)
        wait(app, tab)
        assert tab.alignment.pose.tx == 8 and tab.opacity.value() == 23
        desc, _, _ = descriptor(tmp_path, tab.scan, [[1, 0, 7], [0, 1, 8], [0, 0, 1]], (7, 8, 40, 30))
        tab.load_descriptor(desc)
        wait(app, tab)
        assert tab.image.pixels.shape == (30, 40) and tab.alignment.pose.tx == 8
        assert all(canvas.marked is None for canvas in tab.canvases)
        assert "Cursor: —" in tab.cursor_label.text()
        tab._cursor(3, 4)
        assert "Run grid (10.000, 12.000)" in tab.cursor_label.text()
        assert len(calls) == 1
        # A stale image must not change the displayed snapshot or leave a false chooser label.
        previous = tab.image
        desc_image = previous.choice.path
        desc_image.write_bytes(desc_image.read_bytes() + b"changed")
        tab.select_image(previous.choice)
        wait(app, tab)
        assert tab.image is previous and "Not loaded" in tab.status.text()
        assert tab.image_box.currentData() == previous.choice
        tab.load_reference(inspection_data[2])
        wait(app, tab)
        assert len(calls) == 2
        tab.load_alignment(path)
        wait(app, tab)
        assert tab.alignment.pose.tx == 8
    finally:
        tab.shutdown()
        tab.close()


def test_cancel_and_late_completion_never_replace_verified_pack(inspection_data, monkeypatch):  # noqa: F811
    from PySide6.QtWidgets import QApplication

    from iris_core import gds_inspection as gi
    from iris_gui.gds_overlay import GdsOverlayTab

    app = QApplication.instance() or QApplication([])
    tab = GdsOverlayTab()
    tab.show()
    try:
        tab.set_run(inspection_data[1])
        wait(app, tab)
        tab.load_reference(inspection_data[2])
        wait(app, tab)
        previous = tab.reference
        started, released = threading.Event(), threading.Event()

        def slow(*args, **kwargs):
            started.set()
            released.wait(5)
            return None  # deliberately ignore cancellation: stale generation still must be discarded

        monkeypatch.setattr(gi, "load_reference", slow)
        tab.load_reference(inspection_data[2])
        assert started.wait(2)
        assert not tab.busy_panel.isHidden()
        assert tab.busy_title.text() == "Loading GDS layout…"
        tab.cancel()
        assert tab.busy_panel.isHidden()
        released.set()
        for _ in range(10):
            app.processEvents()
            time.sleep(.01)
        assert tab.reference is previous
        assert "Cancelled" in tab.status.text()
        assert not tab.cancel_button.isEnabled()
    finally:
        tab.shutdown()
        tab.close()


def test_inspection_tab_has_full_workspace_and_restores_primary_inspector(inspection_data):  # noqa: F811
    from PySide6.QtWidgets import QApplication

    from iris_gui.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    win = MainWindow()
    win.load_package(str(inspection_data[1]))
    wait(app, win.gds_tab)
    win.resize(1400, 850)
    win.show()
    try:
        win.tabs.setCurrentWidget(win.gds_tab)
        wait(app, win.gds_tab)
        for _ in range(5):
            app.processEvents()
        assert win.source_panel.isHidden() and win.left_panel.isHidden()
        assert win.gds_tab.width() > 1300
        assert win.gds_tab.open_scan.isEnabled()
        win.tabs.setCurrentWidget(win.proc_tab)
        for _ in range(5):
            app.processEvents()
        assert not win.source_panel.isHidden() and not win.left_panel.isHidden()
    finally:
        win.close()


def test_automatic_reopen_and_close_flush_latest_edit(inspection_data, tmp_path):  # noqa: F811
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    from iris_gui.gds_overlay import GdsOverlayTab

    app = QApplication.instance() or QApplication([])
    state = tmp_path / "memory"
    tab = GdsOverlayTab(state_root=state)
    tab.resize(1500, 850)
    tab.show()
    tab.set_run(inspection_data[1])
    wait(app, tab)
    tab.load_reference(inspection_data[2])
    wait(app, tab)
    tab.native()
    canvas = tab.canvases[1]
    before = tab.alignment.pose
    before_x, before_y = tab.x_offset.value(), tab.y_offset.value()
    center = canvas.viewport().rect().center()
    QTest.mousePress(canvas.viewport(), Qt.MouseButton.LeftButton, pos=center)
    QTest.mouseMove(canvas.viewport(), center + QPoint(9, -6))
    QTest.mouseRelease(canvas.viewport(), Qt.MouseButton.LeftButton, pos=center + QPoint(9, -6))
    wait(app, tab)
    assert tab.alignment.pose.tx == before.tx + 9 and tab.alignment.pose.ty == before.ty - 6
    assert tab.x_offset.value() == pytest.approx(before_x + 9, abs=.001)
    assert tab.y_offset.value() == pytest.approx(before_y - 6, abs=.001)
    tab.x_offset.setValue(-4.25)
    tab.y_offset.setValue(7.5)
    wait(app, tab)
    tab.rotation.setValue(90.5)
    tab.size_percent.setValue(104)
    tab.flip.click()
    wait(app, tab)
    assert tab.x_offset.value() == pytest.approx(-4.25)
    assert tab.y_offset.value() == pytest.approx(7.5)
    tab.line_width.setCurrentIndex(tab.line_width.findData(5))
    tab.opacity.setValue(37)
    tab.layer.setCurrentIndex(0)
    # Close immediately, before the render/save debounce has fired.
    expected, display = tab.alignment, tab.display()
    tab.shutdown()
    tab.close()
    reopened = GdsOverlayTab(state_root=state)
    reopened.show()
    try:
        reopened.set_run(inspection_data[1])
        wait(app, reopened)
        assert reopened.reference is not None and reopened.projection is not None, reopened.status.text()
        h, w = reopened.reference.masks[0].shape
        np.testing.assert_allclose(reopened.alignment.pose.matrix(w,h), expected.pose.matrix(w,h), atol=1e-10)
        assert reopened.display() == display
        assert reopened.x_offset.value() == pytest.approx(-4.25) and reopened.y_offset.value() == pytest.approx(7.5)
        assert reopened.line_width.currentData() == 5
        for index in (1, 2, 0):
            reopened.image_box.setCurrentIndex(index)
            wait(app, reopened)
            assert reopened.alignment == expected and reopened.line_width.currentData() == 5
        reopened.outline.setChecked(False)
        wait(app, reopened)
        assert not reopened.line_width.isEnabled() and reopened.line_width.currentData() == 5
        np.testing.assert_array_equal(reopened.projection.rgba[:, :, 3], reopened.projection.layout)
        reopened.outline.setChecked(True)
        wait(app, reopened)
        assert reopened.line_width.isEnabled() and reopened.line_width.currentData() == 5
        assert reopened._placement_restored and not hasattr(reopened, "alignment_label")
        assert reopened.identity.isHidden()
        # A review seed must not overwrite the user's later saved adjustments.
        reopened.configure(inspection_data[2], tmp_path / "nonexistent-legacy-seed.json")
        wait(app, reopened)
        assert reopened.alignment == expected and "Ready" in reopened.status.text()
    finally:
        reopened.shutdown()
        reopened.close()


@pytest.mark.parametrize("width", [1024, 1500, 2552])
def test_adjustment_labels_stay_beside_fields_and_wrap(width, tmp_path):
    from PySide6.QtCore import QPoint
    from PySide6.QtGui import QFontMetricsF
    from PySide6.QtWidgets import QApplication, QLabel

    from iris_gui.gds_overlay import GdsOverlayTab

    app = QApplication.instance() or QApplication([])
    tab = GdsOverlayTab(state_root=tmp_path)
    tab.resize(width, 850)
    tab.show()
    try:
        for _ in range(5):
            app.processEvents()
        assert tab.width() == width
        editor = tab.rotation.lineEdit()
        margins = editor.textMargins()
        available = editor.contentsRect().width() - margins.left() - margins.right() - 8
        # Both the leading digit and degree suffix must fit without horizontal scrolling.
        assert QFontMetricsF(editor.font()).horizontalAdvance("360.0000°") <= available
        groups = []
        for field in (tab.x_offset, tab.y_offset, tab.rotation, tab.size_percent, tab.layer, tab.line_width, tab.opacity):
            label = next(label for label in field.parentWidget().findChildren(QLabel) if label.buddy() is field)
            assert 0 <= field.x() - (label.x() + label.width()) <= 8
            assert abs(label.geometry().center().y() - field.geometry().center().y()) <= 2
            parent = field.parentWidget()
            origin = parent.mapTo(tab, QPoint())
            assert origin.x() >= 0 and origin.x() + parent.width() <= tab.width()
            assert origin.y() + parent.height() <= tab.splitter.y()
            if field in (tab.x_offset, tab.y_offset, tab.rotation, tab.size_percent):
                groups.append((origin.y() + parent.height() // 2, parent.geometry()))
        for i, (_y, rect) in enumerate(groups):
            assert all(not rect.intersects(other) for _, other in groups[i+1:])
        if width == 2552:
            # Different native editor heights share a row; integer centers may round by one pixel.
            assert max(y for y, _ in groups) - min(y for y, _ in groups) <= 1
    finally:
        tab.shutdown()
        tab.close()


def test_installed_control_qualification_harness(inspection_data, tmp_path):  # noqa: F811
    import json

    from iris_gui.gds_selftest import run_controls

    out = tmp_path / "qualification"
    assert run_controls(str(inspection_data[1]), str(inspection_data[2]), str(out)) == 0
    report = json.loads((out / "gds-controls.json").read_text())
    assert report["passed"] and len(report["checks"]) == 17
    assert len(list(out.glob("controls-*.png"))) == 3


def test_automatic_reopen_rejects_changed_package_and_surfaces_io_failure(inspection_data, tmp_path, monkeypatch):  # noqa: F811
    import json

    from PySide6.QtWidgets import QApplication

    from iris_core import inspection_workspace as ws
    from iris_gui.gds_overlay import GdsOverlayTab

    app = QApplication.instance() or QApplication([])
    state = tmp_path / "memory"
    tab = GdsOverlayTab(state_root=state)
    tab.show()
    tab.set_run(inspection_data[1])
    wait(app, tab)
    tab.load_reference(inspection_data[2])
    wait(app, tab)
    tab.shutdown()
    tab.close()
    current = next(state.rglob("current.json"))
    rec = json.loads(current.read_text(encoding="utf-8"))
    rec["reference_binding"]["manifest_sha256"] = "f" * 64
    current.write_text(json.dumps(rec), encoding="utf-8")
    reopened = GdsOverlayTab(state_root=state)
    reopened.show()
    try:
        reopened.set_run(inspection_data[1])
        wait(app, reopened)
        assert reopened.reference is None and "identity changed" in reopened.status.text()
        def fail(*args):
            raise OSError("test read-only settings directory")
        monkeypatch.setattr(ws, "remember", fail)
        reopened.load_reference(inspection_data[2])
        wait(app, reopened)
        reopened.memory.wait()
        reopened.memory.poll()
        assert reopened.reference is not None
        assert "read-only settings" in reopened.memory_warning.text() and not reopened.memory_warning.isHidden()
    finally:
        reopened.shutdown()
        reopened.close()


@pytest.mark.parametrize("close_immediately", [True, False])
def test_explicit_default_flushes_on_close_and_survives_trials(inspection_data, tmp_path, close_immediately, monkeypatch):  # noqa: F811
    from PySide6.QtWidgets import QApplication

    from iris_core import gds_inspection as gi
    from iris_gui.gds_overlay import GdsOverlayTab

    app = QApplication.instance() or QApplication([])
    state = tmp_path / "memory"
    tab = GdsOverlayTab(state_root=state)
    tab.show()
    try:
        assert not tab.save_default_button.isEnabled() and not tab.flip_vertical.isEnabled()
        tab.set_run(inspection_data[1])
        wait(app, tab)
        assert not tab.save_default_button.isEnabled()
        tab.load_reference(inspection_data[2])
        wait(app, tab)
        source = tab.image.pixels.copy()
        tab.x_offset.setValue(-4.25)
        tab.y_offset.setValue(7.5)
        tab.rotation.setValue(90.5)
        tab.size_percent.setValue(104)
        tab.flip.click()
        tab.flip_vertical.click()
        tab.color_buttons["cyan"].click()
        tab.line_width.setCurrentIndex(tab.line_width.findData(5))
        tab.opacity.setValue(37)
        tab.layer.setCurrentIndex(0)
        expected, display = tab.alignment, tab.display()
        # Save is available before rendering catches up; snapshot the edited controls.
        tab.save_default_button.click()
        assert not tab.save_default_button.isEnabled()
        assert "Saving layout default" in tab.default_status.text()
        if not close_immediately:
            tab.memory.wait()
            tab.memory.poll()
            wait(app, tab)
            assert "Layout default saved" in tab.default_status.text()
            assert tab.save_default_button.isEnabled()
            np.testing.assert_array_equal(tab.image.pixels, source)
            tab.x_offset.setValue(42)
            tab.flip_vertical.click()
            tab.opacity.setValue(5)
    finally:
        tab.shutdown()
        tab.close()
    reopened = GdsOverlayTab(state_root=state)
    reopened.show()
    try:
        reopened.set_run(inspection_data[1])
        wait(app, reopened)
        h, w = reopened.reference.masks[0].shape
        np.testing.assert_allclose(reopened.alignment.pose.matrix(w,h), expected.pose.matrix(w,h), atol=1e-10)
        assert reopened.display() == display
        assert (reopened.x_offset.value(), reopened.y_offset.value()) == (-4.25, 7.5)
        # A subsequent explicit save replaces the default, even without further edits.
        reopened.x_offset.setValue(11)
        reopened.save_default_button.click()
        reopened.memory.wait()
        reopened.memory.poll()
        replacement = reopened.alignment
        reopened.x_offset.setValue(12)
        original = gi.load_reference

        def delayed(*args, **kwargs):
            time.sleep(.3)  # outlast the pending edit's render debounce
            return original(*args, **kwargs)

        monkeypatch.setattr(gi, "load_reference", delayed)
        reopened.load_reference(inspection_data[2])
        wait(app, reopened)
        np.testing.assert_allclose(reopened.alignment.pose.matrix(w,h), replacement.pose.matrix(w,h), atol=1e-10)
    finally:
        reopened.shutdown()
        reopened.close()


def test_default_background_failure_feedback_and_stale_completion(inspection_data, tmp_path, monkeypatch):  # noqa: F811
    from PySide6.QtWidgets import QApplication

    from iris_core import inspection_workspace as ws
    from iris_gui.gds_overlay import GdsOverlayTab

    app = QApplication.instance() or QApplication([])
    tab = GdsOverlayTab(state_root=tmp_path / "memory")
    tab.show()
    started, release = threading.Event(), threading.Event()
    original = ws.remember
    worker_threads = []

    def delayed(*args, **kwargs):
        if kwargs.get("as_default"):
            worker_threads.append(threading.get_ident())
            started.set()
            assert release.wait(10)
            raise OSError("test read-only settings directory")
        return original(*args, **kwargs)

    try:
        tab.set_run(inspection_data[1])
        wait(app, tab)
        tab.load_reference(inspection_data[2])
        wait(app, tab)
        saved = tab.alignment, tab.display()
        tab.save_default_button.click()
        tab.memory.wait()
        tab.memory.poll()
        assert "Layout default saved" in tab.default_status.text()
        monkeypatch.setattr(ws, "remember", delayed)
        tab.x_offset.setValue(42)
        tab.save_default_button.click()
        assert started.wait(2)
        app.processEvents()
        assert "Saving layout default" in tab.default_status.text() and not tab.save_default_button.isEnabled()
        assert worker_threads[0] != threading.get_ident()
        release.set()
        tab.memory.wait()
        tab.memory.poll()
        wait(app, tab)
        # A successful automatic save after this failure must not hide its message.
        tab._remember()
        tab.memory.wait()
        tab.memory.poll()
        assert "read-only settings" in tab.default_status.text() and not tab.default_status.isHidden()
        from .test_inspection_workspace import assert_same_placement
        assert_same_placement(ws.restore(tab.memory.root, tab.scan, tab.reference), saved, tab.reference)
        assert tab.save_default_button.isEnabled()
        started.clear()
        release.clear()
        tab.save_default_button.click()
        assert started.wait(2)
        tab.set_run(inspection_data[1])
        assert tab.default_status.isHidden()
        release.set()
        tab.memory.wait()
        tab.memory.poll()
        assert tab.default_status.isHidden()  # old callback does not label a new context
        wait(app, tab)
        assert_same_placement((tab.alignment, tab.display()), saved, tab.reference)
    finally:
        release.set()
        tab.shutdown()
        tab.close()


def test_repeated_linked_redraw_does_not_creep_by_a_pixel():
    from PySide6.QtCore import QPointF
    from PySide6.QtGui import QTransform
    from PySide6.QtWidgets import QApplication

    from iris_gui.gds_overlay import GdsOverlayTab

    app = QApplication.instance() or QApplication([])
    tab = GdsOverlayTab()
    tab.resize(1600, 1000)
    tab.show()
    try:
        for c in tab.canvases:
            c.set_image(np.zeros((2157, 2126), np.uint8))
        app.processEvents()
        for zoom in (.5, 1, 2, 8):
            tab._syncing = True
            for c in tab.canvases:
                c.setTransform(QTransform.fromScale(zoom, zoom))
                c.centerOn(QPointF(1200, 1000))
            tab._syncing = False
            app.processEvents()
            before = [c.viewportTransform().inverted()[0].map(QPointF(c.viewport().width()/2, c.viewport().height()/2))
                      for c in tab.canvases]
            for i in range(30):
                tab._sync(tab.canvases[i % 3])
                for c in tab.canvases:
                    c.viewport().update()
                app.processEvents()
            after = [c.viewportTransform().inverted()[0].map(QPointF(c.viewport().width()/2, c.viewport().height()/2))
                     for c in tab.canvases]
            assert max(abs(a.x()-b.x())*zoom for a,b in zip(before, after, strict=True)) <= 1, (zoom,before,after)
            assert max(abs(a.y()-b.y())*zoom for a,b in zip(before, after, strict=True)) <= 1, (zoom,before,after)
    finally:
        tab.shutdown()
        tab.close()


def test_loading_banner_colors_neutral_layout_and_persistence(inspection_data, tmp_path, monkeypatch):  # noqa: F811
    from PySide6.QtCore import QPoint
    from PySide6.QtWidgets import QApplication

    from iris_core import gds_inspection as gi
    from iris_gui.gds_overlay import GdsOverlayTab

    app = QApplication.instance() or QApplication([])
    state = tmp_path / "memory"
    tab = GdsOverlayTab(state_root=state)
    tab.resize(1400, 800)
    tab.show()
    release, started = threading.Event(), threading.Event()
    original = gi.load_reference

    def delayed(path, **kwargs):
        kwargs["progress"]("Checking layer masks", 1, 3)
        started.set()
        assert release.wait(10)
        return original(path, **kwargs)

    try:
        tab.set_run(inspection_data[1])
        wait(app, tab)
        monkeypatch.setattr(gi, "load_reference", delayed)
        tab.load_reference(inspection_data[2])
        # Visible synchronously, even before the worker reports any progress.
        assert not tab.busy_panel.isHidden() and tab.bar.maximum() == 0
        assert tab.busy_title.text() == "Loading GDS layout…"
        assert started.wait(2)
        tab.jobs.poll()
        app.processEvents()
        assert tab.bar.maximum() == 3 and tab.bar.value() == 1
        assert tab.busy_detail.text() == "Checking layer masks"
        assert tab.busy_panel.mapTo(tab, QPoint()).y() < tab.splitter.mapTo(tab, QPoint()).y()
        assert not tab.open_pack.isEnabled() and tab.cancel_button.isEnabled()
        release.set()
        wait(app, tab)
        assert tab.reference is not None and tab.busy_panel.isHidden()
        monkeypatch.setattr(gi, "load_reference", original)
        source = tab.image.pixels.copy()
        before = tab.projection
        assert tab.display().color == "green"
        for color, rgb in gi.OVERLAY_COLORS.items():
            tab.color_buttons[color].click()
            wait(app, tab)
            assert tab.display().color == color
            assert sum(b.isChecked() for b in tab.color_buttons.values()) == 1
            assert np.all(tab.projection.rgba[:, :, :3] == rgb)
            np.testing.assert_array_equal(tab.projection.rgba[:, :, 3], before.rgba[:, :, 3])
            np.testing.assert_array_equal(tab.projection.layout, before.layout)
            np.testing.assert_array_equal(tab.image.pixels, source)
        tab._apply_pose(gi.Pose(tx=20, ty=15))
        wait(app, tab)
        uncovered = ~tab.projection.covered
        assert uncovered.any()
        hatch = tab.canvases[1]._overlays["invalid"].pixmap().toImage()
        for y, x in np.argwhere(uncovered)[::max(1, np.count_nonzero(uncovered) // 100)]:
            color = hatch.pixelColor(int(x), int(y))
            assert color.red() == color.green() == color.blue() and color.alpha() > 0
        # Actual scan-invalid styling is unchanged; only the layout uses neutral hatching.
        from iris_gui.canvas import hatch_qimage
        assert hatch_qimage(np.ones((1, 1), bool)).pixelColor(0, 0).red() == 220
        tab.color_buttons["cyan"].click()
        wait(app, tab)
        pose = tab.alignment.pose
        previous = tab.reference

        def broken(*args, **kwargs):
            raise ValueError("deliberate verification failure")

        monkeypatch.setattr(gi, "load_reference", broken)
        tab.load_reference(inspection_data[2])
        wait(app, tab)
        assert "deliberate verification failure" in tab.status.text()
        assert tab.busy_panel.isHidden() and tab.reference is previous
        monkeypatch.setattr(gi, "load_reference", original)
    finally:
        release.set()
        tab.shutdown()
        tab.close()
    reopened = GdsOverlayTab(state_root=state)
    reopened.show()
    try:
        reopened.set_run(inspection_data[1])
        wait(app, reopened)
        assert reopened.reference is not None and reopened.alignment.pose == pose
        assert reopened.display().color == "cyan" and reopened.color_buttons["cyan"].isChecked()
        assert np.all(reopened.projection.rgba[:, :, :3] == gi.OVERLAY_COLORS["cyan"])
    finally:
        reopened.shutdown()
        reopened.close()
