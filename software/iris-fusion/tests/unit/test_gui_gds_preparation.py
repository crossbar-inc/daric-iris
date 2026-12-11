"""Raw preparation UI: warning, cancellation, progress and scan-free use."""

import os
import time

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from .test_gds_inspection import inspection_data  # noqa: E402, F401
from .test_gui_gds_overlay import wait  # noqa: E402
from .test_layout_preparation import raw_fixture, settings  # noqa: E402


@pytest.mark.parametrize("proceed, filename", [(False, ""), (True, ""), (True, "selected.gds")])
def test_raw_warning_precedes_picker_and_cancel_does_not_process(tmp_path, monkeypatch, proceed, filename):
    from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox

    from iris_gui.gds_overlay import GdsOverlayTab

    app = QApplication.instance() or QApplication([])
    tab = GdsOverlayTab(state_root=tmp_path / "memory", library_root=tmp_path / "library")
    shown = []
    def answer(box):
        shown.append(box.text())
        assert box.icon() == QMessageBox.Icon.Warning
        assert box.defaultButton() == box.button(QMessageBox.StandardButton.Cancel)
        if proceed:
            next(b for b in box.buttons() if b.text() == "Continue").click()
        else:
            box.reject()
    monkeypatch.setattr(QMessageBox, "exec", answer)
    inspected = []
    monkeypatch.setattr(tab, "inspect_raw", inspected.append)
    picked = []
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a: (picked.append(a) or filename, ""))
    try:
        assert tab.open_raw.isEnabled() and tab.open_pack.isEnabled()
        tab.open_raw.click()
        app.processEvents()
        assert len(picked) == int(proceed) and "several hours" in shown[0]
        assert [str(p) for p in inspected] == ([filename] if proceed and filename else [])
        assert not tab.jobs.busy and not (tmp_path / "library").exists()
    finally:
        tab.shutdown()
        tab.close()


def test_progress_covers_four_gib_files_without_qt_integer_overflow(tmp_path):
    from PySide6.QtWidgets import QApplication

    from iris_gui.gds_overlay import GdsOverlayTab

    app = QApplication.instance() or QApplication([])
    tab = GdsOverlayTab(state_root=tmp_path / "memory", library_root=tmp_path / "library")
    try:
        tab._progress("Inspecting raw GDS", 2**31, 2**32)
        app.processEvents()
        assert tab.bar.maximum() == 1000 and tab.bar.value() == 500 and tab.bar.text() == "50%"
        tab._progress("Inspecting raw GDS", 2**32, 2**32)
        assert tab.bar.value() == 1000
        tab._progress("Tiles", 2, 10)
        assert tab.bar.maximum() == 10 and tab.bar.value() == 2
        tab._progress("Loading hierarchy")
        assert tab.bar.maximum() == 0
    finally:
        tab.shutdown()
        tab.close()


def test_real_prepare_without_scan_then_attach_scan(inspection_data, tmp_path, monkeypatch):  # noqa: F811
    import numpy as np
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication, QDialog

    from iris_core import gds_inspection as core
    from iris_gui.gds_overlay import GdsOverlayTab
    from iris_gui.gds_preparation import PreparationDialog

    app = QApplication.instance() or QApplication([])
    raw = raw_fixture(tmp_path)
    tab = GdsOverlayTab(state_root=tmp_path / "memory", library_root=tmp_path / "library")
    tab.resize(1500, 850)
    tab.show()
    def choose(dialog):
        assert not dialog.prepare_button.isEnabled()  # multiple layers require an explicit choice
        for i in range(dialog.layers.count()):
            dialog.layers.item(i).setCheckState(Qt.CheckState.Checked)
        assert dialog.prepare_button.isEnabled()
        return QDialog.DialogCode.Accepted
    monkeypatch.setattr(PreparationDialog, "exec", choose)
    try:
        tab.inspect_raw(raw.path)
        assert tab.busy_panel.isVisible() and tab.cancel_button.isEnabled()
        assert not tab.open_raw.isEnabled()
        wait(app, tab, 120)
        assert tab.scan is None and tab.reference is not None, tab.status.text()
        assert tab.reference.root.is_relative_to(tab.library_root)
        assert "no scan loaded" in tab.titles[1].text()
        assert not tab.canvases[1]._base.pixmap().isNull()
        assert tab.layer.isEnabled() and not tab.reset_layout_button.isEnabled()
        assert not tab.busy_panel.isVisible()
        tab.layer.setCurrentIndex(0)
        wait(app, tab)
        tab.native()
        assert tab.canvases[1].zoom_factor() == 1
        tab.fit()
        reference = tab.reference
        def no_reload(*a, **k):
            raise AssertionError("already verified reference should be retained")
        monkeypatch.setattr(core, "load_reference", no_reload)
        tab.set_run(inspection_data[1])
        wait(app, tab, 60)
        assert tab.reference is reference and tab.projection is not None, tab.status.text()
        assert tab.scan is not None and tab.image is not None
        np.testing.assert_array_equal(tab.reference.masks[0], reference.masks[0])
        assert "approximate" in tab.alignment.note.lower()
    finally:
        tab.shutdown()
        tab.close()


def test_raw_cancellation_stays_busy_until_worker_stops(tmp_path, monkeypatch):
    from PySide6.QtWidgets import QApplication

    from iris_core import layout_preparation as prep
    from iris_gui.gds_overlay import GdsOverlayTab

    app = QApplication.instance() or QApplication([])
    tab = GdsOverlayTab(state_root=tmp_path / "memory", library_root=tmp_path / "library")
    tab.show()
    def blocked(raw, settings, *, cancel_check, progress):
        progress("Loading hierarchy", 0, 1)
        while True:
            cancel_check()
            time.sleep(.01)
    monkeypatch.setattr(prep, "prepare_raw", blocked)
    try:
        tab.prepare_raw(raw_fixture(tmp_path), settings())
        tab.cancel()
        assert "Cancelling" in tab.busy_title.text()
        assert not tab.open_raw.isEnabled()
        wait(app, tab)
        assert tab.reference is None and "cancelled" in tab.status.text()
        assert not tab.busy_panel.isVisible() and tab.open_raw.isEnabled()
    finally:
        tab.shutdown()
        tab.close()


def test_preprocessed_package_opens_without_scan_and_preserves_previous_on_failure(inspection_data, tmp_path):  # noqa: F811
    from PySide6.QtWidgets import QApplication

    from iris_gui.gds_overlay import GdsOverlayTab

    app = QApplication.instance() or QApplication([])
    tab = GdsOverlayTab(state_root=tmp_path / "memory", library_root=tmp_path / "library")
    tab.show()
    try:
        tab.configure(reference=inspection_data[2])
        wait(app, tab)
        previous = tab.reference
        assert previous is not None and tab.image is None, tab.status.text()
        assert tab.open_pack.text() == "Open prepared layout…"
        tab.load_reference(tmp_path / "absent")
        wait(app, tab)
        assert tab.reference is previous and "Not loaded" in tab.status.text()
    finally:
        tab.shutdown()
        tab.close()


def test_switching_scan_discards_stale_raw_completion(inspection_data, tmp_path, monkeypatch):  # noqa: F811
    import threading

    from PySide6.QtWidgets import QApplication

    from iris_core import layout_preparation as prep
    from iris_gui.gds_overlay import GdsOverlayTab

    app = QApplication.instance() or QApplication([])
    tab = GdsOverlayTab(state_root=tmp_path / "memory", library_root=tmp_path / "library")
    entered, release = threading.Event(), threading.Event()
    def old_work(*args, **kwargs):
        entered.set()
        release.wait(5)
        return None  # A late completion must not reach the new scan's callback.
    monkeypatch.setattr(prep, "prepare_raw", old_work)
    try:
        tab.prepare_raw(raw_fixture(tmp_path), settings())
        assert entered.wait(5)
        tab.set_run(inspection_data[1])
        release.set()
        tab.show()
        wait(app, tab)
        assert tab.scan is not None and tab.reference is None, tab.status.text()
    finally:
        release.set()
        tab.shutdown()
        tab.close()
