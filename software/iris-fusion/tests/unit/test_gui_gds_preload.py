"""Run selection, real background overlap, immutable handoff and stale-result isolation."""

import os
import threading
import time

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from .test_gds_inspection import inspection_data  # noqa: E402, F401
from .test_verification_reuse import event_for  # noqa: E402


def spin(app, condition, seconds=20):
    end = time.monotonic() + seconds
    while not condition() and time.monotonic() < end:
        app.processEvents()
        time.sleep(.01)
    app.processEvents()
    assert condition()


@pytest.fixture
def gui(tmp_path, monkeypatch):
    from PySide6.QtWidgets import QApplication

    from iris_gui.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    win = MainWindow()
    win._quiet = True
    win.gds_tab.memory.root = tmp_path / "memory"
    win.input_path = str(tmp_path / "movie.avi")
    jobs = []
    monkeypatch.setattr(win.client, "start", lambda job, folder: jobs.append(job))
    yield app, win, jobs
    win.close()
    app.processEvents()


@pytest.mark.parametrize("layout_first", [True, False])
def test_preload_overlaps_video_and_uses_same_reference_once(gui, inspection_data, monkeypatch, layout_first):  # noqa: F811
    from iris_core import gds_inspection as gi

    app, win, jobs = gui
    run, pack = inspection_data[1:3]
    win.set_output(str(run.parent))
    win.set_gds(str(pack))
    release, entered = threading.Event(), threading.Event()
    calls = []
    original = gi.load_reference

    def load(path, **kwargs):
        calls.append(threading.get_ident())
        entered.set()
        assert release.wait(10)
        return original(path, **kwargs)

    monkeypatch.setattr(gi, "load_reference", load)
    monkeypatch.setattr(gi, "verify_run", lambda *a, **k: pytest.fail("fresh publication repeated full verification"))
    try:
        win.start_analyze()
        assert len(jobs) == 1 and entered.wait(2)
        assert win._gds_jobs.busy and calls[0] != threading.get_ident()
        if layout_first:
            release.set()
            spin(app, lambda: win._preloaded_gds is not None)
        event = event_for(run, jobs[0])
        event["processed_pending"] = True
        win._on_event(event)
        if not layout_first:
            spin(app, lambda: win.gds_tab.scan is not None)
            assert win._gds_jobs.busy  # video's verified result is usable before layout finishes
            win._on_event({"event": "result", "status": "complete", "package": str(run)})
            win._on_finished(0, "normal")  # layout must still arrive after the video worker exits
            release.set()
        spin(app, lambda: win.gds_tab.reference is not None and win.gds_tab.projection is not None
             and not win.gds_tab.jobs.busy)
        assert len(calls) == 1
        assert win.gds_tab.reference is win._preloaded_gds
        scan = win.gds_tab.scan
        if layout_first:
            win._on_event({"event": "result", "status": "complete", "package": str(run)})
        spin(app, lambda: not win.gds_tab.jobs.busy and not win.gds_tab._actions)
        assert win.gds_tab.scan.binding == scan.binding and len(calls) == 1
    finally:
        release.set()


@pytest.mark.parametrize("action", ["clear", "cancel", "open", "next_run"])
def test_obsolete_preload_cannot_install_layout(gui, inspection_data, monkeypatch, action):  # noqa: F811
    from iris_core import gds_inspection as gi

    app, win, jobs = gui
    reference = gi.load_reference(inspection_data[2])
    release, entered = threading.Event(), threading.Event()

    def load(*args, **kwargs):
        entered.set()
        assert release.wait(10)
        return reference  # ignore cancellation to exercise completion generation isolation

    monkeypatch.setattr(gi, "load_reference", load)
    win.set_gds(str(reference.root))
    try:
        win.start_analyze()
        assert entered.wait(2)
        if action == "clear":
            win.set_gds("")
        elif action == "cancel":
            win._cancel_run()
        elif action == "open":
            win.load_package(str(inspection_data[1]))
        else:
            win.gds_path = ""
            win.start_analyze()
        release.set()
        win._gds_jobs.pool.shutdown(wait=True)
        app.processEvents()
        assert win._preloaded_gds is None and win.gds_tab.reference is None
    finally:
        release.set()


def test_layout_failure_does_not_cancel_video(gui, inspection_data, monkeypatch):  # noqa: F811
    app, win, jobs = gui
    cancelled = []
    monkeypatch.setattr(win.client, "cancel", lambda: cancelled.append(True))
    win.set_gds(str(inspection_data[0] / "missing-layout"))
    win.start_analyze()
    spin(app, lambda: not win._gds_jobs.busy)
    assert len(jobs) == 1 and not cancelled
    assert "GDS not loaded" in win.gds_status.text() and "continues" in win.gds_status.text()
    assert not win.run_btn.isEnabled()


def test_run_failure_discards_pending_layout(gui, inspection_data, monkeypatch):  # noqa: F811
    from iris_core import gds_inspection as gi

    app, win, jobs = gui
    release, entered = threading.Event(), threading.Event()

    def load(*args, **kwargs):
        entered.set()
        assert release.wait(10)
        return object()

    monkeypatch.setattr(gi, "load_reference", load)
    win.set_gds(str(inspection_data[2]))
    try:
        win.start_analyze()
        assert entered.wait(2)
        win._on_finished(1, "normal")
        release.set()
        win._gds_jobs.pool.shutdown(wait=True)
        app.processEvents()
        assert win._preloaded_gds is None and win._gds_preload_job is None
        assert "stopped" in win.gds_status.text()
    finally:
        release.set()


def test_saved_gds_is_configured_in_setup_and_feedback_lives_in_gds(gui, tmp_path):
    from PySide6.QtWidgets import QAbstractButton, QLabel

    from iris_core.run_inputs import RunPreferences
    from iris_gui.run_settings import RunSettingsDialog

    app, win, jobs = gui
    folder = tmp_path / ("nested-folder-" * 8) / "processed-gds"
    win.apply_run_preferences(RunPreferences(default_gds=True, gds_folder=str(folder)))
    win.resize(980, 720)
    win.show()
    app.processEvents()
    assert win.gds_path == str(folder.resolve())
    run = win.workflow
    assert not any("GDS" in control.text() for control in run.findChildren(QLabel) + run.findChildren(QAbstractButton))
    assert win.gds_status.parentWidget() is win.gds_tab
    assert not win.gds_status.isVisible()
    dialog = RunSettingsDialog(win.run_preferences, win)
    assert dialog.gds.text() == str(folder) and dialog.gds_enabled.isChecked()
    dialog.close()
    win.tabs.setCurrentWidget(win.gds_tab)
    app.processEvents()
    assert win.gds_status.isVisible() and "Loads alongside" in win.gds_status.text()
    assert not jobs
