"""How the main window reports job outcomes (r3 §6.3, §15.1, §15.3; feature acceptance round 0 self-check).

Regression tests for two defects found by tools/acceptance_selfcheck.py:
- A review request (scene choice) was answered while the worker process was still exiting, so the follow-up run
  failed to start ("a job is already running").
- A failed run was reported only in the log; the stage line said "Ended (1)" and the status panel was unchanged.
"""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")


@pytest.fixture
def window(monkeypatch):
    from PySide6.QtWidgets import QApplication

    import iris_gui.main_window as mw

    app = QApplication.instance() or QApplication([])
    dialogs = []
    for name in ("information", "warning", "critical"):
        record = staticmethod(lambda parent, title, text, *a, _n=name, **k: dialogs.append((_n, title, text)))
        monkeypatch.setattr(mw.QMessageBox, name, record)
    win = mw.MainWindow()
    win._mode = "analyze"
    win.dialogs = dialogs
    yield win
    win.close()
    app.processEvents()


def test_review_request_waits_until_the_worker_has_exited(window, monkeypatch):
    seen = []
    monkeypatch.setattr(window, "_review", lambda req: seen.append(req))
    req = {"kind": "scene_choice", "message": "Two stable scenes were found", "scenes": [[1, 2, 3], [7, 8, 9]]}
    window._on_event({"event": "result", "status": "needs_review", "review_request": req})
    assert seen == []  # the worker is still running: a follow-up run could not start yet
    window._on_finished(2, "normal")
    assert seen == [req] and window.stage.text() == "Needs review"
    window._on_finished(0, "normal")
    assert seen == [req]  # shown once


def test_failed_run_is_stated_in_the_status_panel_and_a_dialog(window):
    window._last_error, window._got_result, window._failure_shown = None, False, False
    msg = "The output folder cannot be written: Access is denied. Choose a folder you can write to; nothing was created."
    window._on_event({"event": "error", "code": "output_not_writable", "message": msg})
    window._on_event({"event": "result", "status": "failed", "reason": "output_not_writable"})
    window._on_finished(1, "normal")
    panel = window.status_box.text()
    assert "failed" in panel and "output_not_writable" in panel and "cannot be written" in panel
    assert "Nothing was published" in panel and window.stage.text() == "Failed — nothing was published"
    assert [d for d in window.dialogs if d[0] == "warning" and "cannot be written" in d[2]]


def test_worker_crash_without_a_result_is_reported(window):
    window._last_error, window._got_result, window._failure_shown = None, False, False
    window._on_finished(-1, "failed_to_start")
    assert "failed" in window.status_box.text() and "worker exit -1 (failed_to_start)" in window.status_box.text()
    assert window.dialogs and window.dialogs[-1][1] == "Run failed"
    assert "log" not in window.dialogs[-1][2].lower() and "Try again" in window.dialogs[-1][2]


@pytest.mark.parametrize("result", [{"views": []}, {"view": {}}])
def test_processing_failures_report_the_error_without_removed_log_controls(window, result):
    window._mode = "enhance"
    window._on_event({"event": "error", "message": "The output folder is read-only.", "code": "permission_denied"})
    window._on_event({"event": "result", "status": "failed", **result})
    assert "The output folder is read-only." in window.dialogs[-1][2]
    assert "see the log" not in window.dialogs[-1][2].lower()


def test_successful_and_cancelled_runs_show_no_failure(window):
    window._last_error, window._got_result, window._failure_shown = None, False, False
    window._on_finished(3, "normal")
    assert window.stage.text().startswith("Cancelled") and not window.dialogs
    window._on_finished(0, "normal")
    assert window.stage.text() == "Done" and not window.dialogs


def test_unwritable_output_folder_is_explained_and_the_window_stays_usable(window, tmp_path):
    """Found by the self-check: the job file is written into the output folder before the worker starts; an output
    folder that cannot be created crashed the slot and left Analyze disabled with no job and no message."""
    blocker = tmp_path / "not_a_folder"
    blocker.write_text("x", encoding="utf-8")
    window.set_input(str(tmp_path / "movie.mp4"))
    window.set_output(str(blocker / "out"))
    window.start_analyze()  # must not raise
    assert window.run_btn.isEnabled() and not window.cancel_btn.isEnabled() and not window.client.running
    assert window.stage.text() == "Failed — nothing was published"
    panel = window.status_box.text()
    assert "output_not_writable" in panel and "cannot be written" in panel
    assert [d for d in window.dialogs if d[0] == "warning" and "cannot be written" in d[2]]
    assert blocker.read_text(encoding="utf-8") == "x"


def test_the_log_states_when_the_package_was_shown_after_analyze(window, monkeypatch):
    """IRIS-037 (plan P0.6): the time from Analyze to the package on screen, which the operator actually waits for."""
    import time

    from PySide6.QtWidgets import QApplication

    opened = []
    monkeypatch.setattr(window, "load_package", lambda path: opened.append(path))
    window._analyze_t0 = time.monotonic() - 42.0
    window._on_event({"event": "result", "status": "complete", "package": "C:/runs/iris_run_x"})
    QApplication.processEvents()
    lines = [ln for ln in window.log.toPlainText().splitlines() if ln.startswith("timing: package shown")]
    assert opened == ["C:/runs/iris_run_x"] and len(lines) == 1
    assert 42.0 <= float(lines[0].split()[3]) < 60.0 and lines[0].endswith("s after Analyze")
    window._on_event({"event": "result", "status": "complete", "package": "C:/runs/iris_run_y"})  # e.g. opened later
    QApplication.processEvents()
    assert sum(ln.startswith("timing:") for ln in window.log.toPlainText().splitlines()) == 1


def test_the_package_is_shown_when_published_and_its_processed_fusion_when_the_run_ends(window, monkeypatch):
    """IRIS-039 P2.1: the verified package is opened on its announcement, the Processed fusion tab says it is being
    built, and the result only fills that tab in (the package is not opened again)."""
    import time
    from pathlib import Path
    from types import SimpleNamespace

    from PySide6.QtWidgets import QApplication

    opened, refreshed, shown = [], [], []

    def load(path, *, verification=None, preload=False):
        assert verification is None and not preload
        opened.append(path)
        window.model = SimpleNamespace(root=Path(path))

    monkeypatch.setattr(window, "load_package", load)
    monkeypatch.setattr(window, "_load_processed", lambda *a, **k: refreshed.append(True))
    monkeypatch.setattr(window.proc_tab, "show_empty", lambda text, can_create: shown.append((text, can_create)))
    window._analyze_t0 = time.monotonic() - 30.0
    window._on_event({"event": "artifact", "role": "run_package", "path": "C:/runs/iris_run_x", "processed_pending": True})
    QApplication.processEvents()
    assert opened == ["C:/runs/iris_run_x"] and refreshed == []
    assert len(shown) == 1 and "Preparing processed images" in shown[0][0] and shown[0][1] is False
    lines = [ln for ln in window.log.toPlainText().splitlines() if ln.startswith("timing: package shown")]
    assert len(lines) == 1 and 30.0 <= float(lines[0].split()[3]) < 50.0
    window._on_event({"event": "result", "status": "complete", "package": "C:/runs/iris_run_x", "summary": {}})
    QApplication.processEvents()
    assert opened == ["C:/runs/iris_run_x"] and refreshed == [True]
    assert sum(ln.startswith("timing:") for ln in window.log.toPlainText().splitlines()) == 1
    window.model = None
