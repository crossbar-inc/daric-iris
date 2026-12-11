"""The run panel shows the whole run (owner request 2026-10-07, IRIS-035; r3 §17.2), offscreen.

An Auto run's progress events carry the step, the whole-run fraction and the elapsed time: the panel shows "Step k of 11",
one bar for the whole run and a line with the step's own count and the elapsed time. No time left is shown: it was
measured too unreliable on a PC with varying load. Other jobs (verify, export, previews) keep the bar of their current
stage.
"""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")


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
    yield win
    win.close()
    app.processEvents()


def test_an_auto_run_shows_its_step_and_one_bar_for_the_whole_run(window):
    window._mode = "analyze"
    window.bar.setVisible(True)
    window._on_event({"event": "progress", "stage": "evaluating reference finalists", "done": 1, "total": 3, "step": 6,
                      "steps": 11, "step_name": "Choosing the reference", "overall": 0.38, "elapsed_s": 65.0})
    assert window.stage.text() == "Step 6 of 11 · Choosing the reference"
    assert (window.bar.minimum(), window.bar.maximum(), window.bar.value()) == (0, 1000, 380)
    assert window.stage_detail.isVisibleTo(window)
    assert window.stage_detail.text() == "evaluating reference finalists (1/3) · 1:05 elapsed"
    window._on_event({"event": "progress", "stage": "shortlisting reference candidates", "done": None, "total": None,
                      "step": 6, "steps": 11, "step_name": "Choosing the reference", "overall": 0.2, "elapsed_s": 3.4})
    assert window.stage_detail.text() == "shortlisting reference candidates · 0:03 elapsed"


def test_other_jobs_keep_the_bar_of_their_stage(window):
    window._mode = "verify"
    window._on_event({"event": "progress", "stage": "verifying the package", "done": 2, "total": 6})
    assert window.stage.text() == "verifying the package (2/6)"
    assert (window.bar.maximum(), window.bar.value()) == (6, 2) and not window.stage_detail.isVisibleTo(window)


def test_elapsed_time_reads_minutes_and_seconds():
    from iris_gui.main_window import elapsed_text

    assert elapsed_text(None) == ""
    assert elapsed_text(9.7) == "0:09 elapsed"
    assert elapsed_text(65) == "1:05 elapsed"
    assert elapsed_text(1734.5) == "28:54 elapsed"
