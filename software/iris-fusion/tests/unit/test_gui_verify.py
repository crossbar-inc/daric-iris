"""Independent verification from the GUI in both scopes (r3 §13.3; X8).

The canonical scope checks the package against its saved canonical frames; the original scope first re-decodes the
original movie (the embedded copy, or a movie the operator locates, whose hash must match the recorded input) and
checks the selected frames' canonical rasters, then runs the canonical checks. Both run in a worker process.
"""

import os
import time

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from iris_core.orchestrator import run_auto  # noqa: E402
from iris_testkit.chipclip import chip_frames, write_clip  # noqa: E402

SHIFTS = [(0, 0), (3, -2), (-4, 1), (2, 3), (-1, -4), (5, 2)]


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    d = tmp_path_factory.mktemp("gui_verify")
    clip = write_clip(d / "chip.mp4", chip_frames(SHIFTS, gains=[1.0, 0.9, 1.1, 0.95, 1.05, 0.85]))
    res = run_auto(clip, d / "out")
    assert res.status["job_status"] == "complete"
    other = write_clip(d / "other.mp4", chip_frames(SHIFTS[:4], gains=[1.0, 0.8, 1.2, 0.9]))
    return res.path, clip, other


@pytest.fixture
def window(monkeypatch, tmp_path):
    from PySide6.QtWidgets import QApplication

    import iris_gui.main_window as mw

    app = QApplication.instance() or QApplication([])
    dialogs = []
    for name in ("information", "warning", "critical"):
        record = staticmethod(lambda parent, title, text, *a, _n=name, **k: dialogs.append((_n, title, text)))
        monkeypatch.setattr(mw.QMessageBox, name, record)
    win = mw.MainWindow()
    win.set_output(str(tmp_path / "gui_out"))
    win.dialogs = dialogs
    win.finished_codes = []
    win.client.finished.connect(lambda code, kind: win.finished_codes.append(code))
    yield win
    win.close()
    app.processEvents()


def _run_job(win, start, timeout_s=300):
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    n = len(win.finished_codes)
    start()
    t0 = time.time()
    while len(win.finished_codes) == n and time.time() - t0 < timeout_s:
        app.processEvents()
        time.sleep(0.05)
    app.processEvents()
    assert len(win.finished_codes) > n, "the verify job did not finish"
    return win.finished_codes[-1]


def test_both_scopes_verify_from_the_gui(window, run):
    pkg, _, _ = run
    window.load_package(str(pkg))
    assert window._embedded_original()
    assert _run_job(window, lambda: window.start_verify("canonical")) == 0
    title, text = window.dialogs[-1][1:]
    assert title == "Verification" and "Scope: canonical" in text and "Status: passed" in text and "0 mismatches" in text
    assert "canonical scope" in window.verify_label.text() and "passed" in window.verify_label.text()
    assert window.stage.text() == "Verification passed"
    assert _run_job(window, lambda: window.start_verify("original")) == 0
    kind, title, text = window.dialogs[-1]
    rep = window.last_verification
    n = rep["counts"]["original_container"]["selected_frames"]
    assert kind == "information" and "Scope: original (re-decoded the original movie" in text and "Status: passed" in text
    assert n >= 3 and f"{n} of {n} selected frames reproduce their canonical rasters (no decoder drift)" in text
    assert any(c["check"].startswith("re-decoded selected frames") and c["passed"] for c in rep["checks"])
    assert "original scope" in window.verify_label.text() and f"{n}/{n} frames re-decoded" in window.verify_label.text()


def test_original_scope_with_a_located_movie(window, run, monkeypatch):
    """When the original is not embedded the operator locates it; the verifier checks its hash. A wrong movie fails
    with the reason shown; a cancelled file dialog starts no job."""
    import iris_gui.main_window as mw

    pkg, clip, other = run
    window.load_package(str(pkg))
    monkeypatch.setattr(window, "_embedded_original", lambda: False)
    picked = {"path": str(clip)}
    monkeypatch.setattr(mw.QFileDialog, "getOpenFileName", staticmethod(lambda *a, **k: (picked["path"], "")))
    assert _run_job(window, lambda: window.start_verify("original")) == 0
    assert "Status: passed" in window.dialogs[-1][2]
    picked["path"] = str(other)
    assert _run_job(window, lambda: window.start_verify("original")) == 1
    kind, _, text = window.dialogs[-1]
    assert kind == "warning" and "Status: failed" in text
    assert "Failed: original container hash matches the recorded input hash" in text
    assert window.stage.text() == "Verification did not pass — see the report" and "failed" in window.verify_label.text()
    picked["path"] = ""
    before = len(window.finished_codes)
    window.start_verify("original")
    assert not window.client.running and len(window.finished_codes) == before


def test_scope_choice_dialog_starts_the_chosen_scope(window, run, monkeypatch):
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication, QMessageBox

    pkg, _, _ = run
    window.load_package(str(pkg))
    started = []
    monkeypatch.setattr(window, "start_verify", lambda scope="canonical", movie=None: started.append(scope))
    seen = {}

    def answer(label):
        box = QApplication.activeModalWidget()
        if isinstance(box, QMessageBox):
            seen["text"] = box.text() + " " + box.informativeText()
            next(b for b in box.buttons() if b.text() == label).click()
        else:
            QTimer.singleShot(50, lambda: answer(label))

    for label in ("Original movie", "Canonical sources"):
        QTimer.singleShot(50, lambda lb=label: answer(lb))
        window._verify()
    assert started == ["original", "canonical"]
    assert "source pixel matches" in seen["text"] and "embedded in the package" in seen["text"]


def test_verification_text_states_partial_reports_as_not_passed():
    from iris_gui.main_window import MainWindow

    rep = {"verification_scope": "original", "status": "partial", "passed": False, "incomplete": True, "counts": {},
           "claim": "SOURCE PROVENANCE AND ARITHMETIC ONLY",
           "checks": [{"check": "original container available for scope B", "passed": False,
                       "reason": "original not embedded or linked"}]}
    summary, text = MainWindow.verification_text(rep)
    assert "Status: partial" in text and "not a pass" in text
    assert "Failed: original container available for scope B — original not embedded or linked" in text
    assert "partial" in summary and "0/1 checks" in summary
