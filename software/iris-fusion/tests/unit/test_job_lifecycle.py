"""Job lifecycle as the operator sees it (r3 §2.4, §17.2, §17.3): one heavy job at a time (Analyze is disabled while a
job runs), and progress names the decode/analysis stages separately from packaging and verification."""

import io
import json
import os
import time

import pytest

from iris_core import protocol
from iris_testkit.chipclip import black, chip_frames, write_clip

SHIFTS = [(0, 0), (3, -2), (-4, 1), (2, 3), (-1, -4), (5, 2)]


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    d = tmp_path_factory.mktemp("life")
    return write_clip(d / "chip.mp4", [black()] + chip_frames(SHIFTS, gains=[1.0, 0.9, 1.1, 0.95, 1.05, 0.85]))


@pytest.fixture(scope="module")
def analyze_events(clip, tmp_path_factory):
    from iris_worker.main import run_job

    buf = io.StringIO()
    assert run_job(protocol.new_job("analyze", str(clip), str(tmp_path_factory.mktemp("life_out"))), buf) == 0
    return [json.loads(x) for x in buf.getvalue().splitlines() if x.strip()]


def test_progress_reports_analysis_and_packaging_as_separate_stages(analyze_events):
    prog = [e for e in analyze_events if e["event"] == "progress"]
    stages = [e["stage"] for e in prog]
    order = ["indexing", "caching candidate frames", "evaluating reference finalists", "scoring local quality",
             "writing the package", "verifying the package", "building the processed fusion (derivative views)"]
    firsts = [stages.index(s) for s in order]
    assert stages[0] == "indexing" and firsts == sorted(firsts)  # each announced, in the run's order
    pack = prog[stages.index("writing the package")]
    assert pack["overall"] < 0.9  # packaging and verification are announced, not hidden at "99%" (r3 §17.2)
    post = [i for i, s in enumerate(stages) if s.startswith(("building the processed fusion", "processing:"))]
    assert min(post) > stages.index("verifying the package")  # the processed fusion follows publication (r3 §14.5)
    for e in prog:
        if e.get("done") is not None and e.get("total"):
            assert 0 <= e["done"] <= e["total"], e


def test_an_auto_run_reports_its_whole_progress(analyze_events):
    """IRIS-035: every event of an Auto run says which of the 11 steps runs, the whole run's fraction (never moving
    backwards) and the elapsed time."""
    prog = [e for e in analyze_events if e["event"] == "progress"]
    steps = [e["step"] for e in prog]
    assert all(e["steps"] == 11 for e in prog) and steps == sorted(steps) and set(steps) == set(range(1, 12))
    names = {e["step"]: e["step_name"] for e in prog}
    assert names[1] == "Reading every frame" and names[6] == "Choosing the reference" and names[11].startswith("Building")
    overall = [e["overall"] for e in prog]
    assert overall == sorted(overall) and overall[0] == 0.0 and overall[-1] > 0.95
    elapsed = [e["elapsed_s"] for e in prog]
    assert elapsed == sorted(elapsed) and all("remaining_s" not in e for e in prog)


def test_analyze_is_disabled_while_a_job_runs(clip, tmp_path, monkeypatch):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    import iris_gui.main_window as mw

    app = QApplication.instance() or QApplication([])
    for name in ("information", "warning", "critical"):
        monkeypatch.setattr(mw.QMessageBox, name, staticmethod(lambda *a, **k: None))
    win = mw.MainWindow()
    try:
        win.set_output(str(tmp_path / "gui_out"))
        win.set_input(str(clip))
        done = []
        win.client.finished.connect(lambda code, kind: done.append(code))
        win.start_probe()
        assert win.client.running and not win.run_btn.isEnabled() and win.cancel_btn.isEnabled()
        win.start_analyze()  # refused while the job runs: still one job, nothing queued
        # found by this test: the refusal used to re-enable Analyze, disable Cancel and switch the event mode
        assert not win.run_btn.isEnabled() and win.cancel_btn.isEnabled() and win._mode == "probe"
        t0 = time.time()
        while not done and time.time() - t0 < 120:
            app.processEvents()
            time.sleep(0.05)
        app.processEvents()
        assert done == [0] and win.run_btn.isEnabled() and not win.cancel_btn.isEnabled()
    finally:
        win.close()
        app.processEvents()
