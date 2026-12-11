"""Advanced overrides in the GUI (r3 §2.2, §2.4, §15.3; X1, X2), offscreen with real worker processes.

The panel collects excluded frames, a preferred reference, an ROI (entered, or drawn on the Consensus tab) and a
presentation-time interval; "Rerun with constraints" reruns Auto on the same recording, which the engine checks by
hash before decoding. The new package is user_adjusted and records what was applied.
"""

import io
import json
import os
import time
from contextlib import redirect_stdout
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from iris_core.decoders import UnsupportedInputError  # noqa: E402
from iris_core.hashing import file_sha256  # noqa: E402
from iris_core.orchestrator import run_auto  # noqa: E402
from iris_testkit.chipclip import black, chip_frames, write_clip  # noqa: E402

SHIFTS = [(0, 0), (3, -2), (-4, 1), (2, 3), (-1, -4), (5, 2)]
GAINS = [1.0, 0.9, 1.1, 0.95, 1.05, 0.85]


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    d = tmp_path_factory.mktemp("adv")
    clip = write_clip(d / "chip.mp4", [black()] + chip_frames(SHIFTS, gains=GAINS))  # 0 dark; 1-6 lit; 2 fps
    other = write_clip(d / "other.mp4", [black()] + chip_frames(SHIFTS, gains=GAINS[::-1]))
    res = run_auto(clip, d / "auto")
    assert res.status["job_status"] == "complete"
    return res.path, clip, other


@pytest.fixture
def window(monkeypatch, tmp_path):
    from PySide6.QtWidgets import QApplication

    import iris_gui.main_window as mw

    app = QApplication.instance() or QApplication([])
    dialogs = []
    for name in ("information", "warning", "critical"):
        monkeypatch.setattr(mw.QMessageBox, name,
                            staticmethod(lambda parent, title, text, *a, _n=name, **k: dialogs.append((_n, title, text))))
    win = mw.MainWindow()
    win._quiet = True
    win.dialogs = dialogs
    win.set_output(str(tmp_path / "gui_out"))
    win.codes = []
    win.client.finished.connect(lambda code, kind: win.codes.append(code))
    yield win
    if win.advanced_panel is not None:
        win.advanced_panel.close()
    win.close()
    app.processEvents()


def _wait(win, n, timeout_s=600):
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    t0 = time.time()
    while len(win.codes) < n and time.time() - t0 < timeout_s:
        app.processEvents()
        time.sleep(0.05)
    app.processEvents()
    assert len(win.codes) >= n, "the job did not finish"
    return win.codes[-1]


def test_engine_refuses_a_different_recording_before_decoding(setup, tmp_path):
    from iris_core import protocol
    from iris_worker.main import run_job

    _, clip, other = setup
    with pytest.raises(UnsupportedInputError) as exc:
        run_auto(other, tmp_path / "x", expected_input_sha256=file_sha256(clip))
    assert exc.value.code == "input_mismatch" and "not the recording this rerun refers to" in exc.value.message
    buf = io.StringIO()
    code = run_job(protocol.new_job("analyze", str(other), str(tmp_path / "w"), expected_input_sha256=file_sha256(clip)), buf)
    ev = [json.loads(x) for x in buf.getvalue().splitlines() if x.strip()]
    assert code == 1 and any(e["event"] == "error" and e["code"] == "input_mismatch" for e in ev)
    assert not list((tmp_path / "w").glob("*/manifest.json"))  # nothing published
    from iris_cli.main import main

    out = io.StringIO()
    with redirect_stdout(out):
        rc = main(["analyze", "--input", str(other), "--output", str(tmp_path / "c"), "--expected-sha256", "0" * 64])
    assert rc == 1 and "input_mismatch" in out.getvalue()


def test_panel_loads_the_package_and_builds_constraints(window, setup):
    from PySide6.QtCore import Qt

    pkg, _, _ = setup
    window.load_package(str(pkg))
    window._advanced()
    p = window.advanced_panel
    assert p.isVisible() and p.frames.count() == 7 and p.reference.currentData() is None and not p.roi_on.isChecked()
    dec = json.loads((pkg / "decisions.json").read_text(encoding="utf-8"))
    assert [s.value() for s in p.roi] == dec["roi"]["re_expressed_in_reference_raster"]
    assert p.roi_frame.currentData() == dec["reference"]["ordinal"] and p.constraints() == {}
    p.frames.item(2).setCheckState(Qt.CheckState.Checked)
    p.reference.setCurrentIndex(p.reference.findData(5))
    p.time_on.setChecked(True)
    p.t0.setValue(0.4)
    p.t1.setValue(3.1)
    p.set_roi((200, 80, 1100, 650), 5)
    assert p.constraints() == {"exclude": [2], "reference": 5, "roi": [200, 80, 1100, 650], "roi_frame": 5,
                               "time_interval_ms": [400.0, 3100.0]}
    p.clear()
    assert p.constraints() == {}


def test_roi_drawn_on_the_consensus_tab_becomes_a_native_roi(window, setup):
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QGraphicsView

    pkg, _, _ = setup
    window.load_package(str(pkg))
    window._advanced()
    window._draw_roi()
    canvas = window.product_tabs["consensus"].canvas
    assert window.tabs.currentWidget() is window.consensus_panel
    assert canvas.dragMode() == QGraphicsView.DragMode.NoDrag
    g = window.model.geometry
    assert canvas.finish_roi(QPointF(10.2, 5.7), QPointF(100.5, 80.1)) == (10, 5, 101, 81)
    p = window.advanced_panel
    ref = json.loads((pkg / "decisions.json").read_text(encoding="utf-8"))["reference"]["ordinal"]
    assert [s.value() for s in p.roi] == [g["origin_x"] + 10, g["origin_y"] + 5, g["origin_x"] + 101, g["origin_y"] + 81]
    assert p.roi_on.isChecked() and p.roi_frame.currentData() == ref
    # a real drag on the viewport draws the rectangle and restores panning afterwards
    canvas.resize(400, 300)
    canvas.native()
    window._draw_roi()
    got = []
    canvas.roi_drawn.connect(lambda *r: got.append(r))
    vp = canvas.viewport()
    QTest.mousePress(vp, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(20, 20))
    QTest.mouseMove(vp, QPoint(80, 60))
    QTest.mouseRelease(vp, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(120, 90))
    assert len(got) == 1 and got[0][2] - got[0][0] >= 99 and got[0][3] - got[0][1] >= 69
    assert canvas.dragMode() == QGraphicsView.DragMode.ScrollHandDrag


@pytest.mark.parametrize("mode", ["full", "compact"])
def test_rerun_with_constraints_from_the_panel(window, setup, mode):
    import dataclasses

    from PySide6.QtCore import Qt

    from .test_gui_gds_preload import spin

    pkg, clip, _ = setup
    window.set_input(str(clip))
    window.load_package(str(pkg))
    window.run_preferences = dataclasses.replace(window.run_preferences, output_mode=mode)
    window._advanced()
    p = window.advanced_panel
    p.frames.item(2).setCheckState(Qt.CheckState.Checked)
    p.reference.setCurrentIndex(p.reference.findData(5))
    p.time_on.setChecked(True)
    p.t0.setValue(0.4)
    p.t1.setValue(3.1)
    p.set_roi((200, 80, 1100, 650), 5)
    next(b for b in p.findChildren(type(window.run_btn)) if b.text() == "Rerun with constraints").click()
    jobs = sorted((Path(window.output_path) / ".jobs").glob("job_*.json"))
    job = json.loads(jobs[-1].read_text(encoding="utf-8"))
    assert job["params"]["expected_input_sha256"] == file_sha256(clip)
    assert _wait(window, 1) == 0
    from PySide6.QtWidgets import QApplication
    spin(QApplication.instance(), lambda: window._active_archive is not None)
    root = window._active_archive.root
    assert root != pkg and window._active_archive.mode == mode
    dec = json.loads((root / "decisions.json").read_text(encoding="utf-8"))
    ap = dec["constraints_applied"]
    manifest = root / "manifest.json"
    status = json.loads(manifest.read_text(encoding="utf-8"))["status"]
    assert status["selection_status"] == "user_adjusted" and dec["reference"]["ordinal"] == 5
    assert ap["excluded"] == [2] and ap["outside_time_interval"] == [0] and ap["roi"]["frame"] == 5
    assert "Operator constraints (user_adjusted): excluded frames [2]" in window.choices.toPlainText()
    assert window.model.root == root and window._active_archive.live and window._compact_root is None
    assert window.export_btn.isEnabled() and window.source_panel.isEnabled()
    assert all(window.tabs.isTabEnabled(i) for i in range(window.tabs.count()))
    saved = window._active_archive.archive
    window.close()
    assert not root.exists() and saved.is_file()  # includes Windows virtualized AppData storage


def test_rerun_on_another_movie_is_refused_and_explained(window, setup, monkeypatch):
    import iris_gui.main_window as mw

    pkg, _, other = setup
    window.load_package(str(pkg))
    monkeypatch.setattr(mw.QFileDialog, "getOpenFileName", staticmethod(lambda *a, **k: (str(other), "")))
    window.rerun_with_constraints({"exclude": [2]})
    assert _wait(window, 1) == 1
    assert "input_mismatch" in window.status_box.text() and "not the recording this rerun refers to" in window.status_box.text()
    assert window.model.root == pkg  # still the opened package; nothing new was published


def test_invalid_constraints_are_refused_before_a_job_starts(window, setup):
    pkg, clip, _ = setup
    window.set_input(str(clip))
    window.load_package(str(pkg))
    window.rerun_with_constraints({"roi": [500, 80, 100, 650]})
    assert not window.client.running and window.dialogs and window.dialogs[-1][1] == "Advanced overrides"
