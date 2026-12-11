"""Targeted interventions (r3 §15.3; X10).

Uncertain inclusive crop -> confirm (recorded in logs/operator_review.json) or adjust the ROI; misalignment confined to
a region -> inspect the local alignment map or explicitly narrow the field (a proposed ROI for a constrained rerun);
too few useful observations -> inspect the best source, with guidance for another capture.
"""

import io
import itertools
import json
import os
import shutil
import time

import numpy as np
import pytest

from iris_core.export import export_zip
from iris_core.imageio import read_png, write_png
from iris_core.orchestrator import run_auto
from iris_core.review import (
    CAPTURE_GUIDANCE,
    REVIEW_LOG,
    largest_clear_rect,
    narrowed_field,
    package_reviews,
    record_operator_review,
    review_log,
)
from iris_core.verify import verify_run
from iris_testkit.chipclip import black, chip_frames, write_clip

SHIFTS = [(0, 0), (3, -2), (-4, 1), (2, 3), (-1, -4), (5, 2)]


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    d = tmp_path_factory.mktemp("review")
    clip = write_clip(d / "chip.mp4", [black()] + chip_frames(SHIFTS, gains=[1.0, 0.9, 1.1, 0.95, 1.05, 0.85]))
    res = run_auto(clip, d / "auto")
    assert res.status["job_status"] == "complete"
    return res.path, clip


def _copy(pkg, dst):
    out = dst / pkg.name
    shutil.copytree(pkg, out)
    return out


def _edit_json(path, fn):
    data = json.loads(path.read_text(encoding="utf-8"))
    fn(data)
    path.write_text(json.dumps(data), encoding="utf-8")


def _with_misalignment(pkg, dst):
    """A copy whose alignment map has a contradicted top-left corner and whose status says local_ambiguity."""
    out = _copy(pkg, dst)
    amap = read_png(out / "maps/local_alignment_status.png")
    amap[:40, :48] = 3
    write_png(out / "maps/local_alignment_status.png", amap)
    _edit_json(out / "manifest.json", lambda m: m["status"].update(alignment_status="local_ambiguity"))
    return out


# --- rules -------------------------------------------------------------------------------------------------------------
def _brute(blocks):
    best = 0
    bh, bw = blocks.shape
    for y0, x0 in itertools.product(range(bh), range(bw)):
        for y1, x1 in itertools.product(range(y0 + 1, bh + 1), range(x0 + 1, bw + 1)):
            if not blocks[y0:y1, x0:x1].any():
                best = max(best, (y1 - y0) * (x1 - x0))
    return best


def test_largest_clear_rect():
    assert largest_clear_rect(np.zeros((70, 83), bool)) == (0, 0, 83, 70)  # partial border blocks reach the edges
    bad = np.zeros((64, 80), bool)
    bad[:, 60:] = True
    assert largest_clear_rect(bad) == (0, 0, 56, 64)  # block-aligned and conservative
    assert largest_clear_rect(np.ones((16, 16), bool)) is None
    rng = np.random.default_rng(0)
    for _ in range(25):
        bad = rng.random((48, 56)) < 0.002
        r = largest_clear_rect(bad)
        x0, y0, x1, y1 = r
        assert not bad[y0:y1, x0:x1].any()
        blocks = bad.reshape(6, 8, 7, 8).any(axis=(1, 3))
        assert (x1 - x0) * (y1 - y0) == _brute(blocks) * 64


def test_narrowed_field_avoids_the_contradicted_region(run, tmp_path):
    pkg, _ = run
    assert narrowed_field(pkg) is None or narrowed_field(pkg)["avoided_pixels"] > 0
    bad_pkg = _with_misalignment(pkg, tmp_path)
    p = narrowed_field(bad_pkg)
    reg = json.loads((pkg / "provenance/registration.json").read_text(encoding="utf-8"))
    g = reg["output_geometry"]
    x0, y0, x1, y1 = p["output_rect"]
    amap = read_png(bad_pkg / "maps/local_alignment_status.png")
    assert not np.isin(amap[y0:y1, x0:x1], (3, 4)).any() and 0 < p["kept_fraction"] < 1
    assert p["roi"] == [g["origin_x"] + x0, g["origin_y"] + y0, g["origin_x"] + x1, g["origin_y"] + y1]
    ref = json.loads((pkg / "decisions.json").read_text(encoding="utf-8"))["reference"]["ordinal"]
    assert p["roi_frame"] == ref


def test_reviews_that_apply(run, tmp_path):
    pkg, _ = run
    assert package_reviews(pkg) == []  # an ordinary high-confidence run is not interrupted
    roi_pkg = _copy(pkg, tmp_path / "roi")
    _edit_json(roi_pkg / "decisions.json", lambda d: d["roi"].update(review_suggested=True, confidence="low"))
    (rv,) = package_reviews(roi_pkg)
    assert rv["kind"] == "roi_uncertain" and not rv["resolved"] and rv["actions"] == ["confirm_roi", "adjust_roi"]
    record_operator_review(roi_pkg, {"kind": "roi_confirmed", "roi": rv["roi"]})
    assert package_reviews(roi_pkg)[0]["resolved"]
    (mis,) = package_reviews(_with_misalignment(pkg, tmp_path / "mis"))
    assert mis["kind"] == "regional_misalignment" and mis["proposal"]["kept_fraction"] < 1 and "narrow the field" in mis["message"]
    few = _copy(pkg, tmp_path / "few")
    _edit_json(few / "decisions.json", lambda d: d.update(selected_ordinals=d["selected_ordinals"][:2]))
    (tf,) = package_reviews(few)
    sel = json.loads((pkg / "provenance/selection_report.json").read_text(encoding="utf-8"))["frames"]
    best = max((f for f in sel if f["selected"]), key=lambda f: (f["composite_area_fraction"], -f["ordinal"]))["ordinal"]
    assert tf["kind"] == "too_few_observations" and tf["best_source"] == best and tf["guidance"] == CAPTURE_GUIDANCE


def test_recorded_contradictions_raise_the_review(tmp_path):
    """Found by the acc2 self-check: in real packages contradicted cells are excluded from the contradicted frame and
    another frame supplies them, so the alignment map never shows codes 3/4. The review must read the recorded
    contradiction rectangles (registration.json consensus.excluded_rects), the format the pipeline writes."""
    from .test_package_verify import _build

    pkg, report = _build(tmp_path, seed=7)  # slot 1 has a recorded contradiction rectangle (5, 5, 20, 15)
    assert report["passed"]
    assert package_reviews(pkg) == []  # its status is not local_ambiguity: no review
    _edit_json(pkg / "manifest.json", lambda m: m["status"].update(alignment_status="local_ambiguity"))
    amap = pkg / "maps/local_alignment_status.png"  # the map alone would never have raised it (absent or without 3/4)
    assert not amap.is_file() or not np.isin(read_png(amap), (3, 4)).any()
    (rv,) = package_reviews(pkg)
    frames = {int(f["source_slot"]): int(f["decoded_ordinal"])
              for f in json.loads((pkg / "provenance/frames.json").read_text(encoding="utf-8"))["frames"]}
    assert rv["kind"] == "regional_misalignment" and rv["frames"] == [frames[1]]
    x0, y0, x1, y1 = rv["proposal"]["output_rect"]
    assert x1 <= 5 or x0 >= 20 or y1 <= 5 or y0 >= 15  # the narrowed field avoids the contradicted rectangle


def test_review_log_stays_outside_the_verified_package(run, tmp_path):
    pkg = _copy(run[0], tmp_path)
    hashes = (pkg / "provenance/file_hashes.json").read_bytes()
    record_operator_review(pkg, {"kind": "roi_confirmed", "roi": [1, 2, 3, 4]})
    record_operator_review(pkg, {"kind": "roi_confirmed", "roi": [1, 2, 3, 5]})
    assert [e["roi"] for e in review_log(pkg)] == [[1, 2, 3, 4], [1, 2, 3, 5]] and (pkg / REVIEW_LOG).is_file()
    assert (pkg / "provenance/file_hashes.json").read_bytes() == hashes
    assert verify_run(pkg, "canonical")["passed"]
    rep = export_zip(pkg, tmp_path / "x.zip")
    assert rep["passed"], rep["problems"]


def test_probe_decodes_a_requested_frame(run, tmp_path):
    from iris_core import protocol
    from iris_worker.main import run_job

    _, clip = run
    buf = io.StringIO()
    assert run_job(protocol.new_job("probe", str(clip), str(tmp_path / "p"), frame_ordinal=4), buf) == 0
    art = next(json.loads(x) for x in buf.getvalue().splitlines() if '"role": "preview"' in x)
    report = json.loads((tmp_path / "p/probe.json").read_text(encoding="utf-8"))
    assert art["ordinal"] == 4 and report["frames_decoded"] == 5 and report["preview_rule"] == "requested frame 4"


# --- GUI (offscreen) ---------------------------------------------------------------------------------------------------
@pytest.fixture
def window(monkeypatch, tmp_path):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    import iris_gui.main_window as mw

    app = QApplication.instance() or QApplication([])
    for name in ("information", "warning", "critical"):
        monkeypatch.setattr(mw.QMessageBox, name, staticmethod(lambda *a, **k: None))
    win = mw.MainWindow()
    win._quiet = True
    win.set_output(str(tmp_path / "gui_out"))
    yield win
    if win.advanced_panel is not None:
        win.advanced_panel.close()
    win.close()
    app.processEvents()


@pytest.mark.parametrize("kind", ["ordinary", "roi", "misalignment", "observations"])
def test_post_run_reviews_are_not_presented_or_applied(window, run, tmp_path, kind):
    from PySide6.QtWidgets import QLabel, QPushButton

    pkg = _with_misalignment(run[0], tmp_path) if kind == "misalignment" else _copy(run[0], tmp_path)
    if kind == "roi":
        _edit_json(pkg / "decisions.json", lambda d: d["roi"].update(review_suggested=True, confidence="low"))
    if kind == "observations":
        _edit_json(pkg / "decisions.json", lambda d: d.update(selected_ordinals=d["selected_ordinals"][:2]))
    before = {p.relative_to(pkg): p.read_bytes() for p in pkg.rglob("*") if p.is_file()}
    window.load_package(str(pkg))
    assert not hasattr(window, "review_box") and not hasattr(window, "_narrow_field")
    assert not any(b.objectName().startswith("review_") for b in window.findChildren(QPushButton))
    assert not any("Local alignment contradictions" in label.text() for label in window.findChildren(QLabel))
    assert window.advanced_panel is None
    assert window.choices.isHidden() and window.roi_preview.isHidden() and window.log.isHidden()
    assert before == {p.relative_to(pkg): p.read_bytes() for p in pkg.rglob("*") if p.is_file()}
    if kind != "ordinary":
        assert package_reviews(pkg)  # Internal records survive; only their automatic UI was removed.


def test_insufficient_observations_dialog_previews_the_best_frame(window, run):
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication, QMessageBox

    _, clip = run
    window.set_input(str(clip))
    seen = {}

    def answer():
        box = QApplication.activeModalWidget()
        if isinstance(box, QMessageBox):
            seen["text"] = box.text() + " " + box.informativeText()
            next(b for b in box.buttons() if b.text() == "Show the best frame").click()
        else:
            QTimer.singleShot(50, answer)

    QTimer.singleShot(50, answer)
    window._review({"kind": "insufficient_observations", "message": "No frame with usable structure was found.", "best_frame": 3})
    assert "Best screened frame: 3" in seen["text"] and "record again" in seen["text"]
    t0 = time.time()
    while (window.preview_client.running or window.preview_info is None) and time.time() - t0 < 120:
        QApplication.instance().processEvents()
        time.sleep(0.05)
    assert "decoded frame 3" in window.preview_label.text()
    assert "the frame named by the review" in window.preview_label.toolTip()
