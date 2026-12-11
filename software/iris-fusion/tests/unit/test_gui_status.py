"""Status panel, warnings, help and export of a result that needs review (r3 §6.3, §8.2, §9.4, §15.1, §21.1, §21.2).

Found by the r3 traceability pass: partially_validated is shown as a warning with the validated fraction; the status
panel lists concise warnings and the full log is expandable; the inspector warns in the estimator-disagreement band
and on a suspected fixed-pattern lock; a needs-review result is not exported silently; the ROI preview shows what the
crop excludes; the app includes acquisition guidance.

Owner feedback round 2 (2026-10-06): every finished run showed Warnings. The status panel now lists only what limits the
result as a whole; notes about individual frames go to Details and the pixel inspector (r3 §9.4 "shown on the frame").
"""

import json
import os
import shutil

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from iris_core.orchestrator import run_auto  # noqa: E402
from iris_core.review import frame_notes, package_warnings  # noqa: E402
from iris_testkit.chipclip import black, chip_frames, write_clip  # noqa: E402

SHIFTS = [(0, 0), (3, -2), (-4, 1), (2, 3), (-1, -4), (5, 2)]


@pytest.fixture(scope="module")
def pkg(tmp_path_factory):
    d = tmp_path_factory.mktemp("status")
    clip = write_clip(d / "chip.mp4", [black()] + chip_frames(SHIFTS, gains=[1.0, 0.9, 1.1, 0.95, 1.05, 0.85]))
    res = run_auto(clip, d / "auto")
    assert res.status["job_status"] == "complete"
    return res.path


def _edit(path, fn):
    data = json.loads(path.read_text(encoding="utf-8"))
    fn(data)
    path.write_text(json.dumps(data), encoding="utf-8")


def _flagged(pkg, dst):
    """A copy with every warning condition set in its records (display tests only; not a verified package)."""
    out = dst / pkg.name
    shutil.copytree(pkg, out)
    _edit(out / "manifest.json", lambda m: (m["status"].update(alignment_status="partially_validated"),
                                            m["input"].update(original_embedded=False)))
    _edit(out / "decisions.json", lambda d: (d.update(coverage={"supported": 0.91, "validated": 0.63}),
                                             d["roi"].update(review_suggested=True)))

    def trs(r):
        ts = r["translations"]
        ts[1].update(estimator_disagreement_px=1.2)
        ts[2].update(estimator_disagreement_px=1.7, fixed_pattern_suspected=True, integer_ambiguous=True)
    _edit(out / "provenance/registration.json", trs)
    _edit(out / "provenance/input_decode_report.json", lambda r: r.update(reported_frame_count=r["presented_frames"] + 1))
    return out


def test_package_warnings(pkg, tmp_path):
    assert package_warnings(pkg) == [] and frame_notes(pkg) == []  # an ordinary run: nothing to warn about
    flagged = _flagged(pkg, tmp_path)
    w = "\n".join(package_warnings(flagged))  # run level: the status panel
    assert "partially validated: 63% of the ROI has validated support (supported 91%)" in w and "not embedded" in w
    n = "\n".join(frame_notes(flagged))  # per frame: Details and the inspector
    assert "1.0–1.5 px warning band on frames" in n and "above 1.5 px on frames" in n
    assert "Integer shift ambiguous" in n and "fixed pattern lock suspected" in n
    assert "a presentation-timeline difference, not frame loss" in n
    assert not set(w.splitlines()) & set(n.splitlines())


@pytest.fixture
def window(monkeypatch, tmp_path):
    from PySide6.QtWidgets import QApplication

    import iris_gui.main_window as mw

    app = QApplication.instance() or QApplication([])
    dialogs = []
    for name in ("information", "warning", "critical"):
        monkeypatch.setattr(mw.QMessageBox, name,
                            staticmethod(lambda parent, title, text, *a, _n=name, **k: dialogs.append((_n, title, text))))
    monkeypatch.setattr(mw.ReportDialog, "exec",
                        lambda dialog: dialogs.append(("report", dialog.windowTitle(), dialog.report.toPlainText())))
    win = mw.MainWindow()
    win._quiet = True
    win.dialogs = dialogs
    win.set_output(str(tmp_path / "gui_out"))
    yield win
    win.close()
    app.processEvents()


def test_result_summary_omits_warnings_but_preserves_records_and_expandable_log(window, pkg, tmp_path):
    window.load_package(str(pkg))
    assert "<b>Warnings</b>" not in window.status_box.text()  # an ordinary supported run shows no warnings
    window.load_package(str(_flagged(pkg, tmp_path)))
    text = window.status_box.text()
    assert "Ready" in text and "Warnings" not in text and "not embedded" not in text
    assert window.model.status["alignment_status"] == "partially_validated"
    assert window.model.status["source_verification"] == "passed"
    assert not hasattr(window, "verify_btn")
    for k in ("Job:", "Source verification:", "Alignment:", "Selection:"):
        assert k not in text
    assert window.log.isHidden()
    assert not hasattr(window, "log_toggle")


def test_inspector_shows_coordinates_and_alignment_without_warning_prose(window, pkg, tmp_path):
    flagged = _flagged(pkg, tmp_path)
    window.load_package(str(flagged))
    reg = json.loads((flagged / "provenance/registration.json").read_text(encoding="utf-8"))
    slots = {int(t["source_slot"]): t for t in reg["translations"]}
    sm = window.model.slot_map("best_region")
    for slot, phrase in ((int(reg["translations"][1]["source_slot"]), "1.0–1.5 px warning band"),
                         (int(reg["translations"][2]["source_slot"]), "sensor-fixed pattern lock suspected")):
        ys, xs = np.nonzero(sm == slot)
        if len(xs) == 0:
            continue
        window._clicked("best_region", int(xs[0]), int(ys[0]))
        text = window.source_panel.info.toPlainText()
        assert phrase not in text and "⚠" not in text, (slot, slots[slot])
        assert "Source coordinate" in text and "Geometry status" in text
    window._show_details()
    details = window.dialogs[-1][2]
    assert "fixed-pattern lock suspected" in details and "estimator disagreement 1.20 px" in details
    assert details.startswith("Reference finalists:") and "warning band" not in details


def test_details_give_every_frame_a_reason_and_its_composite_share(window, pkg, tmp_path):
    out = tmp_path / pkg.name
    shutil.copytree(pkg, out)
    sel = json.loads((out / "provenance/selection_report.json").read_text(encoding="utf-8"))
    last = sel["frames"][-1]["ordinal"]  # pretend the last frame is usable but outside the scene (no screening reason)
    _edit(out / "decisions.json", lambda d: d.update(scene=[o for o in d["scene"] if o != last]))
    _edit(out / "provenance/selection_report.json", lambda r: r["frames"][-1].update(
        screening="", selection_reason=None, geometry_reasons=[], geometry_status=None, role="not used"))
    window.load_package(str(out))
    window._show_details()
    details = window.dialogs[-1][2]
    assert f"frame {last:>3}: not used — not part of the selected scene" in details
    assert "geometry None" not in details and "of the composite" in details
    ref = json.loads((out / "decisions.json").read_text(encoding="utf-8"))["reference"]["ordinal"]
    assert f"frame {ref:>3}: reference, geometry reference, " in details


def test_partial_result_exports_with_original_status_and_integrity_guard(window, pkg, tmp_path, monkeypatch):
    out = tmp_path / pkg.name
    shutil.copytree(pkg, out)
    _edit(out / "manifest.json", lambda m: m["status"].update(job_status="needs_review", alignment_status="insufficient"))
    window.load_package(str(out))
    started = []
    monkeypatch.setattr(window, "start_export", lambda p: started.append(p))
    import iris_gui.main_window as mw

    monkeypatch.setattr(mw.QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (str(tmp_path / "x.zip"), "")))
    assert "Partial result" in window.status_box.text()
    window._export()
    assert started == [str((tmp_path / "x.zip").resolve())]
    assert window.model.status["job_status"] == "needs_review"
    window.model.status["source_verification"] = "failed"
    window._export()
    assert len(started) == 1


def test_roi_preview_shades_what_the_crop_excludes(window, pkg, tmp_path):
    from PySide6.QtGui import QImage

    window.load_package(str(_flagged(pkg, tmp_path)))
    assert "uncertain ROI" in window.roi_preview.toolTip()
    img = window.roi_preview.pixmap().toImage().convertToFormat(QImage.Format.Format_RGB888)
    w, h, bpl = img.width(), img.height(), img.bytesPerLine()
    rgb = np.frombuffer(img.constBits(), np.uint8, h * bpl).reshape(h, bpl)[:, : 3 * w].reshape(h, w, 3).astype(int)
    dec = json.loads((window.model.root / "decisions.json").read_text(encoding="utf-8"))
    x0, y0, x1, y1 = dec["roi"]["re_expressed_in_reference_raster"]
    s = w / 1280
    if x0 * s >= 4:  # a column left of the ROI is tinted red; the ROI interior is not
        out = rgb[h // 2, 1]
        inside = rgb[int((y0 + y1) / 2 * s), int((x0 + x1) / 2 * s)]
        assert out[0] - out[2] > 20 and abs(int(inside[0]) - int(inside[2])) <= 2


def test_help_focuses_on_results_and_setup_is_adjacent(window):
    assert [a.text() for a in window.menuBar().actions()] == ["&Help", "&Settings"]
    titles = [a.text() for a in window.menuBar().actions()[0].menu().actions()]
    assert len(titles) == 2 and "Understanding the results…" in titles
    assert not any("Acquisition" in title for title in titles)
    window.show_claims()
    text = window.dialogs[-1][2]
    assert "Default" in text and "Alternatives" in text and "Verify" not in text
    assert "structure is real" not in text and "physical chip correctness" not in text
