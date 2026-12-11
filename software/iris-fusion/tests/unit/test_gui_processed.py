"""The Processed fusion tab and the processing steps of the Adjust panel (r3 §14.5 [r3-D2], [r3-D4]; GUI, offscreen,
real worker processes).

The tab shows the package's processed fusion under its label (how it was built in the label's tooltip; the parent-file
check only when it fails), hold-to-compare shows the faithful composite, and a click reports the composite's unchanged
sample plus what the processed view shows; Source boundaries draws the composite's seams on every view, and each preset
shows its own image. A package without processed views offers to create them. Adjust starts from
the shown preset with every value; processing changes preview in the background, display changes on a preview are
instant and equal to the full computation, and a save adopts the previewed files. Group averaging is refused for the
consensus.
"""

import os
import shutil
import time

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from iris_core.imageio import read_png  # noqa: E402
from iris_core.orchestrator import run_auto  # noqa: E402
from iris_core.processing import ProcessParams, processed_fusion_views, render_processed  # noqa: E402
from iris_core.verify import verify_run  # noqa: E402
from iris_testkit.chipclip import black, chip_frames, write_clip  # noqa: E402

SHIFTS = [(0, 0), (3, -2), (-4, 1), (2, 3), (-1, -4), (5, 2)]


@pytest.fixture(scope="module")
def pkg(tmp_path_factory):
    d = tmp_path_factory.mktemp("gui_processed")
    clip = write_clip(d / "chip.mp4", [black()] + chip_frames(SHIFTS, gains=[1.0, 0.9, 1.1, 0.95, 1.05, 0.85]))
    res = run_auto(clip, d / "auto", requested={"processing": {"presets": ["gentle", "strong"]}})
    assert set(processed_fusion_views(res.path)) == {"gentle", "strong"}
    return res.path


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
    yield win
    win.close()
    app.processEvents()


def _wait(cond, timeout_s=180):
    from PySide6.QtWidgets import QApplication

    t0 = time.time()
    while not cond() and time.time() - t0 < timeout_s:
        QApplication.processEvents()
        time.sleep(0.05)
    QApplication.processEvents()
    return cond()


def _shown(canvas) -> np.ndarray:
    from PySide6.QtGui import QImage

    img = canvas._base.pixmap().toImage().convertToFormat(QImage.Format.Format_Grayscale8)
    w, h, bpl = img.width(), img.height(), img.bytesPerLine()
    return np.frombuffer(img.constBits(), np.uint8, h * bpl).reshape(h, bpl)[:, :w].copy()


def _open(window, path):
    window.load_package(str(path))
    tab = window.proc_tab
    _select(tab, processed_fusion_views(path)["strong"])
    tab.adjust_btn.setChecked(True)
    return tab


def _select(tab, rec):
    tab.view_box.setCurrentIndex(tab.view_box.findData(rec["view_id"]))


def test_processed_tab_shows_labels_compare_and_inspector(window, pkg):
    window.load_package(str(pkg))
    tab = window.proc_tab
    recs = processed_fusion_views(pkg)
    from iris_core.image_bases import CLEANUP_TITLE, TITLES
    assert [tab.view_box.itemText(i) for i in range(tab.view_box.count())] == [CLEANUP_TITLE, *TITLES.values()]
    assert not hasattr(tab, "legacy") and not hasattr(tab, "base_cancel")
    _select(tab, recs["strong"])
    assert window.tabs.tabText(window.tabs.indexOf(tab)) == "Processed fusion" and tab.stack.currentIndex() == 0
    assert tab.preset() == "strong" and tab.badge.text() == "Processed"
    assert "unchanged" not in tab.badge.text()
    assert "Built from this package" in tab.badge.toolTip()
    assert not hasattr(tab, "info") and "Parent files changed" not in tab.badge.text()  # owner decision 2026-10-08
    processed = read_png(pkg / recs["strong"]["output"]["path"])
    faithful = read_png(pkg / "images/best_region_source.png")
    assert np.array_equal(_shown(tab.canvas), processed)
    window._proc_hold(True)
    assert np.array_equal(_shown(tab.canvas), faithful) and "unchanged source pixels" in tab.badge.text()
    window._proc_hold(False)
    assert np.array_equal(_shown(tab.canvas), processed) and tab.badge.text() == "Processed"
    g = window.model.geometry
    x, y = g["width"] // 2, g["height"] // 2
    window._proc_clicked(x, y)
    text = window.source_panel.info.toPlainText()
    assert f"Best-region composite, pixel ({x}, {y})" in text and f"Output value\n {int(faithful[y, x])}" in text
    assert f"Displayed: processed fusion (medium), value {int(processed[y, x])}" in text


def test_inspector_follows_tab_and_live_image_changes_without_changing_sources(window, pkg):
    from iris_core.hashing import file_sha256
    from iris_gui.main_window import PROCESSED

    paths = list((pkg / "images").glob("*_source.png"))
    before = {p: file_sha256(p) for p in paths}
    window.load_package(str(pkg))
    x, y = window.source_panel.xy
    window.tabs.setCurrentWidget(window.consensus_panel)
    assert "Consensus — Default, pixel" in window.source_panel.info.toPlainText()
    assert window.source_panel.xy == (x, y)

    window.tabs.setCurrentWidget(window.proc_tab)
    assert "Best-region composite, pixel" in window.source_panel.info.toPlainText()
    assert "Displayed:" in window.source_panel.info.toPlainText() or "Processed value:" in window.source_panel.info.toPlainText()
    source = window.model.lookup("best_region", x, y)
    preview = np.full_like(window.proc_tab.image, 73)
    window._display(PROCESSED, preview, "Processed preview", "Preview ready", "preview")
    text = window.source_panel.info.toPlainText()
    assert "value 73" in text or "Processed value: 73" in text
    assert f"Output value\n {source.value}" in text
    assert text.index("73") < text.index("Output value")
    window._proc_hold(True)
    text = window.source_panel.info.toPlainText()
    assert "Displayed:" not in text and "Processed value:" not in text
    window._proc_hold(False)
    text = window.source_panel.info.toPlainText()
    assert "value 73" in text or "Processed value: 73" in text

    window.tabs.setCurrentWidget(window.product_tabs["best_region"])
    text = window.source_panel.info.toPlainText()
    assert "Displayed:" not in text and "Processed value:" not in text
    assert window.source_panel.xy == (x, y)
    assert before == {p: file_sha256(p) for p in paths}


def test_source_boundaries_draw_the_composites_seams_on_the_processed_fusion(window, pkg):
    """Owner finding R3-9 (2026-10-08): ticking Source boundaries did nothing in this tab (lost in IRIS-036)."""
    from PySide6.QtGui import QImage

    window.load_package(str(pkg))
    tab = window.proc_tab
    seams = window.model.boundaries("best_region")
    assert seams is not None and seams.any() and tab.bounds.isEnabled() and not tab.bounds.isChecked()
    item = tab.canvas._overlays["bounds"]
    assert not item.isVisible()
    tab.bounds.setChecked(True)
    assert item.isVisible()
    img = item.pixmap().toImage().convertToFormat(QImage.Format.Format_RGBA8888)
    w, h, bpl = img.width(), img.height(), img.bytesPerLine()
    alpha = np.frombuffer(img.constBits(), np.uint8, h * bpl).reshape(h, bpl)[:, : w * 4].reshape(h, w, 4)[..., 3]
    assert np.array_equal(alpha > 0, seams)
    _select(tab, processed_fusion_views(pkg)["strong"])  # another view keeps the overlay
    assert tab.canvas._overlays["bounds"] is item and item.isVisible()
    tab.bounds.setChecked(False)
    assert not item.isVisible()


def test_a_changed_parent_file_is_shown_on_the_label(window, pkg, tmp_path):
    copy = tmp_path / pkg.name
    shutil.copytree(pkg, copy)
    rec = processed_fusion_views(copy)["strong"]
    seams = next(q["path"] for q in rec["parents"] if q["path"].endswith("seams.json"))
    (copy / seams).write_bytes((copy / seams).read_bytes() + b" ")
    window.load_package(str(copy))
    _select(window.proc_tab, rec)
    assert "The source files changed. Reopen the original result to use this saved view." in window.proc_tab.badge.text()


def test_a_package_without_processed_views_can_create_them(window, pkg, tmp_path):
    copy = tmp_path / pkg.name
    shutil.copytree(pkg, copy)
    shutil.rmtree(copy / "views")
    window.load_package(str(copy))
    tab = window.proc_tab
    assert tab.stack.currentIndex() == 1 and tab.create_btn.isVisibleTo(tab) and "No processed images" in tab.empty.text()
    assert not tab.adjust_btn.isEnabled()
    for old in (copy / "images").glob("*_processed.*"):
        old.unlink()
    window._create_processed()
    assert _wait(lambda: not window.client.running and tab.stack.currentIndex() == 0)
    assert len(tab.records) == 3 and verify_run(copy)["passed"]


def test_create_processed_backfills_existing_run(window, pkg, tmp_path):
    from iris_core.hashing import file_sha256

    copy = tmp_path / pkg.name
    shutil.copytree(pkg, copy)
    for p in (copy / "images").glob("*_processed.*"):
        p.unlink()
    before = {p.name: (file_sha256(p), p.stat().st_mtime_ns) for p in (copy / "views").iterdir()}
    window.load_package(str(copy))
    window._create_processed()
    assert _wait(lambda: not window.client.running)
    from iris_core.image_bases import records
    assert len(records(copy)) == 3 and all(r["kind"] != "scan_base" for r in records(copy))
    assert not list((copy / "images").glob("*_processed.png"))
    assert all((file_sha256(copy / "views" / name), (copy / "views" / name).stat().st_mtime_ns) == value
               for name, value in before.items())
    assert verify_run(copy)["passed"]


def test_create_processed_while_busy_preserves_preview_activity(window, pkg, monkeypatch):
    window.load_package(str(pkg))
    monkeypatch.setattr(type(window.client), "running", property(lambda self: True))
    window._mode = "enhance"
    window._proc_running_preview = True
    window._proc_preview = {"tab": "processed_fusion"}
    before = window._adjust_job()
    window._create_processed()
    assert window._proc_running_preview and window._adjust_job() == before
    assert "A job is already running" in window.dialogs[-1][2]
    monkeypatch.undo()  # normal teardown must see the actual worker state


def test_adjust_starts_from_the_shown_preset_with_every_value(window, pkg):
    from iris_gui.viewing_aid import canonical

    tab = _open(window, pkg)
    recs = processed_fusion_views(pkg)
    a = tab.adjust
    assert canonical(a.params()) == recs["strong"]["parameters"] and "Noise & Seam Cleanup" in a.start.text()
    p, c = a.processing, a.controls
    assert p.group_mean.isChecked() and p.harmonize.isChecked() and p.feather.value() == 12 and p.nlm_on.isChecked()
    assert p.deblur.isChecked() and p.method.currentData() == "richardson_lucy" and p.radius_auto.isChecked()
    assert c.sharpen.isChecked() and (c.amount.value(), c.sigma.value(), c.threshold.value()) == (1.0, 2.0, 2.0)
    assert tab.shown == f"saved {recs['strong']['view_id']}" and not window.client.running  # nothing is recomputed


def test_display_changes_on_a_preset_are_previewed_then_instant_and_saved(window, pkg, tmp_path):
    from iris_gui.viewing_aid import canonical

    copy = tmp_path / pkg.name
    shutil.copytree(pkg, copy)
    tab = _open(window, copy)
    c = tab.adjust.controls
    c.amount.setValue(0.6)  # first change: the worker computes it once and keeps the image before the display steps
    assert _wait(lambda: not window.client.running and tab.shown == "processed preview" and tab.base is not None)
    full = render_processed(copy, "best_region", ProcessParams.from_json(tab.adjust.params()))[0]
    assert np.array_equal(tab.view, full) and "Preview, not saved" in tab.adjust.status.text()
    assert tab.view_box.currentText() == "Adjusted — not saved"
    c.amount.setValue(0.9)  # next changes: no worker job, the same result as the full computation
    assert not window.client.running and not window._proc_due
    full = render_processed(copy, "best_region", ProcessParams.from_json(tab.adjust.params()))[0]
    assert _wait(lambda: tab.view is not None and np.array_equal(tab.view, full))
    c.amount.setValue(1.0)  # back to the preset's values: the preset itself is shown
    cleanup = processed_fusion_views(copy)["strong"]
    assert _wait(lambda: tab.shown == f"saved {cleanup['view_id']}") and tab.view_box.currentText() == "Noise & Seam Cleanup"
    c.amount.setValue(0.9)
    assert _wait(lambda: tab.shown == "processed preview")
    params = tab.adjust.params()
    tab.adjust.save_btn.click()
    assert _wait(lambda: not window.client.running and tab.current() is not None and tab.current()["kind"] == "processed")
    rec = tab.current()
    assert canonical(rec["parameters"]) == canonical(params) and tab.view_box.currentText().startswith("Processed:")
    assert np.array_equal(read_png(copy / rec["output"]["path"]), full) and verify_run(copy)["passed"]
    assert "Saved: listed under View." in tab.adjust.status.text()
    c.amount.setValue(0.4)
    tab.adjust.reset_btn.click()  # Reset: back to the view chosen under View (now the saved one)
    assert tab.current()["view_id"] == rec["view_id"] and tab.shown == f"saved {rec['view_id']}"


def test_processing_changes_preview_in_the_background_and_save_by_adoption(window, pkg, tmp_path):
    copy = tmp_path / pkg.name
    shutil.copytree(pkg, copy)
    tab = _open(window, copy)
    tab.adjust.processing.deblur.setChecked(False)  # no Preview button: the change starts the background preview
    assert _wait(lambda: not window.client.running and tab.shown == "processed preview")
    assert tab.badge.text() == "Processed"
    assert "group-averaged, non-local-means denoised, seam-harmonized, sharpened" in tab.badge.toolTip()
    assert "Preview, not saved: group average → non-local means → seam harmonization → sharpening" in tab.adjust.status.text()
    staged = window._proc_preview
    assert staged["view_id"] and not (copy / "views" / f"{staged['view_id']}.json").exists()  # a preview is not saved
    assert not window.dialogs  # a live preview never opens a dialog
    before = len(list((copy / "views").glob("*.json")))
    tab.adjust.save_btn.click()
    assert _wait(lambda: not window.client.running and (copy / "views" / f"{staged['view_id']}.json").is_file())
    assert len(list((copy / "views").glob("*.json"))) == before + 1 and verify_run(copy)["passed"]
    assert not list((copy / "views").glob("*.npy"))  # the preview's stored image never enters the package


def test_changes_during_a_running_preview_are_previewed_when_it_ends(window, pkg, tmp_path):
    copy = tmp_path / pkg.name
    shutil.copytree(pkg, copy)
    tab = _open(window, copy)
    tab.adjust.processing.deblur.setChecked(False)
    assert _wait(lambda: window.client.running)
    tab.adjust.processing.nlm_on.setChecked(False)  # while the first preview runs: one job at a time, newest settings next
    assert _wait(lambda: not window.client.running and window._proc_preview["params"].get("nlm") is None
                 and tab.shown == "processed preview" and not window._proc_due
                 and not window._proc_timer.isActive() and "non-local means" not in tab.adjust.status.text())
    assert tab.badge.text() == "Processed" and "group-averaged, seam-harmonized" in tab.badge.toolTip()


def test_a_display_change_during_a_processing_preview_starts_no_second_job(window, pkg, tmp_path):
    """Found with R3-11: a display change made while a processing preview ran queued a second, identical worker job
    after it (up to 17 s for Strong). The preview's stored image serves display changes, so no job follows."""
    from PySide6.QtWidgets import QApplication

    copy = tmp_path / pkg.name
    shutil.copytree(pkg, copy)
    tab = _open(window, copy)
    started = []
    start = window._start
    window._start = lambda job, job_dir: (started.append(job["kind"]), start(job, job_dir))[1]
    c = tab.adjust.controls
    c.amount.setValue(0.6)  # the first change: a worker job (a saved preset keeps no image from before the display steps)
    assert _wait(lambda: window.client.running)
    c.amount.setValue(0.9)  # while it runs: display settings only
    assert _wait(lambda: not window.client.running and tab.base is not None and not window._proc_due
                 and not window._proc_timer.isActive())
    full = render_processed(copy, "best_region", ProcessParams.from_json(tab.adjust.params()))[0]
    assert _wait(lambda: tab.view is not None and np.array_equal(tab.view, full))
    for _ in range(40):  # time enough for a stray job to start
        QApplication.processEvents()
        time.sleep(0.025)
    assert started == ["enhance"] and not window.client.running


def test_group_averaging_is_not_offered_for_the_consensus(window, pkg):
    window.load_package(str(pkg))
    tab = window.product_tabs["consensus"]
    box = tab.adjust.processing.group_mean
    assert not box.isEnabled() and "never across groups" in box.toolTip()
    box.setChecked(True)  # forced past the disabled box: the core still refuses, in the status line
    window._proc_start("consensus", preview=True)
    assert not window.client.running and "never across groups" in tab.adjust.status.text() and not window.dialogs

def test_three_scan_bases_share_preparation_with_overlay(window, pkg):
    from iris_core import image_bases
    from iris_gui.gds_overlay import GdsOverlayTab

    window.load_package(str(pkg))
    tab = window.proc_tab
    assert tab.view_box.count() == 3 and tab.preset() == "strong"
    for recipe, title in image_bases.TITLES.items():
        tab.view_box.setCurrentIndex(tab.view_box.findData(image_bases.PREFIX + recipe))
        assert _wait(lambda: not window._base_jobs.busy and not window._archive_jobs.busy)
        assert "Ready" in tab.base_status.text(), tab.base_status.text()
        assert tab.badge.text() == "Processed" and title in tab.badge.toolTip() and not tab.adjust_btn.isEnabled()
        assert tab.current()["parameters"]["scan_base_recipe"] == recipe
        window._proc_hold(True)
        np.testing.assert_array_equal(_shown(tab.canvas), window.model.image("best_region"))
        window._proc_hold(False)
        np.testing.assert_array_equal(_shown(tab.canvas), tab.image)
    overlay = window.gds_tab
    assert isinstance(overlay, GdsOverlayTab)
    overlay.load_run()
    assert _wait(lambda: not overlay.jobs.busy and overlay.image is not None)
    labels = [overlay.image_box.itemText(i) for i in range(overlay.image_box.count())]
    assert all(label in labels for label in [image_bases.CLEANUP_TITLE, *image_bases.TITLES.values()])
    overlay.image_box.setCurrentIndex(overlay.image_box.findText(image_bases.TITLES["R-strong"]))
    assert _wait(lambda: not overlay.jobs.busy)
    np.testing.assert_array_equal(overlay.image.pixels, tab.image)
    assert overlay.image.image_to_run.tolist() == [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]


def test_switch_from_preparing_base_discards_late_result(window, pkg, monkeypatch, tmp_path):
    import threading

    from iris_core import image_bases

    pkg = shutil.copytree(pkg, tmp_path / "legacy")
    for rec in image_bases.records(pkg):
        if rec.get("kind") == "saved_scan_base":
            for output in rec["outputs"].values():
                (pkg / output["path"]).unlink()
            (pkg / "views" / f"{rec['view_id']}.json").unlink()
    window.load_package(str(pkg))
    tab = window.proc_tab
    previous = tab.current()
    previous_image = tab.image.copy()
    started, release = threading.Event(), threading.Event()

    def slow(*args, **kwargs):
        started.set()
        release.wait(10)
        return None

    monkeypatch.setattr(image_bases, "prepare", slow)
    tab.view_box.setCurrentIndex(1)
    assert _wait(started.is_set)
    tab.view_box.setCurrentIndex(0)  # a new selection cancels superseded preparation internally
    release.set()
    assert _wait(lambda: not window._base_jobs.pending)
    assert tab.current() == previous and not tab.base_status.text()
    np.testing.assert_array_equal(tab.image, previous_image)
