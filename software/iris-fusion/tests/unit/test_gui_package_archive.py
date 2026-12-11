"""Persistent ZIP modes and native full/lightweight review with external GDS."""

import dataclasses
import json

import pytest

from iris_core import gds_inspection as gi
from iris_core import package_storage
from iris_core.enhance import ViewParams, create_view
from iris_core.hashing import file_sha256
from iris_core.package_archive import open_archive, publish_archive
from iris_core.run_inputs import RunPreferences

from .test_gds_inspection import inspection_data  # noqa: F401
from .test_gui_gds_preload import spin
from .test_gui_run_settings import gui  # noqa: F401
from .test_package_archive import archive_source  # noqa: F401


def test_default_compact_and_persisted_full_migrate_old_folders(gui, tmp_path):  # noqa: F811
    _, make, jobs, _ = gui
    win = make()
    assert win.run_preferences.output_mode == "compact"
    old = {"schema": "iris.run_preferences.v1", "latest_video": True, "video_folder": str(tmp_path),
           "default_gds": False, "gds_folder": ""}
    win.settings.setValue("run_preferences", json.dumps(old))
    win.settings.sync()
    reopened = make()
    assert reopened.run_preferences.latest_video and reopened.run_preferences.output_mode == "compact"
    reopened.apply_run_preferences(dataclasses.replace(reopened.run_preferences, output_mode="full"))
    final = make()
    final.start_analyze()
    assert final.run_preferences.output_mode == "full" and jobs[-1]["params"]["output_mode"] == "full"


@pytest.mark.parametrize("mode", ["full", "compact"])
def test_gui_archive_restart_review_and_managed_cleanup(gui, archive_source, tmp_path, monkeypatch, mode):  # noqa: F811
    app, make, _, dialogs = gui
    monkeypatch.setattr(package_storage, "cache_root", lambda: tmp_path / "cache")
    path = tmp_path / f"{mode}.zip"
    publish_archive(archive_source, path, mode)
    digest = file_sha256(path)
    win = make()
    original_tabs = [win.tabs.widget(i) for i in range(win.tabs.count())]
    win.open_package_zip(str(path))
    spin(app, lambda: win._active_archive is not None)
    root = win._active_archive.root
    assert not win.archive_label.text() and win.archive_label.isHidden()
    assert win.archive_label.toolTip() == str(path) and win.archive_label.accessibleDescription() == str(path)
    assert [win.tabs.widget(i) for i in range(win.tabs.count())] == original_tabs
    if mode == "compact":
        assert win.model.compact and win._compact_root == root
        assert not win.adv_btn.isEnabled() and not win.source_panel.isEnabled()
        assert "Open a full result" in win.adv_btn.toolTip()
        assert all(win.tabs.tabText(i) != "Lightweight review" and win.tabs.isTabEnabled(i) for i in range(win.tabs.count()))
        assert win.tabs.indexOf(win.consensus_panel) >= 0 and win.tabs.indexOf(win.proc_tab) >= 0
        assert [win.proc_tab.view_box.itemText(i) for i in range(win.proc_tab.view_box.count())] == [
            "Noise & Seam Cleanup", "Contrast & Sharpen", "Contrast & Deblur"]
        for n in range(win.proc_tab.view_box.count()):
            win.proc_tab.view_box.setCurrentIndex(n)
            assert win.proc_tab.image is not None and not win.proc_tab.adjust_btn.isEnabled()
        win._check_compact_integrity()
        spin(app, lambda: not win._archive_jobs.busy)
        assert "integrity: passed" in win.verify_label.text()
    else:
        assert win.model.root == root and win.export_btn.isEnabled() and win.source_panel.isEnabled()
        assert win.model.lookup("best_region", 10, 10).valid
    win.close()
    assert not root.exists() and file_sha256(path) == digest
    again = make()
    again.open_package_zip(str(path))
    spin(app, lambda: again._active_archive is not None)
    assert again._active_archive.mode == mode
    assert not dialogs


def test_compact_gds_review_uses_retained_geometry_and_validity(gui, archive_source, inspection_data, tmp_path, monkeypatch):  # noqa: F811
    from iris_core import image_bases
    app, make, _, _ = gui
    monkeypatch.setattr(package_storage, "cache_root", lambda: tmp_path / "cache")
    path = tmp_path / "compact.zip"
    publish_archive(archive_source, path, "compact")
    win = make()
    win.apply_run_preferences(RunPreferences(default_gds=True, gds_folder=str(inspection_data[2])))
    win.open_package_zip(str(path))
    spin(app, lambda: win._active_archive is not None)
    win.tabs.setCurrentWidget(win.gds_tab)
    spin(app, lambda: win.gds_tab.projection is not None, seconds=30)
    scan = win.gds_tab.scan
    assert scan.review and image_bases.virtual_choices(scan) == ()
    assert len(image_bases.menu_choices(scan)) == len(scan.choices)
    assert (~win.gds_tab.image.valid[:, :3]).all()
    assert not win.gds_tab.identity.text() and win.gds_tab.identity.isHidden()
    assert win.gds_tab.reference.root == inspection_data[2]
    assert not win.gds_status.text() and win.gds_status.isHidden()
    assert not list(win._active_archive.root.rglob("*.gds"))
    tab = win.gds_tab
    tab.rotation.setValue(270)
    tab.flip.click()
    tab.flip_vertical.click()
    assert tab.rotation.value() == 270
    tab.rotation.setValue(360)
    assert tab.rotation.value() == 360
    for choice in scan.choices:
        im = gi.load_image(scan, choice)
        assert im.pixels.shape == im.valid.shape and im.image_to_run.shape == (3, 3)


def test_full_saved_variant_publishes_new_zip_preserving_original(gui, archive_source, tmp_path, monkeypatch):  # noqa: F811
    app, make, _, _ = gui
    monkeypatch.setattr(package_storage, "cache_root", lambda: tmp_path / "cache")
    original = tmp_path / "full.zip"
    publish_archive(archive_source, original, "full")
    digest = file_sha256(original)
    win = make()
    win.open_package_zip(str(original))
    spin(app, lambda: win._active_archive is not None)
    archive = win._active_archive
    archive.lease.modified()
    rec = create_view(archive.root, "consensus", ViewParams(gamma=.8))
    win._save_updated_archive()
    spin(app, lambda: archive.archive != original)
    assert file_sha256(original) == digest
    reopened = open_archive(archive.archive, storage_base=tmp_path / "check")
    assert file_sha256(reopened.root / rec["output"]["path"]) == rec["output"]["sha256"]
    assert reopened.lease.release()


def test_switch_waits_for_readers_then_collects_previous_extraction(gui, archive_source, tmp_path, monkeypatch):  # noqa: F811
    app, make, _, _ = gui
    monkeypatch.setattr(package_storage, "cache_root", lambda: tmp_path / "cache")
    first, second = tmp_path / "first.zip", tmp_path / "second.zip"
    publish_archive(archive_source, first, "compact")
    publish_archive(archive_source, second, "compact")
    win = make()
    win.open_package_zip(str(first))
    spin(app, lambda: win._active_archive is not None)
    old = win._active_archive
    win.open_package_zip(str(second))
    spin(app, lambda: win._active_archive.archive == second)
    spin(app, lambda: not win.gds_tab.jobs.pending and not win._gds_jobs.pending)
    win._collect_archives()
    assert not old.root.exists() and win._active_archive.root.exists()


def test_variant_save_waits_for_archive_operation(gui, archive_source, tmp_path, monkeypatch):  # noqa: F811
    import threading

    from iris_core import protocol
    app, make, jobs, dialogs = gui
    monkeypatch.setattr(package_storage, "cache_root", lambda: tmp_path / "cache")
    target = tmp_path / "full.zip"
    publish_archive(archive_source, target, "full")
    win = make()
    win.open_package_zip(str(target))
    spin(app, lambda: win._active_archive is not None)
    ready, release = threading.Event(), threading.Event()
    def operation(check, report):
        ready.set()
        release.wait(10)
    win._archive_jobs.submit(operation, lambda *_: None)
    spin(app, ready.is_set)
    try:
        win._start(protocol.new_job("enhance", None, str(tmp_path), run=str(win.model.root)), tmp_path)
        assert not jobs and dialogs[-1][1] == "Saving package ZIP"
    finally:
        release.set()
    spin(app, lambda: not win._archive_jobs.pending)


def test_compact_comparison_zoom_pan_and_invalid_overlay(gui, archive_source, tmp_path, monkeypatch):  # noqa: F811
    app, make, _, _ = gui
    monkeypatch.setattr(package_storage, "cache_root", lambda: tmp_path / "cache")
    target = tmp_path / "compact.zip"
    publish_archive(archive_source, target, "compact")
    win = make()
    win.open_package_zip(str(target))
    spin(app, lambda: win._active_archive is not None)
    tab = win.proc_tab
    left = tab.canvas
    right = win.product_tabs["best_region"].canvas
    assert left._overlays["invalid"].isVisible() and right._overlays["invalid"].isVisible()
    hatch = left._overlays["invalid"].pixmap().toImage()
    assert any(hatch.pixelColor(1, y).alpha() > 0 for y in range(hatch.height()))
    assert hatch.pixelColor(10, 10).alpha() == 0
    left.native()
    left.scale(16, 16)
    left._emit_view()
    assert right.transform() == left.transform() and right.zoom_factor() == 16
    before_view = (left.transform(), left.horizontalScrollBar().value(), left.verticalScrollBar().value())
    before_image = left._base.pixmap().toImage()
    win._proc_hold(True)
    assert (left.transform(), left.horizontalScrollBar().value(), left.verticalScrollBar().value()) == before_view
    win._proc_hold(False)
    assert left._base.pixmap().toImage() == before_image
    before = file_sha256(target)
    left.fit()
    assert right.transform() == left.transform() and file_sha256(target) == before


def test_switch_to_compact_closes_stale_source_actions_and_restores_full_controls(gui, archive_source, tmp_path, monkeypatch):  # noqa: F811
    app, make, jobs, dialogs = gui
    monkeypatch.setattr(package_storage, "cache_root", lambda: tmp_path / "cache")
    target = tmp_path / "compact.zip"
    publish_archive(archive_source, target, "compact")
    win = make()
    win.load_package(str(archive_source))
    source = win.source_panel
    source.flicker.setChecked(True)
    assert not source.canvas._base.pixmap().isNull() and source.timer.isActive()
    win._advanced()
    panel = win.advanced_panel
    win._draw_roi()
    canvas = win.product_tabs["consensus"].canvas
    assert panel.isVisible() and canvas._roi_mode
    win.open_package_zip(str(target))
    spin(app, lambda: win._active_archive is not None)
    assert not panel.isVisible() and not panel.isEnabled() and not canvas._roi_mode
    assert source.canvas._base.pixmap().isNull() and source.canvas.marked is None
    assert not source.timer.isActive() and not source.flicker.isChecked()
    assert "Frame " not in source.caption.text()
    # Late signals from the previous context cannot request omitted sources or start jobs.
    win._roi_drawn(0, 0, 10, 10)
    win._draw_roi()
    win._advanced()
    win.rerun_with_constraints({})
    win.open_layout_alignment()
    assert not jobs and not dialogs and not panel.isVisible() and not canvas._roi_mode
    win.start_verify("original")
    spin(app, lambda: not win._archive_jobs.pending)
    assert "integrity: passed" in win.verify_label.text() and not jobs
    win.load_package(str(archive_source))
    assert not source.canvas._base.pixmap().isNull() and source.canvas.marked is not None
    win._advanced()
    assert panel.isEnabled() and panel.isVisible()


def test_user_cannot_switch_package_under_an_active_worker(gui, monkeypatch):  # noqa: F811
    _, make, _, dialogs = gui
    win = make()
    monkeypatch.setattr(type(win.client), "running", property(lambda self: True))
    win._pick_package_zip()
    assert dialogs[-1][1] == "Worker busy" and win.model is None
    monkeypatch.undo()
