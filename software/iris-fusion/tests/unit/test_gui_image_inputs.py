"""Explicit PNG selection, unchanged result widgets and external GDS after restart."""

import json

import pytest

from iris_core import package_storage
from iris_core.package_archive import publish_archive
from iris_core.run_inputs import RunPreferences
from tests.synthetic.test_image_set_end_to_end import capture  # noqa: F401

from .test_gds_inspection import inspection_data  # noqa: F401
from .test_gui_gds_preload import spin
from .test_gui_run_settings import gui  # noqa: F401


def test_explicit_images_override_latest_video_and_show_order(gui, tmp_path):  # noqa: F811
    from iris_gui.run_settings import RunSettingsDialog

    _, make, jobs, _ = gui
    win = make()
    prefs = RunPreferences(latest_video=True, video_folder=str(tmp_path))
    win.apply_run_preferences(prefs)
    win.set_images([tmp_path / "image10.png", tmp_path / "image2.png"])
    win.start_analyze()
    assert "latest_video" not in jobs[-1]["params"]
    assert jobs[-1]["params"]["image_paths"] == [str(tmp_path / "image2.png"), str(tmp_path / "image10.png")]
    assert "2 PNG images" in win.input_edit.text()
    assert "1." in win.input_edit.toolTip() and "image2" in win.input_edit.toolTip()
    assert not hasattr(win, "image_list_button") and win.source_path.toolTip() == str(tmp_path)
    dialog = RunSettingsDialog(prefs, win)
    assert dialog.output_mode.itemText(1) == "Minimum (ZIP)"
    dialog.close()
    win.set_input(str(tmp_path / "manual.mp4"))
    win.start_analyze()
    assert jobs[-1]["params"]["latest_video"] is True  # existing folder preference preserved


def test_insufficient_png_review_names_the_image(gui, tmp_path, monkeypatch):  # noqa: F811
    from PySide6.QtWidgets import QMessageBox

    _, make, _, _ = gui
    win = make()
    win.set_images([tmp_path / "image10.png", tmp_path / "image2.png"])
    seen = []
    monkeypatch.setattr(QMessageBox, "exec", lambda box: seen.append(box.informativeText()))
    win._review({"kind": "insufficient_observations", "best_frame": 0})
    assert "Best screened image: 1 (image2.png)" in seen[0]


@pytest.mark.parametrize("mode", ["full", "compact"])
def test_png_zip_normal_native_review_gds_and_rerun(gui, capture, inspection_data, tmp_path, monkeypatch, mode):  # noqa: F811
    app, make, jobs, dialogs = gui
    monkeypatch.setattr(package_storage, "cache_root", lambda: tmp_path / "cache")
    archive = tmp_path / f"{mode}.zip"
    publish_archive(capture[4].path, archive, mode)
    win = make()
    win.apply_run_preferences(RunPreferences(default_gds=True, gds_folder=str(inspection_data[2])))
    tabs = [win.tabs.widget(i) for i in range(win.tabs.count())]
    win.open_package_zip(str(archive))
    spin(app, lambda: win._active_archive is not None)
    assert [win.tabs.widget(i) for i in range(win.tabs.count())] == tabs
    assert "image " in win.model.source_label(1) and "capture.png" in win.model.source_label(1)
    for key in ("consensus", "best_region"):
        win.select_product(key)
        assert win.tabs.isTabEnabled(win.tabs.currentIndex())
    assert win.proc_tab.view_box.count() == 3
    win.tabs.setCurrentWidget(win.gds_tab)
    spin(app, lambda: win.gds_tab.projection is not None, seconds=30)
    assert win.gds_tab.reference.root == inspection_data[2]
    assert win.gds_tab.projection.rgba.shape[:2] == win.gds_tab.image.valid.shape
    if mode == "full":
        win._advanced()
        assert not win.advanced_panel.time_on.isEnabled()
        assert "image 1: capture.png" in win.advanced_panel.frames.item(0).text()
        expected = win.model.manifest["input"]["sha256"]
        win.rerun_with_constraints({"exclude": [0]})
        assert jobs[-1]["params"]["expected_input_sha256"] == expected
        assert len(jobs[-1]["params"]["image_paths"]) == len(capture[1])
    assert not dialogs
    root = win._active_archive.lease.path
    win.close()
    app.processEvents()
    assert not root.exists()
    again = make()
    again.open_package_zip(str(archive))
    spin(app, lambda: again._active_archive is not None)
    assert again.model.manifest["input"]["kind"] == "image_set"
    assert len(json.loads((again.model.root / "provenance/selection_report.json").read_text())["frames"]) == len(capture[1])
