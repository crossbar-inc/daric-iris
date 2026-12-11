"""Persistent PNG-folder automation, explicit overrides and repeat Analyze actions."""

from dataclasses import replace

from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QFileDialog, QScrollArea

from iris_core.run_inputs import RunPreferences
from iris_gui.run_settings import RunSettingsDialog

from .test_gui_run_settings import gui  # noqa: F401


def preferences(path):
    return RunPreferences(latest_images=True, images_folder=str(path))


def selection(job, path):
    return {"event": "log", "job_id": job["job_id"], "message": "selected", "input_selection": {
        "kind": "image_set", "path": str(path), "image_paths": [str(path / "2.png"), str(path / "10.png")],
        "sha256": "a" * 64, "mtime_ns": 1_790_000_000_000_000_000}}


def test_folder_persists_and_each_run_reselects_after_worker_feedback(gui, tmp_path):  # noqa: F811
    _, make, jobs, _ = gui
    win = make()
    win.apply_run_preferences(preferences(tmp_path))
    restored = make()
    assert restored.run_preferences == preferences(tmp_path)
    for number in (1, 2):
        restored.start_analyze()
        job = jobs[-1]
        assert job["input"] == str(tmp_path) and job["params"]["latest_images"] is True
        assert "image_paths" not in job["params"] and "latest_video" not in job["params"]
        restored._on_event(selection(job, tmp_path / f"{number:04d}_capture"))
        assert f"{number:04d}_capture" in restored.source_path.text() and "2 PNG images" in restored.input_edit.text()
        assert not hasattr(restored, "image_list_button") and "10.png" in restored.input_edit.toolTip()
        assert restored.source_path.toolTip() == str(tmp_path / f"{number:04d}_capture")
    assert "Same capture" not in restored.input_edit.text()


def test_explicit_pngs_override_auto_and_rerun_never_reselects(gui, tmp_path):  # noqa: F811
    _, make, jobs, _ = gui
    win = make()
    win.apply_run_preferences(preferences(tmp_path))
    paths = [str(tmp_path / "manual10.png"), str(tmp_path / "manual2.png")]
    win.set_images(paths)
    win.start_analyze()
    assert "latest_images" not in jobs[-1]["params"] and jobs[-1]["params"]["image_paths"] == paths[::-1]
    assert win.run_preferences.latest_images
    win.start_analyze(expected_input_sha256="b" * 64)
    assert "latest_images" not in jobs[-1]["params"]
    assert jobs[-1]["params"]["expected_input_sha256"] == "b" * 64


def test_saving_auto_mode_reactivates_it_after_explicit_selection(gui, tmp_path, monkeypatch):  # noqa: F811
    _, make, jobs, _ = gui
    win = make()
    win.apply_run_preferences(preferences(tmp_path))
    win.set_images([tmp_path / "manual.png"])
    monkeypatch.setattr(RunSettingsDialog, "exec", lambda self: 1)
    win._run_settings()
    win.start_analyze()
    assert jobs[-1]["params"]["latest_images"] and "image_paths" not in jobs[-1]["params"]


def test_manual_movie_picker_disables_auto_capture_persistently(gui, tmp_path, monkeypatch):  # noqa: F811
    _, make, jobs, _ = gui
    win = make()
    win.apply_run_preferences(preferences(tmp_path))
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a: (str(tmp_path / "movie.mp4"), ""))
    monkeypatch.setattr(win, "preview_input", lambda: None)
    win._pick_input()
    win.start_analyze()
    assert jobs[-1]["input"].endswith("movie.mp4") and "latest_images" not in jobs[-1]["params"]
    assert not make().run_preferences.latest_images


def test_dialog_mutual_exclusion_labels_validation_and_small_window(gui, tmp_path):  # noqa: F811
    app, make, _, _ = gui
    prefs = RunPreferences(True, str(tmp_path), True, str(tmp_path / "gds"), "full")
    dialog = RunSettingsDialog(prefs, make())
    dialog.latest_images.setChecked(True)
    assert not dialog.latest.isChecked()
    assert dialog.output_mode.itemText(1) == "Minimum (ZIP)"
    dialog._accept()
    assert dialog.result() == 0 and dialog.error.text()
    dialog.images.setText(str(tmp_path))
    dialog.gds_enabled.setChecked(False)
    dialog.resize(540, 520)
    dialog.show()
    app.processEvents()
    assert dialog.height() <= 520
    scroll = dialog.findChild(QScrollArea)
    assert scroll.horizontalScrollBar().maximum() == 0
    dialog._accept()
    assert dialog.result() == 1 and dialog.preferences.latest_images
    assert dialog.preferences.output_mode == "full" and dialog.preferences.video_folder == str(tmp_path)
    dialog.latest.setChecked(True)
    assert not dialog.latest_images.isChecked() and dialog.output_mode.itemText(1) == "Minimum (ZIP)"
    dialog.close()


def test_input_modes_switch_with_pointer_keyboard_and_can_both_be_off(gui, tmp_path):  # noqa: F811
    app, make, jobs, _ = gui
    win = make()
    prefs = RunPreferences(video_folder=str(tmp_path), images_folder=str(tmp_path), output_mode="compact")
    dialog = RunSettingsDialog(prefs, win)
    dialog.show()
    app.processEvents()
    scroll = dialog.findChild(QScrollArea)
    for toggle, other, field in ((dialog.latest, dialog.latest_images, dialog.video),
                                 (dialog.latest_images, dialog.latest, dialog.images),
                                 (dialog.latest, dialog.latest_images, dialog.video)):
        scroll.ensureWidgetVisible(toggle)
        app.processEvents()
        QTest.mouseClick(toggle, Qt.MouseButton.LeftButton)
        assert toggle.isChecked() and not other.isChecked() and field.isEnabled()
        assert dialog.output_mode.currentData() == "compact"
    dialog.latest_images.setFocus()
    QTest.keyClick(dialog.latest_images, Qt.Key.Key_Space)
    assert dialog.latest_images.isChecked() and not dialog.latest.isChecked()
    assert dialog.images.isEnabled() and not dialog.video.isEnabled()
    QTest.keyClick(dialog.latest_images, Qt.Key.Key_Space)
    assert not dialog.latest_images.isChecked() and not dialog.latest.isChecked()
    dialog._accept()
    assert dialog.result() == 1 and dialog.preferences == prefs
    assert win.apply_run_preferences(dialog.preferences)
    restored = make()
    reopened = RunSettingsDialog(restored.run_preferences, restored)
    assert reopened.preferences == prefs
    assert not reopened.latest.isChecked() and not reopened.latest_images.isChecked()
    assert not jobs
    reopened.close()


def test_stale_selection_ignored_and_no_ready_capture_explained(gui, tmp_path):  # noqa: F811
    _, make, jobs, _ = gui
    win = make()
    win.apply_run_preferences(preferences(tmp_path))
    win.start_analyze()
    old = dict(jobs[-1], job_id="old")
    win._on_event(selection(old, tmp_path / "stale"))
    assert not win.image_paths
    win._on_event({"event": "error", "job_id": jobs[-1]["job_id"], "message": "Newest capture is still changing"})
    assert win.input_edit.text() == "No ready PNG capture selected"
    assert "still changing" in win.preview_label.text()


def test_switching_automatic_input_keeps_gds_and_output_preferences(gui, tmp_path):  # noqa: F811
    _, make, jobs, _ = gui
    win = make()
    original = RunPreferences(True, str(tmp_path), False, str(tmp_path / "gds"), "full")
    win.apply_run_preferences(original)
    win.set_images([tmp_path / "manual.png"])
    win.apply_run_preferences(replace(original, latest_video=False, latest_images=True, images_folder=str(tmp_path)))
    win.start_analyze()
    assert jobs[-1]["params"]["latest_images"] and jobs[-1]["params"]["output_mode"] == "full"
    assert win.run_preferences.gds_folder == original.gds_folder
