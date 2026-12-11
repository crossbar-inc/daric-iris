"""Persistent demo choices, manual/rerun escape paths and verified default GDS loading."""

import json
import os
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from iris_core.run_inputs import RunPreferences  # noqa: E402

from .test_gds_inspection import inspection_data  # noqa: E402, F401
from .test_gui_gds_preload import spin  # noqa: E402


@pytest.fixture
def gui(tmp_path, monkeypatch, _isolated_app_settings):
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication, QMessageBox

    from iris_gui.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, str(tmp_path / "settings"))
    windows, jobs, dialogs = [], [], []
    for name in ("information", "warning", "critical"):
        monkeypatch.setattr(QMessageBox, name, lambda *args: dialogs.append(args))

    def make():
        win = MainWindow()
        win._quiet = True
        win.set_output(str(tmp_path / "runs"))
        win.gds_tab.memory.root = tmp_path / "placements"
        monkeypatch.setattr(win.client, "start", lambda job, folder: jobs.append(job))
        windows.append(win)
        return win

    yield app, make, jobs, dialogs
    for win in windows:
        win.close()
    app.processEvents()
    QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, str(_isolated_app_settings))


@pytest.mark.parametrize("save", [False, True])
def test_setup_menu_opens_preferences_and_only_save_persists(gui, tmp_path, monkeypatch, save):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    from iris_gui.run_settings import RunSettingsDialog

    app, make, jobs, _ = gui
    win = make()
    win.show()
    app.processEvents()
    original = win.run_preferences
    changed = RunPreferences(latest_images=True, images_folder=str(tmp_path), output_mode="compact")
    opened = []

    def interact(dialog):
        opened.append(dialog)
        assert dialog.windowTitle() == "Settings" and dialog.preferences == original
        dialog.latest_images.setChecked(True)
        dialog.images.setText(str(tmp_path))
        dialog.output_mode.setCurrentIndex(dialog.output_mode.findData("compact"))
        dialog.appearance.setCurrentIndex(dialog.appearance.findData("dark"))
        dialog._accept() if save else dialog.reject()
        return dialog.result()

    monkeypatch.setattr(RunSettingsDialog, "exec", interact)
    QTest.mouseClick(win.menuBar(), Qt.MouseButton.LeftButton, pos=win.menuBar().actionGeometry(win.settings_action).center())
    expected = changed if save else original
    assert len(opened) == 1 and win.run_preferences == expected
    assert make().run_preferences == expected and not jobs
    from iris_gui.theme import ensure_theme
    assert ensure_theme().preference == ("dark" if save else "system")
    assert win.settings.value("appearance", "system") == ("dark" if save else "system")


@pytest.mark.parametrize("mode", ["light", "dark", "system"])
def test_appearance_applies_to_open_windows_and_survives_restart(gui, mode):
    from PySide6.QtGui import QColor, QPalette
    from PySide6.QtWidgets import QScrollArea

    from iris_gui.run_settings import RunSettingsDialog
    from iris_gui.theme import ensure_theme

    app, make, jobs, _ = gui
    win = make()
    original_palette = app.palette()
    assert win.apply_run_preferences(win.run_preferences, appearance=mode)
    app.processEvents()
    assert ensure_theme().preference == mode
    if mode != "system":
        assert ensure_theme().mode == mode
    dialog = RunSettingsDialog(win.run_preferences, win)
    dialog.show()
    app.processEvents()
    assert dialog.appearance.currentData() == mode
    assert ensure_theme().colors.background in win.styleSheet()
    assert ensure_theme().colors.background in dialog.styleSheet()
    assert dialog.findChild(QScrollArea).widget().palette().color(QPalette.ColorRole.Window) == QColor(
        ensure_theme().colors.background)
    assert app.palette() == original_palette
    dialog.reject()
    win.close()
    restored = make()
    assert ensure_theme().preference == restored.settings.value("appearance") == mode
    assert not jobs


def test_settings_survive_window_restart_without_starting_work(gui, tmp_path):
    _, make, jobs, _ = gui
    win = make()
    prefs = RunPreferences(True, str(tmp_path / "videos"), True, str(tmp_path / "layout"))
    assert win.apply_run_preferences(prefs)
    win.close()
    reopened = make()
    assert reopened.run_preferences == prefs
    assert reopened.gds_path == str(tmp_path / "layout")
    assert not jobs and not reopened._gds_jobs.busy
    reopened.start_analyze()
    assert jobs[-1]["input"] == str(tmp_path / "videos") and jobs[-1]["params"]["latest_video"] is True


def test_default_gds_is_loaded_and_verified_with_new_run(gui, inspection_data, tmp_path):  # noqa: F811
    app, make, jobs, _ = gui
    win = make()
    win.apply_run_preferences(RunPreferences(True, str(tmp_path), True, str(inspection_data[2])))
    restored = make()
    restored.start_analyze()
    spin(app, lambda: restored._preloaded_gds is not None)
    assert restored._preloaded_gds.root == inspection_data[2]
    assert len(jobs) == 1


def test_missing_default_layout_keeps_video_job(gui, tmp_path):
    app, make, jobs, _ = gui
    win = make()
    win.apply_run_preferences(RunPreferences(True, str(tmp_path), True, str(tmp_path / "missing")))
    win.start_analyze()
    spin(app, lambda: not win._gds_jobs.busy)
    assert jobs and "Video processing continues" in win.gds_status.text()


def test_manual_picker_disables_folder_mode_persistently(gui, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QFileDialog

    _, make, jobs, _ = gui
    win = make()
    win.apply_run_preferences(RunPreferences(True, str(tmp_path)))
    chosen = str(tmp_path / "manual.mp4")
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a: (chosen, ""))
    monkeypatch.setattr(win, "preview_input", lambda: None)
    win._pick_input()
    win.start_analyze()
    assert jobs[-1]["input"] == chosen and "latest_video" not in jobs[-1]["params"]
    assert not make().run_preferences.latest_video


def test_hash_bound_rerun_bypasses_latest_folder(gui, tmp_path):
    _, make, jobs, _ = gui
    win = make()
    win.apply_run_preferences(RunPreferences(True, str(tmp_path)))
    original = str(tmp_path / "original.mp4")
    win.set_input(original)
    win.start_analyze(expected_input_sha256="a" * 64)
    assert jobs[-1]["input"] == original and "latest_video" not in jobs[-1]["params"]
    assert jobs[-1]["params"]["expected_input_sha256"] == "a" * 64
    assert win.run_preferences.latest_video


def test_invalid_saved_settings_fall_back_visibly(gui):
    _, make, jobs, _ = gui
    win = make()
    win.settings.setValue("run_preferences", json.dumps({"unexpected": True}))
    win.settings.sync()
    reopened = make()
    assert reopened.run_preferences == RunPreferences()
    assert "could not be loaded" in reopened.source_path.text() and not jobs


def test_current_selection_is_concise_and_stale_event_is_ignored(gui, tmp_path):
    _, make, jobs, _ = gui
    win = make()
    win.apply_run_preferences(RunPreferences(True, str(tmp_path)))
    win.start_analyze()
    event = {"event": "log", "job_id": "stale", "message": "selected", "input_selection": {
        "path": str(tmp_path / "latest.mp4"), "sha256": "a" * 64, "mtime_ns": 1_790_000_000_000_000_000}}
    win._on_event(event)
    assert win.input_path == ""
    event["job_id"] = jobs[-1]["job_id"]
    win._on_event(event)
    assert win.input_path == event["input_selection"]["path"] == win.source_path.toolTip()
    assert win.input_edit.text() == "Movie"
    win._on_event(event)
    assert "Same recording" not in win.input_edit.text()
    assert win.preview_canvas.isHidden()


def test_dialog_validates_and_cancel_does_not_change_preferences(gui, tmp_path):
    from iris_gui.run_settings import RunSettingsDialog

    app, make, _, _ = gui
    dialog = RunSettingsDialog(RunPreferences(), make())
    assert dialog.error.isHidden()
    dialog.latest.setChecked(True)
    dialog._accept()
    assert dialog.result() == 0 and dialog.error.text()
    assert not dialog.error.isHidden()
    dialog.video.setText(str(tmp_path))
    dialog._accept()
    assert dialog.result() == 1 and dialog.preferences == RunPreferences(True, str(tmp_path))
    dialog.close()
    cancelled = RunSettingsDialog(RunPreferences(), make())
    cancelled.latest.setChecked(True)
    cancelled.video.setText(str(tmp_path))
    cancelled.reject()
    assert cancelled.preferences == RunPreferences()
    app.processEvents()


def test_folder_failure_clears_selecting_label(gui, tmp_path):
    _, make, jobs, _ = gui
    win = make()
    win.apply_run_preferences(RunPreferences(True, str(tmp_path)))
    win.start_analyze()
    win._on_event({"event": "error", "job_id": jobs[-1]["job_id"], "code": "no_video", "message": "No movie found"})
    assert win.input_edit.text() == "No ready recording selected"
    assert win.preview_label.text() == "No movie found"


def test_long_folder_summary_is_compact(gui, tmp_path):
    from iris_gui.run_settings import RunSettingsDialog

    app, make, _, _ = gui
    win = make()
    prefs = RunPreferences(True, str(tmp_path / ("long-folder-" * 8)))
    win.apply_run_preferences(prefs)
    win.resize(980, 720)
    win.show()
    app.processEvents()
    assert win.menuBar().rect().contains(win.menuBar().actionGeometry(win.settings_action))
    assert win.source_path.toolTip() == prefs.video_folder
    dialog = RunSettingsDialog(prefs, win)
    dialog.show()
    app.processEvents()
    assert dialog.width() <= app.primaryScreen().availableGeometry().width()
    for label in dialog.hints:
        assert label.height() >= label.heightForWidth(label.width())
    assert Path(dialog.video.text()) == Path(prefs.video_folder)
    dialog.close()


@pytest.mark.parametrize("font_pt", [12, 18])
def test_setup_repeated_resizing_keeps_compact_spacing_and_editing_state(gui, tmp_path, font_pt):
    from PySide6.QtCore import QPoint
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QDialogButtonBox, QScrollArea

    from iris_gui.run_settings import RunSettingsDialog

    app, make, _, _ = gui
    prefs = RunPreferences(latest_images=True, images_folder=str(tmp_path), output_mode="compact")
    dialog = RunSettingsDialog(prefs, make())
    assert dialog.height() == min(736, dialog.screen().availableGeometry().height() - 64)
    font = dialog.font()
    font.setPointSizeF(font_pt)
    dialog.setFont(font)
    dialog.show()
    scroll = dialog.findChild(QScrollArea)
    buttons = dialog.findChild(QDialogButtonBox)

    def resize(width, height):
        dialog.resize(width, height)
        QTest.qWait(10)
        for _ in range(8):
            app.processEvents()
        scroll.verticalScrollBar().setValue(0)
        assert scroll.horizontalScrollBar().maximum() == 0
        assert dialog.rect().contains(buttons.geometry()) and buttons.isVisible()
        assert all(hint.height() >= hint.heightForWidth(hint.width()) for hint in dialog.hints)

    def positions():
        return [(hint.mapTo(scroll.widget(), QPoint()).toTuple(), hint.size().toTuple()) for hint in dialog.hints]

    resize(600, 736)
    baseline = positions()
    for _ in range(12):
        resize(900, 1000)
        hint = dialog.hints[0]
        assert hint.y() - dialog.output_mode.geometry().bottom() <= 9
        resize(420, 480)
        resize(600, 736)
        assert positions() == baseline  # No accumulated heights/gaps after a drag sequence.
    assert dialog.images.text() == str(tmp_path) and dialog.latest_images.isChecked()
    assert not dialog.latest.isChecked() and dialog.output_mode.currentData() == "compact"
    dialog.reject()
    assert dialog.preferences == prefs
