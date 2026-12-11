"""Compact source summaries reflect input choices without changing job resolution."""

import pytest

from iris_core.run_inputs import RunPreferences

from .test_gui_run_settings import gui  # noqa: F401


@pytest.mark.parametrize("images", [False, True])
def test_automatic_source_card_is_populated_on_save_and_restart(gui, tmp_path, images):  # noqa: F811
    _, make, jobs, _ = gui
    preferences = (RunPreferences(latest_images=True, images_folder=str(tmp_path)) if images else
                   RunPreferences(latest_video=True, video_folder=str(tmp_path)))
    first = make()
    assert first.apply_run_preferences(preferences)
    for win in (first, make()):
        assert win.input_edit.text() == ("Latest PNG capture" if images else "Latest video")
        assert win.source_path.toolTip() == str(tmp_path) and not win.source_path.isHidden()
        assert "Output:" not in win.source_summary.accessibleDescription()
    assert not jobs


def test_manual_summary_groups_folders_and_keeps_exact_processing_order(gui, tmp_path):  # noqa: F811
    _, make, jobs, _ = gui
    win = make()
    paths = [tmp_path / "one" / "10.png", tmp_path / "one" / "2.png", tmp_path / "two" / "3.png"]
    win.set_images(paths)
    assert win.input_edit.text() == "3 PNG images"
    assert "2 in " in win.source_path.text() and "1 in " in win.source_path.text()
    assert all(str(p) in win.source_summary.accessibleDescription() for p in paths)
    win.start_analyze()
    assert jobs[-1]["params"]["image_paths"] == [str(paths[i]) for i in (1, 2, 0)]
    movie = str(tmp_path / "recording.mp4")
    win.set_input(movie)
    assert win.input_edit.text() == "Movie" and win.source_path.accessibleDescription() == movie
    assert not win.image_paths
