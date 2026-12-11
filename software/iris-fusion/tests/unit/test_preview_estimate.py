"""Source preview and the run panel's resource estimate (r3 §15.1, §17.1, §17.2; X4, X6).

The GUI shows a bounded representative preview with a first-frame fallback, in a light worker of its own.
The estimate is the run's disk/memory model, evaluated with the most frames it analyses
in detail, so it bounds what the run then checks.
"""

import io
import json
import os
import time
from contextlib import redirect_stdout
from pathlib import Path

import pytest

from iris_core import orchestrator, runtime
from iris_core.config import resolve_config
from iris_testkit.chipclip import black, chip_frames, write_clip

SHIFTS = [(0, 0), (3, -2), (-4, 1), (2, 3), (-1, -4), (5, 2)]
CAP = 3 * 2**30


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    d = tmp_path_factory.mktemp("preview")
    # ordinals 0-2 dark, 3-8 lit: the preview is frame 3 and needs only four decoded frames
    return write_clip(d / "chip.mp4", [black(), black(), black()] + chip_frames(SHIFTS, gains=[1.0, 0.9, 1.1, 0.95, 1.05, 0.85]))


def test_estimate_is_the_run_model_with_the_budget_bound(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime, "memory_cap", lambda: CAP)
    for budget in ("standard", "deep"):
        cfg = resolve_config({"budget": budget})
        bound = cfg["analysis"]["max_detailed_candidates"] + 1
        for frames, cand in ((17, min(17, bound)), (100_000, bound), (None, bound), (0, bound)):
            est = orchestrator.resource_estimate(3840, 2160, frames, 123_456_789, tmp_path, budget)
            assert est["detailed_candidates_max"] == cand
            assert est["disk_required_bytes"] == int(orchestrator.DISK_SAFETY * orchestrator.estimate_run_bytes(
                3840, 2160, cand, cfg["selection"]["max_selected_frames"], 123_456_789))
            assert est["memory"] == orchestrator.run_memory_plan(3840, 2160, cand, 8, CAP)[0].to_json()
            assert est["memory_ok"] == (CAP >= est["memory"]["memory_minimum_bytes"]) and est["frame_size_ok"]
    std = orchestrator.resource_estimate(3840, 2160, 10_000, 1, tmp_path, "standard")
    deep = orchestrator.resource_estimate(3840, 2160, 10_000, 1, tmp_path, "deep")
    assert deep["disk_required_bytes"] > std["disk_required_bytes"]
    missing = orchestrator.resource_estimate(640, 480, 5, 1, tmp_path / "not" / "yet", "standard")
    assert missing["disk_free_bytes"] is not None  # measured on the nearest existing parent
    assert not orchestrator.resource_estimate(10_000, 6_000, 5, 1, tmp_path)["frame_size_ok"]
    monkeypatch.setattr(runtime, "memory_cap", lambda: 2**20)
    assert not orchestrator.resource_estimate(3840, 2160, 17, 1, tmp_path)["memory_ok"]


def test_estimate_bounds_what_the_run_checks(clip, tmp_path):
    res = orchestrator.run_auto(clip, tmp_path / "out")
    assert res.status["job_status"] == "complete"
    rec = json.loads((res.path / "decisions.json").read_text(encoding="utf-8"))["resources"]
    est = orchestrator.resource_estimate(1280, 720, 9, clip.stat().st_size, tmp_path / "out", "standard")
    assert rec["detailed_candidates"] <= est["detailed_candidates_max"]
    assert rec["disk_required_bytes"] <= est["disk_required_bytes"]
    assert rec["memory_minimum_bytes"] == est["memory"]["memory_minimum_bytes"]


def _events(job):
    from iris_worker.main import run_job

    buf = io.StringIO()
    with redirect_stdout(buf):
        code = run_job(job, buf, None)
    return code, [json.loads(line) for line in buf.getvalue().splitlines() if line.strip()]


def test_preview_mode_shows_a_fallback_then_a_visible_frame(clip, tmp_path):
    from iris_core import protocol

    code, ev = _events(protocol.new_job("probe", str(clip), str(tmp_path / "p"), preview_only=True,
                                        analysis_output=str(tmp_path / "analysis")))
    assert code == 0
    artifacts = [e for e in ev if e["event"] == "artifact" and e["role"] == "preview"]
    art = artifacts[-1]
    res = next(e for e in ev if e["event"] == "result")
    assert artifacts[0]["ordinal"] == 0
    assert 3 <= art["ordinal"] <= 8 and art["time_ms"] == pytest.approx(art["ordinal"] * 500.0)
    assert res["presented_frames"] is None and res["stream"]["width"] == 1280 and res["stream"]["height"] == 720
    assert set(res["estimate"]) == {"standard", "deep"}
    report = json.loads((tmp_path / "p/probe.json").read_text(encoding="utf-8"))
    assert 4 <= report["frames_decoded"] <= 9 and report["resource_estimate"]["deep"]["budget"] == "deep"
    code, ev = _events(protocol.new_job("probe", str(clip), str(tmp_path / "full")))  # installation check: whole input
    res = next(e for e in ev if e["event"] == "result")
    assert code == 0 and res["presented_frames"] == 9 and "estimate" in res


def test_cli_probe_preview_only(clip, tmp_path):
    from iris_cli.main import main

    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = main(["probe", "--input", str(clip), "--output", str(tmp_path / "c"), "--preview-only",
                   "--analysis-output", str(tmp_path)])
    res = [json.loads(x) for x in buf.getvalue().splitlines() if '"result"' in x][-1]
    assert rc == 0 and res["estimate"]["standard"]["width"] == 1280


# --- GUI (offscreen, real worker processes) -----------------------------------------------------------------------------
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
    win.set_output(str(tmp_path / "gui_out"))
    yield win
    win.close()
    app.processEvents()


def _wait(cond, timeout_s=120):
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    t0 = time.time()
    while not cond() and time.time() - t0 < timeout_s:
        app.processEvents()
        time.sleep(0.05)
    app.processEvents()
    return cond()


def test_selecting_a_movie_shows_a_preview_and_the_estimate(window, clip, monkeypatch, tmp_path):
    import iris_gui.main_window as mw

    monkeypatch.setattr(mw.QFileDialog, "getOpenFileName", staticmethod(lambda *a, **k: (str(clip), "")))
    window._pick_input()
    assert _wait(lambda: window.preview_info is not None and window._preview_dirs and not window.preview_client.running)
    assert window.tabs.currentWidget() is window.preview_tab
    pm = window.preview_canvas._base.pixmap()
    assert pm.width() == 1280 and pm.height() == 720
    assert "decoded frame 0" not in window.preview_label.text() and "of chip.mp4" in window.preview_label.text()
    assert "1280 × 720 pixels" in window.preview_label.text() and "not a run product" not in window.preview_label.text()
    assert "quick opening scan" in window.preview_label.toolTip()
    assert "Analyze & Fuse selects the frames" in window.preview_label.toolTip()
    text = window.estimate_label.text()  # one short line; the reasoning is in the tooltip (owner feedback, 2026-10-06)
    assert "Estimate (Standard):</b> up to" in text and " GB disk (" in text and " GiB memory (" in text
    assert "<br>" not in text  # no red problem lines for an ordinary movie and folder
    tip = window.estimate_label.toolTip()
    assert "Upper-bound estimate for Standard" in tip and "1.25x safety margin" in tip and "analysed in detail" in tip
    core = orchestrator.resource_estimate(1280, 720, window.preview_info["reported_frames"], clip.stat().st_size,
                                          window.output_path, "standard")
    assert window.last_estimate["disk_required_bytes"] == core["disk_required_bytes"]
    window.deep.setChecked(True)
    assert "(Deep" in window.estimate_label.text() and window.last_estimate["budget"] == "deep"
    window.set_output(str(tmp_path / "elsewhere"))
    assert window.last_estimate["budget"] == "deep" and "Estimate (Deep):</b> up to" in window.estimate_label.text()


def test_unreadable_movie_is_reported_in_the_preview(window, tmp_path):
    junk = tmp_path / "junk.mp4"
    junk.write_bytes(b"\x00" * 4096)
    window.set_input(str(junk))
    window.preview_input()
    assert _wait(lambda: not window.preview_client.running and "cannot be read" in window.preview_label.text())
    assert "unavailable" in window.estimate_label.text()


def test_analyze_keeps_a_running_preview_and_displays_a_visible_frame(window, clip):
    window.set_input(str(clip))
    window.preview_input()
    assert window.preview_client.running
    window.start_analyze()
    assert window.preview_client.running and window.client.running
    assert _wait(lambda: window.last_preview_path is not None and not window.preview_client.running)
    assert not window.preview_canvas._base.pixmap().isNull()
    assert "decoded frame 0" not in window.preview_label.text()
    assert "preview stopped" not in window.estimate_label.text()
    window.client.cancel()
    assert _wait(lambda: not window.client.running, 180)
    assert Path(window.output_path).is_dir()


@pytest.mark.parametrize("images", [False, True])
def test_automatic_analysis_previews_the_selected_source(window, clip, tmp_path, monkeypatch, images):
    import numpy as np

    from iris_core.imageio import read_png, write_png
    from iris_core.run_inputs import RunPreferences

    first = tmp_path / "capture_001.png"
    pixels = np.full((72, 96), 15, np.uint8)  # Even a dark capture must have a preview.
    write_png(first, pixels)
    jobs = []
    monkeypatch.setattr(window.client, "start", lambda job, folder: jobs.append(job))
    window.run_preferences = RunPreferences(latest_video=not images, video_folder=str(clip.parent),
                                             latest_images=images, images_folder=str(tmp_path))
    window.start_analyze()
    selection = {"path": str(tmp_path if images else clip), "sha256": "1" * 64}
    if images:
        selection.update(kind="image_set", image_paths=[str(first)])
    window._on_event({"event": "log", "job_id": jobs[-1]["job_id"], "input_selection": selection})
    assert window.preview_client.running
    assert _wait(lambda: window.last_preview_path is not None and not window.preview_client.running)
    assert "preview stopped" not in window.estimate_label.text()
    if images:
        assert window.preview_gallery.tiles[0].expand_button.isEnabled()
        np.testing.assert_array_equal(read_png(window.last_preview_path), pixels)
        assert window.preview_gallery.tiles[0].item.path.name == "capture_001.png"
    else:
        assert not window.preview_canvas._base.pixmap().isNull()
        assert "decoded frame 0" not in window.preview_label.text()


def test_preview_is_published_even_if_estimation_fails(clip, tmp_path, monkeypatch):
    from iris_core import protocol
    from iris_core.imageio import read_png

    def fail(*args, **kwargs):
        raise OSError("Disk estimate failed")

    monkeypatch.setattr(orchestrator, "resource_estimate", fail)
    code, events = _events(protocol.new_job("probe", str(clip), str(tmp_path / "preview"),
                                          preview_only=True, frame_ordinal=0))
    assert code != 0
    artifact = next(e for e in events if e["event"] == "artifact" and e["role"] == "preview")
    assert artifact["ordinal"] == 0 and read_png(Path(artifact["path"])).shape == (720, 1280)


def test_better_preview_does_not_switch_back_from_another_tab(window, tmp_path):
    import numpy as np

    from iris_core.imageio import write_png

    first, better = tmp_path / "1.png", tmp_path / "2.png"
    write_png(first, np.zeros((72, 96), np.uint8))
    write_png(better, np.full((72, 96), 123, np.uint8))
    window.set_images([first, better])
    window._show_preview(first, 0, None)
    assert window.tabs.currentWidget() is window.preview_tab
    window.tabs.setCurrentWidget(window.gds_tab)
    window._show_preview(better, 1, None)
    assert window.tabs.currentWidget() is window.gds_tab
    assert window.last_preview_path == better and "image 2" in window.preview_label.text()


def test_old_preview_cannot_replace_a_new_source(window, clip, tmp_path):
    import numpy as np

    from iris_core.imageio import read_png, write_png

    window.set_input(str(clip))
    window.preview_input()
    old_job = window._preview_job
    first = tmp_path / "new_source.png"
    pixels = np.full((72, 96), 123, np.uint8)
    write_png(first, pixels)
    window.set_images([first])
    window.preview_input()
    window._on_preview_event({"event": "artifact", "role": "preview", "job_id": old_job,
                              "path": str(tmp_path / "must-not-read.png"), "ordinal": 0})
    assert _wait(lambda: window.last_preview_path is not None and not window.preview_client.running)
    np.testing.assert_array_equal(read_png(window.last_preview_path), pixels)
    assert window.preview_gallery.tiles[0].item.path.name == "new_source.png"
