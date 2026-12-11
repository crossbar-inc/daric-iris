"""The Adjust panel of every image tab (owner decision 2026-10-08, [r3-D4]; r3 §14, §15.2; X7), offscreen.

One panel per image tab replaces the Viewing enhancements tab and the Viewing aid dialog: the processing steps that
apply to the image and the display steps, previewed in place with no button to press (only the newest settings are
shown), labelled, with hold-to-show-unprocessed and Reset (r3 §14.1-§14.3). A View list per tab shows the image
unchanged or one of its saved views, and the panel then shows that view's settings. Saving writes a NUMERICAL_VIEW
through the worker and lists it under View. Clicks keep reporting the unchanged primary samples.
"""

import os
import shutil
import time

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from iris_core.enhance import render_view, view_inputs  # noqa: E402
from iris_core.verify import verify_run  # noqa: E402

from .test_package_verify import _build  # noqa: E402


@pytest.fixture(scope="module")
def package(tmp_path_factory):
    path, report = _build(tmp_path_factory.mktemp("adjust"), seed=14, groups={0: 0, 1: 0, 2: 0, 3: 1, 4: 1})
    assert report["passed"]
    return path


@pytest.fixture
def window(package, tmp_path):
    from PySide6.QtWidgets import QApplication

    from iris_gui.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    pkg = tmp_path / package.name
    shutil.copytree(package, pkg)
    win = MainWindow()
    win._quiet = True
    win.set_output(str(tmp_path / "gui_out"))
    win.load_package(str(pkg))
    yield win
    win.close()
    app.processEvents()


def _wait(cond, timeout_s=60.0) -> bool:
    from PySide6.QtWidgets import QApplication

    t0 = time.time()
    while not cond() and time.time() - t0 < timeout_s:
        QApplication.processEvents()
        time.sleep(0.01)
    QApplication.processEvents()
    return cond()


def _shown(canvas) -> np.ndarray:
    from PySide6.QtGui import QImage

    img = canvas._base.pixmap().toImage().convertToFormat(QImage.Format.Format_Grayscale8)
    w, h, bpl = img.width(), img.height(), img.bytesPerLine()
    return np.frombuffer(img.constBits(), np.uint8, h * bpl).reshape(h, bpl)[:, :w].copy()


def _expected(window, product, params) -> np.ndarray:
    image, valid, weights, _ = view_inputs(window.model.root, product, params)
    return render_view(image, valid, weights, params)[0]


def test_every_image_tab_has_view_and_adjust_and_there_is_no_enhancements_tab(window):
    titles = [window.tabs.tabText(i) for i in range(window.tabs.count()) if window.tabs.isTabVisible(i)]
    assert titles == ["Source preview", "Consensus", "Best-region composite", "Processed fusion",
                      "GDS overlay", "Source map", "Diagnostics"]
    assert set(window.product_tabs) == {"consensus", "best_region", "group_consensus_g0"}
    for name, tab in window.product_tabs.items():
        assert tab.view_box.itemText(0) == "Unchanged" and tab.view_box.currentData() == ""
        assert not tab.adjust.isVisibleTo(tab) and tab.adjust_btn.isCheckable()
        assert np.array_equal(_shown(tab.canvas), window.model.image(name))
    tab = window.product_tabs["consensus"]
    tab.adjust_btn.setChecked(True)
    assert tab.adjust.isVisibleTo(tab) and tab.adjust.has_processing
    assert not tab.adjust.any() and not tab.adjust.save_btn.isEnabled() and "Tick a step" in tab.adjust.status.text()
    comp = window.product_tabs["best_region"].adjust  # the composite is processed in the Processed fusion tab
    assert not comp.has_processing and not comp.processing.isVisibleTo(comp)


def test_close_adjust_keeps_values_and_allows_reopening(window):
    for tab in (*window.product_tabs.values(), window.proc_tab):
        tab.adjust_btn.setChecked(True)
        before = tab.adjust.params()
        tab.adjust.close_btn.click()
        assert not tab.adjust_btn.isChecked() and not tab.adjust.isVisibleTo(tab)
        assert tab.adjust.params() == before
        tab.adjust_btn.setChecked(True)
        assert not tab.adjust.isHidden() and tab.adjust.params() == before
        tab.adjust.close_btn.click()


def test_a_step_shows_its_settings_only_while_ticked(window):
    tab = window.product_tabs["consensus"]
    tab.adjust_btn.setChecked(True)
    c = tab.adjust.controls
    assert not c.sharpen_opt.body.isVisibleTo(tab) and not c.clahe_opt.body.isVisibleTo(tab)
    c.sharpen.setChecked(True)
    assert c.sharpen_opt.body.isVisibleTo(tab) and not c.clahe_opt.body.isVisibleTo(tab)
    assert (c.amount.value(), c.sigma.value(), c.threshold.value()) == (0.5, 1.0, 2.0)  # the gentle preset (r3 §14.1)


def test_a_change_is_previewed_in_place_without_a_button_then_hold_and_reset(window):
    from PySide6.QtWidgets import QPushButton

    tab = window.product_tabs["consensus"]
    tab.adjust_btn.setChecked(True)
    c = tab.adjust.controls
    assert not [b for b in tab.findChildren(QPushButton) if b.text() == "Preview"]
    c.gamma_on.setChecked(True)  # no Preview button: the change itself starts the preview
    c.gamma.setValue(1.4)
    assert tab.adjust.save_btn.isEnabled()
    expected = _expected(window, "consensus", c.params())
    assert _wait(lambda: tab.view is not None and np.array_equal(tab.view, expected))
    assert np.array_equal(_shown(tab.canvas), expected) and tab.view_box.currentText() == "Adjusted — not saved"
    assert "Processed viewing aid" in tab.badge.text() and "Preview, not saved: gamma ·" in tab.adjust.status.text()
    c.sharpen.setChecked(True)
    expected = _expected(window, "consensus", c.params())
    assert _wait(lambda: np.array_equal(tab.view, expected))
    assert "gamma → sharpening" in tab.adjust.status.text() and "reduced within 3 px" in tab.adjust.status.toolTip()
    window._hold_unprocessed("consensus", True)
    assert np.array_equal(_shown(tab.canvas), window.model.image("consensus"))
    window._hold_unprocessed("consensus", False)
    assert np.array_equal(_shown(tab.canvas), expected)
    g = window.model.geometry
    window._clicked("consensus", g["width"] // 2, g["height"] // 2)
    text = window.source_panel.info.toPlainText()
    assert "processed viewing aid" in text and "Output value" in text
    lk = window.model.lookup("consensus", g["width"] // 2, g["height"] // 2)
    assert lk.value == lk.source_value  # unchanged primary sample
    tab.adjust.reset_btn.click()  # r3 §14.1: back to the unchanged parent
    assert tab.view is None and not tab.adjust.any() and not tab.adjust.save_btn.isEnabled()
    assert np.array_equal(_shown(tab.canvas), window.model.image("consensus")) and tab.view_box.currentText() == "Unchanged"
    assert tab.badge.text() == window._badge_text("consensus")


def test_only_the_newest_settings_are_shown(window):
    from PySide6.QtWidgets import QApplication

    tab = window.product_tabs["best_region"]
    c = tab.adjust.controls
    c.gamma_on.setChecked(True)
    for g in (1.2, 1.6, 2.0, 2.4):  # changes faster than a preview: earlier results are dropped, never shown last
        c.gamma.setValue(g)
        QApplication.processEvents()
    expected = _expected(window, "best_region", c.params())
    assert _wait(lambda: tab.view is not None and np.array_equal(tab.view, expected))
    for _ in range(30):
        QApplication.processEvents()
        time.sleep(0.01)
    assert np.array_equal(tab.view, expected)
    c.gamma_on.setChecked(False)  # nothing ticked: back to the unchanged image
    assert _wait(lambda: tab.view is None)
    assert np.array_equal(_shown(tab.canvas), window.model.image("best_region")) and tab.view_box.currentText() == "Unchanged"


def test_every_clip_limit_step_changes_the_preview(window):
    """Owner finding R3-11 (2026-10-08): adjusting Clip limit worked a few times, then stopped changing the image."""
    tab = window.product_tabs["group_consensus_g0"]
    c = tab.adjust.controls
    c.clahe_on.setChecked(True)
    c.clahe_tile.setValue(32)  # tiles small enough for this 58 x 70 px test image that every limit binds
    shown = []
    for i in range(13):  # the normal range, 1 to 4, in the slider's steps
        c.clahe_clip.setValue(1.0 + 0.25 * i)
        expected = _expected(window, "group_consensus_g0", c.params())
        assert _wait(lambda e=expected: tab.view is not None and np.array_equal(tab.view, e)), c.clahe_clip.value()
        shown.append(tab.view.copy())
    assert all(not np.array_equal(a, b) for a, b in zip(shown, shown[1:], strict=False))


def test_the_adjust_panel_shows_what_is_being_computed(window, monkeypatch):
    """Owner request 2026-10-08 (IRIS-038): processing runs in the background for seconds; the Adjust panel itself says
    so, with the worker's step and a bar, instead of the Run tab alone. A display change says it is being updated."""
    tab = window.product_tabs["group_consensus_g0"]
    a = tab.adjust
    seen: list[tuple[str, int, int]] = []

    def note() -> None:
        if not a.activity.isHidden():
            seen.append((a.activity_text.text(), a.activity_bar.maximum(), a.activity_bar.value()))

    # One processEvents() call may apply the queued message and start the worker before
    # the polling loop runs again. Observe the actual widget update, retaining every
    # assertion below, rather than requiring an intermediate state to survive a poll.
    show_activity = a.show_activity

    def observe_activity(*args, **kwargs):
        show_activity(*args, **kwargs)
        note()

    monkeypatch.setattr(a, "show_activity", observe_activity)
    a.processing.group_mean.setChecked(True)  # a processing step: a worker job
    assert _wait(lambda: note() or (not window.client.running and tab.shown == "processed preview"), 180)
    assert _wait(lambda: a.activity.isHidden())  # nothing runs any more: the line is gone
    texts = [t for t, _, _ in seen]
    assert any(t == "Processing starts in a moment…" for t in texts), texts
    counted = [(t, m, v) for t, m, v in seen if t.startswith("Processing in the background: Averaging the appearance group")]
    assert counted and all(m > 0 and 0 <= v <= m for _, m, v in counted), seen  # a bar of done out of total
    assert all("elapsed" in t for t, _, _ in counted)
    seen.clear()
    a.controls.gamma_on.setChecked(True)  # a display step on the processed preview: instant, from its stored image
    assert _wait(lambda: note() or (a.activity.isHidden() and "gamma" in a.status.text()))
    assert seen and all(t == "Updating the preview…" and m == 0 for t, m, _ in seen), seen  # a moving busy bar


def test_processing_steps_that_do_not_apply_are_disabled_with_the_reason(window):
    p = window.product_tabs["consensus"].adjust.processing
    assert not p.group_mean.isEnabled() and "never across groups" in p.group_mean.toolTip()
    assert not p.harmonize.isEnabled() and "best-region composite only" in p.harmonize.toolTip()
    assert p.nlm_on.isEnabled() and p.deblur.isEnabled()
    r = window.product_tabs["group_consensus_g0"].adjust.processing
    assert r.group_mean.isEnabled() and not r.harmonize.isEnabled()


def test_save_view_through_the_worker_lists_it_under_view(window):
    from PySide6.QtWidgets import QApplication

    from iris_core.imageio import read_png

    app = QApplication.instance()
    tab = window.product_tabs["consensus"]
    hashes = (window.model.root / "provenance/file_hashes.json").read_bytes()
    done = []
    window.client.finished.connect(lambda code, kind: done.append(code))
    tab.adjust.controls.gamma_on.setChecked(True)
    assert _wait(lambda: "Preview, not saved: gamma" in tab.adjust.status.text())
    tab.adjust.save_btn.click()
    t0 = time.time()
    while not done and time.time() - t0 < 180:
        app.processEvents()
        time.sleep(0.05)
    app.processEvents()
    assert done == [0] and len(tab.records) == 1 and "Saved: listed under View." in tab.adjust.status.text()
    rec = next(iter(tab.records.values()))
    assert tab.view_box.currentData() == rec["view_id"] and tab.view_box.currentText().startswith("Viewing aid: gamma")
    assert tab.shown == f"saved {rec['view_id']}" and np.array_equal(tab.view, read_png(window.model.root / rec["output"]["path"]))
    assert rec["class"] == "NUMERICAL_VIEW" and "Parent files changed" not in tab.badge.text()
    assert (window.model.root / "provenance/file_hashes.json").read_bytes() == hashes
    assert verify_run(window.model.root, "canonical")["passed"]
    tab.view_box.setCurrentIndex(0)  # Unchanged: the panel follows the shown image
    assert tab.view is None and not tab.adjust.any()
    tab.view_box.setCurrentIndex(1)  # the saved view again: its settings are back in the panel
    assert tab.adjust.controls.gamma_on.isChecked() and tab.view is not None


def test_pan_zoom_is_shared_between_the_image_tabs(window):
    a, b = window.product_tabs["consensus"].canvas, window.product_tabs["group_consensus_g0"].canvas
    a.native()
    a.scale(2, 2)
    a._emit_view()
    assert b.transform() == a.transform()
    b.fit()
    b._emit_view()
    assert a.transform() == b.transform()
