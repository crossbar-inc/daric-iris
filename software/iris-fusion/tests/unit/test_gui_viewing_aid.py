"""Native viewing-aid flow, offscreen (r3 §14.2–§14.3; IRIS-022, [r3-D4]): a preview in the image tab's Adjust panel is
labelled, hold shows the unprocessed parent, reset restores it, and pixel lookups keep reporting unchanged primary
samples."""

import os
import time

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from iris_core.enhance import GENTLE, ViewParams, render_view, view_inputs  # noqa: E402

from .test_package_verify import _build  # noqa: E402


@pytest.fixture(scope="module")
def window(tmp_path_factory):
    from PySide6.QtWidgets import QApplication

    from iris_gui.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    path, report = _build(tmp_path_factory.mktemp("gui"), seed=12)
    assert report["passed"]
    win = MainWindow()
    win._quiet = True  # no modal dialogs in an unattended test; warnings still go to the log
    win.load_package(str(path))
    yield win
    win.close()
    app.processEvents()


def _preview(window, name: str, params: ViewParams):
    """Set these display steps in the tab's Adjust panel, as a user would, and wait for the tab to show the core's
    render."""
    from PySide6.QtWidgets import QApplication

    tab = window.product_tabs[name]
    tab.adjust.set_values(params.canonical())
    window._adj_changed(name)
    image, valid, weights, _ = view_inputs(window.model.root, name, params)
    expected = render_view(image, valid, weights, params)[0]
    t0 = time.time()
    while not (tab.view is not None and np.array_equal(tab.view, expected)) and time.time() - t0 < 60:
        QApplication.processEvents()
        time.sleep(0.01)
    assert tab.view is not None and np.array_equal(tab.view, expected)
    return tab


def test_preview_is_labelled_and_reset_restores_the_parent(window):
    parent = window.model.image("consensus").copy()
    tab = _preview(window, "consensus", ViewParams(gamma=1.4, unsharp=GENTLE["unsharp"]))
    assert "Processed viewing aid" in tab.badge.text() and tab.unprocessed.isEnabled()
    assert not np.array_equal(tab.view, parent)
    window._hold_unprocessed("consensus", True)   # shows the parent while held
    window._hold_unprocessed("consensus", False)  # back to the view
    tab.adjust.reset_btn.click()
    assert tab.view is None and "Processed" not in tab.badge.text() and not tab.unprocessed.isEnabled()
    assert np.array_equal(window.model.image("consensus"), parent)  # the primary image never changed


def test_clipping_is_numeric_information_without_disclaimer(window):
    tab = _preview(window, "best_region", ViewParams(gamma=0.25))
    assert "newly clipped" in tab.badge.text() and "newly clipped" in tab.adjust.status.text()
    assert "more than 0.5" not in tab.badge.text() and "⚠" not in tab.badge.text()
    _preview(window, "best_region", ViewParams(gamma=1.1))  # a mild curve clips nothing new
    assert "newly clipped" not in tab.badge.text()
    tab.adjust.reset_btn.click()


def test_lookup_reports_primary_samples_while_a_view_is_shown(window):
    tab = _preview(window, "best_region", ViewParams(unsharp=GENTLE["unsharp"]))
    g = window.model.geometry
    lk = window.model.lookup("best_region", g["width"] // 2, g["height"] // 2)
    assert lk.valid and lk.value == lk.source_value  # unchanged primary sample, not the processed display value
    window._clicked("best_region", g["width"] // 2, g["height"] // 2)
    assert "processed viewing aid" in window.source_panel.info.toPlainText()
    tab.adjust.reset_btn.click()
