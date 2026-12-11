"""Retained automatic-choice report data, outside the visible workflow (r3 §21.4ak)."""

import json
import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from iris_core.orchestrator import run_auto  # noqa: E402
from iris_testkit.chipclip import black, chip_frames, write_clip  # noqa: E402

SHIFTS = [(0, 0), (3, -2), (-4, 1), (2, 3), (-1, -4), (5, 2)]


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    d = tmp_path_factory.mktemp("card")
    # ordinal 0 is dark; 1-6 lit; 2 fps -> 0, 500, ..., 3000 ms
    clip = write_clip(d / "chip.mp4", [black()] + chip_frames(SHIFTS, gains=[1.0, 0.9, 1.1, 0.95, 1.05, 0.85]))
    auto = run_auto(clip, d / "auto")
    adj = run_auto(clip, d / "adj", user_constraints={"exclude": [2], "reference": 5, "roi": [200, 80, 1100, 650],
                                                       "roi_frame": 5, "time_interval_ms": [400, 3100]})
    assert auto.status["job_status"] == adj.status["job_status"] == "complete"
    return auto.path, adj.path


@pytest.fixture
def window():
    from PySide6.QtWidgets import QApplication

    from iris_gui.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    win = MainWindow()
    yield win
    win.close()
    app.processEvents()


def _thumb(win) -> np.ndarray:
    from PySide6.QtGui import QImage

    # The removed sidebar preview no longer has an on-screen container width.
    # Validate its retained report raster, independent of hidden-widget geometry.
    img = win.roi_preview._original.toImage().convertToFormat(QImage.Format.Format_RGB888)
    w, h, bpl = img.width(), img.height(), img.bytesPerLine()
    return np.frombuffer(img.constBits(), np.uint8, h * bpl).reshape(h, bpl)[:, : 3 * w].reshape(h, w, 3).copy()


def test_retained_report_has_scene_and_roi_data_without_showing_a_card(window, runs):
    from PySide6.QtWidgets import QApplication

    auto, _ = runs
    window.load_package(str(auto))
    window.show()
    QApplication.processEvents()
    assert window.choices.isHidden() and window.roi_preview.isHidden()
    dec = json.loads((auto / "decisions.json").read_text(encoding="utf-8"))
    scene = dec["scene"]
    text = window.choices.toPlainText()
    assert f"Scene: frames {scene[0]}–{scene[-1]} ({len(scene)} frames, {scene[0] * 0.5:.3f}–{scene[-1] * 0.5:.3f} s)" in text
    assert "Operator constraints" not in text and "ROI: " in text
    rgb = _thumb(window)
    assert rgb.shape[1] == 320 and rgb.shape[0] == 180  # 1280x720 reference frame as a display thumbnail
    x0, y0, x1, y1 = dec["roi"]["re_expressed_in_reference_raster"]
    s = 320 / 1280
    yellow = (rgb[..., 0] > 200) & (rgb[..., 1] > 170) & (rgb[..., 2] < 80)
    ys, xs = np.nonzero(yellow)
    assert len(xs) and abs(xs.min() - x0 * s) <= 2 and abs(xs.max() - x1 * s) <= 2 and abs(ys.min() - y0 * s) <= 2
    ref = dec["reference"]["ordinal"]
    assert f"ROI preview: reference frame {ref} (display thumbnail)" in window.roi_preview.toolTip()


def test_retained_report_states_the_operator_constraints(window, runs):
    _, adj = runs
    window.load_package(str(adj))
    text = window.choices.toPlainText()
    assert "ROI: operator ROI (recorded user adjustment) [200, 80, 1100, 650]" in text
    assert ("Operator constraints (user_adjusted): excluded frames [2]; time interval 0.400–3.100 s (1 frame outside); "
            "preferred reference frame 5; ROI [200, 80, 1100, 650] in the raster of frame 5") in text


def test_retained_report_without_scene_or_roi_record(window, tmp_path):
    from .test_package_verify import _build

    path, _ = _build(tmp_path, seed=5)
    window.load_package(str(path))  # a minimal package: no decisions.json
    assert "Scene: not recorded" in window.choices.toPlainText()
