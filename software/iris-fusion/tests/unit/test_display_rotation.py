"""Display rotation only in viewers (r3 §7.1): the coded orientation is the canonical raster; a recording's orientation
metadata turns the native views, while clicks, lookups and every saved product stay in canonical coordinates."""

import hashlib
import json
import math
import os
import shutil
import subprocess

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from iris_core.orchestrator import run_auto  # noqa: E402
from iris_testkit.chipclip import chip_frames, write_clip  # noqa: E402

from .test_package_verify import _build  # noqa: E402

SHIFTS = [(0, 0), (3, -2), (-4, 1), (2, 3), (-1, -4), (5, 2)]
PRIMARIES = ("images/reference_source.png", "images/consensus_source.png", "images/best_region_source.png",
             "maps/composite_source_slot.npy", "maps/consensus_source_slot.npy")


@pytest.fixture
def window():
    from PySide6.QtWidgets import QApplication

    from iris_gui.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    win = MainWindow()
    win._quiet = True
    win.resize(1400, 900)
    win.show()
    yield win
    win.close()
    app.processEvents()


def _click_canonical(win, product, x, y):
    """Click the viewport where canonical pixel (x, y) is displayed; return what the canvas reports."""
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtTest import QTest

    canvas = win.product_tabs[product].canvas
    win.select_product(product)
    canvas.native()
    canvas.centerOn(x + 0.5, y + 0.5)
    got = []
    canvas.pixel_clicked.connect(lambda a, b: got.append((a, b)))
    vp = canvas.viewportTransform().map(QPointF(x + 0.5, y + 0.5))  # the viewport pixel that shows (x, y)
    QTest.mouseClick(canvas.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                     QPoint(math.floor(vp.x()), math.floor(vp.y())))
    return got


@pytest.mark.parametrize("rot", [90, 180, 270])
def test_views_turn_and_clicks_stay_canonical(window, tmp_path, rot):
    path, report = _build(tmp_path, seed=8, decoder_extra={"orientation_meta_deg": float(rot)})
    assert report["passed"]
    window.load_package(str(path))
    assert window.model.display_rotation == rot
    canvas = window.product_tabs["best_region"].canvas
    expected = {90: (0.0, 1.0), 180: (-1.0, 0.0), 270: (0.0, -1.0)}[rot]
    canvas.native()
    t = canvas.transform()
    assert (round(t.m11(), 6), round(t.m12(), 6)) == expected and canvas.zoom_factor() == pytest.approx(1.0)
    for x, y in ((10, 5), (40, 30)):
        assert _click_canonical(window, "best_region", x, y) == [(x, y)]
        lk = window.model.lookup("best_region", x, y)
        assert lk.valid and lk.value == lk.source_value
    assert window.product_tabs["consensus"].canvas.transform().m12() == pytest.approx(expected[1])  # shared view


def test_unrotated_package_is_unchanged(window, tmp_path):
    path, _ = _build(tmp_path, seed=9)
    window.load_package(str(path))
    assert window.model.display_rotation == 0
    canvas = window.product_tabs["consensus"].canvas
    canvas.native()
    assert canvas.transform().m12() == 0 and canvas.zoom_factor() == pytest.approx(1.0)
    assert _click_canonical(window, "consensus", 12, 7) == [(12, 7)]


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="developer ffmpeg CLI needed to tag display rotation")
def test_rotation_metadata_never_changes_the_products(tmp_path, window):
    """The same coded stream with and without display-rotation metadata gives byte-identical primaries."""
    clip = write_clip(tmp_path / "chip.mp4", chip_frames(SHIFTS, gains=[1.0, 0.9, 1.1, 0.95, 1.05, 0.85]))
    rot = tmp_path / "chip_rot.mp4"
    subprocess.run(["ffmpeg", "-hide_banner", "-v", "error", "-y", "-display_rotation", "90", "-i", str(clip),
                    "-c", "copy", str(rot)], check=True)
    a = run_auto(clip, tmp_path / "a")
    b = run_auto(rot, tmp_path / "b")
    assert a.status["job_status"] == b.status["job_status"] == "complete"
    for rel in PRIMARIES:
        assert hashlib.sha256((a.path / rel).read_bytes()).digest() == hashlib.sha256((b.path / rel).read_bytes()).digest(), rel
    meta = json.loads((b.path / "manifest.json").read_text(encoding="utf-8"))["decoder"]["orientation_meta_deg"]
    assert meta in (90.0, 270.0, -90.0)
    window.load_package(str(b.path))
    assert window.model.display_rotation in (90, 270)
    sm = window.model.slot_map("best_region")
    ys, xs = np.nonzero(sm != 65535)
    x, y = int(xs[len(xs) // 2]), int(ys[len(ys) // 2])
    assert _click_canonical(window, "best_region", x, y) == [(x, y)]
