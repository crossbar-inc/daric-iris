"""The "selected quality" diagnostic map (r3 §12.5; [r3-A3] registry row): the bounded quality score of the source that
supplies each best-region pixel; NaN where no valid sample or where the supplier has no score in that cell."""

import os
import shutil

import numpy as np
import pytest

from iris_core.composite import expand_to_pixels
from iris_core.frame_store import FrameStore
from iris_core.models import INVALID_SLOT, OutputGeometry
from iris_core.orchestrator import run_auto
from iris_core.verify import verify_run
from iris_testkit.chipclip import chip_frames, write_clip

from .test_package_verify import _rehash

SHIFTS = [(0, 0), (3, -2), (-4, 1), (2, 3), (-1, -4), (5, 2)]


def test_values_are_the_supplying_sources_scores(tmp_path):
    rng = np.random.default_rng(3)
    h, w, cell = 70, 90, 32
    frames = [(o, rng.integers(0, 255, (h, w), dtype=np.uint8), o * 100.0) for o in range(3)]
    store = FrameStore.build(tmp_path / "s", frames)
    geom = OutputGeometry(0, 0, w, h)
    ny, nx = -(-h // cell), -(-w // cell)
    q = rng.random((3, ny, nx)).astype(np.float32) - 0.2  # scores may be negative
    q[2, 0, 0] = -np.inf                                    # source 2 ineligible in cell (0, 0)
    labels = np.argmax(np.where(np.isfinite(q), q, -9), axis=0).astype(np.int32)
    labels[1, 1] = 2
    offsets = {0: (0, 0), 1: (3, 0), 2: (0, 0)}  # slot 1 runs out of raster on the right: per-pixel fallback
    asg = expand_to_pixels(labels, q, [0, 1, 2], store, geom, offsets, {0: [], 1: [], 2: [(40, 40, 50, 50)]}, cell, 0)
    sq = asg.selected_quality
    assert sq.dtype == np.float32 and sq.shape == (h, w)
    for y in range(h):
        for x in range(w):
            s = int(asg.slot_map[y, x])
            if s == INVALID_SLOT:
                assert np.isnan(sq[y, x])
                continue
            want = q[s, y // cell, x // cell]
            assert (np.isnan(sq[y, x]) and not np.isfinite(want)) or sq[y, x] == want, (x, y, s)
    assert np.isfinite(sq).any()


@pytest.fixture(scope="module")
def pkg(tmp_path_factory):
    d = tmp_path_factory.mktemp("sq")
    clip = write_clip(d / "chip.mp4", chip_frames(SHIFTS, gains=[1.0, 0.9, 1.1, 0.95, 1.05, 0.85]))
    res = run_auto(clip, d / "out")
    assert res.status["job_status"] == "complete"
    return res.path


def test_published_and_verified_with_its_registry_rules(pkg, tmp_path):
    sq = np.load(pkg / "maps/selected_quality.npy")
    slots = np.load(pkg / "maps/composite_source_slot.npy")
    assert sq.dtype == np.float32 and np.isnan(sq[slots == INVALID_SLOT]).all() and np.isfinite(sq[slots != INVALID_SLOT]).mean() > 0.9
    rep = verify_run(pkg, "canonical")
    names = {c["check"] for c in rep["checks"]}
    assert rep["passed"] and "map maps/selected_quality.npy: NaN wherever maps/composite_valid.png is 0" in names
    for value, needle in ((0.5, "NaN wherever"), (np.inf, "matches the registry")):
        bad = tmp_path / f"bad{value}" / pkg.name
        shutil.copytree(pkg, bad)
        arr = np.load(bad / "maps/selected_quality.npy")
        target = np.argwhere(slots == INVALID_SLOT) if value == 0.5 else np.argwhere(slots != INVALID_SLOT)
        if len(target) == 0:
            continue
        y, x = target[0]
        arr[y, x] = value
        np.save(bad / "maps/selected_quality.npy", arr)
        _rehash(bad)
        failed = [c["check"] for c in verify_run(bad, "canonical")["checks"] if not c["passed"]]
        assert any("selected_quality" in c and needle in c for c in failed), failed


def test_gui_lists_the_map(pkg):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from iris_gui.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    win = MainWindow()
    try:
        win.load_package(str(pkg))
        i = win.diag_box.findData("maps/selected_quality.npy")
        assert i >= 0 and "source actually supplying" in win.diag_box.itemText(i)
        win.diag_box.setCurrentIndex(i)
        assert not win.diag_canvas._base.pixmap().isNull()
    finally:
        win.close()
        app.processEvents()
