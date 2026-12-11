"""Native inspector lookups (iris_gui.run_model) against independently computed canonical values (r3 §15.2; IRIS-020).

RunModel imports no Qt, so it is tested without a display. Expected values come from the persisted files only:
product PNG, slot map, registration record and canonical source frames.
"""

import json

import numpy as np
import pytest

from iris_core.imageio import read_png, write_png
from iris_gui.run_model import RunModel

from .test_package_verify import _build

INVALID = 65535


@pytest.fixture(scope="module")
def package(tmp_path_factory):
    path, report = _build(tmp_path_factory.mktemp("rm"), seed=11)
    assert report["passed"]
    return path


def test_lookups_equal_canonical_values_for_every_product(package):
    m = RunModel(package)
    reg = json.loads((package / "provenance/registration.json").read_text(encoding="utf-8"))
    frames = {f["source_slot"]: f for f in json.loads((package / "provenance/frames.json").read_text(encoding="utf-8"))["frames"]}
    g = reg["output_geometry"]
    applied = {t["source_slot"]: (t["applied_dx"], t["applied_dy"]) for t in reg["translations"]}
    rng = np.random.default_rng(3)
    for prod in ("reference", "consensus", "best_region"):
        entry = next(p for p in json.loads((package / "manifest.json").read_text(encoding="utf-8"))["products"] if p["name"] == prod)
        img, smap = read_png(package / entry["image"]), np.load(package / entry["slot_map"], allow_pickle=False)
        checked = invalid = 0
        for _ in range(300):
            x, y = int(rng.integers(g["width"])), int(rng.integers(g["height"]))
            lk = m.lookup(prod, x, y)
            slot = int(smap[y, x])
            if slot == INVALID:
                invalid += 1
                assert not lk.valid and "not measured black" in lk.message
                continue
            sx, sy = g["origin_x"] + x + applied[slot][0], g["origin_y"] + y + applied[slot][1]
            src = read_png(package / frames[slot]["png"])
            assert (lk.valid, lk.slot, lk.ordinal, lk.source_x, lk.source_y) == (True, slot, frames[slot]["decoded_ordinal"], sx, sy)
            assert lk.value == int(img[y, x]) == lk.source_value == int(src[sy, sx])
            checked += 1
        assert checked >= 100
        if prod == "best_region":
            assert invalid > 0  # the synthetic composite has an unsupported band
    assert not m.lookup("best_region", -1, 0).valid and not m.lookup("best_region", g["width"], 0).valid


def test_localized_alternative_flag_reaches_the_lookup(package, tmp_path):
    import shutil

    copy = tmp_path / package.name
    shutil.copytree(package, copy)
    g = RunModel(copy).geometry
    flag = np.zeros((g["height"], g["width"]), np.uint8)
    flag[10:20, 30:40] = 255
    write_png(copy / "maps/localized_alternative.png", flag)
    m = RunModel(copy)
    assert m.lookup("best_region", 35, 15).localized_alternative
    assert not m.lookup("best_region", 5, 50).localized_alternative
    assert not m.lookup("consensus", 35, 15).localized_alternative  # the flag concerns the best-region choice only


def test_selection_margin_explains_the_best_region_choice(package, tmp_path):
    import shutil

    copy = tmp_path / package.name
    shutil.copytree(package, copy)
    g = RunModel(copy).geometry
    margin = np.full((g["height"], g["width"]), 0.2, np.float32)
    margin[0:10, 0:10] = np.nan  # a single eligible source there
    np.save(copy / "maps/selection_margin.npy", margin)
    m = RunModel(copy)
    x, y = 30, 20
    if m.lookup("best_region", x, y).valid:
        assert m.lookup("best_region", x, y).selection_margin == pytest.approx(0.2)
    assert m.lookup("best_region", 5, 5).selection_margin is None
    assert m.lookup("consensus", x, y).selection_margin is None


def test_local_support_is_reported_for_every_product(tmp_path_factory):
    """X9 (r3 §15.2): every product's inspector reports local support. Products without their own count map report the
    location's eligible and validated observations from the main consensus; group views report their group's count."""
    path, report = _build(tmp_path_factory.mktemp("support"), seed=12, groups={0: 0, 1: 0, 2: 0, 3: 1, 4: 1})
    assert report["passed"]
    m = RunModel(path)
    count = np.load(path / "maps/consensus_sample_count.npy")
    vcount = np.load(path / "maps/consensus_validated_count.npy")
    gcount = np.load(path / "maps/group_consensus_g0_sample_count.npy")
    rng = np.random.default_rng(4)
    for _ in range(80):
        x, y = int(rng.integers(3, m.geometry["width"])), int(rng.integers(0, m.geometry["height"]))
        for prod in ("reference", "consensus", "best_region"):
            lk = m.lookup(prod, x, y)
            if lk.valid:
                assert (lk.sample_count, lk.validated_count) == (int(count[y, x]), int(vcount[y, x])), (prod, x, y)
        lk = m.lookup("group_consensus_g0", x, y)
        if lk.valid:
            assert lk.sample_count == int(gcount[y, x]) and lk.validated_count is None


def test_inspector_shows_the_local_support_row_for_the_composite(package):
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from iris_gui.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    win = MainWindow()
    win._quiet = True
    try:
        win.load_package(str(package))
        g = win.model.geometry
        win._clicked("best_region", g["width"] // 2, g["height"] // 2)
        text = win.source_panel.info.toPlainText()
        assert "Local support" in text and "Validated contributors" in text
    finally:
        win.close()
        app.processEvents()
