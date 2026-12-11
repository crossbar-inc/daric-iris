"""Appearance-group consensus views (r3 §2.4, §10.3, §15.2; X3).

One supplementary consensus per appearance group with at least three eligible non-identical observations: the same
observed-order-statistic rule over that group's sources only. Provenance-exact, registered, independently verified,
labelled, and never a replacement for the main consensus.
"""

import json
import os

import numpy as np
import pytest

from iris_core.consensus import ConsensusEligibility, group_view_plan
from iris_core.imageio import read_png
from iris_core.verify import verify_run

from .test_package_verify import _build, _copy, _rehash

GROUPS = {0: 0, 1: 0, 2: 0, 3: 1, 4: 1}  # group 0: slots 0-2 -> one view; group 1: two slots -> skipped


@pytest.fixture(scope="module")
def gpkg(tmp_path_factory):
    path, report = _build(tmp_path_factory.mktemp("groups"), seed=21, groups=GROUPS)
    assert report["passed"], [c for c in report["checks"] if not c["passed"]]
    return path


def test_plan_rules():
    elig = ConsensusEligibility((0, 1, 2, 3, 4), {s: (0, 0) for s in range(5)}, appearance_groups=GROUPS)
    plan, skipped = group_view_plan(elig)
    assert plan == [(0, (0, 1, 2))]
    assert skipped == [{"group": 1, "observations": 2, "reason": "fewer than 3 eligible observations"}]
    one = ConsensusEligibility((0, 1, 2), {s: (0, 0) for s in range(3)}, appearance_groups={0: 5, 1: 5, 2: 5})
    plan, skipped = group_view_plan(one)
    assert plan == [] and "holds every eligible source" in skipped[0]["reason"]
    assert group_view_plan(ConsensusEligibility((0, 1, 2), {s: (0, 0) for s in range(3)})) == ([], [])


def test_group_view_is_published_labelled_recorded_and_verified(gpkg, tmp_path):
    manifest = json.loads((gpkg / "manifest.json").read_text(encoding="utf-8"))
    prods = {p["name"]: p for p in manifest["products"]}
    gv = prods["group_consensus_g0"]
    assert gv["output_class"] == "SOURCE_COMPOSITE" and gv["appearance_group"] == 0 and gv["group_slots"] == [0, 1, 2]
    assert "supplementary, not the main consensus" in gv["label"]
    reg = json.loads((gpkg / "provenance/registration.json").read_text(encoding="utf-8"))["consensus"]
    assert reg["group_views"] == {"0": {"eligible_slots": [0, 1, 2]}} and reg["group_views_skipped"][0]["group"] == 1
    rep = verify_run(gpkg, "canonical")
    names = {c["check"] for c in rep["checks"]}
    assert rep["passed"] and "group_consensus_g0: values equal an independently recomputed lower observed median" in names
    # the main consensus is unchanged by adding group views
    plain, _ = _build(tmp_path, seed=21)
    assert np.array_equal(read_png(plain / "images/consensus_source.png"), read_png(gpkg / "images/consensus_source.png"))


def test_group_view_values_are_the_group_order_statistic(gpkg):
    """A naive per-pixel recomputation (different code from the engine and the verifier)."""
    reg = json.loads((gpkg / "provenance/registration.json").read_text(encoding="utf-8"))
    frames = {f["source_slot"]: read_png(gpkg / f["png"]) for f in
              json.loads((gpkg / "provenance/frames.json").read_text(encoding="utf-8"))["frames"]}
    g = reg["output_geometry"]
    off = {t["source_slot"]: (t["applied_dx"], t["applied_dy"]) for t in reg["translations"]}
    excl = {int(k): v for k, v in reg["consensus"]["excluded_rects"].items()}
    img = read_png(gpkg / "images/group_consensus_g0.png")
    slots = np.load(gpkg / "maps/group_consensus_g0_slot.npy")
    for y in range(g["height"]):
        for x in range(g["width"]):
            obs = []
            for s in (0, 1, 2):
                sx, sy = g["origin_x"] + x + off[s][0], g["origin_y"] + y + off[s][1]
                inside = 0 <= sy < frames[s].shape[0] and 0 <= sx < frames[s].shape[1]
                cut = any(x0 <= x < x1 and y0 <= y < y1 for x0, y0, x1, y1 in excl.get(s, []))
                if inside and not cut:
                    obs.append((int(frames[s][sy, sx]), s))
            if len(obs) < 3:
                assert slots[y, x] == 65535 and img[y, x] == 0
                continue
            v = sorted(o[0] for o in obs)[(len(obs) - 1) // 2]
            assert img[y, x] == v and slots[y, x] == min(s for val, s in obs if val == v), (x, y)


def test_tampered_group_view_fails_verification(gpkg, tmp_path):
    bad = _copy(gpkg, tmp_path / "a")
    img = read_png(bad / "images/group_consensus_g0.png")
    ys, xs = np.nonzero(np.load(bad / "maps/group_consensus_g0_slot.npy") != 65535)
    img[ys[0], xs[0]] ^= 1
    from iris_core.imageio import write_png

    write_png(bad / "images/group_consensus_g0.png", img)
    _rehash(bad)  # a buggy writer that rehashes after corrupting content
    rep = verify_run(bad, "canonical")
    failed = {c["check"] for c in rep["checks"] if not c["passed"]}
    assert not rep["passed"] and any(c.startswith("group_consensus_g0:") for c in failed), failed
    bad2 = _copy(gpkg, tmp_path / "b")
    m = json.loads((bad2 / "manifest.json").read_text(encoding="utf-8"))
    for p in m["products"]:
        if p["name"] == "group_consensus_g0":
            p["group_slots"] = [0, 1, 2, 3]
    (bad2 / "manifest.json").write_text(json.dumps(m), encoding="utf-8")
    rep2 = verify_run(bad2, "canonical")
    assert not rep2["passed"] and any("recorded group slots" in c["check"] and not c["passed"] for c in rep2["checks"])


def test_registry_rules_cover_group_maps(gpkg, tmp_path):
    bad = _copy(gpkg, tmp_path / "a")
    np.save(bad / "maps/group_consensus_g0_extra.npy", np.zeros((2, 2), np.uint16))
    _rehash(bad)
    rep = verify_run(bad, "canonical")
    assert any("group_consensus_g0_extra.npy is registered" in c["check"] and not c["passed"] for c in rep["checks"])
    bad2 = _copy(gpkg, tmp_path / "b")
    cnt = np.load(bad2 / "maps/group_consensus_g0_sample_count.npy")
    cnt[0, 0] = 9  # more than the main consensus count at that location
    np.save(bad2 / "maps/group_consensus_g0_sample_count.npy", cnt)
    _rehash(bad2)
    rep2 = verify_run(bad2, "canonical")
    assert any("group_consensus_g0_sample_count.npy <= maps/consensus_sample_count.npy" in c["check"] and not c["passed"]
               for c in rep2["checks"])


def test_viewing_aid_on_a_group_view(gpkg, tmp_path):
    from iris_core.enhance import ViewParams, create_view

    pkg = _copy(gpkg, tmp_path)
    rec = create_view(pkg, "group_consensus_g0", ViewParams(gamma=1.4))
    assert rec["class"] == "NUMERICAL_VIEW" and rec["parent"]["path"] == "images/group_consensus_g0.png"
    assert verify_run(pkg, "canonical")["passed"]


@pytest.mark.parametrize("budget", ["standard", "deep"])
def test_gui_shows_alternatives_inside_consensus_in_both_run_modes(gpkg, tmp_path, budget):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from iris_gui.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    win = MainWindow()
    win._quiet = True
    try:
        (win.deep if budget == "deep" else win.std).setChecked(True)
        win.load_package(str(gpkg))
        titles = [win.tabs.tabText(i) for i in range(win.tabs.count()) if win.tabs.isTabVisible(i)]
        assert titles == ["Source preview", "Consensus", "Best-region composite", "Processed fusion",
                          "GDS overlay", "Source map", "Diagnostics"]
        assert not any("Group" in title for title in titles)
        box = win.consensus_panel.mode_box
        assert box.currentData() == "consensus" and box.count() == 2
        assert box.itemText(1) == "Alternative 1: 3 similar-looking frames"
        win.select_product("group_consensus_g0")
        tab = win.product_tabs["group_consensus_g0"]
        assert win.tabs.currentWidget() is win.consensus_panel and win.consensus_panel.current_panel is tab
        assert not tab.badge.isVisibleTo(tab)
        ys, xs = np.nonzero(np.load(gpkg / "maps/group_consensus_g0_slot.npy") != 65535)
        lk = win.model.lookup("group_consensus_g0", int(xs[0]), int(ys[0]))
        assert lk.valid and lk.value == lk.source_value
        plain, _ = _build(tmp_path, seed=3)
        win.load_package(str(plain))  # no alternatives: Default only, with no stale product panel
        assert "group_consensus_g0" not in win.product_tabs
        assert [win.tabs.tabText(i) for i in range(win.tabs.count()) if win.tabs.isTabVisible(i)] == titles
        assert "Lightweight review" not in [win.tabs.tabText(i) for i in range(win.tabs.count())]
        assert box.count() == 1 and box.currentData() == "consensus"
        assert not hasattr(win.consensus_panel, "description")
        assert win.consensus_panel.mode_box.count() == 1
    finally:
        win.close()
        app.processEvents()
