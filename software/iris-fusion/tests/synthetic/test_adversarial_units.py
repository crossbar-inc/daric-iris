"""Adversarial unit tests for validation, ROI, seams and composite assignment (r3 §8.2, §8.3, §12.3–§12.5;
T15, T16, T17, T18, T21, T23, T24)."""

import numpy as np
import pytest

from iris_core.composite import assign, expand_to_pixels, localized_alternatives
from iris_core.diagnostics import seam_records
from iris_core.frame_store import FrameStore
from iris_core.models import INVALID_SLOT, OutputGeometry
from iris_core.quality import CellGrid, frame_features, quality_scores
from iris_core.scene_roi import propose_roi
from iris_core.validation import DEFAULT_PARAMS, EdgeResult, PatchResult, score_edge, validate_edge
from iris_testkit.synthetic import fourier_shift, texture, to_uint8

# --- validation (T15, T16) ----------------------------------------------------------------------------------------


def _patch(x, y, quad, split, shift):
    return PatchResult(x, y, quad, split, True, shift, 0.1, "")


def test_t15_good_fit_but_failed_holdout_is_rejected():
    """Fitting anchors agree perfectly; held-out anchors are 2 px off. The edge must fail on held-out residuals."""
    patches = []
    for i, (x, y) in enumerate((x, y) for y in range(0, 1024, 256) for x in range(0, 1536, 256)):
        quad = (0 if x < 768 else 1) + (0 if y < 512 else 2)
        split = "fit" if i % 2 == 0 else "holdout"
        patches.append(_patch(x, y, quad, split, (0.0, 0.0) if split == "fit" else (2.0, 0.0)))
    e = EdgeResult(0, 1, (0.0, 0.0), patches)
    for p in e.patches:
        p.residual = 0.0 if p.split == "fit" else 2.0
    e = score_edge(e, (1024, 1536), DEFAULT_PARAMS)
    assert not e.passed
    assert "held-out residuals above limits" in e.reasons


def test_t16_only_a_small_textured_patch_cannot_validate_broadly():
    """Texture only in a small region: the spatial-support rule (>= 6 + 6 anchors in >= 3 quadrants) fails."""
    h, w = 1024, 1280
    scene = np.full((h, w), 0.4)
    scene[380:700, 500:820] = texture(320, 320, seed=4, features=40)
    a = to_uint8(scene, 1.0, 1)
    b = to_uint8(np.clip(fourier_shift(scene, 2.0, -1.0), 0, 1), 1.0, 2)
    e = validate_edge(a, b, 0, 1, (2.0, -1.0), None, None, DEFAULT_PARAMS)
    assert not e.passed
    assert any("anchors" in r for r in e.reasons), e.reasons


# --- ROI (T17, T18) ------------------------------------------------------------------------------------------------


def _chip_proxy(h, w, box, seed, lit_left=True, polarity=1.0):
    img = np.full((h, w), 0.08, np.float32)
    x0, y0, x1, y1 = box
    tex = texture(y1 - y0, x1 - x0, seed=seed, features=30).astype(np.float32)
    img[y0:y1, x0:x1] = 0.35 + 0.5 * tex if polarity > 0 else 0.02 + 0.05 * tex
    if not lit_left:  # the left 30 % of the chip is barely lit in this frame
        cut = x0 + int(0.3 * (x1 - x0))
        img[y0:y1, x0:cut] = 0.10 + 0.04 * tex[:, : cut - x0]
    return img


def test_t17_roi_keeps_a_perimeter_that_only_some_lights_reveal():
    h, w, box = 270, 480, (130, 20, 350, 250)
    frames = [_chip_proxy(h, w, box, seed=1, lit_left=i % 2 == 0) for i in range(8)]
    roi = propose_roi(frames, (8.0, 8.0), (h * 8, w * 8))
    x0, y0, x1, y1 = roi.rect
    assert x0 <= box[0] * 8 and x1 >= box[2] * 8, roi
    assert y0 <= box[1] * 8 and y1 >= box[3] * 8


def test_t18_two_comparable_chip_bodies_are_not_chosen_arbitrarily():
    h, w = 270, 480
    frames = []
    for i in range(6):
        img = np.full((h, w), 0.08, np.float32)
        for (x0, y0, x1, y1), seed in (((40, 60, 200, 220), 1), ((280, 60, 440, 220), 2)):
            img[y0:y1, x0:x1] = 0.35 + 0.5 * texture(y1 - y0, x1 - x0, seed=seed + i, features=30)
        frames.append(img)
    roi = propose_roi(frames, (8.0, 8.0), (h * 8, w * 8))
    assert roi.kind == "full_field" and roi.review_suggested
    boxes = [a for a in roi.alternatives if a["kind"] == "object_box"]
    assert len(boxes) >= 2  # both bodies are offered for review
    assert any("comparable objects" in r for r in roi.reasons)


def test_single_chip_with_background_strips_is_not_ambiguous():
    """Background beside a chip forms compact strips of the opposite polarity; they are not rival chip bodies."""
    h, w, box = 270, 480, (126, 0, 398, 270)  # the chip spans the full height, like the supplied recording
    frames = [_chip_proxy(h, w, box, seed=s) for s in range(6)]
    roi = propose_roi(frames, (8.0, 8.0), (h * 8, w * 8))
    assert not roi.review_suggested
    assert roi.kind == "object_box", roi.reasons


# --- seams (T21) ---------------------------------------------------------------------------------------------------


def test_t21_seam_relative_offsets_reproduce_known_values():
    sm = np.zeros((40, 60), np.uint16)
    sm[:, 30:] = 1
    sm[30:, :30] = 2
    sm[0, 0] = INVALID_SLOT
    fitted = {0: (0.3, -0.2), 1: (2.6, 0.1), 2: (-1.4, 0.4)}
    applied = {0: (0, 0), 1: (3, 0), 2: (-1, 0)}
    recs = seam_records(sm, fitted, applied, {0: 0.1, 1: 0.2, 2: 0.3}, {0: False, 1: True, 2: False}, {0: 5, 1: 9, 2: 12})
    by = {tuple(r["slots"]): r for r in recs}
    # residuals: s0 (0.3,-0.2), s1 (-0.4,0.1), s2 (-0.4,0.4)
    assert by[(0, 1)]["relative_offset_px"] == pytest.approx(np.hypot(0.7, -0.3), abs=1e-4)
    assert by[(0, 2)]["relative_offset_px"] == pytest.approx(np.hypot(0.7, -0.6), abs=1e-4)
    assert by[(1, 2)]["relative_offset_px"] == pytest.approx(np.hypot(0.0, -0.3), abs=1e-4)
    assert by[(0, 1)]["boundary_px"] == 30 and by[(0, 2)]["boundary_px"] == 30 and by[(1, 2)]["boundary_px"] == 10
    assert by[(0, 1)]["integer_ambiguous"] == [False, True]


# --- composite (T23, T24) ------------------------------------------------------------------------------------------


def test_t24_icm_energy_is_non_increasing_and_labels_repeatable():
    rng = np.random.default_rng(7)
    q = np.round(rng.uniform(0, 1, (5, 30, 40)), 1).astype(np.float32)  # rounded: many exact ties
    q[2, :5, :5] = -np.inf  # an ineligible block
    cell_mean = rng.uniform(0, 1, (5, 30, 40)).astype(np.float32)
    unc = np.zeros((30, 40), bool)
    l1, log1 = assign(q, [0, 1, 2, 3, 4], cell_mean, 0, unc, lam=0.25, min_region_cells=9)
    l2, log2 = assign(q.copy(), [0, 1, 2, 3, 4], cell_mean.copy(), 0, unc, lam=0.25, min_region_cells=9)
    assert np.array_equal(l1, l2) and log1 == log2
    assert log1["energy_after_icm"] <= log1["energy_before"] + 1e-9
    assert not np.any(l1[:5, :5] == 2)  # never assigns an ineligible source


def test_t23_small_feature_near_cell_corner_is_retained_or_flagged(tmp_path):
    """Source B is softer overall but alone shows a 12 x 12 px feature straddling a 32-px cell corner."""
    h, w = 384, 384
    base = texture(h, w, seed=21, features=60)
    a = to_uint8(base, 1.0, 1)
    b_img = to_uint8(np.clip(0.5 + 0.6 * (base - 0.5), 0, 1), 1.0, 2)
    fy, fx = 192 - 6, 192 - 6  # centred on the corner shared by four cells
    yy, xx = np.mgrid[0:12, 0:12]
    b_img[fy:fy + 12, fx:fx + 12] = np.where((yy // 3 + xx // 3) % 2 == 0, 250, 5).astype(np.uint8)
    a[fy:fy + 12, fx:fx + 12] = a[fy:fy + 12, fx:fx + 12].mean().astype(np.uint8)  # featureless in A
    store = FrameStore.build(tmp_path / "s", [(0, a, 0.0), (1, b_img, 1.0)])
    geom = OutputGeometry(0, 0, w, h)
    grid = CellGrid(geom, 32)
    feats = {s: frame_features(np.asarray(store.frame(s)), grid, 0, 0, None, 8, 247) for s in (0, 1)}
    elig = {s: np.ones(grid.shape, bool) for s in (0, 1)}
    res = quality_scores(feats, elig, {s: np.zeros(grid.shape, np.float32) for s in (0, 1)}, {0: 0.0, 1: 0.0})
    cell_mean = np.stack([feats[s].cell_mean for s in (0, 1)])
    labels, _ = assign(res.q, [0, 1], cell_mean, 0, res.noise_uncharacterized, lam=0.25, min_region_cells=9)
    asg = expand_to_pixels(labels, res.q, [0, 1], store, geom, {0: (0, 0), 1: (0, 0)}, {0: [], 1: []}, 32, 0)
    retained = float(np.mean(asg.slot_map[fy:fy + 12, fx:fx + 12] == 1))
    alt = localized_alternatives(labels, np.stack([feats[s].cell_fine for s in (0, 1)]), np.isfinite(res.q))
    flagged_cells = alt[5:7, 5:7]  # the four cells sharing the corner at (192, 192)
    # r3 §12.4: the 32-px grid ships without refinement if the feature is retained or flagged for comparison
    assert retained >= 0.5 or flagged_cells.any(), (retained, alt.sum())
    assert alt.sum() <= 4  # only the cells around the feature


def test_localized_alternative_flag_ignores_uniform_noise(tmp_path):
    h, w = 384, 384
    base = texture(h, w, seed=22, features=60)
    a = to_uint8(base, 1.0, 1)
    b = to_uint8(base, 6.0, 2)  # same content with strong uniform noise: no localized detail
    geom = OutputGeometry(0, 0, w, h)
    grid = CellGrid(geom, 32)
    feats = {0: frame_features(a, grid, 0, 0, None, 8, 247), 1: frame_features(b, grid, 0, 0, None, 8, 247)}
    labels = np.zeros(grid.shape, np.int32)  # a is chosen everywhere
    alt = localized_alternatives(labels, np.stack([feats[0].cell_fine, feats[1].cell_fine]), np.ones((2,) + grid.shape, bool))
    assert alt.mean() < 0.05, alt.mean()
