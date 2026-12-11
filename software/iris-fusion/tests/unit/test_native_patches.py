"""IRIS-039 ([r3-D7]): the native patch scan (``iris_native.scan_patches``) against the Python patch protocol of
r3 §8.3 it replaced, kept here as the oracle. Each patch gets the same outcome, the shifts and peak statistics agree
up to floating-point rounding, and the edge's result is the same; repeat calls are bitwise identical."""

import math

import iris_native
import numpy as np
import pytest

from iris_core import validation as V
from iris_core.registration import _band_mask, _hann, matched_band
from iris_testkit.synthetic import fourier_shift, quantize

from .python_oracle import phase_correlate  # the Python the kernel replaced


def _oracle_patches(img_a, img_b, t_ab, params, band_a, band_b, noise=None):
    """The per-patch loop of validation.validate_edge before IRIS-039: (outcome, shift, ratio, snr, edge) per patch."""
    h, w = img_a.shape
    p = params.patch
    ix0, iy0 = int(round(t_ab[0])), int(round(t_ab[1]))
    band = matched_band(params.band, 1.0, 4.0)
    floor = params.min_structure_over_noise * (noise if noise else 1.0 / 255.0)

    def spread(v):
        return float(np.mean(np.abs(v - v.mean())) * 1.2533)

    out = []
    for x, y, _gx, _gy in V.patch_grid(h, w, p):
        bx, by = x + ix0, y + iy0
        if bx < 0 or by < 0 or bx + p > img_b.shape[1] or by + p > img_b.shape[0]:
            out.append(("outside overlap", None, None, None, None))
            continue
        a1 = band_a[y:y + p, x:x + p].astype(np.float32)
        b1 = band_b[by:by + p, bx:bx + p].astype(np.float32)
        if spread(a1) < floor or spread(b1) < floor:
            out.append(("insufficient structure", None, None, None, None))
            continue
        r1, _ = phase_correlate(a1, b1, band)
        reason = ("ambiguous peak" if r1.ambiguity_ratio >= params.patch_ambiguity_ratio else
                  "weak peak" if r1.snr < params.min_peak_snr else
                  "peak at window edge" if r1.edge_fraction > params.max_edge_fraction else "candidate")
        out.append((reason, (ix0 + r1.shift[0], iy0 + r1.shift[1]), r1.ambiguity_ratio, r1.snr, r1.edge_fraction))
    return out


@pytest.fixture(scope="module")
def frames():
    """A textured scene, a copy shifted by (6.4, -3.7) px with its own noise, and flat areas (no structure)."""
    rng = np.random.default_rng(39)
    import cv2

    base = cv2.GaussianBlur(rng.random((700, 1100)), (0, 0), 2.0)
    base = (base - base.min()) / (base.max() - base.min())
    base[:, 600:] = 0.5  # flat: the last two patch columns have insufficient structure
    a = quantize(base, 1.0, seed=1)
    b = quantize(np.clip(fourier_shift(base, 6.4, -3.7), 0, 1), 1.0, seed=2)
    return a, b


def _scan(a, b, t_ab, params=V.DEFAULT_PARAMS):
    ba, bb = V.fine_band(a), V.fine_band(b)
    return ba, bb, V.validate_edge(a, b, 0, 1, t_ab, None, None, params, band_a=ba, band_b=bb)


@pytest.mark.parametrize("t_ab", [(6.4, -3.7), (6.0, -4.0), (300.0, 40.0)])
def test_every_patch_gets_the_python_protocol_outcome(frames, t_ab):
    a, b = frames
    ba, bb, edge = _scan(a, b, t_ab)
    ref = _oracle_patches(a, b, t_ab, V.DEFAULT_PARAMS, ba, bb)
    assert len(ref) == len(edge.patches)
    kinds = {r[0] for r in ref}
    if t_ab[0] < 100:
        assert {"insufficient structure", "candidate"} <= kinds  # both outcomes are exercised
    else:
        assert "outside overlap" in kinds
    for r, pr in zip(ref, edge.patches, strict=True):
        got = pr.reason if pr.reason in ("outside overlap", "insufficient structure", "ambiguous peak", "weak peak",
                                         "peak at window edge") else "candidate"
        assert got == r[0], (pr.x, pr.y, got, r)
        if r[1] is not None:
            assert max(abs(r[1][0] - pr.shift[0]), abs(r[1][1] - pr.shift[1])) <= 1e-4


def test_peak_statistics_agree_with_the_python_peak_analysis(frames):
    a, b = frames
    p = V.DEFAULT_PARAMS.patch
    ba, bb = V.fine_band(a), V.fine_band(b)
    grid = V.patch_grid(*a.shape, p)
    band = matched_band(V.DEFAULT_PARAMS.band, 1.0, 4.0)
    codes, tx, ty, peak, ratio, lattice, snr, edge = iris_native.scan_patches(
        ba, bb, np.array([g[0] for g in grid], np.int64), np.array([g[1] for g in grid], np.int64), 6, -4,
        _hann(p, p), _band_mask(p, p, *band), 0.0, 0.0)
    assert set(codes.tolist()) == {iris_native.CORRELATED, iris_native.OUTSIDE}
    for i, (x, y, _gx, _gy) in enumerate(grid):
        if codes[i] != iris_native.CORRELATED:
            continue
        r1, _ = phase_correlate(ba[y:y + p, x:x + p].astype(np.float32),
                                bb[y - 4:y - 4 + p, x + 6:x + 6 + p].astype(np.float32), band)
        assert math.isclose(tx[i], r1.shift[0], abs_tol=1e-4) and math.isclose(ty[i], r1.shift[1], abs_tol=1e-4)
        assert math.isclose(peak[i], r1.peak, rel_tol=1e-4)
        assert math.isclose(ratio[i], r1.ambiguity_ratio, rel_tol=1e-3, abs_tol=1e-6)
        assert lattice[i] == r1.lattice_maxima
        assert math.isclose(snr[i], r1.snr, rel_tol=1e-3)
        assert edge[i] == r1.edge_fraction


def test_the_edge_result_is_that_of_the_python_protocol(frames):
    a, b = frames
    _, _, edge = _scan(a, b, (6.4, -3.7))
    assert edge.passed and edge.weight >= V.DEFAULT_PARAMS.min_anchors
    assert math.hypot(edge.fit_median[0] - 6.4, edge.fit_median[1] + 3.7) < 0.2


def test_repeat_calls_are_bitwise_identical_and_memory_mapped_maps_work(frames, tmp_path):
    a, b = frames
    ba, bb = V.fine_band(a), V.fine_band(b)
    np.save(tmp_path / "a.npy", ba)
    np.save(tmp_path / "b.npy", bb)
    ma, mb = np.load(tmp_path / "a.npy", mmap_mode="r"), np.load(tmp_path / "b.npy", mmap_mode="r")  # as in the workers
    one = V.validate_edge(a, b, 0, 1, (6.4, -3.7), None, None, band_a=ba, band_b=bb)
    two = V.validate_edge(a, b, 0, 1, (6.4, -3.7), None, None, band_a=ma, band_b=mb)
    assert one.summary() == two.summary()
    assert [(p.reason, p.shift) for p in one.patches] == [(p.reason, p.shift) for p in two.patches]
    del ma, mb


def test_bad_inputs_are_refused():
    m = np.zeros((300, 300), np.float16)
    win, mask = _hann(256, 256), _band_mask(256, 256, 0.05, 0.25)
    xs = np.array([0], np.int64)
    with pytest.raises(ValueError, match="square"):
        iris_native.scan_patches(m, m, xs, xs, 0, 0, win[:, :200].copy(), mask, 0.0, 0.0)
    with pytest.raises(ValueError, match="outside the first frame"):
        iris_native.scan_patches(m, m, np.array([100], np.int64), xs, 0, 0, win, mask, 0.0, 0.0)
