"""IRIS-039 ([r3-D7]): the whitened cross-power and the peak analysis of every phase correlation (estimates E0, E1,
E2, scene matching, patches) run in the native kernel. Against the Python they replaced (tests/unit/python_oracle.py):
the same peaks, competitors, lattice counts and edge fractions, shifts and statistics equal up to rounding, and the
same estimator ensemble."""

import math

import iris_native
import numpy as np
import pytest

from iris_core import registration as R
from iris_testkit.synthetic import fourier_shift, quantize

from . import python_oracle as O


def _same(a: R.PCResult, b: R.PCResult, tol: float = 1e-4) -> None:
    assert math.isclose(a.shift[0], b.shift[0], abs_tol=tol) and math.isclose(a.shift[1], b.shift[1], abs_tol=tol)
    assert math.isclose(a.peak, b.peak, rel_tol=1e-4, abs_tol=1e-9)
    assert math.isclose(a.ambiguity_ratio, b.ambiguity_ratio, rel_tol=1e-3, abs_tol=1e-6)
    assert a.second_offset == b.second_offset and a.lattice_maxima == b.lattice_maxima
    assert (math.isinf(a.snr) and math.isinf(b.snr)) or math.isclose(a.snr, b.snr, rel_tol=1e-3)
    assert a.edge_fraction == b.edge_fraction


def _pair(h: int, w: int, tx: float, ty: float, seed: int):
    import cv2

    rng = np.random.default_rng(seed)
    base = cv2.GaussianBlur(rng.random((h, w)), (0, 0), 1.5)
    base = (base - base.min()) / (base.max() - base.min())
    a = quantize(base, 1.0, seed=seed + 1).astype(np.float32) / 255
    b = quantize(np.clip(fourier_shift(base, tx, ty), 0, 1), 1.0, seed=seed + 2).astype(np.float32) / 255
    return a, b


@pytest.mark.parametrize("h, w", [(256, 256), (255, 301), (512, 768)])
@pytest.mark.parametrize("band, full", [((0.0206, 0.25), True), ((0.0206, 0.25), False), (None, False)])
def test_correlation_matches_the_python_whitening_and_peak_analysis(h, w, band, full):
    a, b = _pair(h, w, 3.3, -5.6, seed=h + w)
    fa, fb = R._spectrum(a), R._spectrum(b)
    got = R._correlate_spectra(fa, fb, band, full)
    want = O._correlate_spectra(fa, fb, band, full)
    _same(got[0], want[0])
    assert (got[1] is None) == (want[1] is None)
    if want[1] is not None:
        _same(got[1], want[1])
    assert math.hypot(got[0].shift[0] - 3.3, got[0].shift[1] + 5.6) < 0.3


def _surface(h: int, w: int) -> np.ndarray:
    """A peak, a competitor 40 px away, a lattice ring at +-2 px, noise, and a local maximum on the border."""
    rng = np.random.default_rng(h * w)
    r = (rng.normal(0, 0.01, (h, w))).astype(np.float32)
    cy, cx = h // 2 + 3, w // 2 - 5
    r[cy, cx] = 1.0
    r[cy, cx + 1] = 0.5  # same lobe: not a competitor (below the lattice values, so they stay local maxima)
    for dy, dx in ((2, 0), (-2, 0), (0, 2), (0, -2), (2, 2), (-2, -2)):
        r[cy + dy, cx + dx] = 0.55  # lattice maxima (ratio >= 0.5)
    r[cy - 40, cx + 40] = 0.7  # the competitor
    r[0, w - 1] = 0.3  # a maximum on the border (neighbours outside the surface are ignored)
    return r


@pytest.mark.parametrize("h, w", [(256, 256), (97, 160), (600, 1001)])
def test_peak_analysis_matches_the_python_on_crafted_surfaces(h, w):
    r = _surface(h, w)
    got, want = R._peak_analysis(r), O._peak_analysis(r)
    _same(got, want, tol=1e-9)
    assert want.second_offset == (40, -40) and want.lattice_maxima == 6 and math.isclose(want.ambiguity_ratio, 0.7, rel_tol=1e-6)
    flat = np.zeros((64, 80), np.float32)  # no peak: no competitors, infinite SNR, as the Python
    _same(R._peak_analysis(flat), O._peak_analysis(flat), tol=1e-9)


def test_the_estimator_ensemble_matches_the_python(monkeypatch):
    a, b = _pair(700, 900, 6.4, -3.7, seed=7)
    a8, b8 = (np.round(x * 255).astype(np.uint8) for x in (a, b))
    got = R.estimate_translation(a8, b8)
    monkeypatch.setattr(R, "_correlate_spectra", O._correlate_spectra)
    monkeypatch.setattr(R, "_peak_analysis", O._peak_analysis)
    want = R.estimate_translation(a8, b8)
    for k in ("e0", "e1", "e2", "e3"):
        g, w_ = getattr(got, k), getattr(want, k)
        assert (g is None) == (w_ is None)
        if g is not None:
            assert max(abs(g[0] - w_[0]), abs(g[1] - w_[1])) < 1e-3, k
    assert got.applied == want.applied == (6, -4)
    assert got.lattice_e0 == want.lattice_e0 and got.lattice_e1 == want.lattice_e1
    assert math.isclose(got.snr_e1, want.snr_e1, rel_tol=1e-3) and math.isclose(got.ambiguity_e1, want.ambiguity_e1, abs_tol=1e-6)


def test_repeat_calls_are_bitwise_identical():
    a, b = _pair(256, 300, 1.2, 2.7, seed=3)
    fa, fb = R._spectrum(a), R._spectrum(b)
    one = R._correlate_spectra(fa, fb, (0.0206, 0.25), True)
    two = R._correlate_spectra(fa, fb, (0.0206, 0.25), True)
    assert one == two


def test_bad_inputs_are_refused():
    with pytest.raises(ValueError, match="h x w x 2"):
        iris_native.whiten(np.zeros((4, 4, 3), np.float32), None, False)
    with pytest.raises(ValueError, match="needs a mask"):
        iris_native.whiten(np.zeros((4, 4, 2), np.float32), None, True)
    with pytest.raises(ValueError, match="planes 1 or 2"):
        iris_native.peak_inverse(np.zeros((4, 4, 2), np.float32), 3)
