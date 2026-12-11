"""IRIS-039 P2.2 ([r3-D7]): the quality features read their context sums at the cell centres from integral images
instead of full-frame box filters. The previous full-frame formulation is kept here as the oracle: every feature
agrees with it up to floating-point rounding, also where a context window crosses the raster's edge."""

import cv2
import numpy as np
import pytest

from iris_core import quality as Q
from iris_core.analysis import dog
from iris_core.models import OutputGeometry
from iris_core.render_source import source_window


def _box(x, k):
    return cv2.boxFilter(x, cv2.CV_32F, (k, k), normalize=False, borderType=cv2.BORDER_CONSTANT)


def _oracle_contexts(frame, grid, dx, dy, noise, low, high, contexts):
    """The context features of quality.frame_features before IRIS-039 P2.2 (full-frame box filters, then sampled)."""
    vals, valid = source_window(frame, grid.geometry, dx, dy)
    m = valid.astype(np.float32)
    a = vals.astype(np.float32) * np.float32(1 / 255)
    b1, b2 = np.abs(dog(a, 1.0, 4.0)) * m, np.abs(dog(a, 2.0, 8.0)) * m
    g1 = cv2.GaussianBlur(a, (0, 0), 1.0)
    g2 = cv2.GaussianBlur(a, (0, 0), 2.0)
    g1x, g1y = cv2.Sobel(g1, cv2.CV_32F, 1, 0), cv2.Sobel(g1, cv2.CV_32F, 0, 1)
    g2x, g2y = cv2.Sobel(g2, cv2.CV_32F, 1, 0), cv2.Sobel(g2, cv2.CV_32F, 0, 1)
    wgt = np.sqrt(g1x * g1x + g1y * g1y) * np.sqrt(g2x * g2x + g2y * g2y) * m
    dot = np.maximum(0.0, g1x * g2x + g1y * g2y) * m
    ext = (((vals <= low) | (vals >= high)) & valid).astype(np.float32)
    a_m, a2_m = a * m, a * a * m
    geo = grid.geometry
    grid_e, grid_n, off_e, off_n = (np.zeros_like(a) for _ in range(4))
    mx = m[:, 1:] * m[:, :-1]
    ex = np.abs(a[:, 1:] - a[:, :-1]) * mx
    on = (((geo.origin_x + dx + np.arange(a.shape[1] - 1)) % Q.BLOCK_PERIOD) == Q.BLOCK_PERIOD - 1)[None, :]
    grid_e[:, :-1] += ex * on
    grid_n[:, :-1] += mx * on
    off_e[:, :-1] += ex * ~on
    off_n[:, :-1] += mx * ~on
    my = m[1:, :] * m[:-1, :]
    ey = np.abs(a[1:, :] - a[:-1, :]) * my
    on = (((geo.origin_y + dy + np.arange(a.shape[0] - 1)) % Q.BLOCK_PERIOD) == Q.BLOCK_PERIOD - 1)[:, None]
    grid_e[:-1, :] += ey * on
    grid_n[:-1, :] += my * on
    off_e[:-1, :] += ey * ~on
    off_n[:-1, :] += my * ~on
    cy, cx = grid.centers()
    scale = 1.0 / noise if noise else 255.0
    out = {}

    def at(v):
        return v[np.ix_(cy, cx)].astype(np.float32)

    for k in contexts:
        e_grid = _box(grid_e, k) / np.maximum(_box(grid_n, k), 1.0)
        e_off = _box(off_e, k) / np.maximum(_box(off_n, k), 1.0)
        block = np.clip((e_grid - e_off) / (e_grid + e_off + Q.BLOCK_EPS), 0.0, 1.0)
        n = np.maximum(_box(m, k), 1.0)
        s1, s2 = _box(b1, k) / n, _box(b2, k) / n
        mean = _box(a_m, k) / n
        var = np.maximum(_box(a2_m, k) / n - mean * mean, 0.0)
        ec_den = _box(wgt, k)
        with np.errstate(invalid="ignore", divide="ignore"):
            ec = np.where(ec_den > 1e-9, _box(dot, k) / np.maximum(ec_den, 1e-12), np.nan) * (1.0 - block)
        out[k] = {"structure": at(np.sqrt(s1 * s2) * np.float32(scale) * (1.0 - block)), "edge_cons": at(ec.astype(np.float32)),
                  "tonal": at(2.56 * np.sqrt(var)), "extreme": at(_box(ext, k) / n), "block": at(block)}
    return out


def _frame(h, w, seed):
    rng = np.random.default_rng(seed)
    f = cv2.GaussianBlur(rng.integers(0, 256, (h, w)).astype(np.float32), (0, 0), 1.5)
    f[h // 3: h // 2, w // 4: w // 2] = 250  # a saturated block (extreme) and flat areas
    f[: h // 6, :] = 3
    f[:, -(w // 7):] += rng.normal(0, 12, (h, w // 7))  # a noisy strip
    return np.clip(f, 0, 255).astype(np.uint8)


@pytest.mark.parametrize("k", [7, 8, 64, 129, 384])
def test_centre_sums_equal_the_box_filter_at_the_centres(k):
    rng = np.random.default_rng(k)
    x = rng.random((301, 457)).astype(np.float32)
    cy = np.array([0, 5, 150, 299, 300])
    cx = np.array([0, 17, 228, 456])
    got = Q._centre_sums(x, cy, cx, (k,))[k]
    want = cv2.boxFilter(x.astype(np.float64), cv2.CV_64F, (k, k), normalize=False, borderType=cv2.BORDER_CONSTANT)
    np.testing.assert_allclose(got, want[np.ix_(cy, cx)], rtol=1e-12, atol=1e-9)


@pytest.mark.parametrize("seed, shape, origin, offset, noise, contexts", [
    (1, (301, 457), (0, 0), (0, 0), None, (128, 384)),
    (2, (300, 412), (13, 7), (3, -2), 2.0 / 255, (128, 384)),
    (3, (97, 161), (40, 9), (-5, 4), 1.5 / 255, (32, 96)),
])
def test_features_at_cell_centres_match_the_full_frame_formulation(seed, shape, origin, offset, noise, contexts):
    h, w = shape
    frame = _frame(h + 60, w + 80, seed)
    geom = OutputGeometry(origin[0] + 20, origin[1] + 20, w, h)
    grid = Q.CellGrid(geom, 32)
    got = Q.frame_features(frame, grid, offset[0], offset[1], noise, 16, 235, contexts)
    want = _oracle_contexts(frame, grid, offset[0], offset[1], noise, 16, 235, contexts)
    for k in contexts:
        for f, v in want[k].items():
            g = got.contexts[k][f]
            assert g.dtype == np.float32 and g.shape == v.shape
            np.testing.assert_array_equal(np.isnan(g), np.isnan(v), err_msg=f"{k}/{f}")
            # measured on these frames: at most 1.2e-6 absolute and 2.7e-5 relative (float64 sums against float32
            # box filters); extreme is exact
            np.testing.assert_allclose(g, v, rtol=1e-4, atol=1e-5, equal_nan=True, err_msg=f"{k}/{f}")



def test_one_call_stays_within_the_memory_plan():
    """The memory plan counts QUALITY_BYTES_PER_PIXEL for one running call (NumPy's peak was 82 before P2.2, 54 after,
    measured on the supplied recording's 4K frames)."""
    import tracemalloc

    from iris_core.orchestrator import QUALITY_BYTES_PER_PIXEL

    h, w = 900, 1400
    frame = _frame(h + 40, w + 40, 9)
    grid = Q.CellGrid(OutputGeometry(20, 20, w, h), 32)
    Q.frame_features(frame, grid, 0, 0, 2.0 / 255, 16, 235, (128, 384))  # warm caches
    tracemalloc.start()
    try:
        Q.frame_features(frame, grid, 0, 0, 2.0 / 255, 16, 235, (128, 384))
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak / (h * w) <= QUALITY_BYTES_PER_PIXEL, peak / (h * w)
