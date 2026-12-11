"""IRIS-094: preserve the previous NumPy per-cell percentile oracle exactly."""
import warnings

import numpy as np
import pytest

from iris_core.quality import NORM_CAP, _normalise


def oracle(stack, elig):
    x = np.where(elig, stack, np.nan)
    n_el = elig.sum(axis=0)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        lo = np.nanpercentile(x, 10, axis=0)
        hi = np.nanpercentile(x, 90, axis=0)
    glo, ghi = (float(np.nanpercentile(x, 10)), float(np.nanpercentile(x, 90))) if np.isfinite(x).any() else (0.0, 1.0)
    few = n_el < 3
    lo = np.where(few | ~np.isfinite(lo), glo, lo)
    hi = np.where(few | ~np.isfinite(hi), ghi, hi)
    span = hi - lo
    out = np.where(span[None] > 1e-9, (x - lo[None]) / np.where(span > 1e-9, span, 1.0)[None], 0.5)
    out = np.clip(np.nan_to_num(out, nan=0.5), 0.0, NORM_CAP)
    return np.where(elig, out, 0.0).astype(np.float32), [glo, ghi]


@pytest.mark.parametrize("sources", [1, 2, 3, 4, 9, 32])
@pytest.mark.parametrize("kind", ["random", "tied", "missing", "empty"])
def test_normalisation_matches_oracle(sources, kind):
    rng = np.random.default_rng(94)
    stack = rng.normal(size=(sources, 11, 17)).astype(np.float32)
    eligible = rng.random(stack.shape) > .25
    if kind == "tied":
        stack = np.round(stack)
        stack[:, :2] = 4
    elif kind == "missing":
        stack[rng.random(stack.shape) < .3] = np.nan
    elif kind == "empty":
        eligible[:] = False
    expected, endpoints = oracle(stack, eligible)
    actual, actual_endpoints = _normalise(stack, eligible)
    np.testing.assert_array_equal(actual, expected, strict=True)
    assert actual_endpoints == endpoints
