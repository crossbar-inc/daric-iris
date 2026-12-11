"""Bitwise repeatability of the analysis numerics.

OpenCV 5.0's ``cv2.magnitude`` returns different low bits for the same values depending on the buffer's memory
alignment, which made phase-correlation sub-pixel results vary between calls (by ~1e-11 px). The engine computes
magnitudes with NumPy instead; these tests pin the property for the estimator, the noise proxy and the shared
reference-side cache used by reference trials.
"""

import ast
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from iris_core import runtime
from iris_core.analysis import noise_proxy
from iris_core.registration import ReferenceCache, estimate_translation, phase_correlate

SRC = Path(__file__).resolve().parents[2] / "src"


def _at_offset(x: np.ndarray, off: int) -> np.ndarray:
    """A copy of ``x`` whose data starts ``off`` bytes past a 64-byte boundary."""
    buf = np.empty(x.nbytes + 192, np.uint8)
    start = (-buf.ctypes.data) % 64 + off
    v = buf[start:start + x.nbytes].view(x.dtype).reshape(x.shape)
    v[...] = x
    return v


def test_phase_correlation_is_independent_of_buffer_alignment():
    rng = np.random.default_rng(3)
    for _ in range(12):
        h, w = int(rng.integers(40, 300)), int(rng.integers(40, 300)) | 1  # odd widths: SIMD tails differ per row
        a = rng.integers(0, 256, (h, w), dtype=np.uint8).astype(np.float32)
        b = np.roll(a, (int(rng.integers(-5, 6)), int(rng.integers(-5, 6))), axis=(0, 1))
        results = {repr(phase_correlate(_at_offset(a, o), _at_offset(b, o2), (0.01, 0.25), full_band=True))
                   for o, o2 in ((0, 0), (4, 8), (8, 4), (12, 20), (16, 32), (20, 28), (32, 48), (48, 12))}
        assert len(results) == 1, (h, w)


def test_noise_proxy_is_independent_of_buffer_alignment():
    rng = np.random.default_rng(4)
    img = np.clip(rng.normal(0.5, 0.02, (301, 413)), 0, 1).astype(np.float32)
    assert len({noise_proxy(_at_offset(img, o)) for o in (0, 4, 8, 12, 16, 24, 32, 48)}) == 1


def test_reference_cache_gives_identical_estimates_under_threads():
    rng = np.random.default_rng(5)
    base = rng.integers(0, 256, (300, 420), dtype=np.uint8)
    base = cv2.GaussianBlur(base, (0, 0), 1.2)
    ref = np.ascontiguousarray(base[20:260, 20:380])
    srcs = [np.ascontiguousarray(base[20 + dy:260 + dy, 20 + dx:380 + dx]) for dx, dy in ((1, 2), (-3, 4), (5, -6), (0, 0), (7, 1))]
    plain = [estimate_translation(ref, s) for s in srcs]
    cache = ReferenceCache(ref)
    with ThreadPoolExecutor(4) as ex:
        cached = list(ex.map(lambda s: estimate_translation(ref, s, ref_cache=cache), srcs))
    assert [repr(e) for e in cached] == [repr(e) for e in plain]
    assert [e.applied for e in plain] == [(-1, -2), (3, -4), (-5, 6), (0, 0), (-7, -1)]  # source(x + t) = reference(x)


def test_reference_cache_refuses_another_reference():
    a = np.zeros((64, 64), np.uint8)
    b = np.zeros((64, 64), np.uint8)
    try:
        estimate_translation(a, b, ref_cache=ReferenceCache(b))
    except ValueError:
        return
    raise AssertionError("a cache built for another raster must be refused")


def test_engine_does_not_call_cv2_magnitude():
    hits = []
    for p in (SRC / "iris_core").glob("*.py"):
        for node in ast.walk(ast.parse(p.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Attribute) and node.attr == "magnitude" and getattr(node.value, "id", "") == "cv2":
                hits.append(p.name)
    assert not hits, hits


def test_runtime_settings_are_applied_and_recorded():
    runtime.configure()
    assert not cv2.ocl.useOpenCL()
    assert 1 <= cv2.getNumThreads() <= runtime.OPENCV_THREADS_MAX
    d = runtime.describe()
    assert d["opencv_opencl_in_use"] is False
    assert d["opencv"] == cv2.__version__ and d["numpy"] == np.__version__ and d["opencv_threads"] == cv2.getNumThreads()



def test_shared_spectra_give_identical_estimates_in_any_order_and_budget():
    """IRIS-037 P1.1: every frame's spectra computed once and shared by all estimates, on either side, from parallel
    threads, mixing ensemble estimates with E1-only ones (served by a full set), and with a budget that keeps nothing."""
    from iris_core.registration import SpectraCache

    rng = np.random.default_rng(9)
    base = cv2.GaussianBlur(rng.integers(0, 256, (330, 450), dtype=np.uint8), (0, 0), 1.2)
    frames = {i: np.ascontiguousarray(base[20 + dy:280 + dy, 20 + dx:400 + dx])
              for i, (dx, dy) in enumerate(((0, 0), (1, 2), (-3, 4), (5, -6), (2, 1)))}
    jobs = [(a, b, ens) for a in frames for b in frames if a != b for ens in (True, False)]
    plain = [repr(estimate_translation(frames[a], frames[b], ensemble=e, run_ecc=e)) for a, b, e in jobs]
    for budget in (10**10, 1):
        cache = SpectraCache(budget)
        with ThreadPoolExecutor(4) as ex:
            got = list(ex.map(lambda j, c=cache: repr(estimate_translation(frames[j[0]], frames[j[1]], ensemble=j[2],
                                                                             run_ecc=j[2], spectra=c, ref_id=j[0],
                                                                             src_id=j[1])), jobs))
        assert got == plain, budget
        if budget > 1:  # a frame's set is computed once, or twice when an E1-only request came first and was upgraded
            assert len(frames) <= cache.computed <= 2 * len(frames) and cache.reused > 0
        else:
            assert cache.bytes == 0
