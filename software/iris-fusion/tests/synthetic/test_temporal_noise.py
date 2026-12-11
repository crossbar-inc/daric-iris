"""Temporal noise proxy (r3 §7.4; audit AUD-22): noise is measured against the other aligned observations."""

import numpy as np

from iris_core.models import OutputGeometry
from iris_core.quality import temporal_noise
from iris_testkit.synthetic import texture, to_uint8

H, W = 512, 640
GEOM = OutputGeometry(0, 0, W, H)


def _frames(noise_sigma=(1.0, 1.0, 1.0, 1.0, 1.0), gains=(1.0, 1.0, 1.0, 1.0, 1.0)):
    base = texture(H, W, seed=9, features=60)
    base[100:220, 150:400] = 0.5  # flat areas exist, as on real chips
    base[300:420, 300:600] = 0.3
    return {i: to_uint8(np.clip(base * g, 0, 1), s, 10 + i) for i, (s, g) in enumerate(zip(noise_sigma, gains, strict=True))}


def test_noisy_source_stands_out_and_clean_sources_agree():
    frames = _frames(noise_sigma=(1.0, 1.0, 9.0, 1.0, 1.0))
    est, info = temporal_noise(frames, {i: (0, 0) for i in frames}, GEOM)
    assert est[2] > 4 * max(est[i] for i in (0, 1, 3, 4)), est
    assert info["cells_used"] >= 8


def test_lighting_differences_are_not_noise():
    """A darkened or brightened clean observation (gain 0.3 / 1.6) is fitted by gain/offset, not counted as noise."""
    frames = _frames(gains=(1.0, 0.3, 1.0, 1.6, 1.0))
    est, _ = temporal_noise(frames, {i: (0, 0) for i in frames}, GEOM)
    assert max(est.values()) < 2.0, est  # all below the 2 DN floor: treated as equally clean


def test_needs_three_sources():
    frames = dict(list(_frames().items())[:2])
    est, info = temporal_noise(frames, {i: (0, 0) for i in frames}, GEOM)
    assert est == {} and "fewer than three" in info["unavailable"]


def test_spatial_proxy_is_unavailable_when_compression_flattened_the_flat_areas():
    """AUD-22: a frame whose flat areas carry no grain gives no credible spatial noise estimate (None, not 0)."""
    from iris_core.analysis import noise_proxy, to_float

    base = texture(H, W, seed=9, features=60)
    base[: H // 2, :] = 0.5  # flat areas cover the lowest-gradient quintile, as after compression on the real movie
    clean = to_uint8(base, 0.0, 1)
    assert noise_proxy(to_float(clean)) is None
    noisy = to_uint8(base, 3.0, 1)
    est = noise_proxy(to_float(noisy))
    assert est is not None and 1.5 / 255 < est < 6.0 / 255


def _reference_temporal_noise(frames, offsets, geometry, cell=32, flat_quantile=0.2, stride=2):
    """The original whole-stack formulation (one float32 array of every source's cells)."""
    import cv2

    from iris_core.render_source import source_window

    keys = sorted(frames)
    ny, nx = -(-geometry.height // cell), -(-geometry.width // cell)
    sel = [(cy, cx) for cy in range(0, ny, stride) for cx in range(0, nx, stride)
           if (cy + 1) * cell <= geometry.height and (cx + 1) * cell <= geometry.width]
    blocks = np.zeros((len(keys), len(sel), cell, cell), np.float32)
    ok = np.ones(len(sel), bool)
    for i, k in enumerate(keys):
        vals, valid = source_window(frames[k], geometry, *offsets[k])
        for j, (cy, cx) in enumerate(sel):
            ys, xs = slice(cy * cell, (cy + 1) * cell), slice(cx * cell, (cx + 1) * cell)
            blocks[i, j] = vals[ys, xs]
            ok[j] &= bool(valid[ys, xs].all())
    blocks = blocks[:, ok]
    med = np.median(blocks, axis=0)
    hp = np.abs(med - np.stack([cv2.GaussianBlur(b, (0, 0), 2.0) for b in med])).mean(axis=(1, 2))
    flat = np.argsort(hp, kind="stable")[: max(8, int(round(flat_quantile * len(hp))))]
    out = {}
    for i, k in enumerate(keys):
        res = []
        for j in flat:
            a, m = blocks[i, j].ravel(), med[j].ravel()
            mv = float(m.var())
            gain = float(np.mean((m - m.mean()) * (a - a.mean())) / mv) if mv > 0.25 else 1.0
            r = (a - (gain * (m - m.mean()) + a.mean())).reshape(cell, cell)
            res.append((r - cv2.GaussianBlur(r, (0, 0), 2.0)).ravel())
        r = np.concatenate(res)
        out[k] = round(float(np.median(np.abs(r - np.median(r))) * 1.4826), 4)
    return out


def test_chunked_computation_equals_the_whole_stack_formulation(monkeypatch):
    """VG-6 memory bound: the per-chunk median gives exactly the original result, with shifted sources whose
    rasters do not cover every cell and an even source count (the median then averages the middle pair)."""
    import iris_core.quality as q

    frames = _frames(noise_sigma=(1.0, 2.0, 6.0, 1.0, 1.5))
    frames[5] = frames[0].copy()
    offsets = {0: (0, 0), 1: (3, -2), 2: (-5, 7), 3: (40, 0), 4: (0, -33), 5: (1, 1)}
    geom = OutputGeometry(8, 4, W - 16, H - 8)
    expected = _reference_temporal_noise(frames, offsets, geom)
    for chunk_bytes in (q.TEMPORAL_NOISE_CHUNK_BYTES, 6 * 32 * 32 * 4 * 7, 1):
        monkeypatch.setattr(q, "TEMPORAL_NOISE_CHUNK_BYTES", chunk_bytes)
        est, _ = temporal_noise(frames, offsets, geom)
        assert est == expected, chunk_bytes
