"""Analysis branch helpers (r3 §4.2, §7.3–§7.4). Float copies for estimation and scoring ONLY.

Nothing in this module may feed primary samples: outputs are float32 analysis images or statistics, never uint8
canonical rasters. Filtering, normalisation and resampling are allowed here and nowhere in the sample branch.
"""

from __future__ import annotations

import dataclasses
import math

import cv2
import numpy as np

MAD_TO_SIGMA = 1.0 / 0.67448975  # robust scale convention (r3 §12.2); not a claim of Gaussian sensor noise


def to_float(gray: np.ndarray) -> np.ndarray:
    """uint8 canonical raster -> float32 analysis copy in [0, 1] (a new array; the source stays untouched)."""
    if gray.dtype != np.uint8:
        raise TypeError("analysis copies are made from uint8 canonical rasters")
    return gray.astype(np.float32) * np.float32(1.0 / 255.0)


@dataclasses.dataclass(frozen=True)
class Proxy:
    image: np.ndarray   # float32 analysis image
    scale_x: float      # native px per proxy px (actual, from rounded sizes)
    scale_y: float


def make_proxy(gray: np.ndarray, long_edge: int) -> Proxy:
    """INTER_AREA reduction; carries the ACTUAL width/height scale factors (r3 §9.3: never assume exactly 2 or 4)."""
    h, w = gray.shape
    s = min(1.0, long_edge / max(h, w))
    pw, ph = max(1, int(round(w * s))), max(1, int(round(h * s)))
    img = to_float(gray) if (pw, ph) == (w, h) else cv2.resize(to_float(gray), (pw, ph), interpolation=cv2.INTER_AREA)
    return Proxy(img, w / pw, h / ph)


def half_area(img: np.ndarray) -> np.ndarray:
    """2x2 area average (removes fixed 2-px patterns aligned to the sensor grid; audit AUD-02)."""
    h, w = img.shape
    h2, w2 = h // 2, w // 2
    return img[: 2 * h2, : 2 * w2].reshape(h2, 2, w2, 2).mean(axis=(1, 3), dtype=np.float32)


def dog(img: np.ndarray, s1: float, s2: float) -> np.ndarray:
    f = img.astype(np.float32, copy=False)
    return cv2.GaussianBlur(f, (0, 0), s1) - cv2.GaussianBlur(f, (0, 0), s2)


ACQ_TILES, ACQ_TILE_PX = 2, 512  # acquisition checks: a 2x2 grid of native tiles


def acquisition_measures(gray: np.ndarray) -> dict:
    """Report-only acquisition measurements at native resolution on a 2x2 grid of 512-px tiles (r3 §2.1).

    focus = |DoG(1, 2)| / |DoG(2, 8)|: both bands lie below the Nyquist band, so the sensor-fixed 2-px pattern does not
    count; a defocused frame loses the finer band first. comb = row-alternation / column-alternation energy (second
    differences): interlaced fields captured at different moments alternate along rows. Neither changes any decision."""
    h, w = gray.shape
    fine = coarse = v = hz = 0.0
    n = 0
    for i in range(ACQ_TILES):
        for j in range(ACQ_TILES):
            cy, cx = (2 * i + 1) * h // (2 * ACQ_TILES), (2 * j + 1) * w // (2 * ACQ_TILES)
            y0, x0 = max(0, cy - ACQ_TILE_PX // 2), max(0, cx - ACQ_TILE_PX // 2)
            t = gray[y0:y0 + ACQ_TILE_PX, x0:x0 + ACQ_TILE_PX].astype(np.float32)
            if t.shape[0] < 3 or t.shape[1] < 3:
                continue
            g1, g2, g8 = (cv2.GaussianBlur(t, (0, 0), s) for s in (1.0, 2.0, 8.0))
            fine += float(np.mean(np.abs(g1 - g2)))
            coarse += float(np.mean(np.abs(g2 - g8)))
            v += float(np.mean(np.abs(2 * t[1:-1] - t[:-2] - t[2:])))
            hz += float(np.mean(np.abs(2 * t[:, 1:-1] - t[:, :-2] - t[:, 2:])))
            n += 1
    n = max(n, 1)
    return {"focus": fine / coarse if coarse > 1e-6 else None, "coarse_dn": coarse / n,
            "comb": v / hz if hz > 1e-6 else None, "comb_level_dn": v / n}


def robust_spread(values: np.ndarray) -> float:
    v = np.asarray(values, dtype=np.float64).ravel()
    if v.size == 0:
        return math.nan
    return float(np.median(np.abs(v - np.median(v))) * MAD_TO_SIGMA)


def noise_proxy(img: np.ndarray, patch: int = 16, quantile: float = 0.2, min_samples: int = 2000) -> float | None:
    """Robust high-pass residual spread in the lowest-gradient patch quintile (r3 §7.4, §12.2).

    Returns None when credible low-texture patches are insufficient. This is a noise *proxy*, never a calibrated
    sensor sigma; dense circuit texture is not treated as noise because only the lowest-gradient patches are used.
    """
    f = img.astype(np.float32, copy=False)
    resid = f - cv2.GaussianBlur(f, (0, 0), 1.0)
    sm = cv2.GaussianBlur(f, (0, 0), 1.5)
    gx, gy = cv2.Sobel(sm, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(sm, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.sqrt(gx * gx + gy * gy)  # not cv2.magnitude, whose result depends on buffer alignment (see runtime.py)
    h, w = f.shape
    ny, nx = h // patch, w // patch
    if ny == 0 or nx == 0:
        return None
    g = gmag[: ny * patch, : nx * patch].reshape(ny, patch, nx, patch).mean(axis=(1, 3))
    # exclude clipped/flat-by-saturation patches: they have no measurable noise
    lvl = f[: ny * patch, : nx * patch].reshape(ny, patch, nx, patch)
    sat = ((lvl <= 2 / 255) | (lvl >= 253 / 255)).mean(axis=(1, 3)) > 0.5
    order = np.argsort(np.where(sat, np.inf, g), axis=None)
    k = max(1, int(round(quantile * nx * ny)))
    chosen = [i for i in order[:k] if not sat.flat[i]]
    if len(chosen) * patch * patch < min_samples:
        return None
    r = resid[: ny * patch, : nx * patch].reshape(ny, patch, nx, patch)
    samples = np.concatenate([r[i // nx, :, i % nx, :].ravel() for i in chosen])
    est = robust_spread(samples)
    # Compressed video flattens low-gradient regions (H.264 removes their noise). An estimate below 0.25 DN there is
    # a compression artifact, not a noise level, and must not become a tiny denominator (audit AUD-22).
    if not math.isfinite(est) or est < MIN_CREDIBLE_NOISE:
        return None
    return est


MIN_CREDIBLE_NOISE = 0.25 / 255.0


def cell_reduce(arr: np.ndarray, cell: int, op: str = "mean") -> np.ndarray:
    """Reduce an (H, W) array to (ceil(H/cell), ceil(W/cell)) cells, padding edges by reflection-free NaN handling."""
    h, w = arr.shape
    ny, nx = -(-h // cell), -(-w // cell)
    pad = np.full((ny * cell, nx * cell), np.nan, dtype=np.float32)
    pad[:h, :w] = arr
    blocks = pad.reshape(ny, cell, nx, cell)
    with np.errstate(all="ignore"):
        if op == "mean":
            return np.nanmean(blocks, axis=(1, 3)).astype(np.float32)
        if op == "max":
            return np.nanmax(blocks, axis=(1, 3)).astype(np.float32)
    raise ValueError(op)
