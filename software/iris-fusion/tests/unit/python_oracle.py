"""Python reference implementation for checking native phase correlation.

The reference functions come from upstream src/iris_core/registration.py at commit 3d3b81c.
"""

import math

import cv2
import numpy as np

from iris_core.registration import LATTICE_OFFSETS, PCResult, _band_mask, _hann


def _peak_analysis(r: np.ndarray) -> PCResult:
    h, w = r.shape
    iy, ix = np.unravel_index(int(np.argmax(r)), r.shape)
    peak = float(r[iy, ix])

    def para(m1: float, m0: float, p1: float) -> float:
        d = m1 - 2.0 * m0 + p1
        return 0.0 if d == 0 else float(np.clip(0.5 * (m1 - p1) / d, -0.5, 0.5))

    sx = para(float(r[iy, (ix - 1) % w]), peak, float(r[iy, (ix + 1) % w]))
    sy = para(float(r[(iy - 1) % h, ix]), peak, float(r[(iy + 1) % h, ix]))
    tx, ty = ix - w // 2 + sx, iy - h // 2 + sy
    # Distinct local maxima; only those above 20% of the peak can matter for the 0.5-0.8 decision thresholds,
    # so smaller ones are not enumerated (a 4K surface otherwise has millions of noise maxima).
    dil = cv2.dilate(r, np.ones((3, 3), np.uint8))
    ys, xs = np.nonzero((r >= dil) & (r > 0.2 * peak)) if peak > 0 else (np.array([], int), np.array([], int))
    del dil
    dxs, dys = xs - ix, ys - iy
    vals = r[ys, xs]
    comp = np.maximum(np.abs(dxs), np.abs(dys)) >= 2  # same-lobe maxima (within 1 px) are not competitors
    ratio, second = 0.0, None
    if peak > 0 and comp.any():
        j = int(np.argmax(np.where(comp, vals, -np.inf)))
        ratio = float(vals[j] / peak)
        second = (int(dxs[j]), int(dys[j]))
    lattice = 0
    if peak > 0 and vals.size:
        is_lat = np.array([(int(a), int(b)) in LATTICE_OFFSETS for a, b in zip(dxs, dys, strict=True)], dtype=bool)
        lattice = int(np.sum(is_lat & (vals / peak >= 0.5)))
    # Peak SNR against the robust spread of the surface away from the peak lobe (subsampled for large surfaces).
    step = max(1, int(math.sqrt(r.size / 16384)))
    sub = r[::step, ::step].copy()
    py, px = iy // step, ix // step
    sub[max(0, py - 3):py + 4, max(0, px - 3):px + 4] = np.nan
    bg = sub[np.isfinite(sub)]
    spread = float(np.median(np.abs(bg - np.median(bg)))) / 0.67448975 if bg.size else 0.0
    snr = peak / spread if spread > 0 else math.inf
    edge = max(abs(ix - w // 2) / (w / 2), abs(iy - h // 2) / (h / 2))
    return PCResult((float(tx), float(ty)), peak, ratio, second, lattice, float(snr), float(edge))


def phase_correlate(a: np.ndarray, b: np.ndarray, band: tuple[float, float] | None = (0.01, 0.25),
                    window: bool = True, full_band: bool = False) -> tuple[PCResult, PCResult | None]:
    """Phase correlation of equally sized float images. Returns (band-limited result, full-band result or None).

    The full-band result (lock detection, E0) reuses the same spectra and is only computed when requested."""
    if a.shape != b.shape:
        raise ValueError("phase correlation needs equally sized images")
    return _correlate_spectra(_spectrum(a, window), _spectrum(b, window), band, full_band)


def _spectrum(a: np.ndarray, window: bool = True) -> np.ndarray:
    """Mean-removed, optionally Hann-windowed DFT (complex output) of one phase-correlation input."""
    h, w = a.shape
    a = a.astype(np.float32, copy=False)
    a = a - np.float32(a.mean())
    if window:
        a = a * _hann(h, w)
    return cv2.dft(a, flags=cv2.DFT_COMPLEX_OUTPUT)


def _correlate_spectra(fa: np.ndarray, fb: np.ndarray, band: tuple[float, float] | None,
                       full_band: bool) -> tuple[PCResult, PCResult | None]:
    """Whitened cross-power of two spectra from ``_spectrum`` (a = reference, b = source) and its peak analysis."""
    h, w = fa.shape[:2]
    cross = cv2.mulSpectrums(fb, fa, 0, conjB=True)  # Fb * conj(Fa): peak at the reference->source offset
    re, im = cv2.split(cross)
    del cross
    # NumPy, not cv2.magnitude: OpenCV 5.0's magnitude is not bitwise repeatable (its result depends on the buffer's
    # memory alignment); separate correctly rounded NumPy operations are. The in-place forms compute exactly
    # sqrt(re*re + im*im) + 1e-12 and re/mag, im/mag with fewer full-size temporaries (memory plan).
    mag = re * re
    mag += im * im
    np.sqrt(mag, out=mag)
    mag += np.float32(1e-12)
    np.divide(re, mag, out=re)
    np.divide(im, mag, out=im)
    del mag

    def inverse(re_, im_):
        r = cv2.idft(cv2.merge([re_, im_]), flags=cv2.DFT_REAL_OUTPUT | cv2.DFT_SCALE)
        r = np.fft.fftshift(r)
        return _peak_analysis(r)

    if band is None:
        return inverse(re, im), None
    m = _band_mask(h, w, band[0], band[1])
    return inverse(re * m, im * m), (inverse(re, im) if full_band else None)
