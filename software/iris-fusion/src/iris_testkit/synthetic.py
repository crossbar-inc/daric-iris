"""Synthetic measurement fixtures with recorded ground truth (r3 §19.1; IRIS-030).

Every generator is deterministic given its seed. Shifts follow the product convention: a frame with mapping offset
``t`` satisfies ``frame(x + t) == scene(x)`` (reference->source), i.e. the scene content moved by ``+t``.
"""

from __future__ import annotations

import numpy as np


def texture(h: int, w: int, seed: int = 0, smooth: float = 1.5, features: int = 60) -> np.ndarray:
    """Non-periodic float64 scene in [0, 1]: smoothed noise plus random rectangles/lines (chip-like)."""
    rng = np.random.default_rng(seed)
    base = rng.standard_normal((h, w))
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None, :]
    base = np.real(np.fft.ifft2(np.fft.fft2(base) * np.exp(-2 * (np.pi * smooth) ** 2 * (fx * fx + fy * fy))))
    base = (base - base.min()) / (np.ptp(base) + 1e-12)
    img = 0.35 + 0.3 * base
    for _ in range(features):
        y0, x0 = int(rng.integers(0, h - 8)), int(rng.integers(0, w - 8))
        hh, ww = int(rng.integers(3, max(4, h // 6))), int(rng.integers(3, max(4, w // 6)))
        img[y0:y0 + hh, x0:x0 + ww] += rng.uniform(-0.25, 0.25)
    return np.clip(img, 0, 1)


def fourier_shift(img: np.ndarray, tx: float, ty: float) -> np.ndarray:
    """Exact sub-pixel translation of a (periodic, band-limited) image: out(x + t) = img(x)."""
    h, w = img.shape
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None, :]
    return np.real(np.fft.ifft2(np.fft.fft2(img) * np.exp(-2j * np.pi * (fx * tx + fy * ty))))


def illuminate(img: np.ndarray, gain: float = 1.0, offset: float = 0.0, gradient: tuple[float, float] = (0.0, 0.0),
               gamma: float = 1.0) -> np.ndarray:
    h, w = img.shape
    yy, xx = np.mgrid[0:h, 0:w]
    g = 1.0 + gradient[0] * (xx / w - 0.5) + gradient[1] * (yy / h - 0.5)
    return np.clip((np.clip(img, 0, 1) ** gamma) * gain * g + offset, 0, 1)


def quantize(img: np.ndarray, noise_sigma_dn: float = 0.0, seed: int = 0, lattice_dn: float = 0.0) -> np.ndarray:
    """Float [0,1] -> uint8 with optional independent noise and an optional static 2-px sensor lattice (T41)."""
    rng = np.random.default_rng(seed)
    v = img * 255.0
    if noise_sigma_dn:
        v = v + rng.standard_normal(img.shape) * noise_sigma_dn
    if lattice_dn:
        yy, xx = np.mgrid[0:img.shape[0], 0:img.shape[1]]
        v = v + lattice_dn * (((xx % 2) ^ (yy % 2)) * 2 - 1)  # fixed to the sensor grid, does not move with the scene
    return np.clip(np.rint(v), 0, 255).astype(np.uint8)


def smooth_field(h: int, w: int, sigma: float, seed: int) -> np.ndarray:
    """Zero-mean, unit-std Gaussian-smoothed random field."""
    rng = np.random.default_rng(seed)
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None, :]
    f = np.real(np.fft.ifft2(np.fft.fft2(rng.standard_normal((h, w))) * np.exp(-2 * (np.pi * sigma) ** 2 * (fx * fx + fy * fy))))
    return (f - f.mean()) / (f.std() + 1e-12)


def modulated_lattice(h: int, w: int, amp_dn: float, seed: int = 0, envelope_sigma: float = 4.0) -> np.ndarray:
    """Demosaic-like static sensor pattern: smooth envelopes on (-1)^x and (-1)^y carriers (audit EXP-08).

    Its autocorrelation peaks at every (even, even) offset, the lattice observed in the reference movie's
    phase-correlation surfaces. It is fixed to the sensor grid and must be added after the scene shift."""
    yy, xx = np.mgrid[0:h, 0:w]
    lat = smooth_field(h, w, envelope_sigma, seed) * ((-1.0) ** xx) + smooth_field(h, w, envelope_sigma, seed + 1) * ((-1.0) ** yy)
    return amp_dn * lat


def to_uint8(img: np.ndarray, noise_sigma_dn: float = 0.0, seed: int = 0, sensor_pattern_dn: np.ndarray | None = None) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = img * 255.0 + (rng.standard_normal(img.shape) * noise_sigma_dn if noise_sigma_dn else 0.0)
    if sensor_pattern_dn is not None:
        v = v + sensor_pattern_dn
    return np.clip(np.rint(v), 0, 255).astype(np.uint8)


def periodic_lines(h: int, w: int, pitch: int, duty: float = 0.5, contrast: float = 0.5) -> np.ndarray:
    xx = np.arange(w)[None, :]
    lines = ((xx % pitch) < max(1, int(round(pitch * duty)))).astype(np.float64)
    return np.broadcast_to(0.3 + contrast * lines, (h, w)).copy()


def shifted_set(scene: np.ndarray, shifts: list[tuple[float, float]], *, noise_sigma_dn: float = 2.0,
                illum: list[dict] | None = None, lattice_dn: float = 0.0, seed: int = 0) -> list[np.ndarray]:
    out = []
    for i, (tx, ty) in enumerate(shifts):
        f = fourier_shift(scene, tx, ty)
        if illum is not None:
            f = illuminate(f, **illum[i])
        out.append(quantize(f, noise_sigma_dn, seed + i, lattice_dn))
    return out
