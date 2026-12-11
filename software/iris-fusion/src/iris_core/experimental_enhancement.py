"""Bounded numerical hypotheses for IRIS-057; no production/app entry point.

Reference values never replace observations. Callers bind immutable parents and
freeze calibration, masks and settings; these functions only return derivatives.
All spatial operators have finite support; the 64-pixel seam exclusion exceeds
their source-intensity dependency radius (48 pixels for C at sigma=2).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal

import cv2
import numpy as np


@dataclass(frozen=True)
class Candidate:
    family: Literal["A", "B", "C"]
    strength: int = 1
    guidance: float = 0.0
    noise_dn: float = 4.0
    sigma: float = 1.0

    def __post_init__(self) -> None:
        if self.family not in ("A", "B", "C") or type(self.strength) is not int or self.strength not in (1, 2):
            raise ValueError("unsupported family/strength")
        for name, low, high in (("guidance", 0, .25), ("noise_dn", 2, 12), ("sigma", .6, 2)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (float, int)) or not np.isfinite(value) or not low <= value <= high:
                raise ValueError(f"invalid {name}")
        if self.family != "B" and self.guidance != 0:
            raise ValueError("direction guidance applies to B only")
        if self.family != "A" and self.strength != 1:
            raise ValueError("strength variants apply to A only")

    @classmethod
    def from_json(cls, value: dict) -> Candidate:
        if not isinstance(value, dict) or set(value) - set(cls.__dataclass_fields__):
            raise ValueError("unknown candidate keys")
        try:
            return cls(**value)
        except TypeError as exc:
            raise ValueError("malformed candidate") from exc

    def to_json(self) -> dict:
        return asdict(self)


def blur(x: np.ndarray, sigma: float, truncate: float = 3.) -> np.ndarray:
    radius = int(np.ceil(truncate * sigma))
    return cv2.GaussianBlur(x, (2 * radius + 1, 2 * radius + 1), sigma, borderType=cv2.BORDER_REPLICATE)


def noise_estimate(crops: list[np.ndarray]) -> float:
    estimates = []
    for crop in crops:
        x = crop.astype(np.float32)
        detail = (x - blur(x, .8))[4:-4, 4:-4]
        if detail.size:
            estimates.append(float(np.median(np.abs(detail - np.median(detail))) / .67448975))
    return float(np.clip(np.median(estimates), 2, 12)) if estimates else 4.


def safe_support(valid: np.ndarray, slots: np.ndarray, residual: np.ndarray,
                 status: np.ndarray, halo: int = 64) -> np.ndarray:
    """Exclude seams without trusting missing/null/nonfinite seam residuals as zero."""
    if any(a.shape != valid.shape for a in (slots, residual, status)) or halo < 64:
        raise ValueError("inconsistent support or insufficient halo")
    bad = ~valid | (slots == 65535) | ~np.isfinite(residual) | ~np.isin(status, (1, 2))
    bad[1:] |= slots[1:] != slots[:-1]
    bad[:-1] |= slots[1:] != slots[:-1]
    bad[:, 1:] |= slots[:, 1:] != slots[:, :-1]
    bad[:, :-1] |= slots[:, 1:] != slots[:, :-1]
    safe = cv2.erode((~bad).astype(np.uint8), np.ones((2 * halo + 1, 2 * halo + 1), np.uint8),
                     borderType=cv2.BORDER_CONSTANT, borderValue=0)
    return safe.astype(bool)


def _orientation(x: np.ndarray, gradient_sigma: float, tensor_sigma: float) -> np.ndarray:
    smoothed = blur(x, gradient_sigma)
    gx = cv2.Sobel(smoothed, cv2.CV_32F, 1, 0, ksize=3) / 8
    gy = cv2.Sobel(smoothed, cv2.CV_32F, 0, 1, ksize=3) / 8
    xx, yy = blur(gx * gx, tensor_sigma), blur(gy * gy, tensor_sigma)
    # Horizontal tangent weight is high for a horizontal edge (large y derivative).
    return np.where(xx + yy > 1e-5, yy / np.maximum(xx + yy, 1e-5), .5).astype(np.float32)


def _multiscale(x: np.ndarray, cfg: Candidate) -> np.ndarray:
    gains = (1., 1.2, 1.4, 1.25) if cfg.strength == 1 else (1.1, 1.4, 1.7, 1.4)
    previous, details = x, np.zeros_like(x)
    for sigma, gain, threshold in zip((.8, 1.6, 3.2, 6.4), gains, (.6, .3, .15, .05), strict=True):
        low = blur(x, sigma)
        d = previous - low
        details += gain * np.sign(d) * np.maximum(np.abs(d) - threshold * cfg.noise_dn, 0)
        previous = low
    return previous + details


def _directional(x: np.ndarray, reference: np.ndarray | None, support: np.ndarray, cfg: Candidate) -> np.ndarray:
    horizontal = _orientation(x, 1., 4.)
    if cfg.guidance:
        if reference is None:
            raise ValueError("guided B requires a reference")
        preference = _orientation(reference.astype(np.float32), 4., 8.)
        horizontal = horizontal + cfg.guidance * support * (preference - horizontal)
    u = x.copy()
    for _ in range(3):
        padded = cv2.copyMakeBorder(u, 1, 1, 1, 1, cv2.BORDER_REPLICATE)
        change = np.zeros_like(u)
        for neighbor, weight in ((padded[1:-1, :-2], horizontal), (padded[1:-1, 2:], horizontal),
                                 (padded[:-2, 1:-1], 1 - horizontal), (padded[2:, 1:-1], 1 - horizontal)):
            delta = neighbor - u
            change += weight * np.exp(-(delta / 12.) ** 2) * delta
        u += .2 * change
    return _multiscale(u, cfg)


def _deconvolve(x: np.ndarray, sigma: float) -> np.ndarray:
    # Truncation at 2 sigma bounds six iterations to radius <=48 pixels.
    u = x.copy()
    for _ in range(6):
        residual = x - blur(u, sigma, 2.)
        u += .7 * (blur(residual, sigma, 2.) - .08 * (u - x))
    return u


def render(image: np.ndarray, valid: np.ndarray, safe: np.ndarray, cfg: Candidate,
           reference: np.ndarray | None = None, guidance_support: np.ndarray | None = None) -> np.ndarray:
    if image.ndim != 2 or image.dtype != np.uint8 or valid.dtype != bool or safe.dtype != bool:
        raise ValueError("expected gray8 image and boolean masks")
    if valid.shape != image.shape or safe.shape != image.shape or np.any(safe & ~valid):
        raise ValueError("inconsistent masks")
    support = np.zeros(image.shape, bool) if guidance_support is None else guidance_support
    if support.shape != image.shape or support.dtype != bool or np.any(support & ~safe):
        raise ValueError("invalid guidance support")
    if reference is not None and (reference.shape != image.shape or reference.dtype != np.uint8):
        raise ValueError("expected same-grid gray8 reference")
    x = image.astype(np.float32)
    if cfg.family == "A":
        y = _multiscale(x, cfg)
    elif cfg.family == "B":
        y = _directional(x, reference, support, cfg)
    else:
        y = _deconvolve(x, cfg.sigma)
    y = x + np.clip(y - x, -32, 32)
    return np.where(valid, np.where(safe, np.clip(np.rint(y), 0, 255), image), 0).astype(np.uint8)


def reference_blur_fit(images: list[np.ndarray], references: list[np.ndarray]) -> dict:
    """Deliberately simple optical model. Refuse confounded/inconsistent calibration."""
    if len(images) != len(references) or not images:
        raise ValueError("paired calibration crops required")
    grid = (.6, 1., 1.5, 2., 3., 4.)
    fits = []
    for image, reference in zip(images, references, strict=True):
        if image.shape != reference.shape or min(image.shape) < 40:
            raise ValueError("inconsistent/undersized calibration")
        target = image[16:-16, 16:-16].astype(np.float64).ravel()
        variance = float(np.var(target))
        scores = []
        for sigma in grid:
            pred = blur(reference.astype(np.float32), sigma, 2.)[16:-16, 16:-16].ravel().astype(np.float64)
            centered = pred - pred.mean()
            slope = float(np.dot(centered, target - target.mean()) / max(np.dot(centered, centered), 1e-12))
            residual = target - (slope * centered + target.mean())
            scores.append(round(1 - float(np.mean(residual ** 2)) / variance, 6) if variance > 1e-12 else 0.)
        best = int(np.argmax(scores))
        fits.append({"r2": scores, "sigma": grid[best], "interior": 0 < best < len(grid) - 1})
    supported = (all(max(f["r2"]) >= .5 and f["interior"] for f in fits)
                 and np.ptp([f["sigma"] for f in fits]) <= .5)
    sigma = float(np.median([f["sigma"] for f in fits])) if supported else None
    if sigma is not None and not .6 <= sigma <= 2:
        supported, sigma = False, None
    return {"supported": bool(supported), "sigma": sigma, "grid": grid, "fits": fits,
            "reason": "calibration model supported" if supported else "blur confounded by pose, visibility or intensity mismatch"}


def transition_weights(safe: np.ndarray, width: int = 32) -> np.ndarray:
    """Inward derivative fade; the first mask pixel and exterior have weight zero.

    This softens a processing-mask transition, not a geometric source seam.
    Padding treats the image edge as unsupported even for an all-true mask.
    """
    if safe.ndim != 2 or safe.dtype != bool or not safe.size:
        raise ValueError("expected nonempty boolean support")
    if type(width) is not int or not 1 <= width <= 256:
        raise ValueError("invalid transition width")
    padded = np.pad(safe.astype(np.uint8), 1)
    distance = cv2.distanceTransform(padded, cv2.DIST_L1, 3)[1:-1, 1:-1]
    t = np.clip((distance - 1) / width, 0, 1)
    return t * t * (3 - 2 * t)


def render_on_base(base: np.ndarray, valid: np.ndarray, safe: np.ndarray, cfg: Candidate,
                   reference: np.ndarray | None = None, guidance_support: np.ndarray | None = None,
                   *, weights: np.ndarray) -> np.ndarray:
    """Apply an experimental correction to an immutable numerical-view base.

    Callers preserve the base's lineage and limitations. No additional frame
    blending or geometry correction occurs. Zero weights retain base pixels.
    """
    if (weights.shape != base.shape or weights.dtype != np.float32
            or not np.isfinite(weights).all() or np.any((weights < 0) | (weights > 1))
            or safe.shape != base.shape or safe.dtype != bool or np.any(weights[~safe] != 0)):
        raise ValueError("invalid transition weights")
    candidate = render(base, valid, safe, cfg, reference, guidance_support)
    result = base.astype(np.float32) + weights * (candidate.astype(np.float32) - base)
    return np.where(valid, np.clip(np.rint(result), 0, 255), 0).astype(np.uint8)
