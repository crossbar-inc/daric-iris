"""IRIS-060 isolated numerical trial. Guided images are reconstructions, not evidence.

No primary path calls this module. The fixed configurations are deliberately much
stronger than IRIS-057; original-value equality is not a derivative constraint.
Assumed PSFs and layout intensity targets do not establish optical ground truth.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class StrongConfig:
    recipe: str = "D-strong"
    guided: bool = False

    @classmethod
    def parse(cls, value: dict) -> StrongConfig:
        if not isinstance(value, dict) or set(value) != {"recipe", "guided"}:
            raise ValueError("strong configuration requires exactly recipe and guided")
        if value["recipe"] not in ("D-strong", "D-very", "R-strong", "R-dominant") or type(value["guided"]) is not bool:
            raise ValueError("unsupported strong configuration")
        return cls(**value)

    @property
    def weight(self) -> float:
        return {"D-strong": .35, "D-very": .65, "R-strong": .55, "R-dominant": .90}[self.recipe] if self.guided else 0.


def configurations() -> dict[str, StrongConfig]:
    return {f"{recipe}-{'GDS' if guided else 'scan'}": StrongConfig(recipe, guided)
            for recipe in ("D-strong", "D-very", "R-strong", "R-dominant") for guided in (False, True)}


def _blur(image: np.ndarray, sigma: float) -> np.ndarray:
    radius = math.ceil(3 * sigma)
    return cv2.GaussianBlur(image, (radius * 2 + 1, radius * 2 + 1), sigma, borderType=cv2.BORDER_REPLICATE)


def _check(cancel_check) -> None:
    if cancel_check:
        cancel_check()


def _gray(image: np.ndarray, shape: tuple[int, ...]) -> None:
    if image.dtype != np.uint8 or image.shape != shape:
        raise ValueError("expected matching gray8 grid")


def _weights(support: np.ndarray) -> np.ndarray:
    # Explicit zero padding makes an all-valid field's exterior a true boundary.
    distance = cv2.distanceTransform(np.pad(support.astype(np.uint8), 1), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]
    return np.minimum(distance / 12., 1.)


def render(base: np.ndarray, valid: np.ndarray, config: StrongConfig, reference: np.ndarray | None = None,
           covered: np.ndarray | None = None, *, cancel_check=None) -> np.ndarray:
    """Full-grid deterministic derivative; caller supplies verified immutable parents.

    Processing includes denoise/contrast/restoration and guided target construction.
    Guidance is zero outside reference coverage; a 12px taper avoids hard mask seams.
    Invalid samples never become valid and all input arrays remain untouched.
    """
    StrongConfig.parse(asdict(config))
    if base.ndim != 2 or not base.size or base.size > 16_000_000 or min(base.shape) < 8:
        raise ValueError("bounded nonempty 2D field of at least 8x8 required")
    _gray(base, base.shape)
    if valid.shape != base.shape or valid.dtype != np.bool_ or not valid.any():
        raise ValueError("matching nonempty boolean validity required")
    if config.guided:
        if reference is None or covered is None:
            raise ValueError("guided reconstruction needs reference and coverage")
        _gray(reference, base.shape)
        if covered.shape != base.shape or covered.dtype != np.bool_:
            raise ValueError("matching boolean reference coverage required")
    _check(cancel_check)
    very = config.recipe in ("D-very", "R-dominant")
    # Ignore arbitrary stored invalid bytes. Do not label their filtered neighbors verified.
    clean = np.where(valid, base, 0).astype(np.uint8)
    denoised = cv2.bilateralFilter(clean, 7, 25 if very else 18, 3, borderType=cv2.BORDER_REPLICATE)
    enhanced = cv2.createCLAHE(clipLimit=3.5 if very else 2., tileGridSize=(8, 8)).apply(denoised).astype(np.float32)
    _check(cancel_check)
    if config.recipe.startswith("D"):
        sigma, gain = (1.4, 2.8) if very else (1., 1.7)
        result = enhanced + gain * (enhanced - _blur(enhanced, sigma))
    else:
        sigma, iterations, damping = (1.65, 18, .05) if very else (1.15, 10, .03)
        observed = enhanced / 255. + .001
        result = observed.copy()
        for _ in range(iterations):
            _check(cancel_check)
            ratio = observed / np.maximum(_blur(result, sigma), .001)
            correction = np.clip(_blur(ratio, sigma), .25, 4.)
            result *= correction
            result = (1. - damping) * result + damping * _blur(result, .7)
            np.clip(result, .001, 1.25, out=result)
        result = 255. * (result - .001)
    result = np.clip(result, 0, 255)
    if config.guided:
        layout = reference.astype(np.float32)
        target = np.clip(_blur(result, 12.) + .9 * (layout - _blur(layout, 12.)), 0, 255)
        weight = config.weight * _weights(valid & covered)
        result += weight * (target - result)
    _check(cancel_check)
    output = np.rint(np.clip(result, 0, 255)).astype(np.uint8)
    output[~valid] = 0
    return output
