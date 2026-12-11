"""Synthetic chip-like recordings with recorded ground truth for end-to-end Auto tests (r3 §19.1; IRIS-030).

A textured "chip" rectangle on a dark background is translated by known (possibly fractional) shifts, lit with
varying gain/gradients and quantised with independent noise. Shift convention as in ``synthetic``: frame(x + t) ==
scene(x). Test-only; never bundled.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .synthetic import fourier_shift, illuminate, quantize, texture


def chip_scene(h: int = 720, w: int = 1280, seed: int = 11, margin: tuple[int, int] = (160, 60)) -> np.ndarray:
    scene = np.full((h, w), 0.08)
    mx, my = margin
    scene[my:h - my, mx:w - mx] = texture(h - 2 * my, w - 2 * mx, seed=seed, smooth=1.2, features=120)
    return scene


def chip_frames(shifts: list[tuple[float, float]], *, seed: int = 11, noise_sigma_dn: float = 2.0, h: int = 720,
                w: int = 1280, gains: list[float] | None = None, gradients: list[tuple[float, float]] | None = None,
                scene: np.ndarray | None = None) -> list[np.ndarray]:
    scene = chip_scene(h, w, seed) if scene is None else scene
    out = []
    for i, (tx, ty) in enumerate(shifts):
        f = fourier_shift(scene, tx, ty)
        g = gains[i] if gains else 1.0
        grad = gradients[i] if gradients else (0.0, 0.0)
        out.append(quantize(illuminate(f, gain=g, gradient=grad), noise_sigma_dn, seed * 1000 + i))
    return out


def black(h: int = 720, w: int = 1280, level: int = 3) -> np.ndarray:
    return np.full((h, w), level, np.uint8)


def write_clip(path: str | Path, frames: list[np.ndarray], crf: int = 12) -> Path:
    from .variants import encode_gray_h264

    return encode_gray_h264(Path(path), frames, fps=2, crf=crf)
