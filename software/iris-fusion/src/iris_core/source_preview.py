"""Bounded display-only preview choice; never used by analysis or fusion."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from .decoders import DecodedFrame

MAX_SAMPLES = 24
SCAN_SECONDS = .75


def _quality(gray: np.ndarray) -> tuple[int, float, float]:
    # A small deterministic sample is enough to reject black/washed-out frames
    # and prefer visible structure. The displayed canonical raster is untouched.
    step = max(1, (max(gray.shape) + 255) // 256)
    sample = gray[::step, ::step].astype(np.float32)
    low, high = np.percentile(sample, [2, 98])
    visible = float(np.mean((sample > 8) & (sample < 247)))
    exposed = 8 < float(sample.mean()) < 247 and visible >= .05
    contrast = float(high - low)
    detail = sum(float(np.abs(np.diff(sample, axis=axis)).mean())
                 for axis in (0, 1) if sample.shape[axis] > 1)
    tier = int(exposed) + int(exposed and contrast >= 8)
    return tier, round(contrast * detail ** .5, 6), round(visible, 6)


@dataclass
class PreviewChoice:
    """Keep one real sample, with earliest-ordinal ties and a bounded scan.

    The worker publishes the first sample before doing more work. A wall-clock
    cutoff can reduce the candidate set; it never affects primary processing.
    """

    best: DecodedFrame | None = None
    count: int = 0
    started: float | None = None
    score: tuple[int, float, float] = (-1, -1., -1.)

    def consider(self, frame: DecodedFrame) -> None:
        if self.started is None:
            self.started = time.monotonic()
        score = _quality(frame.gray)
        if self.best is None or score > self.score:
            self.best, self.score = frame, score
        self.count += 1

    @property
    def finished(self) -> bool:
        return self.count >= MAX_SAMPLES or (self.started is not None
                                             and time.monotonic() - self.started >= SCAN_SECONDS)
