"""Shared test fixtures.

Synthetic clips are encoded with PyAV (a test-only dependency) so tests never depend on a developer FFmpeg CLI.
"""

from __future__ import annotations

import fractions
from pathlib import Path

import numpy as np
import pytest


def encode_clip(path: Path, frames: list[np.ndarray], *, codec: str = "libx264", pix_fmt: str = "yuv420p",
                pts_ms: list[int] | None = None, options: dict | None = None) -> Path:
    """Encode gray uint8 frames (H, W) into an MP4 with optional variable presentation times (milliseconds)."""
    import av

    h, w = frames[0].shape
    with av.open(str(path), "w") as c:
        s = c.add_stream(codec, rate=10)
        s.width, s.height, s.pix_fmt = w, h, pix_fmt
        s.time_base = fractions.Fraction(1, 1000)
        s.codec_context.time_base = fractions.Fraction(1, 1000)  # otherwise ms PTS collapse onto 1/rate ticks
        s.options = {"crf": "18", "preset": "veryfast", **(options or {})} if codec in ("libx264", "libx265") else (options or {})
        if codec == "libx265":
            s.options["x265-params"] = "log-level=error"
        for i, g in enumerate(frames):
            rgb = np.repeat(g[:, :, None], 3, axis=2)
            vf = av.VideoFrame.from_ndarray(rgb, format="rgb24").reformat(format=pix_fmt)
            vf.pts = pts_ms[i] if pts_ms is not None else i * 100
            vf.time_base = fractions.Fraction(1, 1000)
            for pkt in s.encode(vf):
                c.mux(pkt)
        for pkt in s.encode():
            c.mux(pkt)
    return path


def textured_frames(n: int = 6, h: int = 96, w: int = 128, seed: int = 7) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    base = (rng.random((h, w)) * 200 + 20).astype(np.uint8)
    yy, xx = np.mgrid[0:h, 0:w]
    out = []
    for i in range(n):
        f = base.astype(np.int16) + ((xx + 3 * i) % 16 < 8) * 25 - 12
        out.append(np.clip(f, 0, 255).astype(np.uint8))
    return out


@pytest.fixture
def clip_factory(tmp_path):
    def make(name: str = "clip.mp4", **kw) -> Path:
        frames = kw.pop("frames", None) or textured_frames()
        return encode_clip(tmp_path / name, frames, **kw)
    return make


@pytest.fixture(scope="session", autouse=True)
def _isolated_app_settings(tmp_path_factory):
    """The GUI remembers the output folder in the user's IRIS Fusion settings. Tests use a private settings folder, so a
    test run never changes what the application remembers on this PC (found 2026-10-06: the remembered output folder
    pointed at a pytest temporary folder)."""
    try:
        from PySide6.QtCore import QSettings
    except ImportError:
        yield None
        return
    path = tmp_path_factory.mktemp("app_settings")
    QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, str(path))
    yield path
