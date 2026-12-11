"""Display-only choice: usable samples, hard work bounds and unchanged source pixels."""

import json

import cv2
import numpy as np
import pytest

from iris_core import protocol, source_preview
from iris_core.decoders import DecodedFrame
from iris_core.hashing import file_sha256
from iris_core.imageio import read_png, write_png

from .test_preview_estimate import _events


def frame(ordinal, pixels):
    return DecodedFrame(ordinal, pixels, None, "image_order", 0)


def structure():
    y, x = np.indices((96, 128))
    return np.where((x // 8 + y // 8) % 2, 180, 35).astype(np.uint8)


def test_choice_prefers_structure_to_black_flat_overexposed_and_blurred_samples():
    sharp = structure()
    samples = [np.zeros_like(sharp), np.full_like(sharp, 120), np.full_like(sharp, 255),
               cv2.GaussianBlur(sharp, (21, 21), 4), sharp, sharp.copy()]
    before = [p.copy() for p in samples]
    choice = source_preview.PreviewChoice()
    for i, pixels in enumerate(samples):
        choice.consider(frame(i, pixels))
    assert choice.best.ordinal == 4  # Earliest equal-quality sample, never a synthesized image.
    assert choice.best.gray is sharp
    for actual, original in zip(samples, before, strict=True):
        np.testing.assert_array_equal(actual, original)


def test_choice_stops_on_sample_count_or_elapsed_time(monkeypatch):
    now = [10.]
    monkeypatch.setattr(source_preview.time, "monotonic", lambda: now[0])
    choice = source_preview.PreviewChoice()
    for i in range(source_preview.MAX_SAMPLES):
        assert not choice.finished
        choice.consider(frame(i, structure()))
    assert choice.finished and choice.best.ordinal == 0
    choice = source_preview.PreviewChoice()
    choice.consider(frame(0, np.zeros((1, 1), np.uint8)))
    now[0] += source_preview.SCAN_SECONDS
    assert choice.finished and choice.best is not None


@pytest.mark.parametrize("dark", [False, True])
def test_png_preview_is_bounded_and_keeps_an_actual_source(tmp_path, monkeypatch, dark):
    # A deterministic clock tests the sample-count cap without machine-load noise.
    monkeypatch.setattr(source_preview.time, "monotonic", lambda: 0.)
    paths = []
    for i in range(30):
        path = tmp_path / f"capture_{i:02}.png"
        write_png(path, np.zeros((96, 128), np.uint8) if dark or i < 3 else structure())
        paths.append(str(path))
    before = [file_sha256(p) for p in paths]
    out = tmp_path / "preview"
    code, events = _events(protocol.new_job("probe", paths[0], str(out), preview_only=True, image_paths=paths))
    assert code == 0
    artifacts = [e for e in events if e["event"] == "artifact" and e["role"] == "preview"]
    assert artifacts[0]["ordinal"] == 0 and artifacts[-1]["ordinal"] == (0 if dark else 3)
    np.testing.assert_array_equal(read_png(artifacts[-1]["path"]), read_png(paths[artifacts[-1]["ordinal"]]))
    report = json.loads((out / "probe.json").read_text(encoding="utf-8"))
    assert report["frames_decoded"] == source_preview.MAX_SAMPLES
    assert [file_sha256(p) for p in paths] == before


def test_requested_dark_image_is_exact_and_later_failure_preserves_fallback(tmp_path):
    first, second = tmp_path / "1.png", tmp_path / "2.png"
    write_png(first, np.zeros((96, 128), np.uint8))
    write_png(second, structure())
    code, events = _events(protocol.new_job("probe", str(first), str(tmp_path / "exact"), preview_only=True,
                                          image_paths=[str(first), str(second)], frame_ordinal=0))
    assert code == 0
    assert [e["ordinal"] for e in events if e.get("role") == "preview"] == [0]
    second.write_bytes(b"broken PNG")
    code, events = _events(protocol.new_job("probe", str(first), str(tmp_path / "failure"), preview_only=True,
                                          image_paths=[str(first), str(second)]))
    assert code != 0 and any(e["event"] == "error" for e in events)
    artifact = next(e for e in events if e.get("role") == "preview")
    np.testing.assert_array_equal(read_png(artifact["path"]), read_png(first))
