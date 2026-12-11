"""Capture ordering, display-only worker output and exact hash-bound expansion."""

from pathlib import Path

import numpy as np
import pytest

from iris_core import protocol
from iris_core.hashing import file_sha256
from iris_core.imageio import read_png, write_png
from iris_core.source_gallery import image_gallery

from .test_preview_estimate import _events


def test_numeric_groups_level_alignment_repeats_dark_and_unknown_metadata(tmp_path):
    names = ["10_CR2450_L2_b.png", "2_CR2450_L1_a.png", "1_CR2250_L2_a.png", "3_CR2250_L1_b.png",
             "4_CR2250_L1_c.png", "0_CR2_dark_view.png", "5_CR2250_L1_a.png", "6_CR2450_L2_a.png",
             "7_cr2250_l2_b.PNG", "8_CR2_DARK_L1.png", "ordinary.png", "CR20.png"]
    gallery = image_gallery([tmp_path / name for name in reversed(names)])
    assert gallery.cr_values == (2250, 2450)
    assert gallery.slots == ((1, 0), (1, 1), (1, 2), (2, 0), (2, 1))
    assert [[x.path.name if x else None for x in row] for row in gallery.cells] == [
        [names[3], names[4], names[6], names[2], names[8]], [names[1], None, None, names[7], names[0]]]
    assert [x.path.name for x in gallery.ungrouped] == ["CR20.png", "ordinary.png"]
    assert [p.name for p in gallery.ignored] == [names[5], names[9]]
    assert gallery.cells[0][3].ordinal == 1  # Display order must never renumber processing ordinals.


def test_numeric_cr_order_and_path_tiebreaks(tmp_path):
    gallery = image_gallery([tmp_path / "b/CR10_L1.png", tmp_path / "a/CR10_L1.png", tmp_path / "CR2_L1.png"])
    assert gallery.cr_values == (2, 10)
    assert gallery.cells[1][0].path.parent.name == "a"
    assert gallery.cells[1][1].path.parent.name == "b"


def test_gallery_worker_decodes_every_non_dark_image_and_continues_past_bad_png(tmp_path, monkeypatch):
    import cv2

    from iris_core import runtime, source_gallery

    original_read = source_gallery.read_gallery_image

    def checked_read(*args, **kwargs):
        assert not cv2.ocl.useOpenCL() and cv2.getNumThreads() <= runtime.OPENCV_THREADS_MAX
        return original_read(*args, **kwargs)

    monkeypatch.setattr(source_gallery, "read_gallery_image", checked_read)
    cv2.setNumThreads(runtime.OPENCV_THREADS_MAX + 1)
    paths = []
    pixels = np.tile(np.arange(800, dtype=np.uint16) % 256, (480, 1)).astype(np.uint8)
    assert max(source_gallery.thumbnail(np.tile(pixels, (1, 2))).shape) == 1024
    for i in range(28):
        p = tmp_path / f"{i:02}_CR{2 if i < 14 else 10}_L{1 if i % 2 else 2}.png"
        write_png(p, pixels)
        paths.append(str(p))
    dark, broken = tmp_path / "dark_CR2.png", tmp_path / "29_CR10_L2.png"
    dark.write_bytes(b"intentionally not decoded")
    broken.write_bytes(b"invalid PNG")
    paths += [str(dark), str(broken)]
    hashes = [file_sha256(p) for p in paths]
    code, events = _events(protocol.new_job("probe", paths[0], str(tmp_path / "out"), image_paths=paths, image_gallery=True))
    assert code == 2
    artifacts = [e for e in events if e.get("role") == "preview_thumbnail"]
    assert len(artifacts) == 28  # Gallery has no representative-preview 24-frame/750 ms cap.
    assert all(read_png(e["path"]).shape == pixels.shape for e in artifacts)  # Retain useful detail beyond the former 384px cap.
    assert [file_sha256(p) for p in paths] == hashes
    warnings = [e for e in events if e.get("code") == "preview_image_unreadable"]
    assert len(warnings) == 1 and warnings[0]["ordinal"] == 28
    result = next(e for e in events if e["event"] == "result")
    assert result["displayed"] == 28 and result["failed"] == 1 and result["ignored"] == 1
    assert result["stream"]["reported_frames"] == 30
    assert result["stream"]["input_size"] == sum(Path(p).stat().st_size for p in paths)


def test_expanded_preview_is_exact_and_rejects_changed_source(tmp_path):
    p = tmp_path / "CR2250_L1.png"
    pixels = np.arange(600 * 420, dtype=np.uint32).reshape(420, 600).astype(np.uint8)
    write_png(p, pixels)
    digest = file_sha256(p)
    params = dict(image_paths=[str(p)], frame_ordinal=0, preview_image_sha256=digest)
    code, events = _events(protocol.new_job("probe", str(p), str(tmp_path / "full"), **params))
    assert code == 0
    artifact = next(e for e in events if e.get("role") == "preview")
    np.testing.assert_array_equal(read_png(artifact["path"]), pixels)
    write_png(p, 255 - pixels)
    code, events = _events(protocol.new_job("probe", str(p), str(tmp_path / "changed"), **params))
    assert code == 1 and any(e.get("code") == "input_changed" for e in events)
    assert not any(e.get("role") == "preview" for e in events)


@pytest.mark.parametrize("extra", [{"image_gallery": 1}, {"image_gallery": True, "frame_ordinal": 0},
                                  {"preview_image_sha256": "x" * 64}])
def test_gallery_protocol_rejects_invalid_options(tmp_path, extra):
    p = str(tmp_path / "capture.png")
    with pytest.raises(protocol.JobError):
        protocol.validate_job(protocol.new_job("probe", p, str(tmp_path / "out"), image_paths=[p], **extra))


def test_all_dark_gallery_is_explicit_and_requires_no_decode(tmp_path):
    p = tmp_path / "CR2_dark_view.png"
    p.write_bytes(b"not decoded")
    code, events = _events(protocol.new_job("probe", str(p), str(tmp_path / "out"), image_paths=[str(p)], image_gallery=True))
    assert code == 0
    result = next(e for e in events if e["event"] == "result")
    assert result["displayed"] == 0 and result["ignored"] == 1
