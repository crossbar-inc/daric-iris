"""Direct image identity, strict formats and pinning; no lossy intermediary."""

import struct
import zlib

import cv2
import numpy as np
import pytest

from iris_core.config import resolve_config
from iris_core.decoders import UnsupportedInputError, canonical_gray_from_bgr
from iris_core.hashing import file_sha256
from iris_core.image_inputs import ImageSetDecoder, PinnedImages, ordered_images, png_gray, validate_image_input
from iris_core.imageio import write_png
from iris_core.ingest import index_video, store_candidates


def test_natural_order_and_duplicate_names(tmp_path):
    paths = [tmp_path / name for name in ("z/shot2.png", "a/shot2.png", "shot10.png", "shot1.png")]
    for n, p in enumerate(paths):
        p.parent.mkdir(parents=True, exist_ok=True)
        write_png(p, np.full((64, 64), n + 30, np.uint8))
    expected = [paths[3], paths[1], paths[0], paths[2]]
    assert list(ordered_images(paths)) == expected
    pinned = PinnedImages.pin(paths[::-1])
    manifest = validate_image_input(pinned.manifest())
    assert len({f["embedded_relpath"] for f in manifest["files"]}) == 4
    assert [f["embedded_relpath"] for f in manifest["files"]] == [f"sources/{i:04d}.png" for i in range(4)]
    assert [s.path for s in pinned.sources] == expected
    assert [f["sha256"] for f in manifest["files"]] == [file_sha256(p) for p in expected]
    with pytest.raises(ValueError, match="distinct"):
        PinnedImages.pin([paths[0], paths[0]])
    # Historical names remain readable without rewriting the original identity.
    for f in manifest["files"]:
        f["embedded_relpath"] = f"sources/images/{f['ordinal']:06d}/{f['filename']}"
    assert validate_image_input(manifest) == manifest


def chunk(tag, payload):
    return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", zlib.crc32(tag + payload))


@pytest.mark.parametrize("depth,color,extra", [(16, 0, b""), (16, 2, b""), (1, 0, b""), (8, 3, b""),
                                              (8, 4, b""), (8, 6, b""), (8, 0, b"tRNS"), (8, 2, b"acTL")])
def test_reject_unsupported_png_without_conversion(depth, color, extra):
    data = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 64, 64, depth, color, 0, 0, 0))
    if extra:
        data += chunk(extra, b"\0\0")
    data += chunk(b"IEND", b"")
    with pytest.raises(UnsupportedInputError, match="supported"):
        png_gray(data)


def test_grayscale_and_rgb_use_declared_canonical_conversion(tmp_path):
    rng = np.random.default_rng(75)
    bgr = rng.integers(0, 256, (64, 72, 3), np.uint8)
    expected, _ = canonical_gray_from_bgr(bgr)
    for pixels in (bgr, expected):
        ok, data = cv2.imencode(".png", pixels)
        assert ok
        gray, _ = png_gray(data.tobytes())
        np.testing.assert_array_equal(gray, expected)
        assert not gray.flags.writeable
    with pytest.raises(UnsupportedInputError, match="corrupt|incomplete"):
        png_gray(data.tobytes()[:-3])


@pytest.mark.parametrize("change", ["modify", "missing", "dimensions"])
def test_changed_missing_and_mismatched_dimensions_stop(tmp_path, change):
    paths = [tmp_path / f"image{i}.png" for i in range(2)]
    for path in paths:
        write_png(path, np.full((64, 64), 100, np.uint8))
    if change == "dimensions":
        write_png(paths[1], np.full((65, 64), 100, np.uint8))
    pinned = PinnedImages.pin(paths)
    if change == "modify":
        write_png(paths[1], np.full((64, 64), 101, np.uint8))
    elif change == "missing":
        paths[1].unlink()
    with ImageSetDecoder(pinned) as decoder, pytest.raises(UnsupportedInputError, match="changed|read image|dimensions"):
        list(decoder.frames())


def test_mutation_between_passes_is_detected_even_for_excluded_input(tmp_path):
    rng = np.random.default_rng(75)
    paths = [tmp_path / f"img{i}.png" for i in range(2)]
    for p in paths:
        write_png(p, rng.integers(30, 200, (64, 64), np.uint8))
    cfg = resolve_config()
    indexed = index_video(PinnedImages.pin(paths), cfg)
    paths[1].unlink()
    with pytest.raises(UnsupportedInputError, match="disappeared"):
        store_candidates(indexed, [0], tmp_path / "store", cfg)


def test_source_schema_rejects_unknown_keys_and_path_escape(tmp_path):
    p = tmp_path / "one.png"
    write_png(p, np.full((64, 64), 100, np.uint8))
    m = PinnedImages.pin([p]).manifest()
    with pytest.raises(ValueError):
        validate_image_input({**m, "unknown": True})
    m["files"][0]["embedded_relpath"] = "../escape.png"
    with pytest.raises(ValueError):
        validate_image_input(m)


def test_missing_selection_and_tiny_images_have_clear_failure(tmp_path):
    with pytest.raises(UnsupportedInputError, match="missing"):
        PinnedImages.pin([tmp_path / "missing.png"])
    path = tmp_path / "tiny.png"
    write_png(path, np.zeros((3, 3), np.uint8))
    with pytest.raises(UnsupportedInputError, match="too small"):
        index_video(PinnedImages.pin([path]), resolve_config())


def test_direct_ingestion_never_opens_video_and_cancel_is_honored(tmp_path, monkeypatch):
    import iris_core.ingest as ingest
    from iris_worker.main import Cancelled

    path = tmp_path / "input.png"
    write_png(path, np.random.default_rng(75).integers(30, 200, (64, 64), np.uint8))
    def no_video(*args):
        raise AssertionError("PNG ingestion must not invoke any video decoder")
    monkeypatch.setattr(ingest, "make_decoder", no_video)
    pinned = PinnedImages.pin([path])
    indexed = index_video(pinned, resolve_config())
    assert indexed.report["timestamp_source"] == "image_order"
    store, _ = store_candidates(indexed, [0], tmp_path / "frames", resolve_config())
    assert store.records[0].time_ms is None
    def cancel():
        raise Cancelled()
    with pytest.raises(Cancelled):
        PinnedImages.pin([path], cancel)


def test_worker_png_preview_has_no_video_duration(tmp_path):
    import io
    import json

    from iris_core.protocol import new_job
    from iris_worker.main import run_job

    path = tmp_path / "image.png"
    write_png(path, np.full((64, 64), 100, np.uint8))
    job = new_job("probe", str(tmp_path / "unused-movie.mp4"), str(tmp_path / "preview"), image_paths=[str(path)], preview_only=True)
    stream = io.StringIO()
    assert run_job(job, stream, None) == 0
    events = [json.loads(line) for line in stream.getvalue().splitlines()]
    preview = next(e for e in events if e.get("role") == "preview")
    assert preview["time_ms"] is None
    result = next(e for e in events if e["event"] == "result")
    assert result["stream"]["input_kind"] == "image_set" and result["stream"]["nominal_fps"] is None


def test_png_end_chunk_must_be_empty_even_when_opencv_accepts_it():
    from iris_core.imageio import encode_png

    data = encode_png(np.zeros((64, 64), np.uint8))
    invalid = data[:-12] + chunk(b"IEND", b"extra")
    with pytest.raises(UnsupportedInputError, match="invalid PNG end"):
        png_gray(invalid)


def test_wrong_image_collection_is_rejected_before_analysis(tmp_path):
    path = tmp_path / "image.png"
    write_png(path, np.full((64, 64), 100, np.uint8))
    with pytest.raises(UnsupportedInputError, match="not the collection this rerun refers to") as exc:
        index_video(PinnedImages.pin([path]), resolve_config(), expected_sha256="0" * 64)
    assert exc.value.code == "input_mismatch"
