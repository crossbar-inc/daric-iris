import numpy as np
import pytest

from iris_core.imageio import PNG_SIGNATURE, decode_png, encode_png, png_chunk_types, read_png, write_png


@pytest.mark.parametrize("dtype,hi", [(np.uint8, 256), (np.uint16, 65536)])
def test_png_round_trip_is_lossless(dtype, hi):
    rng = np.random.default_rng(1)
    a = rng.integers(0, hi, size=(37, 53), dtype=np.int64).astype(dtype)
    assert np.array_equal(decode_png(encode_png(a)), a)


def test_the_png_level_changes_bytes_never_pixels_or_raster_hashes():
    """IRIS-039 P2.3: PNGs are written at zlib level 1; the decoded pixels and the raster hash equal level 6's."""
    from iris_core.hashing import raster_sha256
    from iris_core.imageio import PNG_COMPRESSION

    rng = np.random.default_rng(3)
    a = (rng.integers(0, 40, size=(120, 160)) + np.arange(160)[None, :]).astype(np.uint8)  # compressible structure
    fast, small = encode_png(a), encode_png(a, 6)
    assert PNG_COMPRESSION == 1 and fast == encode_png(a, 1) and fast != small
    assert np.array_equal(decode_png(fast), decode_png(small)) and np.array_equal(decode_png(fast), a)
    assert raster_sha256(decode_png(fast)) == raster_sha256(decode_png(small)) == raster_sha256(a)


def test_png_has_no_colour_management_chunks():
    data = encode_png(np.zeros((4, 4), np.uint8))
    assert set(png_chunk_types(data)) <= {b"IHDR", b"IDAT", b"IEND"}


def test_png_crc_corruption_detected():
    data = bytearray(encode_png(np.arange(64, dtype=np.uint8).reshape(8, 8)))
    data[len(PNG_SIGNATURE) + 10] ^= 0xFF  # flip a byte inside IHDR
    with pytest.raises(ValueError, match="bad CRC"):
        png_chunk_types(bytes(data))


def test_rejects_colour_or_bad_shapes():
    with pytest.raises(ValueError):
        encode_png(np.zeros((4, 4, 3), np.uint8))
    with pytest.raises(ValueError):
        encode_png(np.zeros((4, 4), np.float32))


def test_unicode_path_atomic_write(tmp_path):
    d = tmp_path / "유니코드 경로 ü"
    a = (np.arange(100, dtype=np.uint8).reshape(10, 10) * 2)
    write_png(d / "칩 영상.png", a)
    assert np.array_equal(read_png(d / "칩 영상.png"), a)
    assert [p.name for p in d.iterdir()] == ["칩 영상.png"]  # no temporary files left behind
