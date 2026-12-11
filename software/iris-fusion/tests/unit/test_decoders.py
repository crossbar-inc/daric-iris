"""Decoder contract tests (r3 §7.1–§7.2; T02, T26, T39; audit AUD-07/08)."""

import shutil
import subprocess

import numpy as np
import pytest

from iris_core.decoders import OpenCVDecoder, PyAVDecoder, UnsupportedInputError, make_decoder, mp4_duration_ms
from iris_core.hashing import raster_sha256
from tests.conftest import textured_frames


def _decode(dec):
    with dec as d:
        return d.info, list(d.frames())


def test_opencv_and_pyav_produce_identical_canonical_rasters(clip_factory):
    clip = clip_factory()
    info_cv, f_cv = _decode(OpenCVDecoder(clip))
    info_av, f_av = _decode(PyAVDecoder(clip))
    assert len(f_cv) == len(f_av) == 6
    assert [raster_sha256(f.gray) for f in f_cv] == [raster_sha256(f.gray) for f in f_av]
    assert info_cv.codec_pixel_format == "I420" and info_cv.hardware_acceleration == 0


def test_variable_presentation_times_are_reported_not_index_over_fps(clip_factory):
    pts = [0, 90, 230, 240, 500, 1000]
    # Irregular PTS with x264 B-frames yields non-monotonic DTS at mux time; B-frame decoding is covered by the
    # reference movie (IPPIBBPPPPIPBBPPI) in tests/real_private.
    clip = clip_factory(pts_ms=pts, options={"x264-params": "bframes=0"})
    _, f_cv = _decode(OpenCVDecoder(clip))
    _, f_av = _decode(PyAVDecoder(clip))
    assert [round(f.time_ms) for f in f_cv] == pts
    assert [round(f.time_ms) for f in f_av] == pts
    assert all(f.timestamp_source == "opencv_pos_msec" for f in f_cv)


@pytest.mark.parametrize("backend", [OpenCVDecoder, PyAVDecoder])
def test_wanted_frames_equal_the_full_decode_with_b_frames(clip_factory, backend):
    """Frames outside ``wanted`` are decoded but not converted (pass 2, verifier scope B): ordinals, samples and times
    of the wanted frames must equal a full decode, including with B-frame reordering."""
    clip = clip_factory(frames=textured_frames(n=14), options={"x264-params": "bframes=3:keyint=6"})
    _, full = _decode(backend(clip))
    assert len(full) == 14
    wanted = {0, 3, 4, 9, 13}
    with backend(clip) as d:
        part = list(d.frames(wanted=wanted))
    assert [f.ordinal for f in part] == sorted(wanted)
    by_ord = {f.ordinal: f for f in full}
    for f in part:
        assert raster_sha256(f.gray) == raster_sha256(by_ord[f.ordinal].gray) and f.time_ms == by_ord[f.ordinal].time_ms
    with backend(clip) as d:
        assert list(d.frames(wanted=set())) == []


def test_frames_are_read_only_uint8(clip_factory):
    _, frames = _decode(OpenCVDecoder(clip_factory()))
    g = frames[0].gray
    assert g.dtype == np.uint8 and g.ndim == 2 and g.flags.c_contiguous and not g.flags.writeable
    with pytest.raises(ValueError):
        g[0, 0] = 1


@pytest.mark.parametrize("codec", ["libx264", "libx265"])
def test_high_bit_depth_is_rejected_not_silently_downconverted(clip_factory, codec):
    clip = clip_factory(f"{codec}_10bit.mp4", codec=codec, pix_fmt="yuv420p10le")
    with pytest.raises(UnsupportedInputError) as e:
        OpenCVDecoder(clip).open()
    assert e.value.code == "unsupported_pixel_format"


def test_missing_and_garbage_inputs(tmp_path):
    with pytest.raises(UnsupportedInputError) as e:
        OpenCVDecoder(tmp_path / "missing.mp4").open()
    assert e.value.code == "not_found"
    junk = tmp_path / "junk.mp4"
    junk.write_bytes(b"\x00" * 4096)
    with pytest.raises(UnsupportedInputError) as e:
        OpenCVDecoder(junk).open()
    assert e.value.code in ("open_failed", "unsupported_pixel_format")


def test_mp4_duration_and_bounded_parsing(clip_factory, tmp_path):
    clip = clip_factory(pts_ms=[0, 100, 200, 300, 400, 500])
    d = mp4_duration_ms(clip)
    assert d is not None and 500 <= d <= 700
    truncated = tmp_path / "trunc.mp4"
    truncated.write_bytes(clip.read_bytes()[:40])
    assert mp4_duration_ms(truncated) is None
    notmp4 = tmp_path / "x.bin"
    notmp4.write_bytes(b"\xff" * 100)
    assert mp4_duration_ms(notmp4) is None


def test_make_decoder_rejects_unknown_backend(tmp_path):
    with pytest.raises(ValueError):
        make_decoder(tmp_path / "x.mp4", "gstreamer")


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="developer ffmpeg CLI needed to tag display rotation")
def test_rotation_metadata_recorded_and_raster_not_rotated(clip_factory, tmp_path):
    clip = clip_factory(frames=[np.full((48, 64), 100, np.uint8)] * 3)
    rot = tmp_path / "rot90.mp4"
    subprocess.run(["ffmpeg", "-hide_banner", "-v", "error", "-y", "-display_rotation", "90", "-i", str(clip),
                    "-c", "copy", str(rot)], check=True)
    info, frames = _decode(OpenCVDecoder(rot))
    assert info.orientation_meta_deg in (90.0, 270.0)
    assert frames[0].gray.shape == (48, 64)  # coded orientation kept (r3 §7.1); display rotation is metadata only
