"""Detect and report high-risk acquisition conditions (r3 §2.1, §7.1): strong defocus changes, interlacing, codecs not
exercised with the shipped decoder, and the not-embedded original. The checks are report-only.
"""

import json

import cv2
import numpy as np
import pytest

from iris_core.analysis import acquisition_measures
from iris_core.config import ConfigError, resolve_config
from iris_core.decoders import OpenCVDecoder, UnsupportedInputError
from iris_core.orchestrator import run_auto
from iris_core.verify import verify_run
from iris_testkit.chipclip import chip_frames, write_clip

from ..conftest import encode_clip, textured_frames

SHIFTS = [(0, 0), (3, -2), (-4, 1), (2, 3), (-1, -4), (5, 2)]
GAINS = [1.0, 0.9, 1.1, 0.95, 1.05, 0.85]


def _interlaced(a: np.ndarray, shift: int = 3) -> np.ndarray:
    """Odd rows from a field captured `shift` px later (horizontal motion between fields)."""
    out = a.copy()
    out[1::2] = np.roll(a, shift, axis=1)[1::2]
    return out


def test_measures_separate_defocus_and_interlacing():
    frames = chip_frames(SHIFTS[:4])
    base = np.median([acquisition_measures(f)["focus"] for f in frames])
    assert acquisition_measures(cv2.GaussianBlur(frames[1], (0, 0), 2.0))["focus"] / base < 0.6
    assert acquisition_measures(cv2.GaussianBlur(frames[1], (0, 0), 0.8))["focus"] / base > 0.6
    assert acquisition_measures(frames[0])["comb"] < 1.2
    m = acquisition_measures(_interlaced(frames[0]))
    assert m["comb"] >= 1.5 and m["comb_level_dn"] >= 1.0


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    d = tmp_path_factory.mktemp("acq")
    frames = chip_frames(SHIFTS, gains=GAINS)
    frames[2] = cv2.GaussianBlur(frames[2], (0, 0), 2.5)  # ordinal 2: strongly defocused
    frames[4] = _interlaced(frames[4])                      # ordinal 4: interlaced fields with motion
    clip = write_clip(d / "chip.mp4", frames)
    res = run_auto(clip, d / "out")
    assert res.status["job_status"] == "complete"
    return res.path


def test_flags_are_reported_per_frame_and_in_the_readme(run):
    frames = {f["ordinal"]: f for f in json.loads((run / "provenance/selection_report.json").read_text(encoding="utf-8"))["frames"]}
    assert frames[2]["defocus_suspected"] and frames[2]["focus_index"] < 0.6
    assert frames[4]["interlace_suspected"] and frames[4]["comb_ratio"] >= 1.5
    assert not any(f["defocus_suspected"] or f["interlace_suspected"] for o, f in frames.items() if o not in (2, 4))
    dec = json.loads((run / "decisions.json").read_text(encoding="utf-8"))
    assert dec["acquisition_checks"]["defocus_suspected"] == [2] and dec["acquisition_checks"]["interlace_suspected"] == [4]
    assert "report only" in dec["acquisition_checks"]["rules"]["use"]
    readme = (run / "README.md").read_text(encoding="utf-8")
    assert "Strong defocus change suspected in frames [2]" in readme and "Interlacing suspected in frames [4]" in readme
    assert "apparent-image consistency, not independent metrology" in readme
    assert 0 < dec["coverage"]["validated"] <= dec["coverage"]["supported"] <= 1


@pytest.mark.parametrize("codec, name, extra", [("mpeg4", "m.mp4", {}), ("mjpeg", "j.avi", {"pix_fmt": "yuvj420p"})])
def test_codecs_not_exercised_are_refused(tmp_path, codec, name, extra):
    clip = encode_clip(tmp_path / name, textured_frames(3), codec=codec, **extra)
    with pytest.raises(UnsupportedInputError) as exc:
        OpenCVDecoder(clip).open()
    assert exc.value.code == "unsupported_codec" and "has not been exercised" in exc.value.message


@pytest.mark.parametrize("codec", ["libx264", "libx265"])
def test_exercised_codecs_open(tmp_path, codec):
    clip = encode_clip(tmp_path / f"{codec}.mp4", textured_frames(3), codec=codec)
    dec = OpenCVDecoder(clip)
    info = dec.open()
    assert info.codec in ("h264", "hevc")
    dec.close()


def test_codec_list_must_keep_h264():
    with pytest.raises(ConfigError):
        resolve_config({"input_policy": {"allowed_codecs": ["hevc"]}})


def test_not_embedded_original_is_stated(tmp_path):
    clip = write_clip(tmp_path / "chip.mp4", chip_frames(SHIFTS, gains=GAINS))
    res = run_auto(clip, tmp_path / "out", {"export": {"embed_original_by_default": False}})
    man = json.loads((res.path / "manifest.json").read_text(encoding="utf-8"))
    assert man["input"]["original_embedded"] is False and "embedded_relpath" not in man["input"]
    assert "--scope original --movie" in man["input"]["relink"]
    assert "NOT embedded" in (res.path / "README.md").read_text(encoding="utf-8")
    assert verify_run(res.path, "original")["status"] == "partial"
    assert verify_run(res.path, "original", clip)["passed"]
