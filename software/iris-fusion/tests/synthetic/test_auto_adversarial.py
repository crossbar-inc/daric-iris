"""End-to-end adversarial Auto cases on synthetic chip recordings (r3 §8.1, §9.1, §10.1–§10.2, §19.5; T05–T08, T11).

Each clip is analysed by ``run_auto`` with default settings and no hints. Ground truth comes from the generator.
"""

import json

import numpy as np

from iris_core.orchestrator import run_auto
from iris_testkit.chipclip import black, write_clip
from iris_testkit.synthetic import fourier_shift, quantize, texture

H, W = 720, 1280
CHIP = (160, 60, 1120, 660)  # x0, y0, x1, y1
SHIFTS = [(0, 0), (3, -2), (-4, 1), (2, 3), (-1, -4), (5, 2), (-3, -3), (1, 5)]


def _frame(chip_layer: np.ndarray, shift, seed, background=0.08) -> np.ndarray:
    img = np.full((H, W), background)
    x0, y0, x1, y1 = CHIP
    img[y0:y1, x0:x1] = chip_layer
    return quantize(np.clip(fourier_shift(img, *shift), 0, 1), 1.5, seed)


def _load(res):
    root = res.path
    reg = json.loads((root / "provenance/registration.json").read_text(encoding="utf-8"))
    frames = json.loads((root / "provenance/frames.json").read_text(encoding="utf-8"))["frames"]
    slot_of = {f["decoded_ordinal"]: f["source_slot"] for f in frames}
    ordinal_of = {f["source_slot"]: f["decoded_ordinal"] for f in frames}
    return reg, slot_of, ordinal_of


def _composite_ordinals(res, region_out):
    reg, slot_of, ordinal_of = _load(res)
    sm = np.load(res.path / "maps/composite_source_slot.npy", allow_pickle=False)
    x0, y0, x1, y1 = region_out
    vals, counts = np.unique(sm[y0:y1, x0:x1], return_counts=True)
    return {ordinal_of.get(int(v), None): int(c) / sm[y0:y1, x0:x1].size for v, c in zip(vals, counts, strict=True)}


def _out_rect(res, rect_ref):
    """Reference-raster rectangle -> output coordinates (clipped)."""
    reg, _, _ = _load(res)
    g = reg["output_geometry"]
    x0, y0, x1, y1 = rect_ref
    return (max(0, x0 - g["origin_x"]), max(0, y0 - g["origin_y"]),
            min(g["width"], x1 - g["origin_x"]), min(g["height"], y1 - g["origin_y"]))


def test_t05_reference_uses_spatial_coverage_not_the_marking_band(tmp_path):
    cw, ch = CHIP[2] - CHIP[0], CHIP[3] - CHIP[1]
    interior = texture(ch, cw, seed=51, smooth=1.2, features=120)
    band = np.zeros((ch, cw))
    band[240:330, 140:820] = ((np.arange(680)[None, :] // 9) % 2) * 1.0  # high-contrast lettering-like bars
    is_band = np.zeros((ch, cw), bool)
    is_band[240:330, 140:820] = True
    frames = []
    for i, s in enumerate(SHIFTS):
        c_int, c_band = (0.08, 1.4) if i == 3 else (0.6 + 0.04 * i, 0.5)  # frame 3 reveals only the marking band
        layer = np.where(is_band, 0.45 + c_band * (band - 0.5), 0.45 + c_int * (interior - 0.5))
        frames.append(_frame(layer, s, seed=100 + i))
    res = run_auto(write_clip(tmp_path / "band.mp4", frames), tmp_path / "runs")
    assert res.status["job_status"] == "complete"
    assert res.summary["reference_ordinal"] != 3


def test_t06_t11_complementary_lighting_and_strong_brightness_changes(tmp_path):
    """Left-lit and right-lit frames with 2.5x global brightness differences: one scene, and each side is
    supplied mainly by the frames that light it."""
    cw, ch = CHIP[2] - CHIP[0], CHIP[3] - CHIP[1]
    tex = texture(ch, cw, seed=61, smooth=1.2, features=120)
    ramp = np.linspace(1.0, 0.3, cw)[None, :]
    gains = [0.6, 1.0, 1.5, 0.7, 1.2, 1.4, 0.8, 1.1]
    frames, lit_from = [], []
    for i, s in enumerate(SHIFTS):
        left = i % 2 == 0
        light = ramp if left else ramp[:, ::-1]
        layer = np.clip(gains[i] * light * (0.45 + 0.7 * (tex - 0.5)), 0, 1)
        frames.append(_frame(layer, s, seed=200 + i))
        lit_from.append("left" if left else "right")
    res = run_auto(write_clip(tmp_path / "complementary.mp4", frames), tmp_path / "runs")
    assert res.path is not None, res.status  # T11: brightness/lighting changes are not a scene cut
    assert res.status["job_status"] == "complete"
    assert res.summary["selected_ordinals"] == list(range(8))
    mid = (CHIP[0] + CHIP[2]) // 2
    left_rect = _out_rect(res, (CHIP[0] + 40, CHIP[1] + 40, mid - 160, CHIP[3] - 40))
    right_rect = _out_rect(res, (mid + 160, CHIP[1] + 40, CHIP[2] - 40, CHIP[3] - 40))
    left_share = sum(v for o, v in _composite_ordinals(res, left_rect).items() if o is not None and lit_from[o] == "left")
    right_share = sum(v for o, v in _composite_ordinals(res, right_rect).items() if o is not None and lit_from[o] == "right")
    assert left_share >= 0.7 and right_share >= 0.7, (left_share, right_share)


def test_t07_feature_visible_in_only_one_frame_can_contribute(tmp_path):
    cw, ch = CHIP[2] - CHIP[0], CHIP[3] - CHIP[1]
    tex = texture(ch, cw, seed=71, smooth=1.2, features=120)
    rx0, ry0, rx1, ry1 = 380, 180, 700, 440  # chip coordinates of the region only frame 5 reveals
    frames = []
    for i, s in enumerate(SHIFTS):
        layer = 0.45 + 0.6 * (tex - 0.5)
        if i != 5:
            layer = layer.copy()
            layer[ry0:ry1, rx0:rx1] = 0.45  # featureless there under every other light
        frames.append(_frame(layer, s, seed=300 + i))
    res = run_auto(write_clip(tmp_path / "unique.mp4", frames), tmp_path / "runs")
    assert res.status["job_status"] == "complete"
    assert 5 in res.summary["selected_ordinals"]
    t5 = SHIFTS[5]
    ref_shift = SHIFTS[res.summary["reference_ordinal"]]
    # the region in the reference raster: chip coordinates + chip origin + reference shift
    region_ref = (CHIP[0] + rx0 + ref_shift[0] + 20, CHIP[1] + ry0 + ref_shift[1] + 20,
                  CHIP[0] + rx1 + ref_shift[0] - 20, CHIP[1] + ry1 + ref_shift[1] - 20)
    share = _composite_ordinals(res, _out_rect(res, region_ref)).get(5, 0.0)
    assert share >= 0.5, (share, t5)


def test_t08_exact_repeated_frames_are_collapsed(tmp_path):
    from tests.conftest import encode_clip

    cw, ch = CHIP[2] - CHIP[0], CHIP[3] - CHIP[1]
    tex = texture(ch, cw, seed=81, smooth=1.2, features=120)
    frames = [_frame(0.45 + (0.55 + 0.05 * i) * (tex - 0.5), s, seed=400 + i) for i, s in enumerate(SHIFTS[:6])]
    seq = [black(H, W)] + frames[:3] + [frames[2], frames[2]] + frames[3:]  # frame 3 repeated twice (ordinals 4, 5)
    clip = encode_clip(tmp_path / "dup.mp4", seq, options={"crf": "0", "preset": "ultrafast"})  # lossless: repeats stay identical
    res = run_auto(clip, tmp_path / "runs")
    assert res.status["job_status"] == "complete"
    sel = json.loads((res.path / "provenance/selection_report.json").read_text(encoding="utf-8"))
    by = {f["ordinal"]: f for f in sel["frames"]}
    assert by[4]["selected"] is False and by[5]["selected"] is False
    assert "exact duplicate of frame 3" in by[4]["screening"] and "exact duplicate of frame 3" in by[5]["screening"]
    count = np.load(res.path / "maps/consensus_sample_count.npy", allow_pickle=False)
    assert int(count.max()) <= 6  # duplicates never add votes: at most the six distinct observations
