"""Fixture-derived variant suite (r3 §19.1 a–i; IRIS-030). Test tooling only; never shipped.

Every variant is built from the real decoded frames of the private reference movie, encoded with the test-only PyAV
H.264 encoder, and carries a ground-truth record. Variants are robustness tests, NEVER independent captures.
"""

from __future__ import annotations

import fractions
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

from .synthetic import modulated_lattice


def encode_gray_h264(path: Path, frames: list[np.ndarray], fps: int = 1, crf: int = 12) -> Path:
    import av

    h, w = frames[0].shape
    with av.open(str(path), "w") as c:
        s = c.add_stream("libx264", rate=fps)
        s.width, s.height, s.pix_fmt = w, h, "yuv420p"
        s.time_base = fractions.Fraction(1, 1000)
        s.codec_context.time_base = fractions.Fraction(1, 1000)
        s.options = {"crf": str(crf), "preset": "medium"}
        for i, g in enumerate(frames):
            vf = av.VideoFrame.from_ndarray(np.repeat(g[:, :, None], 3, axis=2), format="rgb24").reformat(format="yuv420p")
            vf.pts = i * 1000 // fps
            vf.time_base = fractions.Fraction(1, 1000)
            for pkt in s.encode(vf):
                c.mux(pkt)
        for pkt in s.encode():
            c.mux(pkt)
    return path


def _cut(frame: np.ndarray, margin: int, ox: int, oy: int) -> np.ndarray:
    h, w = frame.shape
    return np.ascontiguousarray(frame[margin + oy:h - margin + oy, margin + ox:w - margin + ox])


def build_variants(frames: dict[int, np.ndarray], out: Path, seed: int = 20261005, original: Path | None = None) -> dict[str, dict]:
    """Build the variant movies from canonical frames {ordinal: gray}. Returns {name: ground-truth record}.

    ``original`` (the movie the frames were decoded from) enables the (i) identity variants."""
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    lit = [o for o in sorted(frames) if frames[o].mean() > 32]
    dark = [o for o in sorted(frames) if frames[o].mean() <= 32]
    M = 48
    truth: dict[str, dict] = {}

    # (a) known-shift set: frame k cut at (M + ox_k, M + oy_k); expected reference->source offset t = o_ref - o_src (+-1)
    offs = {o: (int(rng.integers(-M, M + 1)), int(rng.integers(-M // 2, M // 2 + 1))) for o in lit}
    encode_gray_h264(out / "a_known_shift.mp4", [_cut(frames[o], M, *offs[o]) for o in lit])
    truth["a_known_shift"] = {"kind": "known_shift", "order": lit, "offsets": {str(o): offs[o] for o in lit},
                              "expect": "applied offset equals o_ref - o_src within 1 px for every eligible source"}

    # (b) noise decoy: one lit frame replaced by a heavily noisy copy (largest naive Laplacian variance)
    decoy_src = lit[len(lit) // 2]
    noisy = np.clip(frames[decoy_src].astype(np.float32) + rng.standard_normal(frames[decoy_src].shape) * 14, 0, 255).astype(np.uint8)
    seq = [noisy if o == decoy_src else frames[o] for o in lit]
    encode_gray_h264(out / "b_noise_decoy.mp4", seq)
    truth["b_noise_decoy"] = {"kind": "noise_decoy", "order": lit, "decoy_position": lit.index(decoy_src),
                              "expect": "the noisy frame is not the reference and supplies little composite area"}

    # (c) leading/trailing black frames and reversed order (content, not ordinal, must drive decisions)
    blacks = [frames[o] for o in dark] or [np.zeros_like(frames[lit[0]])]
    seq = [blacks[0]] * 3 + [frames[o] for o in reversed(lit)] + [blacks[-1]] * 2
    encode_gray_h264(out / "c_blanks_reversed.mp4", seq)
    truth["c_blanks_reversed"] = {"kind": "blanks_reversed", "order": ["black"] * 3 + list(reversed(lit)) + ["black"] * 2,
                                  "expect": "black frames excluded; reference content chosen from content"}

    # (d) decoy scene: 4 frames of a different field (mirrored, re-cropped background)
    h, w = frames[lit[0]].shape
    decoys = [np.ascontiguousarray(np.fliplr(frames[o])[:, ::-1][::-1, :]) for o in lit[:4]]
    decoys = [np.ascontiguousarray(np.roll(np.fliplr(d), w // 3, axis=1)) for d in decoys]
    encode_gray_h264(out / "d_decoy_scene.mp4", [frames[o] for o in lit] + decoys)
    truth["d_decoy_scene"] = {"kind": "decoy_scene", "order": lit + ["decoy"] * 4,
                              "expect": "different scene is never fused: scene review requested or decoys excluded"}

    # (e) rotated copy (0.3 deg about the centre, bilinear; test-only)
    rot_src = lit[2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), 0.3, 1.0)
    rotated = cv2.warpAffine(frames[rot_src], m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    encode_gray_h264(out / "e_rotated_copy.mp4", [frames[o] for o in lit] + [rotated])
    truth["e_rotated_copy"] = {"kind": "rotated_copy", "order": lit + ["rotated"], "rotated_position": len(lit),
                               "expect": "the rotated frame is not validated (ambiguous/rejected/unsupported motion)"}

    # (e2) 1 % scaled copy about the centre (bilinear; test-only)
    sc_src = lit[6]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), 0.0, 1.01)
    scaled = cv2.warpAffine(frames[sc_src], m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    encode_gray_h264(out / "e2_scaled_copy.mp4", [frames[o] for o in lit] + [scaled])
    truth["e2_scaled_copy"] = {"kind": "rotated_copy", "order": lit + ["scaled"], "rotated_position": len(lit),
                               "expect": "the 1 % scaled frame is not validated (unsupported motion / contradictions)"}

    # (f) static demosaic-like lattice on top of the known-shift set (sensor-fixed: added after the cut)
    lat = modulated_lattice(h - 2 * M, w - 2 * M, 4.0, seed=3)
    seq = [np.clip(np.rint(_cut(frames[o], M, *offs[o]).astype(np.float32) + lat), 0, 255).astype(np.uint8) for o in lit]
    encode_gray_h264(out / "f_lattice_known_shift.mp4", seq)
    truth["f_lattice_known_shift"] = {"kind": "known_shift", "order": lit, "offsets": {str(o): offs[o] for o in lit},
                                      "expect": "known offsets recovered despite a static sensor lattice"}

    # (g) non-rigid: interior of one frame shifted 6 px horizontally, perimeter rigid
    nr_src = lit[3]
    g = frames[nr_src].copy()
    y0, y1, x0, x1 = h // 4, 3 * h // 4, w // 3, 2 * w // 3
    g[y0:y1, x0:x1] = np.roll(frames[nr_src], 6, axis=1)[y0:y1, x0:x1]
    encode_gray_h264(out / "g_nonrigid.mp4", [g if o == nr_src else frames[o] for o in lit])
    truth["g_nonrigid"] = {"kind": "nonrigid", "order": lit, "position": lit.index(nr_src), "interior": [x0, y0, x1, y1],
                           "expect": "the deformed frame is not validated over its interior (contradiction or inferred)"}

    # (h) 8x8 block-artifact frame: heavy JPEG re-compression of one frame
    bl_src = lit[4]
    ok, enc = cv2.imencode(".jpg", frames[bl_src], [cv2.IMWRITE_JPEG_QUALITY, 4])
    blocky = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)
    encode_gray_h264(out / "h_block_artifacts.mp4", [blocky if o == bl_src else frames[o] for o in lit])
    truth["h_block_artifacts"] = {"kind": "block_artifacts", "order": lit, "position": lit.index(bl_src),
                                  "expect": "the blocky frame does not win the reference or dominate the composite"}

    # (T45) locally useful dark frame: every lit frame is defocused inside region R; one extra copy of a lit frame is
    # globally darkened to 22 % but stays sharp and fully exposed inside R. It is globally poor and locally the best.
    ld_src = lit[5]
    ry0, ry1, rx0, rx1 = h // 3, 2 * h // 3, int(w * 0.42), int(w * 0.60)
    seq = []
    for o in lit:
        f = frames[o].copy()
        f[ry0:ry1, rx0:rx1] = cv2.GaussianBlur(frames[o], (0, 0), 4.0)[ry0:ry1, rx0:rx1]
        seq.append(f)
    local_dark = np.clip(np.rint(frames[ld_src].astype(np.float32) * 0.22), 0, 255).astype(np.uint8)
    local_dark[ry0:ry1, rx0:rx1] = frames[ld_src][ry0:ry1, rx0:rx1]
    encode_gray_h264(out / "j_local_dark.mp4", seq + [local_dark])
    truth["j_local_dark"] = {"kind": "local_dark", "order": lit + ["local_dark"], "position": len(lit),
                             "region": [rx0, ry0, rx1, ry1], "source_content": ld_src,
                             "expect": "retained as a candidate, not the reference, and supplies most of region R"}

    # (i) renamed copy (same bytes), re-containerised copy (stream copy, no re-encode) and an H.264 re-encode
    if original is not None:
        shutil.copyfile(original, out / "i1 renamed copy ü.mp4")
        remux(original, out / "i2_remuxed.mp4")
        all_ordinals = sorted(frames)
        encode_gray_h264(out / "i3_reencoded.mp4", [frames[o] for o in all_ordinals], crf=16)
        truth["i1_renamed"] = {"kind": "identity", "file": "i1 renamed copy ü.mp4", "compare_to": "original",
                               "expect": "identical decisions and byte-identical primary images (no filename dependence)"}
        truth["i2_remuxed"] = {"kind": "remuxed", "file": "i2_remuxed.mp4", "compare_to": "original",
                               "expect": "same decoded images; decisions identical by content; decoder differences explained"}
        truth["i3_reencoded"] = {"kind": "reencoded", "file": "i3_reencoded.mp4", "compare_to": "original",
                                 "order": all_ordinals,
                                 "expect": "black frames excluded; validated contents kept; offsets within 1 px by content"}
    (out / "variants_truth.json").write_text(json.dumps(truth, indent=1, ensure_ascii=False), encoding="utf-8")
    return truth


def remux(src: Path, dst: Path) -> Path:
    """Copy the video stream into a new MP4 container without re-encoding (test-only, PyAV)."""
    import av

    with av.open(str(src)) as inp, av.open(str(dst), "w") as out:
        ins = inp.streams.video[0]
        outs = out.add_stream_from_template(ins)
        for pkt in inp.demux(ins):
            if pkt.dts is None:  # flush packet
                continue
            pkt.stream = outs
            out.mux(pkt)
    return dst
