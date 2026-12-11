"""Targeted interventions on a published package (r3 §15.3; X10).

A review states the ambiguity, shows the alternatives and proposes the minimum action. This module holds the rules: which
reviews apply to a package, the narrowed field that avoids contradicted or ambiguous regions, and the operator review
log. The GUI displays them and starts any rerun, which is a full Auto rerun with constraints (user_adjusted).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from . import __version__
from .imageio import atomic_write_bytes, read_png

REVIEW_LOG = "logs/operator_review.json"  # outside the primary hash index, like views/ (verify.py, export.py)
ALIGNMENT_MAP = "maps/local_alignment_status.png"
BAD_ALIGNMENT_CODES = (3, 4)  # local contradiction, ambiguous
ACQUISITION_HELP = (  # r3 §21.2: suggestions, not claims about the current hardware
    "Acquisition suggestions for better results:\n"
    "• Keep the camera and chip geometry stable for the whole recording.\n"
    "• Lock the focus where practical.\n"
    "• Avoid clipped (fully black or fully white) exposures.\n"
    "• Record repeated frames at each useful lighting condition.\n\n"
    "These are suggestions, not requirements of your hardware. For dimensional measurements, provide calibrated scale "
    "and optics data separately: IRIS Fusion does not infer physical units from the raster size (a '4K' frame says nothing "
    "about microns per pixel), and it does not invent dark/flat-field calibration, RAW data, exposure or light-angle "
    "metadata that the recording does not contain.")
CAPTURE_GUIDANCE = ("For a better result, record again: keep the whole chip in the same field of view, keep the camera and "
                    "stage still, use several illumination states (a consensus needs at least three frames with visible chip "
                    "structure), and avoid defocus and motion blur.")


def largest_clear_rect(bad: np.ndarray, block: int = 8) -> tuple[int, int, int, int] | None:
    """Largest axis-aligned rectangle (x0, y0, x1, y1; half-open pixels) that contains no ``bad`` pixel.

    Computed on a block grid (a block is bad when any of its pixels is), so the answer is conservative and
    block-aligned; the first maximum in row-major order wins (deterministic). None when every block is bad."""
    h, w = bad.shape
    bh, bw = -(-h // block), -(-w // block)
    pad = np.zeros((bh * block, bw * block), bool)
    pad[:h, :w] = bad
    blocks = pad.reshape(bh, block, bw, block).any(axis=(1, 3))
    heights = np.zeros(bw, np.int64)
    best_area, best = 0, None
    for r in range(bh):
        heights = np.where(blocks[r], 0, heights + 1)
        stack: list[tuple[int, int]] = []  # (start column, height), heights increasing
        for c in range(bw + 1):
            hc = int(heights[c]) if c < bw else 0
            start = c
            while stack and stack[-1][1] >= hc:
                s, hs = stack.pop()
                x0, y0, x1, y1 = s * block, (r - hs + 1) * block, min(c * block, w), min((r + 1) * block, h)
                area = (x1 - x0) * (y1 - y0)
                if hs > 0 and area > best_area:
                    best_area, best = area, (x0, y0, x1, y1)
                start = s
            stack.append((start, hc))
    return best


def _json(root: Path, rel: str) -> dict:
    p = root / rel
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}


def contradicted_regions(run_dir: str | Path) -> np.ndarray | None:
    """Where local alignment was contradicted or ambiguous, in output pixels: the contradiction rectangles recorded for
    every source (registration.json consensus.excluded_rects; those cells are excluded from that source, so another
    source usually supplies them and the alignment map shows its code instead) and any alignment-map code 3 or 4."""
    root = Path(run_dir)
    reg = _json(root, "provenance/registration.json")
    if not reg:
        return None
    g = reg["output_geometry"]
    h, w = int(g["height"]), int(g["width"])
    mask = np.zeros((h, w), bool)
    for rects in (reg.get("consensus") or {}).get("excluded_rects", {}).values():
        for x0, y0, x1, y1 in rects:
            mask[max(0, int(y0)):max(0, min(h, int(y1))), max(0, int(x0)):max(0, min(w, int(x1)))] = True
    if (root / ALIGNMENT_MAP).is_file():
        status = read_png(root / ALIGNMENT_MAP)
        if status.shape == mask.shape:
            mask |= np.isin(status, BAD_ALIGNMENT_CODES)
    return mask


def narrowed_field(run_dir: str | Path) -> dict | None:
    """'Explicitly narrow the field' (r3 §15.3): the largest rectangle of the output field that avoids every contradicted
    or ambiguous region (contradicted_regions), as an ROI in the reference frame's raster for a constrained rerun. None
    when the package has no such region."""
    root = Path(run_dir)
    bad = contradicted_regions(root)
    if bad is None or not bad.any():
        return None
    valid = read_png(root / "maps/composite_valid.png") > 0 if (root / "maps/composite_valid.png").is_file() else np.ones_like(bad)
    rect = largest_clear_rect(bad)
    if rect is None:
        return None
    reg = _json(root, "provenance/registration.json")
    g, slot = reg["output_geometry"], int(reg["reference_slot"])
    t = next(tr for tr in reg["translations"] if int(tr["source_slot"]) == slot)
    ordinal = next(int(f["decoded_ordinal"]) for f in _json(root, "provenance/frames.json")["frames"] if int(f["source_slot"]) == slot)
    ox, oy = int(g["origin_x"]) + int(t["applied_dx"]), int(g["origin_y"]) + int(t["applied_dy"])
    x0, y0, x1, y1 = rect
    field = int(np.count_nonzero(valid)) or valid.size
    kept = int(np.count_nonzero(valid[y0:y1, x0:x1]))
    return {"roi": [ox + x0, oy + y0, ox + x1, oy + y1], "roi_frame": ordinal, "output_rect": [x0, y0, x1, y1],
            "kept_fraction": round(kept / field, 4), "avoided_pixels": int(bad.sum()),
            "rule": "largest rectangle of the output field avoiding recorded contradiction regions and alignment codes "
                    "3/4 (8-px blocks)"}


def review_log(run_dir: str | Path) -> list[dict]:
    return _json(Path(run_dir), REVIEW_LOG).get("entries", [])


def record_operator_review(run_dir: str | Path, entry: dict) -> dict:
    """Append an operator decision to logs/operator_review.json. Never changes a primary file or a decision record."""
    root = Path(run_dir)
    log = _json(root, REVIEW_LOG) or {"schema": "iris.operator_review.v1", "entries": []}
    rec = {**entry, "recorded_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "app_version": __version__}
    log["entries"].append(rec)
    (root / "logs").mkdir(exist_ok=True)
    atomic_write_bytes(root / REVIEW_LOG, json.dumps(log, indent=1).encode("utf-8"))
    return rec


def package_warnings(run_dir: str | Path) -> list[str]:
    """Run-level warnings for the status panel (r3 §15.1): only what limits how far the whole result can be relied on.
    An ordinary supported run has none. Per-frame notes (estimator disagreement, integer ambiguity, fixed-pattern lock,
    decoding counts, localized detail) belong where they apply: the pixel inspector and the Details dialog (r3 §9.4
    'shown on the frame'; frame_notes)."""
    root = Path(run_dir)
    man = _json(root, "manifest.json")
    st, inp = man.get("status", {}), man.get("input", {})
    dec = _json(root, "decisions.json")
    cov = dec.get("coverage") or {}
    w: list[str] = []
    align = st.get("alignment_status")
    if align == "partially_validated":
        w.append(f"Alignment partially validated: {cov.get('validated', 0):.0%} of the ROI has validated support (supported "
                 f"{cov.get('supported', 0):.0%}); elsewhere the sources rest on globally inferred geometry.")
    elif align == "local_ambiguity":
        w.append("Local alignment contradictions or ambiguity in part of the field: see the local alignment map.")
    elif align == "insufficient":
        w.append(f"Supported coverage {cov.get('supported', 0):.0%} is below 70 %: review the source views and diagnostics "
                 "before using this result.")
    if st.get("selection_status") == "insufficient_candidates":
        w.append("Fewer than three sources were selected: the consensus is thin or unavailable.")
    acq = dec.get("acquisition_checks") or {}
    if acq.get("defocus_suspected"):
        w.append(f"Strong defocus change suspected in frames {acq['defocus_suspected']}.")
    if acq.get("interlace_suspected"):
        w.append(f"Interlacing suspected in frames {acq['interlace_suspected']}.")
    if inp.get("original_embedded") is False:
        w.append("The original movie is not embedded: original-scope verification needs that file.")
    return w


def frame_notes(run_dir: str | Path) -> list[str]:
    """Per-frame and decoding notes for the Details dialog: facts about individual frames that the pixel inspector also
    shows where they apply. They do not limit the result as a whole."""
    root = Path(run_dir)
    reg = _json(root, "provenance/registration.json")
    ordinal = {int(f["source_slot"]): int(f["decoded_ordinal"]) for f in _json(root, "provenance/frames.json").get("frames", [])}
    w: list[str] = []
    trs = reg.get("translations", [])

    def frames_where(pred) -> list[int]:
        return sorted(ordinal.get(int(t["source_slot"]), int(t["source_slot"])) for t in trs if pred(t))

    band = frames_where(lambda t: t.get("estimator_disagreement_px") is not None and 1.0 < t["estimator_disagreement_px"] <= 1.5)
    if band:
        w.append(f"Estimator disagreement in the 1.0–1.5 px warning band on frames {band}.")
    high = frames_where(lambda t: t.get("estimator_disagreement_px") is not None and t["estimator_disagreement_px"] > 1.5)
    if high:
        w.append(f"Estimator disagreement above 1.5 px on frames {high} (used only where the appearance graph confirms them).")
    amb = frames_where(lambda t: t.get("integer_ambiguous"))
    if amb:
        w.append(f"Integer shift ambiguous (±1 px) on frames {amb}.")
    fp = frames_where(lambda t: t.get("fixed_pattern_suspected"))
    if fp:
        w.append(f"Sensor-fixed pattern lock suspected on frames {fp}: their estimates may be pulled toward even offsets.")
    rep = _json(root, "provenance/input_decode_report.json")
    if rep.get("reported_frame_count") and rep.get("presented_frames") and rep["reported_frame_count"] != rep["presented_frames"]:
        w.append(f"The container reports {rep['reported_frame_count']} frames and {rep['presented_frames']} are presented "
                 "(a presentation-timeline difference, not frame loss).")
    if (root / "maps/localized_alternative.png").is_file():
        frac = float(np.mean(read_png(root / "maps/localized_alternative.png") > 0))
        if frac >= 0.01:
            w.append(f"Another source shows localized fine detail the chosen source lacks in {frac:.1%} of the output: compare "
                     "the sources there.")
    return w


def package_reviews(run_dir: str | Path) -> list[dict]:
    """The targeted reviews that apply to a published package, each with the ambiguity, the alternatives and the
    minimum actions (r3 §15.3). An empty list means nothing needs the operator."""
    root = Path(run_dir)
    st = _json(root, "manifest.json").get("status", {})
    dec = _json(root, "decisions.json")
    cfg = _json(root, "config_resolved.json")
    out: list[dict] = []
    roi = dec.get("roi", {})
    if roi.get("review_suggested") and not (dec.get("constraints_applied") or {}).get("roi"):
        confirmed = any(e.get("kind") == "roi_confirmed" and e.get("roi") == roi.get("used") for e in review_log(root))
        out.append({"kind": "roi_uncertain", "resolved": confirmed,
                    "message": f"The automatic ROI is uncertain ({roi.get('kind')}, confidence {roi.get('confidence')}): "
                               + "; ".join(roi.get("reasons", [])),
                    "alternatives": roi.get("alternatives", []), "roi": roi.get("used"), "actions": ["confirm_roi", "adjust_roi"]})
    if st.get("alignment_status") in ("local_ambiguity", "insufficient"):
        bad = contradicted_regions(root)
        if bad is not None and bad.any():
            frac = float(bad.sum()) / bad.size
            reg = _json(root, "provenance/registration.json")
            ordinal = {int(f["source_slot"]): int(f["decoded_ordinal"])
                       for f in _json(root, "provenance/frames.json").get("frames", [])}
            frames = sorted(ordinal.get(int(s), int(s)) for s, r in (reg.get("consensus") or {}).get("excluded_rects", {}).items()
                            if r)
            out.append({"kind": "regional_misalignment", "resolved": False, "fraction": round(frac, 4), "frames": frames,
                        "message": f"Local alignment contradictions in {frac:.1%} of the output field"
                                   + (f" (frames {frames})" if frames else "")
                                   + f"; alignment {st.get('alignment_status')}. Those cells are excluded from the "
                                   "contradicted frames. Inspect the regions, or narrow the field to exclude them.",
                        "proposal": narrowed_field(root), "actions": ["show_regions", "narrow_field"]})
    min_obs = int(cfg.get("selection", {}).get("min_consensus_observations", 3))
    selected = dec.get("selected_ordinals")
    if selected is not None and len(selected) < min_obs:
        frames = _json(root, "provenance/selection_report.json").get("frames", [])
        chosen = [f for f in frames if f.get("selected")]
        best = max(chosen, key=lambda f: (f.get("composite_area_fraction") or 0.0, -f["ordinal"]))["ordinal"] if chosen else None
        out.append({"kind": "too_few_observations", "resolved": False, "best_source": best,
                    "message": f"Too few useful observations: {len(selected)} source(s) selected; a consensus needs at least "
                               f"{min_obs}. Inspect the best source.",
                    "guidance": CAPTURE_GUIDANCE, "actions": ["show_best_source"]})
    return out
