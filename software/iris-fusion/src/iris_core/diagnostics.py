"""Diagnostic maps, seam records, contact sheet, source-region map and run README (r3 §12.5, §13.2.1, §13.4).

Everything here is DIAGNOSTIC: scores, counts and labels about processing, never confidence that a chip structure is
real. Primary samples are not touched.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from .models import INVALID_SLOT, LocalAlignmentCode

PALETTE = [(31, 119, 180), (255, 127, 14), (44, 160, 44), (214, 39, 40), (148, 103, 189), (140, 86, 75), (227, 119, 194),
           (127, 127, 127), (188, 189, 34), (23, 190, 207), (174, 199, 232), (255, 187, 120), (152, 223, 138), (255, 152, 150),
           (197, 176, 213), (196, 156, 148), (247, 182, 210), (199, 199, 199), (219, 219, 141), (158, 218, 229)]


def slot_color(slot: int) -> tuple[int, int, int]:
    """Stable colour per source slot (never an intensity ramp that looks like an ordinal value)."""
    return PALETTE[slot % len(PALETTE)]


def alignment_maps(slot_map: np.ndarray, status_by_slot: dict[int, str], residual_by_slot: dict[int, float | None],
                   contradictions_by_slot: dict[int, list], ambiguous_slots: set[int]) -> tuple[np.ndarray, np.ndarray]:
    """local_alignment_status.png codes and local_alignment_residual.npy (NaN where unmeasured; never fake zeros)."""
    status = np.full(slot_map.shape, LocalAlignmentCode.NO_DATA, np.uint8)
    resid = np.full(slot_map.shape, np.nan, np.float32)
    for s in np.unique(slot_map).tolist():
        if s == INVALID_SLOT:
            continue
        sel = slot_map == s
        st = status_by_slot.get(s, "inferred")
        code = (LocalAlignmentCode.AMBIGUOUS if s in ambiguous_slots else
                LocalAlignmentCode.MEASURED if st in ("reference", "validated") else LocalAlignmentCode.INFERRED)
        status[sel] = code
        r = residual_by_slot.get(s)
        if code == LocalAlignmentCode.MEASURED and r is not None and math.isfinite(r):
            resid[sel] = r
        for x0, y0, x1, y1 in contradictions_by_slot.get(s, []):
            region = np.zeros_like(sel)
            region[max(0, y0):max(0, y1), max(0, x0):max(0, x1)] = True
            status[sel & region] = LocalAlignmentCode.CONTRADICTION
    return status, resid


def seam_records(slot_map: np.ndarray, fitted: dict[int, tuple[float, float]], applied: dict[int, tuple[int, int]],
                 disagreement: dict[int, float], int_ambiguous: dict[int, bool], ordinal: dict[int, int]) -> list[dict]:
    """Relative fractional offset of adjacent sources along composite seams (audit AUD-11)."""
    pairs: dict[tuple[int, int], int] = {}
    for a, b in ((slot_map[:, :-1], slot_map[:, 1:]), (slot_map[:-1, :], slot_map[1:, :])):
        m = (a != b) & (a != INVALID_SLOT) & (b != INVALID_SLOT)
        if not m.any():
            continue
        lo, hi = np.minimum(a[m], b[m]), np.maximum(a[m], b[m])
        keys, counts = np.unique(lo.astype(np.int64) * 65536 + hi, return_counts=True)
        for k, c in zip(keys.tolist(), counts.tolist(), strict=True):
            pairs[(k // 65536, k % 65536)] = pairs.get((k // 65536, k % 65536), 0) + c
    out = []
    for (s1, s2), length in sorted(pairs.items(), key=lambda kv: -kv[1]):
        r1 = (fitted[s1][0] - applied[s1][0], fitted[s1][1] - applied[s1][1])
        r2 = (fitted[s2][0] - applied[s2][0], fitted[s2][1] - applied[s2][1])
        out.append({"slots": [s1, s2], "ordinals": [ordinal[s1], ordinal[s2]], "boundary_px": int(length),
                    "relative_offset_px": round(math.hypot(r1[0] - r2[0], r1[1] - r2[1]), 4),
                    "estimator_disagreement_px": [round(disagreement.get(s1, math.nan), 4), round(disagreement.get(s2, math.nan), 4)],
                    "integer_ambiguous": [bool(int_ambiguous.get(s1)), bool(int_ambiguous.get(s2))],
                    "note": "processing transition; a line crossing it can jog by about this offset plus estimator uncertainty"})
    return out


def source_region_map(slot_map: np.ndarray, ordinal: dict[int, int], time_ms: dict[int, float | None], max_width: int = 1200,
                      source_labels: dict[int, str] | None = None) -> np.ndarray:
    """Readable colour map with a legend (diagnostic; machine maps are the .npy files)."""
    h, w = slot_map.shape
    s = min(1.0, max_width / w)
    small = cv2.resize(slot_map, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_NEAREST)
    rgb = np.full(small.shape + (3,), 30, np.uint8)
    slots = [x for x in np.unique(slot_map).tolist() if x != INVALID_SLOT]
    for sl in slots:
        rgb[small == sl] = slot_color(sl)[::-1]
    legend_w = 300
    canvas = np.full((max(rgb.shape[0], 40 + 28 * len(slots)), rgb.shape[1] + legend_w, 3), 255, np.uint8)
    canvas[: rgb.shape[0], : rgb.shape[1]] = rgb
    cv2.putText(canvas, "Source-region map (diagnostic)", (rgb.shape[1] + 10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    for i, sl in enumerate(slots):
        y = 40 + 28 * i
        cv2.rectangle(canvas, (rgb.shape[1] + 10, y), (rgb.shape[1] + 34, y + 20), slot_color(sl)[::-1], -1)
        t = time_ms.get(sl)
        name = source_labels[sl] if source_labels else f"frame {ordinal[sl]}"
        label = f"slot {sl}: {name}" + (f" @ {t / 1000:.3f}s" if t is not None else "")
        cv2.putText(canvas, label, (rgb.shape[1] + 42, y + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
    return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)


def contact_sheet(thumbs: list[tuple[np.ndarray, str, bool]], cols: int = 6, tw: int = 320) -> np.ndarray:
    """Thumbnails with selection labels (diagnostic, JPEG). thumbs: (gray uint8, label, selected)."""
    tiles = []
    for img, label, selected in thumbs:
        h, w = img.shape
        th = max(1, int(round(h * tw / w)))
        t = cv2.cvtColor(cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
        bar = np.full((44, tw, 3), (40, 140, 40) if selected else (60, 60, 160), np.uint8)
        for k, line in enumerate(label.split("\n")[:2]):
            cv2.putText(bar, line[:52], (6, 17 + 18 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
        tiles.append(np.vstack([bar, t]))
    th = max(t.shape[0] for t in tiles)
    tiles = [np.vstack([t, np.zeros((th - t.shape[0], tw, 3), np.uint8)]) for t in tiles]
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    return np.vstack(rows)


def readme(summary: dict) -> str:
    s = summary
    lines = [
        "# IRIS Fusion run package",
        "",
        "**Source-derived inspection images with exact per-pixel provenance. Not a certified physical layout.**",
        "",
        f"Input: `{s['input_name']}` (SHA-256 `{s['input_sha256'][:16]}…`), {s['presented_frames']} presented frames "
        f"(reported {s['reported_frames']}).",
        f"Reference: frame {s['reference_ordinal']}. Selected sources: {len(s['selected_ordinals'])} "
        f"({', '.join(map(str, s['selected_ordinals']))}). Output field: {s['geometry']}.",
        "",
        "## Status (separate axes; never a single 'verified chip' claim)",
        f"- job: **{s['job_status']}** · source verification: **{s['source_verification']}** · alignment: **{s['alignment_status']}** "
        f"· selection: **{s['selection_status']}**",
        f"- Locally validated sources: {s['validated']}; globally inferred only: {s['inferred']}; excluded: {s['excluded']}.",
        f"- Supported area {s['supported_coverage']:.0%}, validated support {s['validated_coverage']:.0%} of the ROI.",
        *([f"- ROI review suggested: {'; '.join(s['roi']['reasons'])} (alternatives in `decisions.json`)."]
          if s.get("roi", {}).get("review_suggested") else []),
        *([f"- Strong defocus change suspected in frames {s['acquisition']['defocus_suspected']} (focus below 0.6 x the median "
           "of the usable frames; report only, see `provenance/selection_report.json`)."]
          if s.get("acquisition", {}).get("defocus_suspected") else []),
        *([f"- Interlacing suspected in frames {s['acquisition']['interlace_suspected']} (rows alternate between fields; report "
           "only). Interlaced fields captured at different moments are not a single observation."]
          if s.get("acquisition", {}).get("interlace_suspected") else []),
        *([f"- Another source shows localized fine detail the chosen source lacks in {s['localized_alternative_fraction']:.1%} of "
           "the output (`maps/localized_alternative.png`): compare the sources there."]
          if s.get("localized_alternative_fraction") else []),
        "",
        "## What the images are",
        "- `images/reference_source.png`: the reference frame's decoded samples on the output field (Recorded source view).",
        "- `images/consensus_source.png`: per pixel, the lower observed median of the eligible observations; every valid pixel is "
        "one unchanged decoded sample named in `maps/consensus_source_slot.npy`. It reduces isolated variations but can suppress "
        "features seen under only a few lighting conditions and can combine appearances never jointly visible.",
        "- `images/best_region_source.png`: per pixel, one unchanged decoded sample from the locally selected source "
        "(`maps/composite_source_slot.npy`). Source switches are processing transitions, not chip edges "
        "(`maps/composite_source_boundaries.png`).",
        *([f"- `images/group_consensus_g<N>.png`: supplementary appearance-group consensus views for groups "
           f"{', '.join(str(v['group']) for v in s.get('appearance_group_views', []))}: the same observed-median rule over "
           "only the sources of one appearance group (similar lighting), so features seen under that lighting are not "
           "outvoted by other lighting. They never replace the main consensus."] if s.get("appearance_group_views") else []),
        "",
        "## Limitations you must keep in mind",
        "- Geometry is stated at the integer-pixel level. Under changing illumination sub-pixel offsets are not identifiable; "
        f"estimator disagreement in this run: median {s['median_disagreement']:.2f} px, max {s['max_disagreement']:.2f} px.",
        "- Where the number of contributing observations changes, the consensus can step "
        "(`maps/consensus_support_boundaries.png`). For even counts the lower observed median is used, which is systematically "
        "darker than the upper one.",
        "- Seams between sources can show brightness steps and line jogs of about a pixel (`provenance/seams.json`).",
        "- Alignment residuals measure apparent-image consistency, not independent metrology: changing reflectance can move an "
        "apparent edge, so high-contrast features can still disagree between lighting states. Residuals measured with the same "
        "estimator family share its biases; only synthetic known-shift tests establish accuracy.",
        "- Inferred sources were globally registered but could not be locally validated under their illumination.",
        "- 'Validated' means consistent at the scale of the 256-px validation grid: displaced regions smaller than about "
        "384 px may go undetected, so it does not rule out smaller local deformation.",
        "- Samples are decoded grayscale from a compressed video, not sensor RAW; compression artifacts persist.",
        "- Diagnostic maps are scores and counts, not confidence that a structure is real.",
        "",
        ("Verify: `iris-cli verify --run <this folder> --scope canonical` (or `--scope original` with the embedded movie)."
         if s.get("original_embedded", True) else
         "Verify: `iris-cli verify --run <this folder> --scope canonical`. The original movie is NOT embedded "
         "(`original_embedded=false` in `manifest.json`, with its SHA-256): verification against the original container "
         "requires that file, `--scope original --movie <file>`."),
    ]
    return "\n".join(lines) + "\n"
