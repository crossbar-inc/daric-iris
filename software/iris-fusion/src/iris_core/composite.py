"""Best-region source assignment: deterministic ICM over cell labels, no pixel blending (r3 §12.3–§12.5; IRIS-015).

Energy:  E(labels) = sum_c -Q(label_c, c) + lambda * sum_(c,d) [label_c != label_d] * seam(c, d, label_c, label_d)
seam = min(1, mean |cell-mean difference of the two sources on both cells| / 0.15). It is a bounded processing-
transition cost that discourages gratuitous source switching. ICM is a local heuristic, not a global optimum.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from .models import INVALID_SLOT, OutputGeometry

Rect = tuple[int, int, int, int]


@dataclasses.dataclass
class AssignmentResult:
    labels: np.ndarray            # (ny, nx) index into slots, -1 = no eligible source
    slot_map: np.ndarray          # (H, W) uint16 per-pixel source slot (65535 invalid)
    margin: np.ndarray            # (H, W) float32 Q(winner) - Q(runner-up); NaN with < 2 eligible
    single_source: np.ndarray     # (H, W) bool: only one eligible source in the cell
    selected_quality: np.ndarray  # (H, W) float32 Q of the supplying source in its cell; NaN where invalid or unscored
    log: dict


def _seam(mean: np.ndarray, c: tuple[int, int], d: tuple[int, int], l1: int, l2: int) -> float:
    diff = 0.5 * (abs(float(mean[l1][c] - mean[l2][c])) + abs(float(mean[l1][d] - mean[l2][d])))
    return min(1.0, diff / 0.15)


def assign(q: np.ndarray, slots: list[int], cell_mean: np.ndarray, reference_index: int | None,
           noise_uncharacterized: np.ndarray, lam: float = 0.08, sweeps: int = 5, topk: int = 4,
           conservative_margin: float = 0.10, min_region_cells: int = 4, island_keep_margin: float = 0.15) -> tuple[np.ndarray, dict]:
    n, ny, nx = q.shape
    eligible = np.isfinite(q)
    order = np.argsort(-np.where(eligible, q, -1e9), axis=0, kind="stable")  # ties -> lower index (earlier ordinal)
    labels = np.where(eligible.any(axis=0), order[0], -1).astype(np.int32)
    conservative = 0
    if reference_index is not None:
        # r3 §12.2 noise-uncharacterised branch: do not displace the reference on high-frequency energy alone.
        ref_q = np.where(eligible[reference_index], q[reference_index], 0.0)
        best_q = np.where(labels >= 0, np.take_along_axis(np.where(eligible, q, 0.0), np.maximum(labels, 0)[None], 0)[0], 0.0)
        keep_ref = noise_uncharacterized & eligible[reference_index] & (best_q - ref_q < conservative_margin) & (labels >= 0)
        conservative = int(keep_ref.sum())
        labels = np.where(keep_ref, reference_index, labels)

    def local_energy(y: int, x: int, lab: int) -> float:
        e = -float(q[lab, y, x])
        for yy, xx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
            if 0 <= yy < ny and 0 <= xx < nx:
                other = int(labels[yy, xx])
                if other >= 0 and other != lab:
                    e += lam * _seam(cell_mean, (y, x), (yy, xx), lab, other)
        return e

    def total() -> float:
        t = 0.0
        for y in range(ny):
            for x in range(nx):
                lab = int(labels[y, x])
                if lab < 0:
                    continue
                t -= float(q[lab, y, x])
                for yy, xx in ((y + 1, x), (y, x + 1)):
                    if yy < ny and xx < nx and labels[yy, xx] >= 0 and labels[yy, xx] != lab:
                        t += lam * _seam(cell_mean, (y, x), (yy, xx), lab, int(labels[yy, xx]))
        return t

    e0 = total()
    changes_per_sweep = []
    for sweep in range(sweeps):
        changed = 0
        ys = range(ny) if sweep % 2 == 0 else range(ny - 1, -1, -1)
        for y in ys:
            xs = range(nx) if sweep % 2 == 0 else range(nx - 1, -1, -1)
            for x in xs:
                cur = int(labels[y, x])
                if cur < 0:
                    continue
                cands = {int(v) for v in order[:topk, y, x] if eligible[v, y, x]}
                for yy, xx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                    if 0 <= yy < ny and 0 <= xx < nx and labels[yy, xx] >= 0 and eligible[labels[yy, xx], y, x]:
                        cands.add(int(labels[yy, xx]))
                best_l, best_e = cur, local_energy(y, x, cur)
                for lab in sorted(cands):
                    e = local_energy(y, x, lab)
                    if e < best_e - 1e-9:
                        best_l, best_e = lab, e
                if best_l != cur:
                    labels[y, x] = best_l
                    changed += 1
        changes_per_sweep.append(changed)
        if changed == 0:
            break
    e_icm = total()  # ICM alone never increases the energy (T24); island merging may trade energy for coherence
    islands = remove_islands(labels, q, min_cells=min_region_cells, keep_margin=island_keep_margin)
    e1 = total()
    return labels, {"energy_before": round(e0, 6), "energy_after_icm": round(e_icm, 6), "energy_after": round(e1, 6),
                    "sweeps": len(changes_per_sweep),
                    "changes_per_sweep": changes_per_sweep, "lambda": lam, "candidates_per_cell": topk,
                    "conservative_reference_cells": conservative, "islands_merged": islands,
                    "min_region_cells": min_region_cells, "island_keep_margin": island_keep_margin,
                    "method": "deterministic ICM (local heuristic) + small-island merge"}


def remove_islands(labels: np.ndarray, q: np.ndarray, min_cells: int, keep_margin: float, max_passes: int = 4) -> int:
    """Merge label components smaller than ``min_cells`` into an adjacent eligible label, unless the island's mean
    quality advantage over that label is at least ``keep_margin`` (r3 §12.3 "avoid salt-and-pepper labels", §12.4 "do not
    remove meaningful single-light regions"). Deterministic: smallest components first, ties by position."""
    import cv2

    ny, nx = labels.shape
    eligible = np.isfinite(q)
    merged = 0
    for _ in range(max_passes):
        changed = False
        comps = []
        for lab in sorted(int(v) for v in np.unique(labels) if v >= 0):
            n, cc = cv2.connectedComponents((labels == lab).astype(np.uint8), connectivity=4)
            for k in range(1, n):
                cells = np.argwhere(cc == k)
                if len(cells) < min_cells:
                    comps.append((len(cells), int(cells[0][0]) * nx + int(cells[0][1]), lab, cells))
        for _, _, lab, cells in sorted(comps, key=lambda t: (t[0], t[1])):
            if not np.all(labels[cells[:, 0], cells[:, 1]] == lab):
                continue  # already changed by an earlier merge in this pass
            neigh: set[int] = set()
            for y, x in cells:
                for yy, xx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                    if 0 <= yy < ny and 0 <= xx < nx and labels[yy, xx] >= 0 and labels[yy, xx] != lab:
                        neigh.add(int(labels[yy, xx]))
            best, best_adv = None, None
            for l2 in sorted(neigh):
                if not np.all(eligible[l2, cells[:, 0], cells[:, 1]]):
                    continue
                adv = float(np.mean(q[lab, cells[:, 0], cells[:, 1]] - q[l2, cells[:, 0], cells[:, 1]]))
                if best_adv is None or adv < best_adv:
                    best, best_adv = l2, adv
            if best is not None and best_adv < keep_margin:
                labels[cells[:, 0], cells[:, 1]] = best
                merged += 1
                changed = True
        if not changed:
            break
    return merged


def localized_alternatives(labels: np.ndarray, fine: np.ndarray, eligible: np.ndarray, ratio: float = 5.0,
                           local: float = 4.0, floor: float = 6.0 / 255.0) -> np.ndarray:
    """(ny, nx) True where a non-chosen eligible source shows strongly localized fine detail that the contextual
    score cannot see (r3 §12.4, T23). The chosen source is NOT changed; the cell is flagged for comparison.

    ``fine`` is (n, ny, nx, S, S): mean |DoG(1,4)| per sub-block. A sub-block of source i triggers when its energy is
    >= ``ratio`` x the chosen source's in the same sub-block, >= ``local`` x its own median sub-block in that cell
    (localized, not uniform texture or noise) and >= ``floor`` (6 DN in [0, 1] units). Calibrated on the supplied
    movie so the flag stays informative: (2, 2, 2 DN) flagged 40 % of the output, (5, 4, 6 DN) flags 6 %."""
    n, ny, nx = fine.shape[:3]
    lab = np.maximum(labels, 0)
    chosen = np.take_along_axis(fine, lab[None, :, :, None, None], 0)[0]
    flag = np.zeros((ny, nx), bool)
    for i in range(n):
        f = fine[i]
        med = np.median(f.reshape(ny, nx, -1), axis=2)[:, :, None, None]
        hit = ((f >= ratio * chosen) & (f >= local * med) & (f >= floor)).any(axis=(2, 3))
        flag |= hit & eligible[i] & (labels != i) & (labels >= 0)
    return flag


def expand_to_pixels(labels: np.ndarray, q: np.ndarray, slots: list[int], frames, geometry: OutputGeometry,
                     offsets: dict[int, tuple[int, int]], excluded: dict[int, list[Rect]], cell: int,
                     reference_index: int | None) -> AssignmentResult:
    """Per-pixel source slots from cell labels, with per-pixel eligibility fallback (raster bounds, local
    contradictions): next-best label of the cell, then the reference, else invalid. Never extrapolated."""
    h, w = geometry.height, geometry.width
    ny, nx = labels.shape
    n = len(slots)
    shapes = [frames.frame(s).shape for s in slots]

    def ok_block(i: int, y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
        """Source coordinates inside the raster and outside local contradictions (rectangle arithmetic only)."""
        dx, dy = offsets[slots[i]]
        hs, ws = shapes[i]
        ys = geometry.origin_y + np.arange(y0, y1) + dy
        xs = geometry.origin_x + np.arange(x0, x1) + dx
        m = ((ys >= 0) & (ys < hs))[:, None] & ((xs >= 0) & (xs < ws))[None, :]
        for ex0, ey0, ex1, ey1 in excluded.get(slots[i], []):
            m[max(0, ey0 - y0):max(0, ey1 - y0), max(0, ex0 - x0):max(0, ex1 - x0)] = False
        return m

    order = np.argsort(-np.where(np.isfinite(q), q, -1e9), axis=0, kind="stable")
    slot_map = np.full((h, w), INVALID_SLOT, np.uint16)
    fallback_px = 0
    for cy in range(ny):
        for cx in range(nx):
            y0, y1, x0, x1 = cy * cell, min(h, (cy + 1) * cell), cx * cell, min(w, (cx + 1) * cell)
            ranked = [int(v) for v in order[:, cy, cx] if np.isfinite(q[v, cy, cx])]
            first = int(labels[cy, cx])
            cands = ([first] if first >= 0 else []) + [v for v in ranked if v != first]
            if reference_index is not None and reference_index not in cands:
                cands.append(reference_index)
            remaining = np.ones((y1 - y0, x1 - x0), dtype=bool)
            block = slot_map[y0:y1, x0:x1]
            for k, i in enumerate(cands):
                okb = ok_block(i, y0, y1, x0, x1) & remaining
                if okb.any():
                    block[okb] = slots[i]
                    if k:
                        fallback_px += int(okb.sum())
                    remaining &= ~okb
                if not remaining.any():
                    break
    qs = np.where(np.isfinite(q), q, -np.inf)
    srt = np.sort(qs, axis=0)
    if n > 1:
        with np.errstate(invalid="ignore"):
            cell_margin = np.where(np.isfinite(srt[-2]), srt[-1] - srt[-2], np.nan)
    else:  # a single source has no runner-up: the margin is undefined, never a number
        cell_margin = np.full(srt.shape[1:], np.nan)
    margin = np.repeat(np.repeat(cell_margin.astype(np.float32), cell, axis=0), cell, axis=1)[:h, :w]
    single = np.repeat(np.repeat(np.isfinite(q).sum(axis=0) == 1, cell, axis=0), cell, axis=1)[:h, :w]
    # r3 §12.5 "selected quality": Q of the source that actually supplies each pixel (after per-pixel fallback), on the
    # bounded quality scale. NaN where no valid sample, or where the supplier has no score in that cell (reference fallback).
    index_of = np.full(INVALID_SLOT + 1, -1, np.int32)
    index_of[np.asarray(slots, np.int64)] = np.arange(n, dtype=np.int32)
    pix = index_of[slot_map]
    yy, xx = np.nonzero(pix >= 0)
    vals = q[pix[yy, xx], yy // cell, xx // cell].astype(np.float32)
    selected_quality = np.full((h, w), np.nan, np.float32)
    selected_quality[yy, xx] = np.where(np.isfinite(vals), vals, np.float32(np.nan))
    return AssignmentResult(labels, slot_map, margin, single & (slot_map != INVALID_SLOT), selected_quality,
                            {"fallback_pixels": fallback_px, "invalid_pixels": int(np.sum(slot_map == INVALID_SLOT))})
