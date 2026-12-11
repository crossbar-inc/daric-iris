"""Frame screening, appearance groups, candidate reservoir, stable scene and inclusive ROI (r3 §7.3, §7.5, §8.1–§8.2;
IRIS-009/010). All decisions are made from content; nothing depends on file names, hashes or fixed indices (I11)."""

from __future__ import annotations

import dataclasses

import cv2
import numpy as np

from .ingest import CELLS, FrameIndexEntry
from .registration import phase_correlate


@dataclasses.dataclass
class Screening:
    usable: dict[int, bool]
    reasons: dict[int, str]


ABS_STRUCTURE_FLOOR = 0.5 / 255.0  # pass-1 structure cell, [0,1] units; lit reference-movie frames peak at 14-22 DN


def screen_frames(entries: list[FrameIndexEntry], uniform_frac: float = 0.6, useful_rel: float = 0.5,
                  min_useful_cells: int = 2, meaningful_rel: float = 0.1, abs_floor: float = ABS_STRUCTURE_FLOOR) -> Screening:
    """Reject only frames that are near-uniform (mostly at the low or high digital level) AND lack usable
    structure across the field (r3 §7.3). A dark frame keeps its candidacy when it carries a localized useful
    feature: >= ``min_useful_cells`` cells where its structure reaches ``useful_rel`` of the best structure for that
    cell AND is meaningful in absolute terms (>= ``meaningful_rel`` of the image's median best-cell structure).
    Without the absolute floor, cells where every frame is flat would count as "useful" for a black frame.
    Relative tests cannot see a recording that is featureless throughout, so a frame whose best structure cell is
    below ``abs_floor`` (0.5 DN of band-pass spread) is rejected as featureless at any brightness (T22)."""
    S = np.stack([e.structure_cells for e in entries])
    best = np.maximum(S.max(axis=0), 1e-9)
    floor = max(meaningful_rel * float(np.median(best)), abs_floor)
    usable, reasons = {}, {}
    for e in entries:
        if e.duplicate_of is not None:
            usable[e.ordinal], reasons[e.ordinal] = False, f"exact duplicate of frame {e.duplicate_of} (collapsed; ordinal link kept)"
            continue
        if float(e.structure_cells.max()) < abs_floor:
            usable[e.ordinal], reasons[e.ordinal] = False, "featureless field (no band-pass structure above 0.5 DN anywhere)"
            continue
        useful_cells = int((((e.structure_cells / best) >= useful_rel) & (e.structure_cells >= floor)).sum())
        uniform = e.low_frac >= uniform_frac or e.high_frac >= uniform_frac
        if uniform and useful_cells < min_useful_cells:
            level = "dark" if e.low_frac >= uniform_frac else "bright"
            usable[e.ordinal] = False
            reasons[e.ordinal] = f"uninformative {level} field (useful structure in {useful_cells} of {CELLS * CELLS} cells)"
        else:
            usable[e.ordinal], reasons[e.ordinal] = True, ""
    return Screening(usable, reasons)


DEFOCUS_REL = 0.6        # focus below 0.6 x the median of the usable frames (supplied movie: >= 0.85; blur sigma 1.5: 0.59)
COMB_RATIO = 1.5         # row/column alternation (supplied movie: <= 1.08; interlaced fields 1 px apart: 1.61)
COMB_FLOOR_DN = 1.0      # alternation energy floor: flat or dark frames are not judged
COARSE_FLOOR_DN = 0.5    # structure floor for judging focus


def acquisition_checks(entries: list[FrameIndexEntry], usable: dict[int, bool]) -> dict:
    """Detect and report strong defocus changes and interlacing (r3 §2.1). Report-only: no decision uses them."""
    focus = {e.ordinal: e.focus for e in entries
             if usable.get(e.ordinal) and e.focus is not None and e.coarse_dn >= COARSE_FLOOR_DN}
    med = float(np.median(list(focus.values()))) if focus else None
    frames = {}
    for e in entries:
        rel = round(focus[e.ordinal] / med, 4) if med and e.ordinal in focus else None
        comb = round(float(e.comb), 4) if e.comb is not None else None
        frames[e.ordinal] = {"focus_index": rel, "defocus_suspected": rel is not None and rel < DEFOCUS_REL,
                             "comb_ratio": comb,
                             "interlace_suspected": comb is not None and e.comb_level_dn >= COMB_FLOOR_DN and comb >= COMB_RATIO}
    return {"frames": frames,
            "defocus_suspected": [o for o, f in frames.items() if f["defocus_suspected"]],
            "interlace_suspected": [o for o, f in frames.items() if f["interlace_suspected"]],
            "rules": {"focus_index": "(|DoG(1,2)| / |DoG(2,8)|) / median over usable frames on 2x2 native 512-px tiles; "
                                     f"defocus suspected below {DEFOCUS_REL}",
                      "comb_ratio": "row-alternation / column-alternation energy; interlacing suspected at or above "
                                    f"{COMB_RATIO} with at least {COMB_FLOOR_DN} DN of alternation",
                      "use": "report only; no selection, registration or rendering decision uses these flags"}}


def pair_similarity(a: FrameIndexEntry, b: FrameIndexEntry) -> float:
    """Shift-tolerant appearance similarity: correlation of normalised DoG thumbnails after PC alignment."""
    if a.descriptor.shape != b.descriptor.shape:
        return 0.0
    res, _ = phase_correlate(a.descriptor, b.descriptor, band=None)
    dx, dy = int(round(res.shift[0])), int(round(res.shift[1]))
    m = np.float32([[1, 0, dx], [0, 1, dy]])
    bb = cv2.warpAffine(b.descriptor, m, b.descriptor.shape[::-1], flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
    return float(np.mean(a.descriptor * bb))


def descriptor_similarity(entries: list[FrameIndexEntry]) -> dict[tuple[int, int], float]:
    """Pairwise ``pair_similarity`` (both directions)."""
    out = {}
    for i, a in enumerate(entries):
        for b in entries[i + 1:]:
            out[(a.ordinal, b.ordinal)] = out[(b.ordinal, a.ordinal)] = pair_similarity(a, b)
    return out


REPRESENTATIVES_MAX = 160  # scene/appearance analysis is exact up to this many usable frames


def representatives(ordinals: list[int], max_n: int = REPRESENTATIVES_MAX) -> list[int]:
    """All frames when few; otherwise a temporally stratified subset in decode order (r3 §6.2: every frame is screened
    cheaply, detailed pairwise work is bounded). Deterministic."""
    if len(ordinals) <= max_n:
        return list(ordinals)
    idx = np.unique(np.round(np.linspace(0, len(ordinals) - 1, max_n)).astype(int))
    return [ordinals[i] for i in idx]


def nearest_representative(entries: dict[int, FrameIndexEntry], others: list[int], reps: list[int], k: int = 4) -> dict[int, int]:
    """Each non-representative frame -> the most similar of its ``k`` nearest representatives in decode order
    (ties -> the earlier representative). Linear in the number of frames."""
    import bisect

    out = {}
    for o in others:
        i = bisect.bisect_left(reps, o)
        near = reps[max(0, i - k // 2): min(len(reps), i + (k - k // 2))] or reps[:1]
        out[o] = max(near, key=lambda r: (pair_similarity(entries[o], entries[r]), -r))
    return out


def appearance_groups(ordinals: list[int], sim: dict[tuple[int, int], float], threshold: float = 0.93) -> dict[int, int]:
    """Deterministic average-linkage agglomeration. Labels are 'appearance groups', not physical light directions.

    Merge rule: repeatedly merge the pair of clusters with the highest mean member-pair similarity, if it exceeds
    ``threshold``; ties go to the first pair in (i, j) order of the current cluster list. Cluster similarity sums are
    kept in a matrix (Lance-Williams update for average linkage), so each merge costs O(k^2) array work."""
    order = sorted(ordinals)
    n = len(order)
    if n == 0:
        return {}
    sums = np.array([[sim[(a, b)] if a != b else 0.0 for b in order] for a in order], dtype=np.float64)
    sizes = np.ones(n)
    clusters = [[o] for o in order]
    alive = list(range(n))
    while len(alive) > 1:
        idx = np.array(alive)
        # quantised (1e-9) so summation order cannot change a decision or a tie (r3 §16.2)
        avg = np.round(sums[np.ix_(idx, idx)] / np.outer(sizes[idx], sizes[idx]), 9)
        iu, ju = np.triu_indices(len(alive), 1)
        vals = avg[iu, ju]
        p = int(np.argmax(vals))  # first maximum in row-major (i, j) order
        if not vals[p] > threshold:
            break
        ci, cj = alive[iu[p]], alive[ju[p]]
        sums[ci, :] += sums[cj, :]
        sums[:, ci] += sums[:, cj]
        sizes[ci] += sizes[cj]
        clusters[ci] = sorted(clusters[ci] + clusters[cj])
        del alive[ju[p]]
    final = sorted((clusters[c] for c in alive), key=lambda c: c[0])
    return {o: g for g, c in enumerate(final) for o in c}


def scene_components(ordinals: list[int], sim: dict[tuple[int, int], float], link: float = 0.5) -> list[list[int]]:
    """Stable-scene components by shift-tolerant appearance overlap; brightness alone never splits a scene (r3 §8.1)."""
    parent = {o: o for o in ordinals}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a in ordinals:
        for b in ordinals:
            if a < b and sim.get((a, b), 0.0) >= link:
                parent[find(b)] = find(a)
    comps: dict[int, list[int]] = {}
    for o in ordinals:
        comps.setdefault(find(o), []).append(o)
    return sorted((sorted(c) for c in comps.values()), key=lambda c: (-len(c), c[0]))


def reservoir(entries: list[FrameIndexEntry], usable: dict[int, bool], groups: dict[int, int],
              budget: int, per_group: int = 3) -> tuple[list[int], dict[int, str]]:
    """Bounded candidate reservoir with three quotas (r3 §7.5). The budget is a cap, not a target.

    - Local utility: the best-structure frame of every coarse cell.
    - Appearance diversity: up to ``per_group`` examples per appearance group (best structure, spread over time),
      so repeated observations of a lighting state are available to the consensus.
    - Temporal coverage: budget // 6 frames evenly spaced over the recording.

    No single global ranking fills the reservoir. Recordings within the budget keep every usable frame. When the quotas
    together exceed the budget, the cut follows quota priority (cell bests, then group examples rank by rank, groups
    in a temporally spread order), never decode order: a cap limits computation, not the end of the movie (r3 §6.2)."""
    cand = [e for e in entries if usable.get(e.ordinal)]
    if len(cand) <= budget:
        return sorted(e.ordinal for e in cand), {e.ordinal: "retained (within budget)" for e in cand}
    why: dict[int, str] = {}  # insertion order is the priority order
    S = np.stack([e.structure_cells for e in cand])
    for cell in range(S.shape[1] * S.shape[2]):
        o = cand[int(np.argmax(S[:, cell // S.shape[2], cell % S.shape[2]]))].ordinal
        why.setdefault(o, f"best structure for coarse cell {cell}")
    examples: dict[int, list[FrameIndexEntry]] = {}
    for g in sorted(set(groups.get(e.ordinal, -1) for e in cand)):
        members = sorted((e for e in cand if groups.get(e.ordinal, -1) == g), key=lambda e: e.ordinal)
        thirds = np.array_split(np.arange(len(members)), min(per_group, len(members)))
        # best example in each temporal third of the group
        examples[g] = [max((members[i] for i in part), key=lambda e: (float(np.median(e.structure_cells)), -e.ordinal))
                       for part in thirds]
    for rank in range(per_group):
        tier = sorted((ex[rank].ordinal, g) for g, ex in examples.items() if rank < len(ex))
        for i in spread_order(len(tier)):
            why.setdefault(tier[i][0], f"example of appearance group {tier[i][1]}")
    times = sorted(cand, key=lambda e: e.ordinal)
    k = max(1, min(budget // 6, budget - len(why)))
    for i in np.linspace(0, len(times) - 1, min(k, len(times))).astype(int):
        if len(why) >= budget:
            break
        why.setdefault(times[i].ordinal, "temporal coverage")
    keep = sorted(list(why)[:budget])
    return keep, {o: why[o] for o in keep}


def spread_order(n: int) -> list[int]:
    """0..n-1 ordered so that every prefix is spread evenly over the range (van der Corput order)."""
    out: list[int] = []
    seen: set[int] = set()
    k = 0
    while len(out) < n:
        x, f, i = 0.0, 0.5, k
        while i:
            if i & 1:
                x += f
            i >>= 1
            f /= 2
        p = int(x * n)
        if p not in seen:
            seen.add(p)
            out.append(p)
        k += 1
    return out


@dataclasses.dataclass
class ROIProposal:
    rect: tuple[int, int, int, int]       # x0, y0, x1, y1 (half-open) in the native raster
    kind: str                              # "object_box" | "full_field"
    confidence: str                        # "high" | "low"
    reasons: list[str]
    alternatives: list[dict]
    review_suggested: bool = False         # T18: comparable alternatives exist; the operator may restrict the ROI


def _is_object(c: dict) -> bool:
    """A compact, contrasting component that is not the surround (touching three or four field edges)."""
    return c["fill"] >= 0.6 and c["contrast"] >= 1.0 and c["touches_edges"] <= 2


def _box_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union else 0.0


def propose_roi(proxies: list[np.ndarray], scale: tuple[float, float], native_hw: tuple[int, int],
                margin_frac: float = 0.03) -> ROIProposal:
    """Inclusive ROI: the dominant compact object separated from its surround in the median of useful frames,
    with a margin; otherwise the full field. Never tightened to improve metrics (r3 §8.2)."""
    H, W = native_hw
    full = (0, 0, W, H)
    alts = [{"kind": "full_field", "rect": list(full)}]
    med = np.median(np.stack(proxies), axis=0).astype(np.float32)
    m8 = np.clip(med * 255, 0, 255).astype(np.uint8)
    thr, bin_ = cv2.threshold(cv2.GaussianBlur(m8, (0, 0), 3), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    h, w = m8.shape
    cands: list[dict] = []
    for pol_id, polarity in enumerate((bin_, 255 - bin_)):
        # Opening scale tied to the minimum object size (>= 10% of the area, hence >~30% of a side): thin traces
        # touching a compact object are detached without eroding the object itself.
        k = max(3, int(round(min(h, w) * 0.05)) | 1)
        kernel = np.ones((k, k), np.uint8)
        clean = cv2.morphologyEx(cv2.morphologyEx(polarity, cv2.MORPH_OPEN, kernel), cv2.MORPH_CLOSE, kernel)
        n, lab, stats, cents = cv2.connectedComponentsWithStats(clean)
        for i in range(1, n):
            x, y, bw, bh, area = stats[i]
            frac = area / (h * w)
            if not 0.10 <= frac <= 0.90:
                continue
            dist = float(np.hypot(cents[i][0] - w / 2, cents[i][1] - h / 2)) / np.hypot(w / 2, h / 2)
            fill = area / max(1, bw * bh)
            inside, outside = med[lab == i], med[lab != i]
            contrast = abs(float(inside.mean()) - float(outside.mean())) / (np.sqrt(0.5 * (inside.var() + outside.var())) + 1e-6)
            touch = int(x == 0) + int(y == 0) + int(x + bw == w) + int(y + bh == h)
            cand = dict(rect_proxy=(int(x), int(y), int(x + bw), int(y + bh)), polarity=pol_id, area_frac=round(frac, 3),
                        center_dist=round(dist, 3),
                        fill=round(float(fill), 3), contrast=round(contrast, 3), touches_edges=touch)
            cands.append(cand)
    cands.sort(key=lambda c: (not _is_object(c), c["center_dist"], -c["fill"], c["rect_proxy"]))
    best = cands[0] if cands else None
    if best is None:
        return ROIProposal(full, "full_field", "high", ["no dominant compact object; the full field is the inclusive ROI"], alts)
    mx, my = int(round(margin_frac * W)), int(round(margin_frac * H))

    def native(r: tuple[int, int, int, int]) -> tuple[int, int, int, int]:  # proxy box -> native box plus margin
        return (max(0, int(np.floor(r[0] * scale[0])) - mx), max(0, int(np.floor(r[1] * scale[1])) - my),
                min(W, int(np.ceil(r[2] * scale[0])) + mx), min(H, int(np.ceil(r[3] * scale[1])) + my))

    rect = native(best["rect_proxy"])
    alts.append({"kind": "object_box", "rect": list(rect), **{k: v for k, v in best.items() if k != "rect_proxy"}})
    reasons = [f"object/background separation contrast {best['contrast']:.2f}, fill {best['fill']:.2f}"]
    if best["touches_edges"]:
        reasons.append(f"the object touches {best['touches_edges']} field edge(s): it may extend beyond the recorded field")
    # T18: a second compact, well-separated object of comparable size makes any single box an arbitrary choice.
    # A rival has the chip's polarity (background strips beside a chip have the opposite one) and is not a border band.
    rivals = [c for c in cands[1:] if _is_object(c) and c["polarity"] == best["polarity"]
              and c["area_frac"] >= 0.5 * best["area_frac"] and _box_iou(c["rect_proxy"], best["rect_proxy"]) < 0.3]
    if _is_object(best) and rivals:
        for c in rivals:
            alts.append({"kind": "object_box", "rect": list(native(c["rect_proxy"])), **{k: v for k, v in c.items() if k != "rect_proxy"}})
        reasons.append(f"{len(rivals) + 1} comparable objects; none is chosen arbitrarily, so the full field is used. "
                       "Review the alternatives to restrict the ROI")
        return ROIProposal(full, "full_field", "low", reasons, alts, review_suggested=True)
    confident = _is_object(best) and best["center_dist"] <= 0.35
    if not confident:
        reasons.append("object box not confident; using the full field so no weakly visible structure is excluded")
        return ROIProposal(full, "full_field", "low", reasons, alts)
    return ROIProposal(rect, "object_box", "high", reasons, alts)
