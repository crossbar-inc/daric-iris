"""Local validation: reliable patches, appearance validation graph, loop closure (r3 §8.3, §9.4, §9.7; AUD-01; IRIS-014).

Rationale (audit EXP-06/07): under changing illumination a frame often cannot be validated against a differently lit
reference, but it validates well against similarly lit neighbours. Applied transforms stay DIRECT to the reference; a
path through the graph only CHECKS the direct estimate (loop closure). Loop closure cannot detect a common-mode bias,
which is why registration.py has a separate fixed-pattern-lock detector.
"""

from __future__ import annotations

import dataclasses
import math
import os
import threading
from pathlib import Path

import iris_native
import numpy as np

from .analysis import dog, to_float
from .registration import _band_mask, _hann, matched_band

Rect = tuple[int, int, int, int]


@dataclasses.dataclass(frozen=True)
class ValidationParams:
    """Patch reliability = unique peak (ambiguity < 0.8) AND peak SNR >= 8 AND peak inside the window AND spatial
    coherence (>= 2 of the 8 neighbouring patches agree within 0.75 px)."""

    patch: int = 256
    band: tuple[float, float] = (0.01, 0.25)
    patch_ambiguity_ratio: float = 0.8
    min_peak_snr: float = 8.0
    max_edge_fraction: float = 0.5     # reject peaks in the outer half of the correlation window
    coherence_px: float = 0.75
    min_coherent_neighbours: int = 2
    min_structure_over_noise: float = 2.0
    min_anchors: int = 6
    min_quadrants: int = 3
    median_residual_limit: float = 0.75
    p90_residual_limit: float = 1.25
    contradiction_residual: float = 2.0
    loop_closure_limit: float = 0.75
    max_path_edges: int = 4
    affine_deviation_limit: float = 1.0


DEFAULT_PARAMS = ValidationParams()  # frozen: safe to share as a default


@dataclasses.dataclass
class PatchResult:
    x: int
    y: int
    quadrant: int
    split: str            # "fit" or "holdout" (checkerboard)
    reliable: bool
    shift: tuple[float, float] | None
    residual: float | None
    reason: str = ""


@dataclasses.dataclass
class EdgeResult:
    a: int                          # frame ids (decoded ordinals) — validation happens in a's coordinates
    b: int
    t_ab: tuple[float, float]       # global reference(a) -> source(b) estimate used for the patch window
    patches: list[PatchResult]
    passed: bool = False
    weight: int = 0                 # reliable held-out anchors
    fit_median: tuple[float, float] | None = None   # E4 for this edge
    holdout_median_residual: float | None = None
    holdout_p90_residual: float | None = None
    affine_deviation_px: float | None = None
    contradictions: list[Rect] = dataclasses.field(default_factory=list)
    reasons: list[str] = dataclasses.field(default_factory=list)

    def summary(self) -> dict:
        rel = [p for p in self.patches if p.reliable]
        return {"a": self.a, "b": self.b, "t_ab": [round(self.t_ab[0], 4), round(self.t_ab[1], 4)], "passed": self.passed,
                "weight": self.weight, "patches": len(self.patches), "reliable": len(rel),
                "fit_reliable": sum(p.split == "fit" for p in rel), "holdout_reliable": sum(p.split == "holdout" for p in rel),
                "fit_quadrants": sorted({p.quadrant for p in rel if p.split == "fit"}),
                "holdout_quadrants": sorted({p.quadrant for p in rel if p.split == "holdout"}),
                "holdout_median_residual": self.holdout_median_residual, "holdout_p90_residual": self.holdout_p90_residual,
                "affine_deviation_px": self.affine_deviation_px, "contradictions": [list(r) for r in self.contradictions],
                "reasons": self.reasons}


def patch_grid(h: int, w: int, p: int) -> list[tuple[int, int, int, int]]:
    """(x, y, ix, iy) patch origins covering the frame with ~25% overlap."""
    def axis(n):
        k = max(2, int(math.ceil((n - p) / (0.75 * p))) + 1)
        return np.linspace(0, n - p, k).astype(int).tolist()
    xs, ys = axis(w), axis(h)
    return [(x, y, ix, iy) for iy, y in enumerate(ys) for ix, x in enumerate(xs)]


def fine_band(img: np.ndarray) -> np.ndarray:
    """Full-frame DoG(1,4) analysis image, computed once per frame and cropped per patch (stored as float16)."""
    return dog(to_float(img), 1.0, 4.0).astype(np.float16)


class BandCache:
    """Lazily computed per-frame DoG(1,4) maps shared by every edge that touches a frame (thread-safe).

    At most ``max_resident`` maps are kept (least recently used are evicted and recomputed on demand), which bounds
    memory for long recordings (VG-6: 16.6 MB per 4K map). Results do not depend on the bound. Edges are visited in
    sorted (u, v) order, so the maps that are reused are the reference's and the current u's; a small bound loses
    little (a reference trial sweeps every frame once, which no bound below the frame count could cache)."""

    DEFAULT_MAX_RESIDENT = 16
    BYTES_PER_PIXEL = 2  # float16 maps

    def __init__(self, frames: dict[int, np.ndarray], max_resident: int = DEFAULT_MAX_RESIDENT, slots=None,
                 spill_dir: str | Path | None = None):
        """``slots`` (concurrency.HeavySlots): computing a map is full-frame work and holds a slot (memory plan).
        ``spill_dir``: where ``path`` writes maps for worker processes (IRIS-037 P1.2)."""
        import threading
        from collections import OrderedDict

        self._frames = frames
        self._maps: OrderedDict[int, np.ndarray] = OrderedDict()
        self._lock = threading.Lock()
        self._max = max(2, int(max_resident))
        self._slots = slots
        self._spill = Path(spill_dir) if spill_dir is not None else None
        self._files: dict[int, Path] = {}
        self._file_locks: dict[int, threading.Lock] = {}

    def path(self, fid: int) -> Path:
        """The map of ``fid`` as a ``.npy`` file in the spill folder, written once (exactly ``fine_band``'s float16
        values) and then read by the worker processes; the map is not kept in this process."""
        with self._lock:
            done = self._files.get(fid)
            lock = self._file_locks.setdefault(fid, threading.Lock())
        if done is not None:
            return done
        with lock:
            if fid in self._files:
                return self._files[fid]
            if self._slots is not None:
                with self._slots.hold(priority=True):
                    m = fine_band(self._frames[fid])
            else:
                m = fine_band(self._frames[fid])
            self._spill.mkdir(parents=True, exist_ok=True)
            out = self._spill / f"band_{fid}.npy"
            tmp = out.with_name(out.name + ".tmp")
            with open(tmp, "wb") as f:
                np.save(f, m, allow_pickle=False)
            os.replace(tmp, out)
            with self._lock:
                self._files[fid] = out
            return out

    def get(self, fid: int) -> np.ndarray:
        with self._lock:
            m = self._maps.get(fid)
            if m is not None:
                self._maps.move_to_end(fid)
                return m
        if self._slots is not None:
            with self._slots.hold(priority=True):
                m = fine_band(self._frames[fid])
        else:
            m = fine_band(self._frames[fid])
        with self._lock:
            m = self._maps.setdefault(fid, m)
            self._maps.move_to_end(fid)
            while len(self._maps) > self._max:
                self._maps.popitem(last=False)
        return m


def validate_edge(img_a: np.ndarray, img_b: np.ndarray, a: int, b: int, t_ab: tuple[float, float],
                  noise_a: float | None, noise_b: float | None, params: ValidationParams = DEFAULT_PARAMS,
                  band_a: np.ndarray | None = None, band_b: np.ndarray | None = None) -> EdgeResult:
    """Patch protocol of r3 §8.3 between two canonical frames, in frame a's coordinates.

    ``band_a``/``band_b`` are optional precomputed full-frame DoG(1,4) maps (see BandCache). Each patch is scanned by
    the native kernel (``iris_native.scan_patches``, IRIS-039): crop at the patch and at its translated position, the
    structure floors (scaled mean absolute deviation), the mean-removed Hann-windowed spectra, the whitened
    band-limited cross-power and the peak analysis of its surface (registration's ``_peak_analysis``), with the same
    definitions as the Python it replaced; the reasons, spatial coherence and scoring follow here."""
    band_a = fine_band(img_a) if band_a is None else band_a
    band_b = fine_band(img_b) if band_b is None else band_b
    h, w = img_a.shape
    p = params.patch
    ix0, iy0 = int(round(t_ab[0])), int(round(t_ab[1]))
    band = matched_band(params.band, 1.0, 4.0)
    floor_a = params.min_structure_over_noise * (noise_a if noise_a else 1.0 / 255.0)
    floor_b = params.min_structure_over_noise * (noise_b if noise_b else 1.0 / 255.0)
    grid = patch_grid(h, w, p)
    codes, tx, ty, _peak, ratio, _lattice, snr, edge = iris_native.scan_patches(
        np.asarray(band_a, dtype=np.float16), np.asarray(band_b, dtype=np.float16),
        np.array([g[0] for g in grid], np.int64), np.array([g[1] for g in grid], np.int64), ix0, iy0,
        _hann(p, p), _band_mask(p, p, band[0], band[1]), float(floor_a), float(floor_b))
    patches: list[PatchResult] = []
    grid_pos: dict[tuple[int, int], int] = {}
    for i, (x, y, gx, gy) in enumerate(grid):
        quad = (0 if x + p / 2 < w / 2 else 1) + (0 if y + p / 2 < h / 2 else 2)
        split = "fit" if (gx + gy) % 2 == 0 else "holdout"
        grid_pos[(gx, gy)] = len(patches)
        if codes[i] == iris_native.OUTSIDE:
            patches.append(PatchResult(x, y, quad, split, False, None, None, "outside overlap"))
            continue
        if codes[i] == iris_native.LOW_STRUCTURE:
            patches.append(PatchResult(x, y, quad, split, False, None, None, "insufficient structure"))
            continue
        s1 = (ix0 + float(tx[i]), iy0 + float(ty[i]))
        reason = ("ambiguous peak" if ratio[i] >= params.patch_ambiguity_ratio else
                  "weak peak" if snr[i] < params.min_peak_snr else
                  "peak at window edge" if edge[i] > params.max_edge_fraction else "")
        patches.append(PatchResult(x, y, quad, split, not reason, s1, None, reason or "candidate"))
    # Spatial coherence: a candidate is reliable only if >= N grid neighbours (themselves candidates) agree with it.
    candidates = {k for k, i in grid_pos.items() if patches[i].reliable}
    for (gx, gy), i in grid_pos.items():
        pr = patches[i]
        if not pr.reliable:
            continue
        agree = sum(1 for dx in (-1, 0, 1) for dy in (-1, 0, 1)
                    if (dx or dy) and (gx + dx, gy + dy) in candidates
                    and math.hypot(patches[grid_pos[(gx + dx, gy + dy)]].shift[0] - pr.shift[0],
                                   patches[grid_pos[(gx + dx, gy + dy)]].shift[1] - pr.shift[1]) <= params.coherence_px)
        if agree >= params.min_coherent_neighbours:
            pr.reason = ""
            pr.residual = math.hypot(pr.shift[0] - t_ab[0], pr.shift[1] - t_ab[1])
        else:
            pr.reliable = False
            pr.reason = "spatially incoherent"
    return score_edge(EdgeResult(a, b, t_ab, patches), (h, w), params)


def score_edge(e: EdgeResult, shape: tuple[int, int], params: ValidationParams) -> EdgeResult:
    rel = [p for p in e.patches if p.reliable]
    fit = [p for p in rel if p.split == "fit"]
    hold = [p for p in rel if p.split == "holdout"]
    e.weight = len(hold)
    if fit:
        e.fit_median = (float(np.median([p.shift[0] for p in fit])), float(np.median([p.shift[1] for p in fit])))
    p_size = params.patch
    e.contradictions = [(p.x, p.y, p.x + p_size, p.y + p_size) for p in rel if p.residual > params.contradiction_residual]
    ok = True
    if len(fit) < params.min_anchors or len({p.quadrant for p in fit}) < params.min_quadrants:
        e.reasons.append(f"fitting anchors {len(fit)} in {len({p.quadrant for p in fit})} quadrants")
        ok = False
    if len(hold) < params.min_anchors or len({p.quadrant for p in hold}) < params.min_quadrants:
        e.reasons.append(f"held-out anchors {len(hold)} in {len({p.quadrant for p in hold})} quadrants")
        ok = False
    if hold:
        res = np.array([p.residual for p in hold])
        e.holdout_median_residual = round(float(np.median(res)), 4)
        e.holdout_p90_residual = round(float(np.percentile(res, 90)), 4)
        if e.holdout_median_residual > params.median_residual_limit or e.holdout_p90_residual > params.p90_residual_limit:
            e.reasons.append("held-out residuals above limits")
            ok = False
    if len(rel) >= 6 and len({p.quadrant for p in rel}) >= 3:
        e.affine_deviation_px = round(affine_deviation(rel, shape, params.patch), 4)
        if e.affine_deviation_px > params.affine_deviation_limit:
            e.reasons.append("patch shifts indicate rotation/scale/deformation (unsupported motion)")
            ok = False
    e.passed = ok
    return e


def affine_deviation(patches: list[PatchResult], shape: tuple[int, int], p: int) -> float:
    """Max deviation (px) over the frame corners of an affine displacement field from pure translation.

    Robust: patches farther than 2 px from the median shift (local contradictions, handled separately) are excluded
    before the least-squares fit, so a few outliers cannot fake rotation or scale."""
    med = np.median(np.array([q.shift for q in patches]), axis=0)
    inl = [q for q in patches if math.hypot(q.shift[0] - med[0], q.shift[1] - med[1]) <= 2.0]
    if len(inl) >= 6 and len({q.quadrant for q in inl}) >= 3:
        patches = inl
    cx = np.array([q.x + p / 2 for q in patches])
    cy = np.array([q.y + p / 2 for q in patches])
    A = np.stack([np.ones_like(cx), cx, cy], axis=1)
    sx = np.array([q.shift[0] for q in patches])
    sy = np.array([q.shift[1] for q in patches])
    coef_x, *_ = np.linalg.lstsq(A, sx, rcond=None)
    coef_y, *_ = np.linalg.lstsq(A, sy, rcond=None)
    h, w = shape
    corners = np.array([[1, 0, 0], [1, w, 0], [1, 0, h], [1, w, h]], dtype=float)
    fx, fy = corners @ coef_x, corners @ coef_y
    tx, ty = float(np.median(sx)), float(np.median(sy))
    return float(np.max(np.hypot(fx - tx, fy - ty)))


@dataclasses.dataclass
class GraphResult:
    edges: dict[tuple[int, int], EdgeResult]
    status: dict[int, str]                       # frame -> "reference" | "validated" | "inferred" | "ambiguous" | "rejected"
    paths: dict[int, list[int] | None]
    loop_closure: dict[int, float | None]
    contradictions: dict[int, list[Rect]]        # in reference/output-raster coordinates
    reasons: dict[int, list[str]]

    def to_json(self) -> dict:
        return {"edges": [e.summary() for e in self.edges.values()],
                "frames": {str(f): {"status": self.status[f], "path": self.paths.get(f), "loop_closure_px": self.loop_closure.get(f),
                                    "contradictions": [list(r) for r in self.contradictions.get(f, [])],
                                    "reasons": self.reasons.get(f, [])} for f in sorted(self.status)}}


def edge_shift(edges: dict[tuple[int, int], EdgeResult], u: int, v: int) -> tuple[float, float]:
    """MEASURED u->v shift of a stored edge (median of its reliable fitting anchors), in either direction.

    Loop closure must use this independent measurement, never the window estimate ``t_ab``: if ``t_ab`` were derived
    from the direct estimates, closure would be satisfied by construction (a circular check)."""
    e = edges[(u, v)] if (u, v) in edges else edges[(v, u)]
    s = e.fit_median if e.fit_median is not None else e.t_ab
    return s if (u, v) in edges else (-s[0], -s[1])


def widest_paths(reference: int, nodes: list[int], edges: dict[tuple[int, int], EdgeResult], max_edges: int) -> dict[int, list[int] | None]:
    """For every node, the path to the reference through PASSING edges maximising the minimum edge weight;
    ties -> fewer edges -> lexicographically smaller ordinals. Bounded depth; deterministic."""
    adj: dict[int, list[tuple[int, int]]] = {n: [] for n in nodes}
    for (u, v), e in edges.items():
        if e.passed and u in adj and v in adj:
            adj[u].append((v, e.weight))
            adj[v].append((u, e.weight))

    def better(c, d):  # higher bottleneck, then fewer edges, then lexicographically smaller path
        return d is None or (c[0], -(len(c[1]) - 1), [-x for x in c[1]]) > (d[0], -(len(d[1]) - 1), [-x for x in d[1]])

    # Exact-length dynamic programme: layer L only extends layer L-1, so no path exceeds max_edges.
    layer: dict[int, tuple[int, list[int]]] = {reference: (10 ** 9, [reference])}
    best: dict[int, tuple[int, list[int]]] = {}
    for _ in range(max_edges):
        nxt: dict[int, tuple[int, list[int]]] = {}
        for u in sorted(layer):
            bw, path = layer[u]
            for v, wgt in sorted(adj[u]):
                if v in path:
                    continue
                cand = (min(bw, wgt), [*path, v])
                if better(cand, nxt.get(v)):
                    nxt[v] = cand
        for v, cand in nxt.items():
            if v != reference and better(cand, best.get(v)):
                best[v] = cand
        layer = nxt
        if not layer:
            break
    out: dict[int, list[int] | None] = {}
    for n in nodes:
        if n == reference:
            out[n] = [reference]
        else:
            out[n] = list(reversed(best[n][1])) if n in best else None
    return out


def validate_graph(reference: int, frames: dict[int, np.ndarray], direct: dict[int, tuple[float, float]],
                   neighbours: dict[int, list[int]], noise: dict[int, float | None], global_status: dict[int, str],
                   params: ValidationParams = DEFAULT_PARAMS,
                   edge_cache: dict[tuple[int, int], EdgeResult] | None = None,
                   pair_estimate=None, cancel_check=None, band_cache: BandCache | None = None,
                   workers: int = 8, pair_prefetch=None, tick=None, edge_pool=None) -> GraphResult:
    """Build/extend the appearance validation graph and assign geometry status to every frame.

    ``direct``: frame -> direct reference->frame estimate (E1). ``neighbours``: frame -> appearance neighbours.
    ``global_status``: frame -> "ok" | "ambiguous" | "rejected" from the global gates.
    ``pair_estimate(u, v)`` returns the global u->v estimate for non-reference edges; edges are cached by (u, v).
    ``pair_prefetch(edges)``, if given, is told up front which pair estimates will be needed, so that they can be
    computed while the reference edges are validated. ``tick("edge")``, if given, is told of each validated edge
    (progress only). ``edge_pool`` (edge_pool.EdgePool), if given, does each edge's patch work in a worker process;
    the threads, their order and the bookkeeping here are unchanged, and so are the results.
    """
    edges = edge_cache if edge_cache is not None else {}
    nodes = sorted(f for f in frames if global_status.get(f, "ok") != "rejected")
    wanted: set[tuple[int, int]] = set()
    for f in nodes:
        if f == reference:
            continue
        wanted.add((reference, f))
        for n in neighbours.get(f, []):
            if n in nodes and n != f:
                wanted.add((min(f, n), max(f, n)))
    todo = [(u, v) for u, v in sorted(wanted) if (u, v) not in edges and (v, u) not in edges]
    bands = band_cache if band_cache is not None else BandCache(frames)

    def run(uv: tuple[int, int]) -> EdgeResult:
        if cancel_check is not None:
            cancel_check()
        u, v = uv
        if u == reference:
            t = direct[v]
        elif pair_estimate is not None:
            t = pair_estimate(u, v)
        else:
            t = (direct[v][0] - direct[u][0], direct[v][1] - direct[u][1])
        if edge_pool is not None:
            result = edge_pool.validate(u, v, t, noise.get(u), noise.get(v), params, bands.path(u), bands.path(v))
        else:
            result = validate_edge(frames[u], frames[v], u, v, t, noise.get(u), noise.get(v), params, bands.get(u),
                                   bands.get(v))
        if tick is not None:
            tick("edge")
        return result

    # Edges are independent; OpenCV releases the GIL in DFT/filters. Reference edges, which need no pair estimate,
    # are validated first; results are stored in sorted order whatever the execution order.
    from concurrent.futures import ThreadPoolExecutor

    if pair_prefetch is not None and pair_estimate is not None:
        pair_prefetch([uv for uv in todo if uv[0] != reference])
    order = sorted(todo, key=lambda uv: (uv[0] != reference, uv))
    with ThreadPoolExecutor(max_workers=max(1, min(8, workers))) as pool:
        results = dict(zip(order, pool.map(run, order), strict=True))
    for uv in todo:
        edges[uv] = results[uv]
    paths = widest_paths(reference, nodes, {k: e for k, e in edges.items() if k[0] in nodes and k[1] in nodes}, params.max_path_edges)
    status: dict[int, str] = {}
    closure: dict[int, float | None] = {}
    contra: dict[int, list[Rect]] = {}
    reasons: dict[int, list[str]] = {}
    for f in sorted(frames):
        reasons[f] = []
        g = global_status.get(f, "ok")
        if f == reference:
            status[f] = "reference"
            continue
        if g == "rejected":
            status[f] = "rejected"
            reasons[f].append("failed global registration gates")
            continue
        # Local contradictions from every edge touching f. Edge rects are in u's coordinates; map them to
        # reference coordinates (x_ref = x_u - direct[u]). On a neighbour edge the faulty frame is unknown, so both
        # endpoints are excluded locally (conservative). On a reference edge only f is affected.
        rects: list[Rect] = []
        for (u, v), e in edges.items():
            if f not in (u, v) or not e.contradictions:
                continue
            du = (0.0, 0.0) if u == reference else direct.get(u, (0.0, 0.0))
            ox, oy = int(round(du[0])), int(round(du[1]))
            rects += [(x0 - ox, y0 - oy, x1 - ox, y1 - oy) for x0, y0, x1, y1 in e.contradictions]
        contra[f] = rects
        path = paths.get(f)
        if path is None:
            status[f] = "ambiguous" if g == "ambiguous" else "inferred"
            reasons[f].append("no validated path to the reference (locally unmeasurable under this illumination)")
            continue
        comp = (0.0, 0.0)
        for u, v in zip(path[:-1], path[1:], strict=True):
            s = edge_shift(edges, u, v)
            comp = (comp[0] + s[0], comp[1] + s[1])
        # path runs f -> ... -> reference, so comp maps f->reference; direct maps reference->f
        lc = math.hypot(comp[0] + direct[f][0], comp[1] + direct[f][1])
        closure[f] = round(lc, 4)
        if lc > params.loop_closure_limit:
            status[f] = "ambiguous"
            reasons[f].append(f"loop closure {lc:.2f} px exceeds {params.loop_closure_limit} px")
        elif rects:
            # r3 §6.3: validated requires that no reliable local contradiction exists. The contradicting regions stay
            # excluded; the rest of the frame remains eligible as an inferred observation.
            status[f] = "inferred"
            reasons[f].append(f"reliable local contradiction in {len(rects)} region(s); excluded there and not validated")
        else:
            status[f] = "validated"
    return GraphResult(edges, status, paths, closure, contra, reasons)
