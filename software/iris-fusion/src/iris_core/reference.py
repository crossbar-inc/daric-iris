"""Reference shortlist, finalist trials and choice (r3 §9.1–§9.2, §9.4 global gates, §9.6; IRIS-012).

The reference is chosen for the validated, spatially broad alignment it gives the OTHER observations, not because it
is the sharpest, brightest, first or middle frame. Every trial, component and rejection reason is recorded.

Trials run as a pipeline (``run_trials``): the direct estimates of later finalists (full-frame, memory-heavy, mostly
outside the GIL) overlap the patch validation of earlier ones (light, GIL-bound). Graphs are still validated in
finalist order against one shared edge cache, so the trials equal evaluating the finalists one after another.
"""

from __future__ import annotations

import contextlib
import dataclasses
import math
import threading
from concurrent.futures import Future, ThreadPoolExecutor

import numpy as np

from .concurrency import HeavySlots
from .models import quantize_score
from .registration import (
    ReferenceCache,
    SpectraCache,
    TranslationEstimate,
    coarse_shift_from_spectra,
    estimate_translation,
    proxy_spectrum,
)
from .validation import BandCache, EdgeResult, GraphResult, ValidationParams, validate_graph

_MISSING = object()
WEIGHTS = {"validated_coverage": 0.30, "alignable": 0.25, "anchor_stability": 0.20, "broad_quality": 0.15,
           "roi_overlap": 0.10, "residual_penalty": -0.20}


def global_gate(est: TranslationEstimate, reg_cfg: dict, min_peak_snr: float = 8.0) -> tuple[str, list[str]]:
    """Frame eligibility from the direct global estimate (r3 §9.4). Returns ("ok"|"ambiguous"|"rejected", reasons)."""
    reasons: list[str] = []
    if est.e1 is None:
        return "rejected", ["no overlapping structure for a global estimate", *est.reasons]
    if est.snr_e1 < min_peak_snr:
        return "rejected", [f"no reliable global correlation (peak SNR {est.snr_e1:.1f} < {min_peak_snr})"]
    status = "ok"
    if est.ambiguity_e1 >= reg_cfg["global_peak_ambiguity_ratio"]:
        status = "ambiguous"
        reasons.append(f"competing global peak (ratio {est.ambiguity_e1:.2f})")
    if est.lattice_e1 >= 3:
        status = "ambiguous"
        reasons.append("global estimate shows the sensor-lattice signature")
    d = est.disagreement
    if math.isfinite(d) and d > reg_cfg["disagreement_reject_px"]:
        status = "ambiguous"
        reasons.append(f"estimator disagreement {d:.2f} px > {reg_cfg['disagreement_reject_px']} px")
    elif math.isfinite(d) and d > reg_cfg["disagreement_warn_px"]:
        reasons.append(f"estimator disagreement {d:.2f} px (warning)")
    return status, reasons


@dataclasses.dataclass
class Trial:
    reference: int
    estimates: dict[int, TranslationEstimate]
    gates: dict[int, tuple[str, list[str]]]
    graph: GraphResult
    components: dict[str, float]
    score: float
    roi: tuple[int, int, int, int]
    residual: float


def broad_quality(entry_cells: np.ndarray, best_cells: np.ndarray, roi_cells: np.ndarray) -> float:
    rel = np.minimum(1.0, entry_cells / np.maximum(best_cells, 1e-9))
    return float(rel[roi_cells].mean()) if roi_cells.any() else float(rel.mean())


def shortlist(ordinals: list[int], groups: dict[int, int], quality: dict[int, float], k: int) -> list[tuple[int, str]]:
    out: list[tuple[int, str]] = []
    for g in sorted({groups[o] for o in ordinals}):
        members = [o for o in ordinals if groups[o] == g]
        best = max(members, key=lambda o: (quality[o], -o))
        out.append((best, f"best broad quality in appearance group {g}"))
    for o in sorted(ordinals, key=lambda o: (-quality[o], o)):
        if len(out) >= k:
            break
        if o not in [x for x, _ in out]:
            out.append((o, "high broad quality"))
    out.sort(key=lambda t: (-quality[t[0]], t[0]))
    return out[:k]


def provisional_scores(short: list[int], panel: list[int], proxies: dict[int, object], groups: dict[int, int],
                       quality: dict[int, float], quadrant_cover: dict[int, float], spectra: dict | None = None,
                       workers: int = 1) -> dict[int, dict[str, float]]:
    """Cheap proxy-scale alignability of a balanced panel to each shortlisted reference (finalist pre-selection).
    The coarse shifts run on ``workers`` threads from each proxy's spectrum, computed once (``spectra`` may give
    them); the scores are summed in the same order as one after another, so they are the same (IRIS-037 P1.4)."""
    gsize = {g: sum(1 for p in panel if groups[p] == g) for g in {groups[p] for p in panel}}
    pairs = [(r, p) for r in short for p in panel if p != r]
    spectra = dict(spectra or {})
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        missing = sorted({o for pair in pairs for o in pair} - set(spectra))
        spectra.update(zip(missing, ex.map(lambda o: proxy_spectrum(proxies[o]), missing), strict=True))
        shifts = dict(zip(pairs, ex.map(lambda rp: coarse_shift_from_spectra(proxies[rp[0]], spectra[rp[0]],
                                                                               spectra[rp[1]])[1], pairs), strict=True))
    out = {}
    for r in short:
        num = den = 0.0
        for p in panel:
            if p == r:
                continue
            res = shifts[(r, p)]
            wgt = 1.0 / gsize[groups[p]]
            den += wgt
            if res.ambiguity_ratio < 0.7 and res.snr >= 8.0:
                num += wgt
        align = num / den if den else 0.0
        prov = 0.25 * align + 0.20 * quadrant_cover[r] + 0.15 * quality[r]
        out[r] = {"alignable_proxy": round(align, 4), "anchor_stability_proxy": round(quadrant_cover[r], 4),
                  "broad_quality": round(quality[r], 4), "provisional_score": quantize_score(prov)}
    return out


def _bands(reg_cfg: dict) -> tuple[tuple[float, float], tuple[float, float]]:
    return tuple(reg_cfg["crosspower_band_cycles_per_px"]), tuple(reg_cfg["bandpass_sigmas_native_px"])


def direct_estimate(r: int, f: int, frames: dict[int, np.ndarray], reg_cfg: dict,
                    ref_cache: ReferenceCache | None = None, spectra: SpectraCache | None = None) -> TranslationEstimate:
    """The direct reference->frame estimate of one trial (the identity for the finalist itself)."""
    if f == r:
        est = TranslationEstimate((0, 0), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0), peak_e1=1.0, ambiguity_e1=0.0)
        est.snr_e1 = math.inf
        return est
    band, sig = _bands(reg_cfg)
    return estimate_translation(frames[r], frames[f], band=band, sigmas=sig, ref_cache=ref_cache, spectra=spectra,
                                ref_id=r, src_id=f)


def run_trials(finalists: list[int], rois: dict[int, tuple[int, int, int, int]], frames: dict[int, np.ndarray],
               candidates: list[int], groups: dict[int, int], neighbours: dict[int, list[int]],
               noise: dict[int, float | None], quality: dict[int, float], reg_cfg: dict, params: ValidationParams,
               heavy: int, light: int, cancel_check=None,
               progress=None, tick=None, edge_pool=None, band_dir=None,
               spectra_bytes: int = 0, spectra_cache: SpectraCache | None = None,
               ) -> tuple[list[Trial], dict[tuple[int, int], EdgeResult]]:
    """Evaluate the reference finalists (r3 §9.2). Returns the trials in finalist order and the shared edge cache.

    At most ``heavy`` full-frame operations (direct and pair estimates, band maps) run at once, the memory plan's
    bound; graph validation runs on ``light`` threads and its full-frame work has priority over the estimates of
    later finalists, which run in the background. ``tick(kind)`` is told of each finished unit of work ("estimate",
    "pair", "edge"), from any thread, for whole-run progress; it never affects the result. ``edge_pool`` (with ``band_dir`` for
    the band maps it reads) validates the edges' patches in worker processes, with the same results.
    ``spectra_bytes`` > 0 shares every frame's spectra between all direct and pair estimates (IRIS-037 P1.1) within
    that many bytes, or ``spectra_cache`` (one the caller already filled); the results are the same."""
    tick = tick or (lambda kind: None)
    slots = HeavySlots(heavy)
    edge_cache: dict[tuple[int, int], EdgeResult] = {}
    pair_cache: dict = {}  # (u, v) -> E1, or a future while it is being computed
    band_cache = BandCache({o: frames[o] for o in candidates}, slots=slots, spill_dir=band_dir)
    shared = spectra_cache if spectra_cache is not None else (SpectraCache(spectra_bytes) if spectra_bytes > 0 else None)
    spectra = {} if shared is not None else {r: ReferenceCache(frames[r]) for r in finalists}  # else each finalist's own
    left = {r: len(candidates) for r in finalists}
    lock = threading.Lock()

    def task(r: int, f: int) -> TranslationEstimate:
        if cancel_check:
            cancel_check()
        with slots.hold():
            est = direct_estimate(r, f, frames, reg_cfg, spectra.get(r), shared)
        with lock:
            left[r] -= 1
            if left[r] == 0:
                spectra.pop(r, None)  # every estimate of r is done: release its spectra (memory)
        tick("estimate")
        return est

    band, sig = _bands(reg_cfg)

    def pair_task(u: int, v: int):
        if cancel_check:
            cancel_check()
        with slots.hold(priority=True):  # graph validation waits for these: ahead of background estimates
            e1 = estimate_translation(frames[u], frames[v], band=band, sigmas=sig, run_ecc=False, ensemble=False,
                                      spectra=shared, ref_id=u, src_id=v).e1
        tick("pair")
        return e1

    trials: list[Trial] = []
    pool = ThreadPoolExecutor(max_workers=max(1, heavy))       # direct estimates, in finalist order
    pair_pool = ThreadPoolExecutor(max_workers=max(1, heavy))  # graph pair estimates (separate queue, priority slots)

    def prefetch(uvs: list[tuple[int, int]]) -> None:
        for u, v in uvs:
            if (u, v) not in pair_cache:
                pair_cache[(u, v)] = pair_pool.submit(pair_task, u, v)

    try:
        futures = {r: [(f, pool.submit(task, r, f)) for f in candidates] for r in finalists}
        for r in finalists:
            estimates = {f: fut.result() for f, fut in futures[r]}
            trials.append(score_trial(r, estimates, frames, candidates, groups, neighbours, noise, quality, rois[r], reg_cfg,
                                      params, edge_cache, band_cache, pair_cache, cancel_check, light, slots, prefetch,
                                      tick=tick, edge_pool=edge_pool, spectra=shared))
            if progress:
                progress(len(trials), len(finalists))
    except BaseException:
        for p in (pool, pair_pool):  # stop queued work promptly (cancellation, errors)
            p.shutdown(wait=True, cancel_futures=True)
        raise
    for p in (pool, pair_pool):
        p.shutdown(wait=True)
    return trials, edge_cache


def score_trial(r: int, estimates: dict[int, TranslationEstimate], frames: dict[int, np.ndarray], candidates: list[int],
                groups: dict[int, int], neighbours: dict[int, list[int]], noise: dict[int, float | None],
                quality: dict[int, float], roi: tuple[int, int, int, int], reg_cfg: dict, params: ValidationParams,
                edge_cache: dict[tuple[int, int], EdgeResult], band_cache: BandCache, pair_cache: dict,
                cancel_check=None, workers: int = 4, slots: HeavySlots | None = None, prefetch=None, tick=None,
                edge_pool=None, spectra: SpectraCache | None = None) -> Trial:
    """Global gates, graph validation and the reference score of one finalist, given its direct estimates."""
    band, sig = _bands(reg_cfg)
    gates = {f: (("ok", []) if f == r else global_gate(estimates[f], reg_cfg)) for f in candidates}

    def pair(u: int, v: int):
        key = (u, v)
        value = pair_cache.get(key, _MISSING)
        if value is _MISSING:
            with slots.hold(priority=True) if slots is not None else contextlib.nullcontext():
                value = estimate_translation(frames[u], frames[v], band=band, sigmas=sig, run_ecc=False, ensemble=False,
                                             spectra=spectra, ref_id=u, src_id=v).e1
            pair_cache[key] = value
            if tick is not None:
                tick("pair")
        elif isinstance(value, Future):
            value = pair_cache[key] = value.result()
        return value

    usable = [f for f in candidates if gates[f][0] != "rejected"]
    graph = validate_graph(r, {f: frames[f] for f in usable}, {f: estimates[f].e1 for f in usable}, neighbours, noise,
                           {f: gates[f][0] for f in usable}, params, edge_cache=edge_cache, pair_estimate=pair,
                           cancel_check=cancel_check, band_cache=band_cache, workers=workers, pair_prefetch=prefetch,
                           tick=tick, edge_pool=edge_pool)
    for f in candidates:  # frames rejected by the global gates never entered the graph
        if f not in graph.status:
            graph.status[f] = "rejected"
            graph.reasons[f] = list(gates[f][1])
            graph.paths[f] = None
    for f in usable:  # E4: median of reliable fitting anchors on the direct reference edge
        e = edge_cache.get((r, f)) or edge_cache.get((f, r))
        if f != r and e is not None and e.fit_median is not None:
            estimates[f].e4 = e.fit_median if (r, f) in edge_cache else (-e.fit_median[0], -e.fit_median[1])
    eligible = [f for f in candidates if graph.status[f] in ("reference", "validated", "inferred")]
    validated = [f for f in candidates if graph.status[f] in ("reference", "validated")]
    gsize = {g: sum(1 for f in candidates if groups[f] == g) for g in {groups[f] for f in candidates}}
    others = [f for f in candidates if f != r]
    den = sum(1.0 / gsize[groups[f]] for f in others) or 1.0
    align = sum(1.0 / gsize[groups[f]] for f in others if f in eligible) / den
    # validated coverage of the ROI on a coarse grid: >= 3 eligible observations with >= 2 validated (incl. reference)
    x0, y0, x1, y1 = roi
    gy, gx = np.mgrid[y0:y1:64, x0:x1:64]
    h, w = frames[r].shape

    def covers(f: int) -> np.ndarray:
        t = estimates[f].applied or (0, 0)
        sx, sy = gx + t[0], gy + t[1]
        inside = (sx >= 0) & (sx < w) & (sy >= 0) & (sy < h)
        for ex0, ey0, ex1, ey1 in graph.contradictions.get(f, []):
            inside &= ~((gx >= ex0) & (gx < ex1) & (gy >= ey0) & (gy < ey1))
        return inside

    cov_e = sum(covers(f).astype(int) for f in eligible) if eligible else np.zeros(gx.shape, int)
    cov_v = sum(covers(f).astype(int) for f in validated) if validated else np.zeros(gx.shape, int)
    supported = cov_e >= 3
    validated_cov = float(np.mean(supported & (cov_v >= 2)))
    edges = [edge_cache.get((r, f)) or edge_cache.get((f, r)) for f in others]
    quads = [len({p.quadrant for p in e.patches if p.reliable}) / 4.0 for e in edges if e is not None]
    anchor = float(np.mean(quads)) if quads else 0.0
    res = [e.holdout_median_residual for e in edges if e is not None and e.passed and e.holdout_median_residual is not None]
    residual = float(np.median(res)) if res else 1.25
    overlap = float(np.mean((gx < w) & (gy < h)))
    comps = {"validated_coverage": validated_cov, "alignable": align, "anchor_stability": anchor, "broad_quality": quality[r],
             "roi_overlap": overlap, "residual_penalty": min(1.0, residual / 1.25), "supported_coverage": float(np.mean(supported))}
    score = quantize_score(sum(WEIGHTS[k] * comps[k] for k in WEIGHTS))
    return Trial(r, estimates, gates, graph, {k: round(v, 4) for k, v in comps.items()}, score, roi, residual)


def choose(trials: list[Trial]) -> tuple[Trial, list[str]]:
    """Best score; near ties (< 0.01) -> lower residual -> better coverage -> earlier ordinal (r3 §9.2)."""
    best = max(t.score for t in trials)
    near = [t for t in trials if best - t.score < 0.01]
    near.sort(key=lambda t: (t.residual, -t.components["validated_coverage"], t.reference))
    why = [f"highest reference score {best:.4f}"] if len(near) == 1 else \
          [f"near tie among {[t.reference for t in near]}; resolved by lower residual, then coverage, then earlier ordinal"]
    return near[0], why
