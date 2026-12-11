"""Local quality features on the analysis branch (r3 §7.4, §12.2; IRIS-008).

Features are computed per source on the analysis copy sampled through the SAME integer coordinate table as the
renderer (r3 §12.2 "score what is rendered"). They are reduced to a cell grid with two context sizes using
mask-aware normalised box sums, so out-of-raster borders never act as structure. The sums are read at the cell
centres from integral images (IRIS-039 P2.2; the same values as full-frame box filters sampled there, up to rounding).

Feature definitions (those of algorithm v1, unchanged in v2; frozen with the algorithm id):
  structure   sqrt(s1 * s2), with s_k = mean |DoG_k| over the context (DoG(1,4), DoG(2,8)), in DN, divided by the
              source's noise proxy: the TEMPORAL proxy when at least three sources are eligible (see temporal_noise;
              audit AUD-22), else the spatial proxy when credible, else bounded structural contrast
              (noise_uncharacterized). A noisy source therefore cannot win on noise-inflated band-pass energy.
  edge_cons   gradient-magnitude-weighted mean of max(0, cos angle) between gradients at sigma 1 and 2. Used as an
              absolute noise GUARD, clip((raw - EDGE_LO) / (EDGE_HI - EDGE_LO), 0, 1), not pool-normalised: raw values
              order blur > sharp > noisy, so stretching small differences across the pool rewarded defocus (T45).
  tonal       2.56 x local standard deviation (the p10-p90 span of a Gaussian; documented approximation)
  extreme     fraction of samples at or beyond the low/high digital cutoffs (bounded penalty, not normalised)
  block       coded-block-grid dominance (r3 §7.4, T46): (E_grid - E_off) / (E_grid + E_off + eps), clipped to [0, 1],
              where E_grid / E_off are mean |first differences| across / away from the 8-px block grid of the SOURCE
              raster (phase from the integer source coordinate). Structure and edge consistency are multiplied by
              (1 - block), so block-grid energy does not count as structure. Real H.264 frames of the reference movie
              measure ~0.03 over the chip; a JPEG-q4 block frame measures ~0.87.
"""

from __future__ import annotations

import dataclasses

import cv2
import numpy as np

from .analysis import dog
from .models import OutputGeometry
from .render_source import source_window

FEATURES = ("structure", "edge_cons", "tonal", "extreme", "block")
SUB_BLOCK = 8                  # sub-block size (px) for localized-detail flags inside an assignment cell
NORM_CAP = 2.0                 # bounded headroom above the pool's p90 for positive features (structure, tonal)
EDGE_LO, EDGE_HI = 0.50, 0.85  # edge-consistency guard: <= 0.50 -> 0 (incoherent), >= 0.85 -> 1 (no extra reward)
BLOCK_PERIOD = 8
BLOCK_EPS = 0.5 / 255.0  # mean |difference| floor: flat or black areas give no block-grid evidence


@dataclasses.dataclass(frozen=True)
class CellGrid:
    geometry: OutputGeometry
    cell: int

    @property
    def shape(self) -> tuple[int, int]:
        return -(-self.geometry.height // self.cell), -(-self.geometry.width // self.cell)

    def centers(self) -> tuple[np.ndarray, np.ndarray]:
        ny, nx = self.shape
        cy = np.minimum(np.arange(ny) * self.cell + self.cell // 2, self.geometry.height - 1)
        cx = np.minimum(np.arange(nx) * self.cell + self.cell // 2, self.geometry.width - 1)
        return cy, cx


def _centre_sums(x: np.ndarray, cy: np.ndarray, cx: np.ndarray, contexts: tuple[int, ...]) -> dict[int, np.ndarray]:
    """Unnormalised k x k box sums of ``x`` at the cell centres, zero outside the raster, from one float64 integral
    image: what a centred ``cv2.boxFilter`` (BORDER_CONSTANT) gives at ``np.ix_(cy, cx)``, without filtering the whole
    frame (IRIS-039 P2.2). The window of an output pixel c covers [c - k//2, c - k//2 + k), clipped to the raster."""
    h, w = x.shape
    ii = cv2.integral(x, sdepth=cv2.CV_64F)  # (h + 1, w + 1): ii[r, c] = sum of x[:r, :c]
    out: dict[int, np.ndarray] = {}
    for k in contexts:
        r0, r1 = np.clip(cy - k // 2, 0, h), np.clip(cy - k // 2 + k, 0, h)
        c0, c1 = np.clip(cx - k // 2, 0, w), np.clip(cx - k // 2 + k, 0, w)
        out[k] = ii[np.ix_(r1, c1)] - ii[np.ix_(r0, c1)] - ii[np.ix_(r1, c0)] + ii[np.ix_(r0, c0)]
    return out


@dataclasses.dataclass
class FrameFeatures:
    slot: int
    contexts: dict[int, dict[str, np.ndarray]]   # context size -> feature -> (ny, nx)
    cell_valid_frac: np.ndarray                   # (ny, nx) fraction of the 32-px cell inside the raster
    cell_mean: np.ndarray                         # (ny, nx) mean analysis intensity (seam costs)
    cell_band: np.ndarray                         # (ny, nx, 8, 8) coarse DoG samples per cell (repeat support)
    noise_characterized: bool
    cell_fine: np.ndarray | None = None           # (ny, nx, S, S) mean |DoG(1,4)| per 8-px sub-block (localized detail)


def frame_features(frame: np.ndarray, grid: CellGrid, dx: int, dy: int, noise: float | None,
                   low: int, high: int, contexts: tuple[int, ...] = (128, 384)) -> FrameFeatures:
    vals, valid = source_window(frame, grid.geometry, dx, dy)
    m = valid.astype(np.float32)
    a = vals.astype(np.float32) * np.float32(1 / 255)
    cy, cx = grid.centers()
    # Each full-frame map is reduced to its context sums at the cell centres as soon as it is computed, and then
    # released (IRIS-039 P2.2): the features below need the sums at the centres only.
    sums: dict[str, dict[int, np.ndarray]] = {}

    def keep(name: str, x: np.ndarray) -> None:
        sums[name] = _centre_sums(x, cy, cx, contexts)

    b1 = np.abs(dog(a, 1.0, 4.0)) * m  # also needed below (localized detail)
    keep("b1", b1)
    keep("b2", np.abs(dog(a, 2.0, 8.0)) * m)
    g1 = cv2.GaussianBlur(a, (0, 0), 1.0)
    g2 = cv2.GaussianBlur(a, (0, 0), 2.0)
    g1x, g1y = cv2.Sobel(g1, cv2.CV_32F, 1, 0), cv2.Sobel(g1, cv2.CV_32F, 0, 1)
    g2x, g2y = cv2.Sobel(g2, cv2.CV_32F, 1, 0), cv2.Sobel(g2, cv2.CV_32F, 0, 1)
    del g1, g2
    keep("wgt", np.sqrt(g1x * g1x + g1y * g1y) * np.sqrt(g2x * g2x + g2y * g2y) * m)
    keep("dot", np.maximum(0.0, g1x * g2x + g1y * g2y) * m)
    del g1x, g1y, g2x, g2y
    keep("ext", (((vals <= low) | (vals >= high)) & valid).astype(np.float32))
    keep("m", m)
    a_m = a * m  # also needed below (cell means)
    keep("a_m", a_m)
    keep("a2_m", a * a * m)
    # Block-grid evidence in the source raster's phase: a difference between columns c and c+1 crosses the grid when
    # (source column c) % 8 == 7; likewise for rows.
    geo = grid.geometry
    grid_e, grid_n, off_e, off_n = (np.zeros_like(a) for _ in range(4))
    mx = m[:, 1:] * m[:, :-1]
    ex = np.abs(a[:, 1:] - a[:, :-1]) * mx
    on = (((geo.origin_x + dx + np.arange(a.shape[1] - 1)) % BLOCK_PERIOD) == BLOCK_PERIOD - 1)[None, :]
    grid_e[:, :-1] += ex * on
    grid_n[:, :-1] += mx * on
    off_e[:, :-1] += ex * ~on
    off_n[:, :-1] += mx * ~on
    my = m[1:, :] * m[:-1, :]
    ey = np.abs(a[1:, :] - a[:-1, :]) * my
    on = (((geo.origin_y + dy + np.arange(a.shape[0] - 1)) % BLOCK_PERIOD) == BLOCK_PERIOD - 1)[:, None]
    grid_e[:-1, :] += ey * on
    grid_n[:-1, :] += my * on
    off_e[:-1, :] += ey * ~on
    off_n[:-1, :] += my * ~on
    del mx, ex, my, ey
    for name, x in (("grid_e", grid_e), ("grid_n", grid_n), ("off_e", off_e), ("off_n", off_n)):
        keep(name, x)
    del grid_e, grid_n, off_e, off_n
    scale = 1.0 / noise if noise else 255.0  # credible noise: structure / noise; else structure in DN
    out: dict[int, dict[str, np.ndarray]] = {}
    for k in contexts:
        s = {name: v[k] for name, v in sums.items()}
        e_grid = s["grid_e"] / np.maximum(s["grid_n"], 1.0)
        e_off = s["off_e"] / np.maximum(s["off_n"], 1.0)
        block = np.clip((e_grid - e_off) / (e_grid + e_off + BLOCK_EPS), 0.0, 1.0)
        n = np.maximum(s["m"], 1.0)
        structure = np.sqrt((s["b1"] / n) * (s["b2"] / n)) * scale * (1.0 - block)
        mean = s["a_m"] / n
        tonal = 2.56 * np.sqrt(np.maximum(s["a2_m"] / n - mean * mean, 0.0))
        edge_cons = np.where(s["wgt"] > 1e-9, s["dot"] / np.maximum(s["wgt"], 1e-12), np.nan) * (1.0 - block)
        out[k] = {name: v.astype(np.float32) for name, v in (("structure", structure), ("edge_cons", edge_cons),
                                                            ("tonal", tonal), ("extreme", s["ext"] / n), ("block", block))}
    ny, nx = grid.shape
    c = grid.cell
    pad_h, pad_w = ny * c, nx * c
    mp = np.zeros((pad_h, pad_w), np.float32)
    ap = np.zeros((pad_h, pad_w), np.float32)
    bp = np.zeros((pad_h, pad_w), np.float32)
    mp[: m.shape[0], : m.shape[1]] = m
    ap[: a.shape[0], : a.shape[1]] = a_m
    del a_m
    bp[: a.shape[0], : a.shape[1]] = dog(a, 2.0, 8.0) * m
    del a, m
    cell_m = mp.reshape(ny, c, nx, c).sum(axis=(1, 3))
    cell_mean = ap.reshape(ny, c, nx, c).sum(axis=(1, 3)) / np.maximum(cell_m, 1.0)
    cell_band = cv2.resize(bp, (nx * 8, ny * 8), interpolation=cv2.INTER_AREA).reshape(ny, 8, nx, 8).transpose(0, 2, 1, 3)
    # Localized fine detail (T23): mean |DoG(1,4)| per 8-px sub-block, over valid samples only.
    sub = SUB_BLOCK
    k = c // sub
    fp = np.zeros((pad_h, pad_w), np.float32)
    fp[: b1.shape[0], : b1.shape[1]] = b1
    fine_sum = fp.reshape(ny, k, sub, nx, k, sub).sum(axis=(2, 5))
    fine_n = mp.reshape(ny, k, sub, nx, k, sub).sum(axis=(2, 5))
    cell_fine = (fine_sum / np.maximum(fine_n, 1.0)).transpose(0, 2, 1, 3)
    return FrameFeatures(-1, out, (cell_m / (c * c)).astype(np.float32), cell_mean.astype(np.float32),
                         cell_band.astype(np.float32), noise is not None, cell_fine.astype(np.float32))


TEMPORAL_NOISE_FLOOR_DN = 2.0   # below this, sources are treated as equally clean (compression differences)
TEMPORAL_NOISE_CHUNK_BYTES = 64 * 2**20  # bound on the float32 source stack held per chunk of cells


def temporal_noise(frames: dict[int, np.ndarray], offsets: dict[int, tuple[int, int]], geometry: OutputGeometry,
                   cell: int = 32, flat_quantile: float = 0.2, stride: int = 2) -> tuple[dict[int, float], dict]:
    """Relative noise of each aligned source, from its residual against the per-pixel median of all sources in the
    flattest cells (r3 §7.4 noise proxy; audit AUD-22: the spatial proxy is unusable on compressed frames).

    Cells on a ``stride`` grid that are inside every source's raster are gathered; the ``flat_quantile`` with the least
    high-pass structure in the median are used. Per cell, the source is fitted to the median by gain/offset (lighting
    differs between frames and is not noise); the residual's high-pass part (minus a Gaussian sigma 2) is pooled, and
    its robust spread (MAD x 1.4826, in DN) is the source's temporal noise proxy. Unique structure in otherwise flat
    cells raises it only slightly (the spread is a median statistic). Needs at least three sources.
    """
    keys = sorted(frames)
    info: dict = {"method": "temporal residual vs median of aligned sources in flat cells (gain/offset fit, high-pass "
                            "sigma 2, MAD x 1.4826)", "floor_dn": TEMPORAL_NOISE_FLOOR_DN, "sources": len(keys)}
    if len(keys) < 3:
        info["unavailable"] = "fewer than three eligible sources"
        return {}, info
    for k in keys:
        if not all(isinstance(v, (int, np.integer)) for v in offsets[k]):
            raise ValueError("applied offsets must be integers (I04)")
    ny, nx = -(-geometry.height // cell), -(-geometry.width // cell)
    sel = [(cy, cx) for cy in range(0, ny, stride) for cx in range(0, nx, stride)
           if (cy + 1) * cell <= geometry.height and (cx + 1) * cell <= geometry.width]

    def corner(k: int, c: tuple[int, int]) -> tuple[int, int]:  # source (y, x) of an output cell: integer lookup
        return geometry.origin_y + c[0] * cell + int(offsets[k][1]), geometry.origin_x + c[1] * cell + int(offsets[k][0])

    def inside(k: int, c: tuple[int, int]) -> bool:
        y, x = corner(k, c)
        return y >= 0 and x >= 0 and y + cell <= frames[k].shape[0] and x + cell <= frames[k].shape[1]

    def block(k: int, c: tuple[int, int]) -> np.ndarray:
        y, x = corner(k, c)
        return frames[k][y:y + cell, x:x + cell]

    cells = [c for c in sel if all(inside(k, c) for k in keys)]  # cells inside every source's raster
    if len(cells) < 8:
        info["unavailable"] = "too few cells inside every source"
        return {}, info
    # Per-pixel median over the sources, a chunk of cells at a time: cells are independent, so the result does not
    # depend on the chunking, and memory stays bounded for many 4K sources (VG-6).
    med = np.empty((len(cells), cell, cell), np.float32)
    chunk = max(1, TEMPORAL_NOISE_CHUNK_BYTES // (len(keys) * cell * cell * 4))
    for c0 in range(0, len(cells), chunk):
        part = cells[c0:c0 + chunk]
        stack = np.empty((len(keys), len(part), cell, cell), np.float32)
        for i, k in enumerate(keys):
            for j, c in enumerate(part):
                stack[i, j] = block(k, c)
        med[c0:c0 + len(part)] = np.median(stack, axis=0)
    hp = np.abs(med - np.stack([cv2.GaussianBlur(b, (0, 0), 2.0) for b in med])).mean(axis=(1, 2))
    flat = np.argsort(hp, kind="stable")[: max(8, int(round(flat_quantile * len(hp))))]
    info["cells_used"] = int(len(flat))
    out: dict[int, float] = {}
    for k in keys:
        res = []
        for j in flat:
            a, m = block(k, cells[j]).astype(np.float32).ravel(), med[j].ravel()
            mv = float(m.var())
            gain = float(np.mean((m - m.mean()) * (a - a.mean())) / mv) if mv > 0.25 else 1.0
            r = (a - (gain * (m - m.mean()) + a.mean())).reshape(cell, cell)
            res.append((r - cv2.GaussianBlur(r, (0, 0), 2.0)).ravel())
        r = np.concatenate(res)
        out[k] = round(float(np.median(np.abs(r - np.median(r))) * 1.4826), 4)
    return out, info


def repeat_support(feats: dict[int, FrameFeatures], groups: dict[int, int], eligible: dict[int, np.ndarray],
                   corr_min: float = 0.90, cap: int = 2) -> dict[int, np.ndarray]:
    """Capped count of other eligible same-group observations whose coarse local band correlates >= corr_min
    (r3 §12.2). Exact duplicates were collapsed upstream, so they never inflate this count."""
    out = {}
    for s, f in feats.items():
        cnt = np.zeros(f.cell_mean.shape, np.int32)
        a = f.cell_band - f.cell_band.mean(axis=(2, 3), keepdims=True)
        na = np.sqrt((a * a).sum(axis=(2, 3)))
        for t, g in feats.items():
            if t == s or groups.get(t, -1) != groups.get(s, -2):
                continue
            b = g.cell_band - g.cell_band.mean(axis=(2, 3), keepdims=True)
            corr = (a * b).sum(axis=(2, 3)) / np.maximum(na * np.sqrt((b * b).sum(axis=(2, 3))), 1e-12)
            cnt += ((corr >= corr_min) & eligible[s] & eligible[t]).astype(np.int32)
        out[s] = np.minimum(cnt, cap).astype(np.float32) / cap
    return out


@dataclasses.dataclass
class QualityResult:
    slots: list[int]
    q: np.ndarray                 # (n, ny, nx); -inf where ineligible
    components: dict[str, np.ndarray]
    endpoints: dict[str, list[float]]
    noise_uncharacterized: np.ndarray   # (ny, nx) True where any eligible source lacks a credible noise proxy


WEIGHTS = {"structure": 0.40, "edge_cons": 0.25, "tonal": 0.20, "repeat": 0.15, "extreme": -0.25, "residual": -0.20}


def _normalise(stack: np.ndarray, elig: np.ndarray) -> tuple[np.ndarray, list[float]]:
    """Per-cell robust p10/p90 against the FIXED eligible pool, clipped to [0, NORM_CAP]; constant -> 0.5 (r3 §12.2).

    [r3-M2] With a small pool, p90 is the second-best source, so clipping at 1 made a uniquely superior source
    indistinguishable from the runner-up (T45). Values above p90 keep bounded headroom up to NORM_CAP. Noise can no
    longer exploit this headroom: structure is divided by the temporal noise proxy first."""
    x = np.where(elig, stack, np.nan)
    n_el = elig.sum(axis=0)
    # NumPy's nanpercentile visits every cell in Python. Group columns by their
    # observed count instead, then use the same linear percentile in one batch.
    # Cells with <3 eligible sources use global endpoints below anyway.
    flat = x.reshape(x.shape[0], -1)
    counts = np.count_nonzero(~np.isnan(flat), axis=0)
    local = (n_el.ravel() >= 3) & (counts > 0)
    lo, hi = np.full((2, flat.shape[1]), np.nan, dtype=x.dtype)
    for count in np.unique(counts[local]):
        columns = np.flatnonzero(local & (counts == count))
        observed = np.sort(flat[:, columns], axis=0)[:count]
        with np.errstate(all="ignore"):
            lo[columns] = np.percentile(observed, 10, axis=0)
            hi[columns] = np.percentile(observed, 90, axis=0)
    lo, hi = lo.reshape(x.shape[1:]), hi.reshape(x.shape[1:])
    glo, ghi = (float(np.nanpercentile(x, 10)), float(np.nanpercentile(x, 90))) if np.isfinite(x).any() else (0.0, 1.0)
    few = n_el < 3  # too few candidates in this cell: use the declared global pool endpoints
    lo = np.where(few | ~np.isfinite(lo), glo, lo)
    hi = np.where(few | ~np.isfinite(hi), ghi, hi)
    span = hi - lo
    out = np.where(span[None] > 1e-9, (x - lo[None]) / np.where(span > 1e-9, span, 1.0)[None], 0.5)
    out = np.clip(np.nan_to_num(out, nan=0.5), 0.0, NORM_CAP)
    return np.where(elig, out, 0.0).astype(np.float32), [glo, ghi]


def quality_scores(feats: dict[int, FrameFeatures], eligible: dict[int, np.ndarray], repeat: dict[int, np.ndarray],
                   residual_penalty: dict[int, float], contexts: tuple[int, ...] = (128, 384)) -> QualityResult:
    slots = sorted(feats)
    elig = np.stack([eligible[s] for s in slots])
    comps: dict[str, np.ndarray] = {}
    endpoints: dict[str, list[float]] = {}
    for f in ("structure", "tonal"):
        acc = []
        for k in contexts:
            norm, ep = _normalise(np.stack([feats[s].contexts[k][f] for s in slots]), elig)
            acc.append(norm)
            endpoints[f"{f}@{k}"] = ep
        comps[f] = np.mean(acc, axis=0)
    # Edge consistency is an absolute guard (see module docstring); unavailable (flat) cells are neutral, never perfect.
    guard = []
    for k in contexts:
        raw = np.stack([feats[s].contexts[k]["edge_cons"] for s in slots])
        g = np.clip((raw - EDGE_LO) / (EDGE_HI - EDGE_LO), 0.0, 1.0)
        guard.append(np.where(np.isfinite(raw), g, 0.5))
    comps["edge_cons"] = np.where(elig, np.mean(guard, axis=0), 0.0).astype(np.float32)
    endpoints["edge_cons"] = [EDGE_LO, EDGE_HI]
    comps["extreme"] = np.mean([np.stack([feats[s].contexts[k]["extreme"] for s in slots]) for k in contexts], axis=0)
    comps["block"] = np.mean([np.stack([feats[s].contexts[k]["block"] for s in slots]) for k in contexts], axis=0)  # diagnostic
    comps["repeat"] = np.stack([repeat[s] for s in slots])
    comps["residual"] = np.stack([np.full(elig.shape[1:], residual_penalty.get(s, 1.0), np.float32) for s in slots])
    q = sum(w * comps[name] for name, w in WEIGHTS.items())
    q = np.where(elig, q, -np.inf).astype(np.float32)
    unc = np.any(np.stack([elig[i] & (not feats[s].noise_characterized) for i, s in enumerate(slots)]), axis=0)
    return QualityResult(slots, q, comps, endpoints, unc)
