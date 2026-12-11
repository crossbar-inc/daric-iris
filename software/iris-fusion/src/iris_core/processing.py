"""Processed derivative tier (owner request 2026-10-06; r3 §14.5 [r3-D2]; I07, I12).

A processed view is a NUMERICAL_VIEW: a processed image, labelled as one, never a primary image. Primary images, their
maps and their verification are untouched (I02–I06). A view is computed from the published package's own files and
names every file it read by SHA-256 (multi-frame lineage, schema ``iris.view.v2``); the verifier checks those claims.
Views live under ``views/``, outside the primary hash index, and creating one never modifies an existing file.

Stages, always in this order, each optional:

``group_mean``
    Noise reduction: at every pixel, the mean of the eligible aligned frames of one appearance group, never across
    groups. For the best-region composite the group is that of the frame supplying the pixel; for the reference, the
    reference frame's group; for a group view, its own group. Alignment is the package's integer applied offsets (no
    resampling); eligibility follows the consensus (inside the raster, outside recorded contradiction rectangles).
``nlm``
    OpenCV non-local means, applied to each group layer separately, so it never mixes groups either.
``harmonize``
    Best-region composite only (r3 §14.4, un-deferred as a derivative): per-region gain and offset, fitted on the
    overlaps of adjacent regions, then a narrow feathered blend at the seams with nonnegative normalised weights. A seam
    whose sources disagree in local geometry (relative offset above the limit, or a recorded contradiction near it) is
    neither fitted nor feathered: it stays a hard seam.
``deconvolve``
    Wiener or Richardson–Lucy deconvolution with a Gaussian point-spread function of a set radius, or of a radius
    estimated from the image's edges (reblur gradient ratio). Classical and non-generative.
``gamma``, ``clahe``, ``unsharp``
    The existing viewing aid (``enhance.py``; r3 §14.1–§14.3).

Deblurring and sharpening are reduced near processing transitions and invalid pixels (r3 §14.2). Averaged and blended
samples are labelled explicitly: each view writes a frames-averaged map and, when it feathers, a blend map.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import shutil
import threading
import time
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path

import cv2
import numpy as np

from . import ALGORITHM_ID, __version__, runtime
from .enhance import (
    CLIP_WARNING_FRACTION,
    LOCAL_CONTRAST,
    EnhanceError,
    ViewParams,
    apply_view_ops,
    id_tags,
    product_files,
    product_transitions,
    suppression_weights,
)
from .hashing import file_sha256
from .imageio import atomic_write_bytes, encode_png, read_png

SCHEMA = "iris.view.v2"
PROCESSING_VERSION = "processed-tier-1"  # part of every view id: a changed algorithm never passes for an existing view
VIEW_CLASS = "NUMERICAL_VIEW"
INVALID = 65535
STAGES = ("group_mean", "nlm", "harmonize", "deconvolve", "gamma", "clahe", "unsharp")
PROCESSING_STAGES = ("group_mean", "nlm", "harmonize", "deconvolve")
METHODS = ("wiener", "richardson_lucy")
LIMITS = {
    "nlm.h": (1.0, 30.0), "nlm.template_px": (3, 11), "nlm.search_px": (7, 35),
    "harmonize.feather_px": (0, 64), "harmonize.fit_band_px": (4, 64), "harmonize.max_relative_offset_px": (0.0, 3.0),
    "deconvolve.sigma": (0.3, 4.0), "deconvolve.k": (1e-4, 0.5), "deconvolve.iterations": (1, 100),
}
KEYS = {"nlm": {"h", "template_px", "search_px"}, "harmonize": {"feather_px", "fit_band_px", "max_relative_offset_px"},
        "deconvolve": {"method", "sigma", "k", "iterations"}}
DEFAULT_SIGMA = 1.0          # native px, used when the blur estimate is unavailable (recorded as such)
BLUR_ESTIMATE_RANGE = (0.3, 4.0)
MIN_EDGE_SAMPLES = 200
MIN_OVERLAP_PX = 64
GAIN_RANGE, OFFSET_RANGE = (0.67, 1.5), (-48.0, 48.0)
# Pull to the identity: a 2 % gain or a 5 DN offset costs about 1 DN. Gains stay near 1, so harmonization mostly matches
# brightness and keeps each region's local contrast (the detail it was chosen for); on the supplied movie a weaker
# gain prior did not lower the seam step but pushed gains to their clamp (processed_tier_report.md).
PRIOR_GAIN_DN, PRIOR_OFFSET = 50.0, 0.2
ANCHOR_WEIGHT = 1000.0  # regions supplied by the reference frame keep gain 1 and offset 0; the others adapt to them

# Presets of the processed fusion built after every run.
PRESETS: dict[str, dict] = {
    # gentle: restores the edge sharpness that group averaging costs, with little ringing and noise
    "gentle": {"group_mean": True,
               "harmonize": {"feather_px": 8, "fit_band_px": 16, "max_relative_offset_px": 1.0},
               "deconvolve": {"method": "wiener", "sigma": None, "k": 0.05},
               "unsharp": {"amount": 0.2, "sigma": 1.0, "threshold": 3.0 / 255.0}},
    # strong: non-local means against grain, then stronger deblurring and a wider, stronger sharpening (more ringing).
    # Retuned 2026-10-08 [r3-D5]: with amount 0.5 at 1 px it looked like gentle (the denoising undid the sharpening)
    "strong": {"group_mean": True,
               "nlm": {"h": 3.0, "template_px": 7, "search_px": 21},
               "harmonize": {"feather_px": 12, "fit_band_px": 16, "max_relative_offset_px": 1.0},
               "deconvolve": {"method": "richardson_lucy", "sigma": None, "iterations": 20},
               "unsharp": {"amount": 1.0, "sigma": 2.0, "threshold": 2.0 / 255.0}},
}
STAGE_WORDS = {"group_mean": "group-averaged", "nlm": "non-local-means denoised", "harmonize": "seam-harmonized",
               "deconvolve": "deblurred", "gamma": "gamma-adjusted", "clahe": "contrast-equalised", "unsharp": "sharpened"}


class ProcessError(EnhanceError):
    pass


def _within(name: str, value, rng) -> None:
    if not (rng[0] <= value <= rng[1]):
        raise ProcessError(f"{name}={value} is outside the allowed range {rng}")


@dataclasses.dataclass(frozen=True)
class ProcessParams:
    group_mean: bool = False
    nlm: dict | None = None          # {"h": DN, "template_px": odd, "search_px": odd}
    harmonize: dict | None = None    # {"feather_px", "fit_band_px", "max_relative_offset_px"}
    deconvolve: dict | None = None   # {"method": "wiener"|"richardson_lucy", "sigma": px or None (estimate), "k"|"iterations"}
    gamma: float | None = None
    clahe: dict | None = None
    unsharp: dict | None = None
    advanced: bool = False

    @classmethod
    def preset(cls, name: str) -> ProcessParams:
        if name not in PRESETS:
            raise ProcessError(f"unknown preset {name!r}; presets are {sorted(PRESETS)}")
        return cls(**json.loads(json.dumps(PRESETS[name])))

    @classmethod
    def from_json(cls, d: dict) -> ProcessParams:
        unknown = set(d) - {f.name for f in dataclasses.fields(cls)}
        if unknown:
            raise ProcessError(f"unknown processing parameters {sorted(unknown)}")
        return cls(**d)

    def view(self) -> ViewParams | None:
        if self.gamma is None and self.clahe is None and self.unsharp is None:
            return None
        return ViewParams(gamma=self.gamma, clahe=self.clahe, unsharp=self.unsharp, advanced=self.advanced)

    def stages(self) -> list[str]:
        on = {"group_mean": bool(self.group_mean), "nlm": self.nlm is not None, "harmonize": self.harmonize is not None,
              "deconvolve": self.deconvolve is not None, "gamma": self.gamma is not None, "clahe": self.clahe is not None,
              "unsharp": self.unsharp is not None}
        return [s for s in STAGES if on[s]]

    def validate(self, product: str) -> None:
        try:
            self._validate(product)
        except (TypeError, ValueError, KeyError) as exc:
            if isinstance(exc, EnhanceError):  # already a clear refusal (range, product, unknown key)
                raise
            raise ProcessError(f"malformed processing parameters: {exc}") from exc

    def _validate(self, product: str) -> None:
        if not set(self.stages()) & set(PROCESSING_STAGES):
            raise ProcessError("no processing stage selected (gamma, CLAHE and sharpening alone are a viewing aid)")
        if self.group_mean and product == "consensus":
            raise ProcessError("group averaging works within one appearance group; the consensus mixes groups, so it is not "
                               "offered for the consensus (never across groups)")
        if self.harmonize is not None and product != "best_region":
            raise ProcessError("seam harmonization applies to the best-region composite only")
        for name in ("nlm", "harmonize", "deconvolve"):
            d = getattr(self, name)
            if d is None:
                continue
            if not isinstance(d, dict) or set(d) - KEYS[name]:
                raise ProcessError(f"{name}: unknown keys {sorted(set(d) - KEYS[name]) if isinstance(d, dict) else d}")
        if self.nlm is not None:
            _within("nlm.h", float(self.nlm["h"]), LIMITS["nlm.h"])
            for k in ("template_px", "search_px"):
                v = int(self.nlm.get(k, 7 if k == "template_px" else 21))
                _within(f"nlm.{k}", v, LIMITS[f"nlm.{k}"])
                if v % 2 == 0:
                    raise ProcessError(f"nlm.{k} must be odd")
        if self.harmonize is not None:
            for k, default in (("feather_px", 8), ("fit_band_px", 16), ("max_relative_offset_px", 1.0)):
                _within(f"harmonize.{k}", self.harmonize.get(k, default), LIMITS[f"harmonize.{k}"])
        if self.deconvolve is not None:
            d = self.deconvolve
            if d.get("method") not in METHODS:
                raise ProcessError(f"deconvolve.method must be one of {METHODS}")
            if d.get("sigma") is not None:
                _within("deconvolve.sigma", float(d["sigma"]), LIMITS["deconvolve.sigma"])
            if d["method"] == "wiener":
                _within("deconvolve.k", float(d.get("k", 0.02)), LIMITS["deconvolve.k"])
            else:
                _within("deconvolve.iterations", int(d.get("iterations", 15)), LIMITS["deconvolve.iterations"])
        v = self.view()
        if v is not None:
            v.validate()

    def canonical(self) -> dict:
        return {"group_mean": bool(self.group_mean), "nlm": self.nlm, "harmonize": self.harmonize, "deconvolve": self.deconvolve,
                "gamma": self.gamma, "clahe": self.clahe, "unsharp": self.unsharp, "advanced": self.advanced}

    def view_id(self, product: str, preset: str | None = None) -> str:
        blob = json.dumps({**self.canonical(), "version": PROCESSING_VERSION, **id_tags(self.clahe)}, sort_keys=True,
                          separators=(",", ":"))
        digest = hashlib.sha256(blob.encode()).hexdigest()[:12]
        return f"{product}-{preset}-{digest}" if preset else f"{product}-proc-{digest}"


# -- package access -----------------------------------------------------------------------------------------------------
@dataclasses.dataclass
class _Pkg:
    root: Path
    manifest: dict
    geom: dict
    frames: dict[int, dict]
    offsets: dict[int, tuple[int, int]]
    eligible: list[int]
    excluded: dict[int, list[tuple[int, int, int, int]]]
    group_of: dict[int, int]
    reference_slot: int
    parents: dict[str, dict] = dataclasses.field(default_factory=dict)  # path -> lineage entry (every file read)

    def read(self, rel: str, role: str, **extra) -> Path:
        p = self.root / rel
        if rel not in self.parents:
            self.parents[rel] = {"role": role, "path": rel, "sha256": file_sha256(p), **extra}
        return p

    def json(self, rel: str, role: str):
        return json.loads(self.read(rel, role).read_text(encoding="utf-8"))

    def png(self, rel: str, role: str, **extra) -> np.ndarray:
        return read_png(self.read(rel, role, **extra))

    def frame(self, slot: int) -> np.ndarray:
        f = self.frames[slot]
        return self.png(f["png"], "source_frame", slot=slot, ordinal=int(f["decoded_ordinal"]),
                        group=self.group_of.get(slot))


def _load(root: Path) -> _Pkg:
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("status", {}).get("source_verification") != "passed":
        raise ProcessError("processed views are created only from packages whose source verification passed")
    pkg = _Pkg(root, manifest, {}, {}, {}, [], {}, {}, -1)
    reg = pkg.json("provenance/registration.json", "registration")
    frames = pkg.json("provenance/frames.json", "frame_records")["frames"]
    pkg.geom = reg["output_geometry"]
    pkg.frames = {int(f["source_slot"]): f for f in frames}
    pkg.offsets = {int(t["source_slot"]): (int(t["applied_dx"]), int(t["applied_dy"])) for t in reg["translations"]}
    cons = reg["consensus"]
    pkg.eligible = sorted(int(s) for s in cons["eligible_slots"])
    pkg.excluded = {int(k): [tuple(int(v) for v in r) for r in rects] for k, rects in cons.get("excluded_rects", {}).items()}
    pkg.group_of = {s: int(f["appearance_group"]) for s, f in pkg.frames.items() if f.get("appearance_group") is not None}
    pkg.reference_slot = int(reg["reference_slot"])
    return pkg


def _group_slots(pkg: _Pkg, group: int) -> list[int]:
    return [s for s in pkg.eligible if pkg.group_of.get(s) == group]


class LayerCache(dict):
    """Group layers shared by the presets of one processed fusion: key -> (mean, count). Its ``lock`` makes presets
    running on parallel threads compute each layer once: one computes it, the others wait and reuse it (IRIS-037 P1.6)."""

    def __init__(self) -> None:
        super().__init__()
        self.lock = threading.Lock()


def _layer(pkg: _Pkg, slots: list[int], cancel_check=None, cache: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Mean of the eligible aligned frames ``slots`` at every output pixel, and how many frames each mean averages.
    Integer applied offsets only (window slicing, no resampling); contradiction rectangles are left out (r3 §11.1).
    ``cache`` shares layers between the presets of one processed fusion; every frame is still named as a parent."""
    key = tuple(slots)
    with getattr(cache, "lock", nullcontext()):
        if cache is None or key not in cache:
            return _compute_layer(pkg, slots, cancel_check, cache)
    for s in slots:  # lineage: the frames this layer averages, hashed again (the files are not decoded again)
        f = pkg.frames[s]
        pkg.read(f["png"], "source_frame", slot=s, ordinal=int(f["decoded_ordinal"]), group=pkg.group_of.get(s))
    return cache[key]


def _compute_layer(pkg: _Pkg, slots: list[int], cancel_check, cache: dict | None) -> tuple[np.ndarray, np.ndarray]:
    key = tuple(slots)
    h, w = int(pkg.geom["height"]), int(pkg.geom["width"])
    ox, oy = int(pkg.geom["origin_x"]), int(pkg.geom["origin_y"])
    total = np.zeros((h, w), np.float32)
    count = np.zeros((h, w), np.uint16)
    for s in slots:
        if cancel_check is not None:
            cancel_check()
        frame = pkg.frame(s)
        dx, dy = pkg.offsets[s]
        y0, y1 = max(0, -(oy + dy)), min(h, frame.shape[0] - (oy + dy))
        x0, x1 = max(0, -(ox + dx)), min(w, frame.shape[1] - (ox + dx))
        if y1 <= y0 or x1 <= x0:
            continue
        eligible = np.ones((y1 - y0, x1 - x0), bool)
        for rx0, ry0, rx1, ry1 in pkg.excluded.get(s, []):
            eligible[max(ry0, y0) - y0:max(min(ry1, y1) - y0, 0), max(rx0, x0) - x0:max(min(rx1, x1) - x0, 0)] = False
        win = frame[oy + dy + y0:oy + dy + y1, ox + dx + x0:ox + dx + x1].astype(np.float32)
        total[y0:y1, x0:x1] += np.where(eligible, win, 0.0)
        count[y0:y1, x0:x1] += eligible.astype(np.uint16)
    mean = np.where(count > 0, total / np.maximum(count, 1), 0.0).astype(np.float32)
    if cache is not None:
        mean.setflags(write=False)  # shared between presets: never modified in place
        count.setflags(write=False)
        cache[key] = (mean, count)
    return mean, count


def _nlm(layer: np.ndarray, valid: np.ndarray, cfg: dict, bbox: tuple[int, int, int, int],
         need: np.ndarray | None = None) -> np.ndarray:
    """Non-local means (OpenCV) on one layer, inside ``bbox`` (x0, y0, x1, y1); invalid pixels are filled from their
    valid neighbourhood first so they do not pollute patches, and stay invalid.

    ``need`` (a mask of the layer's shape): only these pixels are used afterwards. Non-local means at a pixel depends
    only on the pixels within half the search window plus half the template around it, so the box is denoised around
    the needed pixels only, with that much of the box around them: the needed pixels get exactly the values of
    denoising the whole box (IRIS-039), and the rest keeps the layer's values."""
    x0, y0, x1, y1 = bbox
    out = layer.copy()
    crop, vcrop = layer[y0:y1, x0:x1], valid[y0:y1, x0:x1]
    if crop.size == 0 or not vcrop.any():
        return out
    filled = _fill_invalid(crop, vcrop)
    u8 = np.clip(np.rint(filled), 0, 255).astype(np.uint8)

    def denoise(img: np.ndarray) -> np.ndarray:
        return cv2.fastNlMeansDenoising(np.ascontiguousarray(img), None, h=float(cfg["h"]),
                                        templateWindowSize=int(cfg.get("template_px", 7)),
                                        searchWindowSize=int(cfg.get("search_px", 21))).astype(np.float32)

    if need is None:
        den = denoise(u8)
    else:
        # One call per box around each connected part of the needed pixels (padded by the reach, overlapping boxes
        # merged): far less area than the whole box when a group's regions are scattered, in calls large enough for
        # OpenCV's threads (small tiles cost twice as much per pixel, measured).
        reach = int(cfg.get("search_px", 21)) // 2 + int(cfg.get("template_px", 7)) // 2
        h, w = u8.shape
        n, _, stats, _ = cv2.connectedComponentsWithStats(need[y0:y1, x0:x1].astype(np.uint8), connectivity=8)
        boxes = [[max(0, int(x) - reach), max(0, int(y) - reach), min(w, int(x + bw) + reach), min(h, int(y + bh) + reach)]
                 for x, y, bw, bh, _a in stats[1:n]]
        merged = True
        while merged:  # merge overlapping boxes until none overlap
            merged = False
            for i in range(len(boxes)):
                for j in range(i + 1, len(boxes)):
                    a, b = boxes[i], boxes[j]
                    if a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]:
                        boxes[i] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                        del boxes[j]
                        merged = True
                        break
                if merged:
                    break
        den = crop.copy()
        for bx0, by0, bx1, by1 in sorted(boxes, key=lambda b: (b[1], b[0])):
            # Pixels within the reach of a box's edge only matter if the edge is the crop's: they are not needed
            # (each needed pixel is at least the reach inside its box), but writing them back would differ.
            res = denoise(u8[by0:by1, bx0:bx1])
            ia, ib = (by0 if by0 == 0 else by0 + reach), (by1 if by1 == h else by1 - reach)
            ja, jb = (bx0 if bx0 == 0 else bx0 + reach), (bx1 if bx1 == w else bx1 - reach)
            den[ia:ib, ja:jb] = res[ia - by0:ib - by0, ja - bx0:jb - bx0]
    out[y0:y1, x0:x1] = np.where(vcrop, den, crop)
    return out


def _fill_invalid(x: np.ndarray, valid: np.ndarray, sigma: float = 8.0) -> np.ndarray:
    if valid.all():
        return x
    m = valid.astype(np.float32)
    num = cv2.GaussianBlur(x * m, (0, 0), sigma)
    den = cv2.GaussianBlur(m, (0, 0), sigma)
    fill = np.where(den > 1e-6, num / np.maximum(den, 1e-6), float(x[valid].mean()) if valid.any() else 0.0)
    return np.where(valid, x, fill).astype(np.float32)


# -- composite regions, overlaps and seam harmonization ---------------------------------------------------------------
def composite_regions(slot_map: np.ndarray) -> tuple[np.ndarray, list[dict]]:
    """Connected regions (4-connectivity) of one supplying slot each; -1 where the composite is invalid."""
    labels = np.full(slot_map.shape, -1, np.int32)
    regions: list[dict] = []
    for s in sorted(int(v) for v in np.unique(slot_map) if v != INVALID):
        n, lab, stats, _ = cv2.connectedComponentsWithStats((slot_map == s).astype(np.uint8), connectivity=4)
        for k in range(1, n):
            x, y, w, h, area = (int(v) for v in stats[k])
            rid = len(regions)
            sub = lab[y:y + h, x:x + w] == k
            labels[y:y + h, x:x + w][sub] = rid
            regions.append({"id": rid, "slot": s, "pixels": area, "bbox": [x, y, x + w, y + h]})
    return labels, regions


def _boundaries(labels: np.ndarray) -> dict[tuple[int, int], tuple[np.ndarray, np.ndarray]]:
    """For every pair of 4-adjacent regions, the pixels on either side of their shared boundary."""
    n = int(labels.max()) + 1 if labels.size else 0
    keys, ys, xs = [], [], []
    for a, b, dy, dx in ((labels[:, :-1], labels[:, 1:], 0, 1), (labels[:-1, :], labels[1:, :], 1, 0)):
        m = (a != b) & (a >= 0) & (b >= 0)
        yy, xx = np.nonzero(m)
        la, lb = a[m].astype(np.int64), b[m].astype(np.int64)
        k = np.minimum(la, lb) * n + np.maximum(la, lb)
        keys += [k, k]
        ys += [yy, yy + dy]
        xs += [xx, xx + dx]
    if not keys:
        return {}
    k, y, x = np.concatenate(keys), np.concatenate(ys), np.concatenate(xs)
    order = np.argsort(k, kind="stable")
    k, y, x = k[order], y[order], x[order]
    cuts = np.flatnonzero(np.diff(k)) + 1
    out = {}
    for ks, yy, xx in zip(np.split(k, cuts), np.split(y, cuts), np.split(x, cuts), strict=True):
        out[(int(ks[0] // n), int(ks[0] % n))] = (yy, xx)
    return out


def _band(shape, yy: np.ndarray, xx: np.ndarray, radius: int) -> tuple[tuple[int, int, int, int], np.ndarray]:
    """Pixels within ``radius`` (Euclidean) of boundary pixels (yy, xx), as a crop: ((x0, y0, x1, y1), mask)."""
    h, w = shape
    x0, y0 = max(0, int(xx.min()) - radius), max(0, int(yy.min()) - radius)
    x1, y1 = min(w, int(xx.max()) + radius + 1), min(h, int(yy.max()) + radius + 1)
    free = np.ones((y1 - y0, x1 - x0), np.uint8)
    free[yy - y0, xx - x0] = 0
    if radius <= 0:
        return (x0, y0, x1, y1), free == 0
    return (x0, y0, x1, y1), cv2.distanceTransform(free, cv2.DIST_L2, 5) <= radius


def _solve_gain_offset(n: int, pairs: list[dict], anchors: set[int] = frozenset()) -> tuple[np.ndarray, np.ndarray, dict]:
    """Per-region gain a and offset b so adjacent regions match in mean and contrast on their overlaps, with a weak pull
    to the identity and the ``anchors`` held at it (least squares; clamped to safe ranges)."""
    rows, rhs = [], []
    for p in pairs:
        r, q = p["regions"]
        wgt = math.sqrt(min(p["overlap_px"], 4096) / 4096.0)
        row = np.zeros(2 * n)
        row[r], row[q], row[n + r], row[n + q] = p["mean"][0], -p["mean"][1], 1.0, -1.0
        rows.append(wgt * row)
        rhs.append(0.0)
        row = np.zeros(2 * n)
        row[r], row[q] = p["std"][0], -p["std"][1]
        rows.append(wgt * row)
        rhs.append(0.0)
    for k in range(n):
        f = ANCHOR_WEIGHT if k in anchors else 1.0
        row = np.zeros(2 * n)
        row[k] = PRIOR_GAIN_DN * f
        rows.append(row)
        rhs.append(PRIOR_GAIN_DN * f)
        row = np.zeros(2 * n)
        row[n + k] = PRIOR_OFFSET * f
        rows.append(row)
        rhs.append(0.0)
    z, *_ = np.linalg.lstsq(np.array(rows), np.array(rhs), rcond=None)
    gain, offset = np.clip(z[:n], *GAIN_RANGE), np.clip(z[n:], *OFFSET_RANGE)
    clamped = int(np.sum(gain != z[:n]) + np.sum(offset != z[n:]))
    return gain, offset, {"method": "weighted least squares on overlap means and standard deviations, weak prior to "
                                    "gain 1 and offset 0", "prior_gain_dn": PRIOR_GAIN_DN, "prior_offset": PRIOR_OFFSET,
                          "anchored_regions": sorted(anchors), "anchor_weight": ANCHOR_WEIGHT,
                          "gain_range": list(GAIN_RANGE), "offset_range_dn": list(OFFSET_RANGE), "clamped_values": clamped}


def harmonize(labels: np.ndarray, regions: list[dict], layer_of: Callable[[dict], tuple[np.ndarray, np.ndarray]],
              cfg: dict, incompatible: Callable[[dict, dict, tuple, np.ndarray], str | None],
              anchors: set[int] = frozenset()) -> tuple[np.ndarray, np.ndarray, dict]:
    """Seam harmonization (r3 §14.4): fit per-region gain/offset on overlaps, the ``anchors`` held at the identity, then
    blend each region's harmonized layer with nonnegative normalised weights (box-filtered region masks) within
    ``feather_px`` of a seam. Seams flagged by ``incompatible`` are neither fitted nor feathered. Returns (image,
    own-weight map, record)."""
    feather = int(cfg.get("feather_px", 8))
    band_px = int(cfg.get("fit_band_px", 16))
    shape = labels.shape
    pairs, rejected = [], []
    hard = np.zeros(shape, bool)
    for (r, q), (yy, xx) in sorted(_boundaries(labels).items()):
        ra, qa = regions[r], regions[q]
        (x0, y0, x1, y1), band = _band(shape, yy, xx, band_px)
        lab = labels[y0:y1, x0:x1]
        lr, vr = layer_of(ra)
        lq, vq = layer_of(qa)
        sel = band & ((lab == r) | (lab == q)) & vr[y0:y1, x0:x1] & vq[y0:y1, x0:x1]
        why = incompatible(ra, qa, (x0, y0, x1, y1), band)
        if why is None and int(sel.sum()) < MIN_OVERLAP_PX:
            why = f"overlap of {int(sel.sum())} px is below {MIN_OVERLAP_PX} px"
        if why is not None:
            rejected.append({"regions": [r, q], "slots": [ra["slot"], qa["slot"]], "boundary_px": int(len(yy)), "reason": why})
            if feather > 0:
                (hx0, hy0, hx1, hy1), hb = _band(shape, yy, xx, feather)
                hard[hy0:hy1, hx0:hx1] |= hb
            continue
        a, b = lr[y0:y1, x0:x1][sel], lq[y0:y1, x0:x1][sel]
        pairs.append({"regions": [r, q], "slots": [ra["slot"], qa["slot"]], "overlap_px": int(sel.sum()),
                      "boundary_px": int(len(yy)), "mean": [float(a.mean()), float(b.mean())],
                      "std": [float(a.std()), float(b.std())]})
    gain, offset, solver = _solve_gain_offset(len(regions), pairs, anchors)
    num = np.zeros(shape, np.float32)
    den = np.zeros(shape, np.float32)
    own = np.zeros(shape, np.float32)
    own_w = np.zeros(shape, np.float32)
    k = 2 * feather + 1
    for reg in regions:
        r = reg["id"]
        bx0, by0, bx1, by1 = reg["bbox"]
        x0, y0 = max(0, bx0 - feather), max(0, by0 - feather)
        x1, y1 = min(shape[1], bx1 + feather), min(shape[0], by1 + feather)
        mask = (labels[y0:y1, x0:x1] == r).astype(np.float32)
        wgt = cv2.blur(mask, (k, k), borderType=cv2.BORDER_REFLECT) if feather > 0 else mask
        lr, vr = layer_of(reg)
        val = float(gain[r]) * lr[y0:y1, x0:x1] + float(offset[r])
        wv = wgt * vr[y0:y1, x0:x1]
        num[y0:y1, x0:x1] += wv * val
        den[y0:y1, x0:x1] += wv
        inside = mask > 0
        own[y0:y1, x0:x1][inside] = val[inside]
        own_w[y0:y1, x0:x1][inside] = wv[inside]
    out = np.where(den > 1e-6, num / np.maximum(den, 1e-6), own)
    out = np.where(hard, own, out)
    weight_own = np.where(hard, 1.0, np.where(den > 1e-6, own_w / np.maximum(den, 1e-6), 1.0)).astype(np.float32)
    out = np.where(labels >= 0, out, 0.0).astype(np.float32)
    record = {
        "regions": [{**{k2: reg[k2] for k2 in ("id", "slot", "pixels")}, "gain": round(float(gain[reg["id"]]), 6),
                     "offset_dn": round(float(offset[reg["id"]]), 4)} for reg in regions],
        "pairs_fitted": [{**p, "mean": [round(v, 4) for v in p["mean"]], "std": [round(v, 4) for v in p["std"]]} for p in pairs],
        "pairs_rejected": rejected, "feather_px": feather, "fit_band_px": band_px, "solver": solver,
        "weights": "box-filtered region masks of width 2*feather_px+1: nonnegative, normalised to sum 1 over the regions "
                   "with a valid layer at the pixel; rejected seams keep each pixel's own region (hard seam)",
        "blended_pixels": int(np.sum((weight_own < 0.999) & (labels >= 0))),
    }
    return out, weight_own, record


# -- blur estimate and deconvolution -----------------------------------------------------------------------------------
def _grad(x: np.ndarray) -> np.ndarray:
    gy, gx = np.gradient(x)
    return np.hypot(gx, gy)


# The discrete gradient of a sampled edge adds blur of its own; this offset (in px^2, removed in quadrature) is calibrated
# on synthetic steps of known blur (blur 0.5–2.5 px recovered within about 0.15 px without noise; noise lowers large
# estimates): tests/unit/test_processing.py::test_blur_estimate_recovers_known_radii.
CALIBRATION_OFFSET_SQ = 0.40


def estimate_blur_sigma(x: np.ndarray, valid: np.ndarray, exclude: np.ndarray | None = None) -> tuple[float | None, dict]:
    """Gaussian blur radius (native px) from edges by the reblur gradient ratio (Zhuo & Sim, 2011): reblurring a step
    edge of blur s by r changes its peak gradient by sqrt(s^2 + r^2) / s. ``x`` is a float image in [0, 1]. Returns
    (sigma or None when fewer than MIN_EDGE_SAMPLES edges qualify, details)."""
    s0, sr = 0.5, 1.0
    g1 = _grad(cv2.GaussianBlur(x, (0, 0), s0))
    g2 = _grad(cv2.GaussianBlur(x, (0, 0), math.hypot(s0, sr)))
    usable = cv2.erode(valid.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    if exclude is not None:
        usable &= ~exclude
    info = {"method": "reblur gradient ratio at Canny edges (Zhuo & Sim 2011), median over edges",
            "presmoothing_px": s0, "reblur_px": sr, "edge_samples": 0}
    if not usable.any():
        return None, info
    u8 = np.clip(np.rint(cv2.GaussianBlur(x, (0, 0), s0) * 255.0), 0, 255).astype(np.uint8)
    sobel = np.hypot(cv2.Sobel(u8, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(u8, cv2.CV_32F, 0, 1, ksize=3))
    hi = float(np.percentile(sobel[usable], 95))  # the strongest 5 % of gradients start an edge
    edges = cv2.Canny(u8, max(1.0, hi / 2.0), max(2.0, hi), L2gradient=True) > 0
    sel = edges & usable & (g2 > 1e-6)
    ratio = g1[sel] / g2[sel]
    ratio = ratio[ratio > 1.001]
    info["edge_samples"] = int(ratio.size)
    if ratio.size < MIN_EDGE_SAMPLES:
        return None, info
    s2 = sr * sr / (ratio * ratio - 1.0) - s0 * s0 - CALIBRATION_OFFSET_SQ
    est = np.sqrt(np.clip(s2, 0.0, None))
    sigma_raw = float(np.median(est))
    info.update({"sigma_raw_px": round(sigma_raw, 4), "quartiles_px": [round(float(v), 4) for v in np.percentile(est, (25, 75))]})
    return float(np.clip(sigma_raw, *BLUR_ESTIMATE_RANGE)), info


def _wiener(x: np.ndarray, sigma: float, k: float) -> np.ndarray:
    """Wiener filter H / (H^2 + k) for a Gaussian OTF H, scaled by (1 + k) so flat areas keep their brightness."""
    pad = int(math.ceil(4 * sigma)) + 8
    xp = cv2.copyMakeBorder(x, pad, pad, pad, pad, cv2.BORDER_REFLECT)
    fy = np.fft.fftfreq(xp.shape[0])[:, None]
    fx = np.fft.rfftfreq(xp.shape[1])[None, :]
    otf = np.exp(-2.0 * math.pi ** 2 * sigma ** 2 * (fx ** 2 + fy ** 2))
    y = np.fft.irfft2(np.fft.rfft2(xp) * (otf * (1.0 + k) / (otf ** 2 + k)), s=xp.shape)
    return y[pad:-pad, pad:-pad].astype(np.float32)


def _richardson_lucy(x: np.ndarray, sigma: float, iterations: int) -> np.ndarray:
    eps = 1e-4
    d = np.clip(x, eps, None).astype(np.float32)
    u = d.copy()
    for _ in range(int(iterations)):
        conv = cv2.GaussianBlur(u, (0, 0), sigma, borderType=cv2.BORDER_REFLECT)
        u = u * cv2.GaussianBlur(d / np.maximum(conv, eps), (0, 0), sigma, borderType=cv2.BORDER_REFLECT)
    return u


def deconvolve(x: np.ndarray, valid: np.ndarray, cfg: dict, exclude: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
    """Deblur a float image in [0, 1] with a Gaussian PSF of the set or estimated radius. Invalid pixels are filled
    from their surroundings for the filter and stay invalid."""
    info: dict = {"method": cfg["method"], "psf": "Gaussian"}
    if cfg.get("sigma") is not None:
        sigma, info["sigma_source"] = float(cfg["sigma"]), "set"
    else:
        est, details = estimate_blur_sigma(x, valid, exclude)
        info["estimate"] = details
        if est is None:
            sigma, info["sigma_source"] = DEFAULT_SIGMA, f"default {DEFAULT_SIGMA} px (estimate unavailable: too few edges)"
        else:
            sigma, info["sigma_source"] = est, "estimated"
    info["sigma_px"] = round(sigma, 4)
    filled = _fill_invalid(x, valid)
    if cfg["method"] == "wiener":
        info["k"] = float(cfg.get("k", 0.02))
        y = _wiener(filled, sigma, info["k"])
    else:
        info["iterations"] = int(cfg.get("iterations", 15))
        y = _richardson_lucy(filled, sigma, info["iterations"])
    return np.where(valid, y, 0.0).astype(np.float32), info


# -- views ---------------------------------------------------------------------------------------------------------------
def _product_kind(pkg: _Pkg, product: str) -> dict:
    for p in pkg.manifest.get("products", []):
        if p.get("name") == product:
            return p
    raise ProcessError(f"unknown product {product!r}")


def view_label(stages: list[str], preset: str | None = None) -> str:
    """The label of a processed view: that it is processed, and how (r3 §14.5, I12; wording [r3-D5])."""
    words = ", ".join(STAGE_WORDS[s] for s in stages)
    head = f"Processed fusion ({preset})" if preset else "Processed view"
    return f"{head} — {words}"


LEGACY_LABEL_TAILS = ("; not unchanged source pixels", " — not unchanged source pixels")  # views made before [r3-D5]


def shown_label(label: str) -> str:
    """Display legacy records without rewriting them: current preset names and no pre-D5 disclaimer tail."""
    for tail in LEGACY_LABEL_TAILS:
        if label.endswith(tail):
            label = label[:-len(tail)]
            break
    return label.replace("Processed fusion (strong)", "Processed fusion (medium)", 1)


def _save_preset_image(root: Path, rec: dict, cancel_check=None) -> None:
    """Publish a discoverable copy, retaining the versioned view and all its lineage (r3-D11)."""
    preset = rec["preset"]
    stem, title = {"gentle": ("gentle_processed", "Gentle processed"),
                   "strong": ("medium_processed", "Medium processed")}[preset]
    if cancel_check is not None:
        cancel_check()
    for p in [*rec["parents"], *rec["outputs"].values()]:
        if file_sha256(root / p["path"]) != p["sha256"]:
            raise ProcessError(f"preset file changed: {p['path']}")
    image_path = root / "images" / f"{stem}.png"
    meta_path = image_path.with_suffix(".json")
    named = json.loads(json.dumps(rec))
    named["label"] = title
    named["outputs"]["image"]["path"] = f"images/{stem}.png"
    named["output"] = named["outputs"]["image"]
    digest = rec["output"]["sha256"]
    same_image = image_path.is_file() and file_sha256(image_path) == digest
    old = None
    if meta_path.exists():
        try:
            old = json.loads(meta_path.read_text(encoding="utf-8"))
        except (ValueError, OSError) as exc:
            raise ProcessError(f"cannot replace unrelated file: {meta_path.name}") from exc
        if not isinstance(old, dict) or not (old.get("schema") == SCHEMA and old.get("kind") == "processed_fusion"
                and old.get("class") == "NUMERICAL_VIEW" and old.get("preset") == preset
                and old.get("output", {}).get("path") == named["output"]["path"]):
            raise ProcessError(f"cannot replace unrelated file: {meta_path.name}")
    elif image_path.exists() and not same_image:
        raise ProcessError(f"cannot replace unrelated file: {image_path.name}")
    if not same_image:
        atomic_write_bytes(image_path, (root / rec["output"]["path"]).read_bytes())
    if old != named:
        atomic_write_bytes(meta_path, json.dumps(named, indent=2, sort_keys=True).encode("utf-8"))


def display_steps(xf: np.ndarray, valid: np.ndarray, transitions: list[np.ndarray],
                  view: ViewParams) -> tuple[np.ndarray, int]:
    """Stage 5 of a processed view (r3 §14.5): the viewing aid on the floating-point image, sharpening reduced near
    processing transitions and invalid pixels (§14.2). Returns the image and the suppression distance."""
    dist = int(math.ceil(3 * float(view.unsharp["sigma"]))) if view.unsharp else 0
    w = suppression_weights(valid, transitions, dist) if view.unsharp else np.ones(valid.shape, np.float32)
    out, _ = apply_view_ops(xf, valid, w, view)
    return out, dist


def _quantize(xf: np.ndarray, valid: np.ndarray) -> np.ndarray:
    return np.where(valid, np.round(np.clip(xf, 0.0, 1.0) * 255.0), 0).astype(np.uint8)


def _statistics(out: np.ndarray, parent: np.ndarray, valid: np.ndarray) -> dict:
    nvalid = max(1, int(valid.sum()))
    parent_clipped = int(np.count_nonzero(valid & ((parent == 0) | (parent == 255))))
    view_clipped = int(np.count_nonzero(valid & ((out == 0) | (out == 255))))
    diff = np.abs(out.astype(np.int16) - parent.astype(np.int16))[valid]
    return {
        "valid_pixels": int(valid.sum()), "clipped_fraction_parent": round(parent_clipped / nvalid, 6),
        "clipped_fraction_view": round(view_clipped / nvalid, 6),
        "clipped_fraction_added": round(max(0, view_clipped - parent_clipped) / nvalid, 6),
        "clip_warning": max(0, view_clipped - parent_clipped) / nvalid > CLIP_WARNING_FRACTION,
        "mean_abs_change_dn": round(float(diff.mean()) if diff.size else 0.0, 4),
        "p99_abs_change_dn": round(float(np.percentile(diff, 99)) if diff.size else 0.0, 4),
    }


def display_on_base(run_dir: str | Path, product: str, base: np.ndarray, view: ViewParams | None) -> tuple[np.ndarray, dict]:
    """The display steps of a processed preview, recomputed on its stored base (the floating-point image before the
    display steps, ``views/<id>.base.npy`` of a preview folder) for another set of display settings ([r3-D4]). The
    same function on the same input as ``render_processed``, so the result equals the full computation; only reads."""
    root = Path(run_dir)
    parent = read_png(root / product_files(root, product)[0])
    valid, transitions, _ = product_transitions(root, product)
    if base.shape != valid.shape:
        raise ProcessError(f"the stored image is {base.shape}, the product is {valid.shape}")
    xf = base.copy()
    if view is not None:
        view.validate()
        xf, _ = display_steps(xf, valid, transitions, view)
    out = _quantize(xf, valid)
    return out, _statistics(out, parent, valid)


def render_processed(run_dir: str | Path, product: str, params: ProcessParams, cancel_check=None,
                     progress: Callable[[str], None] | None = None,
                     layer_cache: dict | None = None,
                     keep_base: bool = False) -> tuple[np.ndarray, dict, dict[str, np.ndarray], _Pkg]:
    """Pure computation of a processed view: (uint8 image, record fields, companion maps, package lineage).
    ``keep_base`` adds maps["base"]: the floating-point image before the display steps (see ``display_on_base``)."""
    runtime.configure()
    root = Path(run_dir)
    params.validate(product)
    pkg = _load(root)
    prod = _product_kind(pkg, product)
    image_rel, valid_rel, _ = product_files(root, product)
    parent = pkg.png(image_rel, "parent_image", product=product)
    valid = pkg.png(valid_rel, "validity") > 0
    _, transitions, transition_rels = product_transitions(root, product)
    for rel in transition_rels:
        pkg.read(rel.split(" ")[0], "transitions")
    timings: dict[str, float] = {}
    fields: dict = {}
    maps: dict[str, np.ndarray] = {}
    t = time.time()

    def lap(name: str) -> None:
        nonlocal t
        timings[name] = round(time.time() - t, 3)
        t = time.time()

    units = {"done": 0, "total": 0}  # progress units: layers, then harmonization, deblurring and the viewing aid
    tail = (params.deconvolve is not None) + (params.view() is not None)

    def say(msg: str) -> None:  # a unit starts: the units before it are done
        if progress is not None:
            progress(msg, min(units["done"], units["total"]), units["total"])
        units["done"] += 1
        if cancel_check is not None:
            cancel_check()

    x = parent.astype(np.float32)
    frames_used = np.zeros(parent.shape, np.uint16)
    stages = params.stages()
    composite_path = product == "best_region" and (params.group_mean or params.harmonize is not None or params.nlm is not None)
    units["total"] = tail + (0 if composite_path else int(params.group_mean or params.nlm is not None))
    if composite_path:
        slot_map = np.load(pkg.read(prod["slot_map"], "source_map"), allow_pickle=False)
        labels, regions = composite_regions(slot_map)
        keys = sorted({(pkg.group_of[r["slot"]] if params.group_mean else r["slot"]) for r in regions})
        units["total"] = tail + len(keys) + (params.harmonize is not None)
        layers: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        groups_record: dict[str, dict] = {}
        margin = (int(params.harmonize.get("feather_px", 8)) + int(params.harmonize.get("fit_band_px", 16))
                  if params.harmonize is not None else 0)
        for i, key in enumerate(keys):
            what = "averaging appearance group" if params.group_mean else "reading source frame"
            say(f"processing: {what} {i + 1} of {len(keys)}" + (", then non-local means" if params.nlm is not None else ""))
            slots = _group_slots(pkg, key) if params.group_mean else [key]
            mean, count = _layer(pkg, slots, cancel_check, layer_cache)
            if params.nlm is not None:
                used = [r for r in regions if (pkg.group_of[r["slot"]] if params.group_mean else r["slot"]) == key]
                pad = margin + int(params.nlm.get("search_px", 21)) // 2 + int(params.nlm.get("template_px", 7)) // 2
                bx0 = max(0, min(r["bbox"][0] for r in used) - pad)
                by0 = max(0, min(r["bbox"][1] for r in used) - pad)
                bx1 = min(mean.shape[1], max(r["bbox"][2] for r in used) + pad)
                by1 = min(mean.shape[0], max(r["bbox"][3] for r in used) + pad)
                # Only this group's regions and the harmonization margin around them are used afterwards.
                need = np.isin(labels, [r["id"] for r in used]).astype(np.uint8)
                if margin:
                    need = cv2.dilate(need, np.ones((2 * margin + 1, 2 * margin + 1), np.uint8))
                mean = _nlm(mean, count > 0, params.nlm, (bx0, by0, bx1, by1), need.astype(bool))
            layers[key] = (mean, count)
            if params.group_mean:
                groups_record[str(key)] = {"slots": slots, "ordinals": [int(pkg.frames[s]["decoded_ordinal"]) for s in slots]}
        lap("layers")

        def layer_of(reg: dict) -> tuple[np.ndarray, np.ndarray]:
            mean, count = layers[pkg.group_of[reg["slot"]] if params.group_mean else reg["slot"]]
            return mean, count > 0

        for reg in regions:  # how many frames each pixel's own (region) value averages
            bx0, by0, bx1, by1 = reg["bbox"]
            inside = labels[by0:by1, bx0:bx1] == reg["id"]
            count = layers[pkg.group_of[reg["slot"]] if params.group_mean else reg["slot"]][1]
            frames_used[by0:by1, bx0:bx1][inside] = count[by0:by1, bx0:bx1][inside]
        if params.harmonize is not None:
            say("processing: harmonizing seams")
            seams = pkg.json("provenance/seams.json", "seams")
            rel_off = {tuple(sorted(int(s) for s in rec["slots"])): float(rec.get("relative_offset_px") or 0.0) for rec in seams}
            limit = float(params.harmonize.get("max_relative_offset_px", 1.0))
            align = pkg.png("maps/local_alignment_status.png", "alignment_status") \
                if (root / "maps/local_alignment_status.png").is_file() else None

            def incompatible(ra: dict, qa: dict, box: tuple, band: np.ndarray) -> str | None:
                off = rel_off.get(tuple(sorted((ra["slot"], qa["slot"]))), 0.0)
                if off > limit:
                    return f"relative offset {off:.2f} px > {limit} px"
                x0, y0, x1, y1 = box
                if align is not None and np.isin(align[y0:y1, x0:x1][band], (3, 4)).any():
                    return "local alignment contradiction or ambiguity at the seam"
                for s in (ra["slot"], qa["slot"]):
                    for rx0, ry0, rx1, ry1 in pkg.excluded.get(s, []):
                        sub = band[max(ry0 - y0, 0):max(ry1 - y0, 0), max(rx0 - x0, 0):max(rx1 - x0, 0)]
                        if sub.any():
                            return f"recorded local contradiction of slot {s} at the seam"
                return None

            anchors = ({r["id"] for r in regions if r["slot"] == pkg.reference_slot}
                       or {max(regions, key=lambda r: r["pixels"])["id"]})
            x, own_weight, hrec = harmonize(labels, regions, layer_of, params.harmonize, incompatible, anchors)
            hrec["anchor_rule"] = ("regions supplied by the reference frame keep gain 1 and offset 0 (or the largest region "
                                   "when the reference supplies none); the other regions adapt to them")
            for r in hrec["regions"]:
                r["ordinal"] = int(pkg.frames[r["slot"]]["decoded_ordinal"])
                r["group"] = pkg.group_of.get(r["slot"])
            fields["harmonization"] = hrec
            maps["blend"] = np.where((own_weight < 0.999) & (labels >= 0), 255, 0).astype(np.uint8)
            lap("harmonize")
        else:
            x = np.zeros(parent.shape, np.float32)
            for reg in regions:
                bx0, by0, bx1, by1 = reg["bbox"]
                inside = labels[by0:by1, bx0:bx1] == reg["id"]
                x[by0:by1, bx0:bx1][inside] = layer_of(reg)[0][by0:by1, bx0:bx1][inside]
        if params.group_mean:
            fields["groups"] = groups_record
        fields["regions_count"] = len(regions)
    elif params.group_mean:
        group = int(prod["appearance_group"]) if "appearance_group" in prod else pkg.group_of.get(pkg.reference_slot)
        if group is None:
            raise ProcessError(f"{product}: no appearance group is recorded for its frames")
        slots = [int(s) for s in prod.get("group_slots", [])] or _group_slots(pkg, group)
        say("processing: averaging the appearance group" + (", then non-local means" if params.nlm is not None else ""))
        mean, count = _layer(pkg, slots, cancel_check, layer_cache)
        if params.nlm is not None:
            mean = _nlm(mean, count > 0, params.nlm, (0, 0, mean.shape[1], mean.shape[0]))
        x, frames_used = np.where(valid, mean, 0.0).astype(np.float32), np.where(valid, count, 0).astype(np.uint16)
        fields["groups"] = {str(group): {"slots": slots, "ordinals": [int(pkg.frames[s]["decoded_ordinal"]) for s in slots]}}
        lap("layers")
    elif params.nlm is not None:
        say("processing: non-local means")
        x = _nlm(x, valid, params.nlm, (0, 0, x.shape[1], x.shape[0]))
        frames_used = valid.astype(np.uint16)
        lap("nlm")
    else:
        frames_used = valid.astype(np.uint16)
    if params.nlm is not None:
        fields["nlm"] = {"implementation": f"OpenCV {cv2.__version__} fastNlMeansDenoising on the rounded 8-bit layer",
                         **params.nlm, "scope": "each appearance-group layer separately" if params.group_mean else "the image"}
    xf = np.clip(x / 255.0, 0.0, 1.0).astype(np.float32)
    transition_mask = np.zeros(valid.shape, bool)
    for tmask in transitions:
        transition_mask |= tmask
    if params.deconvolve is not None:
        say("processing: deblurring")
        y, dinfo = deconvolve(xf, valid, params.deconvolve, exclude=cv2.dilate(transition_mask.astype(np.uint8),
                                                                              np.ones((9, 9), np.uint8)).astype(bool))
        dist = int(math.ceil(3 * dinfo["sigma_px"]))
        w = suppression_weights(valid, transitions, dist)
        xf = xf + w * (y - xf)
        dinfo["suppression"] = {"distance_px": dist, "transitions": transition_rels,
                                "ramp": "linear from 0 at a transition or invalid pixel to 1 at the distance"}
        fields["deconvolution"] = dinfo
        lap("deconvolve")
    if keep_base:  # the image before the display steps, for instant display changes on a preview ([r3-D4])
        maps["base"] = xf.copy()
    view = params.view()
    if view is not None:
        say("processing: viewing aid")
        xf, dist = display_steps(xf, valid, transitions, view)
        fields["viewing_aid_suppression"] = {"distance_px": dist, "transitions": transition_rels}
        if view.clahe is not None:
            fields["local_contrast"] = LOCAL_CONTRAST
        lap("viewing_aid")
    out = _quantize(xf, valid)
    fields["statistics"] = {
        **_statistics(out, parent, valid),
        "frames_averaged": {str(int(v)): int(c) for v, c in zip(*np.unique(frames_used[valid], return_counts=True), strict=True)},
    }
    fields["timing_s"] = timings
    maps["frames"] = np.clip(frames_used, 0, 255).astype(np.uint8)
    fields["operation_order"] = stages
    return out, fields, maps, pkg


def named_image_path(root: Path, title: str, sha256: str) -> str:
    """Readable standard result name; preserve any different historical result."""
    from .archive_paths import relative_path

    if "/" in title:
        raise ValueError("image title must be a filename")
    rel = relative_path(f"views/{title}.png")
    if (root / rel).exists() and file_sha256(root / rel) != sha256:
        rel = relative_path(f"views/{title}-{sha256[:20]}.png")
    return rel


def create_processed_view(run_dir: str | Path, product: str, params: ProcessParams, preset: str | None = None,
                          out_dir: str | Path | None = None, cancel_check=None, progress=None,
                          layer_cache: dict | None = None, keep_base: bool = False, image_title: str | None = None) -> dict:
    """Compute a processed view and write ``views/<id>.png`` with its companion maps and ``views/<id>.json`` (written
    last). ``out_dir`` writes the same files under ``<out_dir>/views/`` instead (a preview; see adopt_view). A preview
    with ``keep_base`` also writes ``views/<id>.base.npy``, the image before the display steps (``display_on_base``);
    it is not part of the record and is never adopted into a package."""
    root = Path(run_dir)
    vid = params.view_id(product, preset)
    started = time.time()
    keep_base = keep_base and out_dir is not None  # a package's views/ holds only files its records claim
    out, fields, maps, pkg = render_processed(root, product, params, cancel_check, progress, layer_cache, keep_base)
    parent_rel = product_files(root, product)[0]
    files = {"image": (f"views/{vid}.png", out), "frames_averaged": (f"views/{vid}.frames.png", maps["frames"])}
    if "blend" in maps:
        files["blend"] = (f"views/{vid}.blend.png", maps["blend"])
    encoded = {k: (rel, encode_png(arr)) for k, (rel, arr) in files.items()}
    dest = Path(out_dir) if out_dir is not None else root
    if image_title:
        data = encoded["image"][1]
        encoded["image"] = (named_image_path(dest, image_title, hashlib.sha256(data).hexdigest()), data)
    stages = fields.pop("operation_order")
    record = {
        "schema": SCHEMA, "view_id": vid, "class": VIEW_CLASS, "kind": "processed_fusion" if preset else "processed",
        "preset": preset, "label": view_label(stages, preset),
        "parent": {"product": product, "path": parent_rel, "sha256": pkg.parents[parent_rel]["sha256"]},
        "parents": sorted(pkg.parents.values(), key=lambda p: (p["role"] != "parent_image", p["path"])),
        "parameters": params.canonical(), "operation_order": stages,
        "samples": "Every valid pixel is computed, not copied: frames_averaged gives how many aligned frames of one "
                   "appearance group each value averages (1 = a single frame), blend marks feathered seam pixels.",
        **fields,
        "outputs": {k: {"path": rel, "sha256": hashlib.sha256(data).hexdigest()} for k, (rel, data) in encoded.items()},
        "app_version": __version__, "algorithm_id": ALGORITHM_ID, "processing_version": PROCESSING_VERSION,
        "elapsed_s": round(time.time() - started, 3),
    }
    record["output"] = record["outputs"]["image"]
    staging = dest / "views" / f".staging-{uuid.uuid4().hex[:8]}"
    staging.mkdir(parents=True, exist_ok=True)
    try:
        for rel, data in encoded.values():
            atomic_write_bytes(staging / Path(rel).name, data)
        atomic_write_bytes(staging / f"{vid}.json", json.dumps(record, indent=1).encode("utf-8"))
        if cancel_check is not None:
            cancel_check()
        for rel, _ in encoded.values():  # images first, the record last: a record never names a missing file
            (staging / Path(rel).name).replace(dest / rel)
        if keep_base:
            np.save(staging / f"{vid}.base.npy", maps["base"], allow_pickle=False)
            (staging / f"{vid}.base.npy").replace(dest / "views" / f"{vid}.base.npy")
        (staging / f"{vid}.json").replace(dest / "views" / f"{vid}.json")
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    changed = [p["path"] for p in record["parents"] if file_sha256(root / p["path"]) != p["sha256"]]
    if changed:  # I07: belt and braces
        raise ProcessError(f"parent files changed while creating a view: {changed[:5]}")
    return record


def create_processed_fusion(run_dir: str | Path, presets=("standard",), cancel_check=None, progress=None) -> list[dict]:
    """Build the three standard results (r3 §21.4z), reusing unchanged saved views.

    Explicit legacy presets retain their original named-copy behavior under images/.
    Those presets run on parallel threads and share their group layers
    (IRIS-037 P1.6); each view is the one a preset computed alone. Records are returned in preset order, and the first
    failure in that order is raised. Progress counts the units done in all presets together, so it never goes back."""
    if tuple(presets) == ("standard",):
        from .image_bases import create_standard_views
        return create_standard_views(Path(run_dir), cancel_check=cancel_check, progress=progress)
    runtime.configure()  # legacy parallel presets also need parent-thread initialization
    root = Path(run_dir)
    layer_cache = LayerCache()  # the presets average the same groups: read and average each frame once
    n = len(presets)
    lock = threading.Lock()
    units: dict[str, tuple[int, int]] = {}  # preset -> (done, total) of its last progress report

    def per_preset(preset: str):
        def report(m, d=None, t=None) -> None:
            with lock:
                if t:
                    units[preset] = (int(d or 0), int(t))
                total = sum(u[1] for u in units.values()) + (n - len(units)) * max((u[1] for u in units.values()), default=0)
                title = "medium" if preset == "strong" else preset
                progress(f"{m} ({title})", sum(u[0] for u in units.values()) if t else None, total if t else None)
        return report

    def one(preset: str) -> dict:
        params = ProcessParams.preset(preset)
        vid = params.view_id("best_region", preset)
        meta = root / "views" / f"{vid}.json"
        if meta.is_file():
            rec = json.loads(meta.read_text(encoding="utf-8"))
            if all((root / o["path"]).is_file() and file_sha256(root / o["path"]) == o["sha256"] for o in rec["outputs"].values()):
                _save_preset_image(root, rec, cancel_check)
                return rec
        rec = create_processed_view(root, "best_region", params, preset, cancel_check=cancel_check,
                                    progress=None if progress is None else per_preset(preset), layer_cache=layer_cache)
        _save_preset_image(root, rec, cancel_check)
        return rec

    with ThreadPoolExecutor(max(1, n), thread_name_prefix="iris-preset") as pool:
        return list(pool.map(one, presets))


def adopt_view(run_dir: str | Path, staged_root: str | Path, view_id: str) -> dict:
    """Save a previewed view into the package: re-check every parent hash against the package, then copy the outputs
    and the record (last). Never modifies an existing file."""
    root, staged = Path(run_dir), Path(staged_root)
    rec = json.loads((staged / "views" / f"{view_id}.json").read_text(encoding="utf-8"))
    changed = [p["path"] for p in rec.get("parents", []) if file_sha256(root / p["path"]) != p["sha256"]]
    if changed:
        raise ProcessError(f"the package changed since the preview: {changed[:5]}")
    for o in rec["outputs"].values():
        src = staged / o["path"]
        if file_sha256(src) != o["sha256"]:
            raise ProcessError(f"preview output {o['path']} does not match its record")
    (root / "views").mkdir(exist_ok=True)
    for o in rec["outputs"].values():
        atomic_write_bytes(root / o["path"], (staged / o["path"]).read_bytes())
    atomic_write_bytes(root / "views" / f"{view_id}.json", (staged / "views" / f"{view_id}.json").read_bytes())
    return rec


def list_views(run_dir: str | Path) -> list[dict]:
    """Every view record of a package (v1 viewing aids and v2 processed views), sorted by id."""
    vdir = Path(run_dir) / "views"
    out = []
    for meta in sorted(vdir.glob("*.json")) if vdir.is_dir() else []:
        try:
            out.append(json.loads(meta.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            continue
    return out


def processed_fusion_views(run_dir: str | Path) -> dict[str, dict]:
    """The package's processed fusion views by preset: the record made with the preset's current parameters, else the
    most recently written one (a package can hold views made by an earlier version of a preset)."""
    root = Path(run_dir)
    found: dict[str, tuple[bool, float, dict]] = {}
    for rec in list_views(root):
        preset = rec.get("preset")
        if rec.get("schema") != SCHEMA or rec.get("kind") != "processed_fusion" or not preset:
            continue
        current = (preset in PRESETS and rec.get("parameters") == ProcessParams.preset(preset).canonical()
                   and rec.get("processing_version") == PROCESSING_VERSION)
        meta = root / "views" / f"{rec.get('view_id')}.json"
        key = (current, meta.stat().st_mtime if meta.is_file() else 0.0)
        if preset not in found or key > found[preset][:2]:
            found[preset] = (*key, rec)
    return {p: v[2] for p, v in found.items()}
