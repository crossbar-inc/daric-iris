"""Bounded approximate layout placement; never part of primary registration/rendering.

Match large low-directionality regions first, with a boundary fallback for sparse layouts.
Search fixed rotation/scale/reflection grids and translation on bounded thumbnails.
Only verified in-memory snapshots enter this routine. All resampling is analysis-only.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass, replace

import cv2
import numpy as np

from . import gds_inspection as core
from . import inspection_workspace as workspace
from . import runtime

SELECTION_SECONDS = 6.0
SEARCH_SECONDS = 4.5
THUMBNAIL_SIDE = 160
STRUCTURE_SIDE = 600
REFINEMENT_SIDE = 400


@dataclass(frozen=True)
class Estimate:
    alignment: core.Alignment
    accepted: bool
    score: float
    candidates: int
    elapsed_seconds: float
    reason: str


@dataclass(frozen=True)
class _Candidate:
    score: float
    angle: float
    scale: float
    mirror: bool
    matrix: np.ndarray


@dataclass(frozen=True)
class _StructuralFit:
    candidate: _Candidate
    evaluations: int
    score: float = 0.
    reliable: bool = False


def _thumbnail(array: np.ndarray, side: int = THUMBNAIL_SIDE) -> tuple[np.ndarray, np.ndarray]:
    h, w = array.shape
    factor = min(1., side / max(h, w))
    # Explicit pixel-center mapping, including rounded thumbnail dimensions.
    tw, th = max(1, round(w * factor)), max(1, round(h * factor))
    sx, sy = tw / w, th / h
    mapping = np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1.]])
    return cv2.resize(array, (tw, th), interpolation=cv2.INTER_AREA), mapping


def _edges(array: np.ndarray) -> np.ndarray:
    blurred = cv2.GaussianBlur(array.astype(np.float32), (5, 5), .8)
    dx = cv2.Sobel(blurred, cv2.CV_32F, 1, 0)
    dy = cv2.Sobel(blurred, cv2.CV_32F, 0, 1)
    magnitude = np.sqrt(dx * dx + dy * dy)
    peak = float(magnitude.max())
    if peak > 0:
        magnitude /= peak
    return magnitude


def _regions(array: np.ndarray, valid: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Large quiet regions between directional blocks; lettering/fine wiring is suppressed.

    Structure tensor coherence ignores contrast polarity and resolves texture before
    reducing the matching grid. Keep only field-sized components, not a single chip ROI.
    All thresholds are fractions of the analysis field, independent of input identity.
    """
    h, w = array.shape
    factor = min(1., STRUCTURE_SIDE / max(h, w))
    shape = max(1, round(w * factor)), max(1, round(h * factor))
    scale = max(shape) / STRUCTURE_SIDE
    pixels = cv2.resize(array, shape, interpolation=cv2.INTER_AREA).astype(np.float32)
    support = np.ones(pixels.shape, np.uint8)
    closing = max(3, round(13 * scale) | 1)
    if valid is not None:
        support = np.uint8(cv2.resize(valid.astype(np.float32), shape, interpolation=cv2.INTER_AREA) >= .999999)
        pixels[support == 0] = 0
        support = cv2.erode(support, np.ones((closing, closing), np.uint8),
                            borderType=cv2.BORDER_CONSTANT, borderValue=0)
    pixels = cv2.GaussianBlur(pixels, (0, 0), max(.5, .8 * scale))
    dx = cv2.Sobel(pixels, cv2.CV_32F, 1, 0)
    dy = cv2.Sobel(pixels, cv2.CV_32F, 0, 1)
    sigma = max(1., 4 * scale)
    xx = cv2.GaussianBlur(dx * dx, (0, 0), sigma)
    yy = cv2.GaussianBlur(dy * dy, (0, 0), sigma)
    xy = cv2.GaussianBlur(dx * dy, (0, 0), sigma)
    energy = np.sqrt(xx + yy)
    coherence = np.sqrt((xx - yy) ** 2 + 4 * xy ** 2) / (xx + yy + 1e-5)
    median_energy = float(np.percentile(energy[support > 0], 50)) if np.any(support) else 0.
    coherence *= np.minimum(energy / max(median_energy, 1e-5), 1)
    regions = np.uint8(coherence < .15)
    opening = max(3, round(9 * scale) | 1)
    regions = cv2.morphologyEx(regions, cv2.MORPH_OPEN, np.ones((opening, opening), np.uint8))
    regions = cv2.morphologyEx(regions, cv2.MORPH_CLOSE, np.ones((closing, closing), np.uint8))
    regions[support == 0] = 0
    count, labels, stats, _ = cv2.connectedComponentsWithStats(regions)
    keep = [i for i in range(1, count) if .04 * regions.size <= stats[i, cv2.CC_STAT_AREA] <= .45 * regions.size]
    field = np.float32(np.isin(labels, keep))
    small, mapping = _thumbnail(array)
    return cv2.resize(field, (small.shape[1], small.shape[0]), interpolation=cv2.INTER_AREA), mapping


def _structural_edges(pixels: np.ndarray, support: np.ndarray, angle: float) -> np.ndarray:
    """Polarity-independent directional evidence; suppress short lettering/fine texture."""
    pixels = pixels.astype(np.float32).copy()
    pixels[~support] = 0
    # Preserve narrow perimeter structures that help distinguish wiring-phase
    # aliases. The five-pixel validity margin covers the explicit blur radius
    # (four) plus Sobel (one); no invalid sample can supply edge evidence.
    pixels = cv2.GaussianBlur(pixels, (9, 9), 1.)
    supported = cv2.erode(support.astype(np.uint8), np.ones((11, 11), np.uint8),
                          borderType=cv2.BORDER_CONSTANT, borderValue=0)
    gx = cv2.Sobel(pixels, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(pixels, cv2.CV_32F, 0, 1)
    c, s = math.cos(angle), math.sin(angle)
    edges = []
    length = max(5, round(max(pixels.shape) * .04) | 1)
    # Follow the already detected layout axes. Screen-axis openings otherwise
    # suppress oblique block boundaries and leave misleading wiring fragments.
    for gradient, direction in ((gx * c + gy * s, (-s, c)), (-gx * s + gy * c, (c, s))):
        dx, dy = (round(v * (length // 2)) for v in direction)
        kernel = np.zeros((2 * abs(dy) + 1, 2 * abs(dx) + 1), np.uint8)
        cv2.line(kernel, (abs(dx) - dx, abs(dy) - dy), (abs(dx) + dx, abs(dy) + dy), 1, 1)
        edge = cv2.morphologyEx(np.abs(gradient) * supported, cv2.MORPH_OPEN, kernel)
        edges.append(edge)
    field = np.dstack(edges)
    positive = field[field > 1e-5]
    if positive.size:
        field = np.minimum(field / max(float(np.percentile(positive, 85)), 1), 1)
    return field


def _refine_size_offset(candidate: _Candidate, image: core.InspectionImage, reference: core.Reference,
                        check: Callable[[], None], guard: Callable[[np.ndarray], bool] | None = None
                        ) -> tuple[_Candidate, int]:
    fit = _fit_size_offset(candidate, image, reference, check, guard)
    return fit.candidate, fit.evaluations


def _fit_size_offset(candidate: _Candidate, image: core.InspectionImage, reference: core.Reference,
                     check: Callable[[], None], guard: Callable[[np.ndarray], bool] | None = None, *, scale_radius: float = .08
                     ) -> _StructuralFit:
    """Local structural fit on a finer grid, with fixed rotation/reflection.

    The coarse confidence is retained. This is a bounded display placement, not
    pixel metrology. Weak, ambiguous or boundary-limited adjustments keep the seed.
    """
    check()
    source, source_map = _thumbnail(image.pixels, REFINEMENT_SIDE)
    layout, layout_map = _thumbnail(reference.masks[-1], REFINEMENT_SIDE)
    valid = cv2.resize(image.valid.astype(np.float32), (source.shape[1], source.shape[0]),
                       interpolation=cv2.INTER_AREA) >= .999999
    reference_h, reference_w = reference.masks[-1].shape
    # Refine the uniform pose the viewer can actually display. Rounded thumbnail
    # dimensions can otherwise leave a tiny anisotropy in the coarse matrix.
    displayed = workspace._from_matrix(candidate.matrix, reference_w, reference_h).matrix(reference_w, reference_h)
    pose = source_map @ displayed @ np.linalg.inv(layout_map)
    angle = math.atan2(pose[1, 0], pose[0, 0])
    source_edges = _structural_edges(source, valid, angle)
    if any(np.count_nonzero(source_edges[:, :, axis] > .15) < 40 for axis in (0, 1)):
        return _StructuralFit(candidate, 0)
    pad = REFINEMENT_SIDE
    target = np.pad(source_edges, ((pad, pad), (pad, pad), (0, 0)))
    support = np.pad(valid.astype(np.float32), pad)
    h, w = layout.shape
    corners = np.array([[0, 0, 1], [w - 1, 0, 1], [0, h - 1, 1], [w - 1, h - 1, 1.]]).T
    center = pose @ [(w - 1) / 2, (h - 1) / 2, 1]
    radius = max(4, round(max(source.shape) * .04))
    candidates: list[tuple[float, float, bool, np.ndarray]] = []
    seen: set[float] = set()
    baseline = 0.
    low_scale, high_scale = round(1 - scale_radius, 6), round(1 + scale_radius, 6)

    def evaluate(factor):
        nonlocal baseline
        check()
        factor = round(float(factor), 6)
        if factor in seen or not low_scale <= factor <= high_scale:
            return
        seen.add(factor)
        proposed = pose.copy()
        proposed[:2, :2] *= factor
        proposed[:2, 2] = center[:2] - proposed[:2, :2] @ [(w - 1) / 2, (h - 1) / 2]
        bounds = proposed @ corners
        low, high = np.floor(bounds[:2].min(axis=1)), np.ceil(bounds[:2].max(axis=1))
        tw, th = (high - low + 1).astype(int)
        if min(tw, th) < 16 or max(tw, th) > 2 * REFINEMENT_SIDE:
            return
        local = proposed.copy()
        local[:2, 2] -= low
        pixels = cv2.warpAffine(layout, local[:2], (int(tw), int(th)))
        coverage = cv2.warpAffine(np.ones(layout.shape, np.float32), local[:2], (int(tw), int(th))) >= .999999
        template = _structural_edges(pixels, coverage, angle)
        if any(np.count_nonzero(template[:, :, axis] > .15) < 40 for axis in (0, 1)):
            return
        x0, y0 = (low + pad - radius).astype(int)
        if x0 < 0 or y0 < 0 or x0 + tw + 2 * radius > target.shape[1] or y0 + th + 2 * radius > target.shape[0]:
            return
        crop = target[y0:y0 + th + 2 * radius, x0:x0 + tw + 2 * radius]
        # Balance the directions: dense wiring in one direction must not drown
        # out the other direction's block boundaries that constrain size/offset.
        scores = sum(cv2.matchTemplate(crop[:, :, axis], template[:, :, axis], cv2.TM_CCORR_NORMED)
                     for axis in (0, 1)) / 2
        weights = template.sum(axis=2)
        visible = cv2.matchTemplate(support[y0:y0 + th + 2 * radius, x0:x0 + tw + 2 * radius],
                                    weights, cv2.TM_CCORR) / max(float(weights.sum()), 1e-5)
        scores[visible < .90] = -1
        if factor == 1:
            baseline = round(float(scores[radius, radius]), 6)
        for _ in range(2):
            _, score, _, (x, y) = cv2.minMaxLoc(scores)
            if score <= 0:
                break
            boundary = x in (0, 2 * radius) or y in (0, 2 * radius) or factor in (low_scale, high_scale)
            offset = np.zeros(2)
            if 0 < x < 2 * radius and 0 < y < 2 * radius:
                for axis, (left, right) in enumerate(((scores[y, x - 1], scores[y, x + 1]),
                                                       (scores[y - 1, x], scores[y + 1, x]))):
                    curvature = float(left) + float(right) - 2 * score
                    if curvature < -1e-6:
                        offset[axis] = np.clip(.5 * (float(left) - float(right)) / curvature, -.5, .5)
            fitted = local.copy()
            fitted[:2, 2] += np.array([x + x0 - pad, y + y0 - pad]) + offset
            full = np.linalg.inv(source_map) @ fitted @ layout_map
            candidates.append((round(float(score), 6), factor, boundary, full))
            gap = max(3, radius // 2)
            scores[max(0, y - gap):y + gap + 1, max(0, x - gap):x + gap + 1] = -1

    evaluate(1.)
    for step in range(1, round(scale_radius / .02) + 1):
        evaluate(1 - step * .02)
        evaluate(1 + step * .02)
    if not candidates:
        return _StructuralFit(candidate, len(seen))
    seed = max(candidates, key=lambda c: c[0])
    for step in range(-8, 9):
        evaluate(seed[1] + step * .0025)
    check()
    candidates.sort(key=lambda c: -c[0])
    score, factor, boundary, matrix = candidates[0]
    if boundary or score < .35:
        return _StructuralFit(candidate, len(seen), score)
    refined = replace(candidate, scale=candidate.scale * factor, matrix=matrix)
    for rival_score, rival_factor, _, rival_matrix in candidates[1:]:
        rival = replace(candidate, scale=candidate.scale * rival_factor, matrix=rival_matrix)
        if _separation(refined, rival, reference) > 4 and score - rival_score < .004:
            return _StructuralFit(candidate, len(seen), score)
    if guard is not None and not guard(matrix):
        return _StructuralFit(candidate, len(seen), score)
    if score < baseline + .005:
        return _StructuralFit(candidate, len(seen), baseline, True)
    return _StructuralFit(refined, len(seen), score, True)


def _resolve_region_ambiguity(candidates: list[_Candidate], image: core.InspectionImage,
                              reference: core.Reference, check: Callable[[], None],
                              overlap: Callable[[np.ndarray], float]) -> tuple[_Candidate | None, int]:
    """Compare every competitive pose using finer, balanced directional evidence.

    Quiet-region silhouettes can alias even when their long boundaries differ.
    Keep the regional score gate, and require a separately decisive structural
    match. An unresolved rival's best local score still counts against the winner.
    Too many competing basins or an interrupted search remains unknown.
    """
    seeds: list[_Candidate] = []
    for candidate in candidates:  # already sorted by quantized regional score
        check()
        if candidates[0].score - candidate.score >= .035:
            break
        if all(_separation(candidate, other, reference) > 20 for other in seeds):
            seeds.append(candidate)
            if len(seeds) > 6:
                return None, 0
    fits = []
    for seed in seeds:
        original = overlap(seed.matrix)
        # A segmented quiet interior can underestimate the whole layout's size.
        # Ambiguous seeds get a bounded ±12% structural fit (ordinary refinements
        # retain ±8%); boundary maxima still cannot authorize placement.
        fits.append(_fit_size_offset(seed, image, reference, check,
                                     lambda matrix, original=original: overlap(matrix) >= original - .035,
                                     scale_radius=.12))
    check()
    fits.sort(key=lambda fit: -fit.score)
    count = sum(f.evaluations for f in fits)
    if not fits:
        return None, count
    best = fits[0]
    if not best.reliable or best.score < .40 or best.candidate.score < .72:
        return None, count
    if any(_separation(best.candidate, rival.candidate, reference) > 20 and best.score - rival.score < .025
           for rival in fits[1:]):
        return None, count
    return best.candidate, count


def estimate(scan: core.Scan, reference: core.Reference, image: core.InspectionImage, *,
             deadline: float | None = None, cancel_check: Callable[[], None] | None = None,
             progress: Callable | None = None) -> Estimate:
    """Coarse analysis-only placement; incomplete searches are never accepted.

    Accept a verified run-grid scan-only image (including retained cleanup in compact
    review). Loading/lineage validation belongs to the caller; no originals are reread
    during this bounded retry. The GUI separately enforces click-to-display latency.
    """
    if (image.choice not in scan.choices or image.artifact_class not in ("SOURCE_COMPOSITE", "SOURCE_REFERENCE", "NUMERICAL_VIEW")
            or image.pixels.shape != (scan.height, scan.width) or image.valid.shape != image.pixels.shape
            or not np.array_equal(image.image_to_run, np.eye(3))):
        raise ValueError("automatic layout alignment requires a verified run-grid scan image")
    started = time.monotonic()
    limit = min(started + SEARCH_SECONDS, deadline if deadline is not None else math.inf)
    initial = workspace.initial_placement(scan, reference)
    count = 0

    def check():
        if cancel_check:
            cancel_check()
        if time.monotonic() >= limit:
            raise TimeoutError

    def result(reason, candidate=None):
        accepted = candidate is not None
        if accepted:
            h, w = reference.masks[-1].shape
            pose = workspace._from_matrix(candidate.matrix, w, h)
            alignment = core.Alignment(pose, "Automatic coarse alignment; check the large structures and adjust if needed. "
                                        "Physical accuracy and uncertainty are unknown. No authenticity conclusion.")
        else:
            alignment = core.Alignment(initial.pose, f"Auto alignment unavailable: {reason}. "
                                        "Keep the current placement and adjust layout manually. Uncertainty unknown.")
        return Estimate(alignment, accepted, candidate.score if accepted else 0., count,
                        time.monotonic() - started, reason)

    def search(source_edges, layout_edges, source_map, layout_map, valid, *, regions):
        nonlocal count
        if (np.count_nonzero(source_edges > .15) < 40 or np.count_nonzero(layout_edges > .15) < 40
                or min(source_edges.shape + layout_edges.shape) < 16):
            return None, "too few visible large structures", []
        pad = THUMBNAIL_SIDE // 2
        target = np.pad(source_edges, pad)
        support = np.pad(valid.astype(np.float32), pad)
        integral = cv2.integral(target)
        candidates: list[_Candidate] = []
        seen = set()
        h, w = layout_edges.shape
        corners = np.array([[0, 0, 1], [w - 1, 0, 1], [0, h - 1, 1], [w - 1, h - 1, 1.]]).T

        def evaluate(angle, scale, mirror):
            nonlocal count
            check()
            angle = (angle + 180) % 360 - 180
            key = round(angle, 6), round(scale, 6), mirror
            if key in seen:
                return
            seen.add(key)
            theta = math.radians(angle)
            a, b = scale * math.cos(theta), scale * math.sin(theta)
            matrix = np.array([[a, -b, 0.], [b, a, 0.], [0., 0., 1.]])
            if mirror:
                matrix = matrix @ np.array([[-1., 0., w - 1], [0., 1., 0.], [0., 0., 1.]])
            bounds = matrix @ corners
            low = np.floor(bounds[:2].min(axis=1))
            high = np.ceil(bounds[:2].max(axis=1))
            tw, th = (high - low + 1).astype(int)
            if min(tw, th) < 12 or tw > target.shape[1] or th > target.shape[0]:
                return
            matrix[:2, 2] -= low
            template = cv2.warpAffine(layout_edges, matrix[:2], (int(tw), int(th)),
                                      flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            weight = float(template.sum())
            if weight < 10:
                return
            if regions:
                # Soft Dice overlap penalizes dense unrelated regions and avoids
                # normalized-correlation singularities on constant/empty patches.
                sums = integral[th:, tw:] - integral[:-th, tw:] - integral[th:, :-tw] + integral[:-th, :-tw]
                scores = np.float32(2 * cv2.matchTemplate(target, template, cv2.TM_CCORR) /
                                    np.maximum(weight + sums, 1e-5))
            else:
                scores = cv2.matchTemplate(target, template, cv2.TM_CCORR_NORMED)
            coverage = cv2.matchTemplate(support, template, cv2.TM_CCORR) / weight
            scores[coverage < .85] = -1
            count += 1
            for _ in range(2):
                _, score, _, (x, y) = cv2.minMaxLoc(scores)
                if score <= 0:
                    break
                placed = matrix.copy()
                placed[:2, 2] += [x - pad, y - pad]
                full = image.image_to_run @ np.linalg.inv(source_map) @ placed @ layout_map
                candidates.append(_Candidate(round(float(score), 6), angle, scale, mirror, full))
                scores[max(0, y - 12):y + 13, max(0, x - 12):x + 13] = -1

        for residual in (0, -15, 15, -30, 30, -45):
            for turn in (0, 90, 180, 270):
                angle = turn + residual
                c, s = abs(math.cos(math.radians(angle))), abs(math.sin(math.radians(angle)))
                fit = min(source_edges.shape[1] / (c * (w - 1) + s * (h - 1) + 1),
                          source_edges.shape[0] / (s * (w - 1) + c * (h - 1) + 1))
                for mirror in (False, True):
                    for factor in (.6, .8, 1., 1.2, 1.4):
                        evaluate(angle, fit * factor, mirror)
        if not candidates:
            return None, "insufficient overlap", []

        def basins():
            seeds = []
            for candidate in sorted(candidates, key=lambda c: -c.score):
                if all(_separation(candidate, other, reference) > 40 for other in seeds):
                    seeds.append(candidate)
                if len(seeds) == 3:
                    break
            return seeds

        for seed in basins():
            for da in (-10, -5, 0, 5, 10):
                for factor in (.9, .95, 1., 1.05, 1.1):
                    evaluate(seed.angle + da, seed.scale * factor, seed.mirror)
        for seed in basins():
            for da in (-3, -1.5, 0, 1.5, 3):
                for factor in (.96, .98, 1., 1.02, 1.04):
                    evaluate(seed.angle + da, seed.scale * factor, seed.mirror)
        check()
        candidates.sort(key=lambda c: -c.score)
        best = candidates[0]
        rivals = [c for c in candidates[1:] if _separation(best, c, reference) > 20]
        if best.score < (.72 if regions else .40):
            return None, "weak large-structure match", candidates
        if rivals and best.score - rivals[0].score < (.035 if regions else .025):
            return None, "ambiguous large-structure match", candidates
        return best, "large-region match" if regions else "coarse boundary match", candidates

    try:
        check()
        runtime.configure()
        if progress:
            progress(f"Matching large GDS structures (up to {SELECTION_SECONDS:g} seconds)")
        source, source_map = _thumbnail(image.pixels)
        layout, layout_map = _thumbnail(reference.masks[-1])
        valid = cv2.resize(image.valid.astype(np.float32), (source.shape[1], source.shape[0]),
                           interpolation=cv2.INTER_AREA) >= .999999
        valid = cv2.erode(valid.astype(np.uint8), np.ones((7, 7), np.uint8),
                          borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
        source_regions, _ = _regions(image.pixels, image.valid)
        check()
        layout_regions, _ = _regions(reference.masks[-1])
        source_regions[~valid] = 0
        best, reason, candidates = search(source_regions, layout_regions, source_map, layout_map, valid, regions=True)

        def overlap(matrix):
            placed = source_map @ matrix @ np.linalg.inv(layout_map)
            warped = cv2.warpAffine(layout_regions, placed[:2], (source.shape[1], source.shape[0]))
            return float(2 * np.sum(warped * source_regions) / max(float(warped.sum() + source_regions.sum()), 1e-5))

        if best is None and reason == "ambiguous large-structure match":
            best, evaluations = _resolve_region_ambiguity(candidates, image, reference, check, overlap)
            count += evaluations
            if best is not None:
                return result("large-region match; resolved by structural boundaries", best)
        if best is not None:
            original_overlap = overlap(best.matrix)
            refined, evaluations = _refine_size_offset(best, image, reference, check,
                                                       lambda matrix: overlap(matrix) >= original_overlap - .035)
            count += evaluations
            check()
            return result(reason + ("; size/offset refined" if refined is not best else ""), refined)
        # Sparse layouts may have boundary features without a large quiet interior.
        source_edges, layout_edges = _edges(source), _edges(layout)
        source_edges[~valid] = 0
        best, reason, _ = search(source_edges, layout_edges, source_map, layout_map, valid, regions=False)
        if best is not None:
            refined, evaluations = _refine_size_offset(best, image, reference, check)
            count += evaluations
            reason += "; size/offset refined" if refined is not best else ""
            best = refined
        check()
        return result(reason, best)
    except TimeoutError:
        return result(f"{SELECTION_SECONDS:g}-second budget exhausted")


def _separation(a: _Candidate, b: _Candidate, reference: core.Reference) -> float:
    """Pose separation in thumbnail-equivalent units (independent of input pixel size)."""
    h, w = reference.masks[-1].shape
    points = np.array([[0, 0, 1], [w - 1, 0, 1], [0, h - 1, 1], [w - 1, h - 1, 1.]]).T
    delta = (a.matrix @ points - b.matrix @ points)[:2]
    span = max(np.linalg.norm(a.matrix[:2, 0]) * w, np.linalg.norm(a.matrix[:2, 1]) * h, 1)
    return float(np.sqrt(np.mean(np.sum(delta * delta, axis=0))) * THUMBNAIL_SIDE / span)
