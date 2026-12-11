"""Bounded experimental reference-pose diagnostics; not primary registration.

No app/worker entry point. Filtering and interpolation touch analysis arrays only.
Scores are not physical uncertainty, visibility or authenticity measurements.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import cv2
import numpy as np

BOUNDS = np.array([32., 32., 1., .02])
SIGMAS = (12., 6.)
STEPS = ((8., 8., .4, .005), (4., 4., .2, .0025), (2., 2., .1, .00125), (1., 1., .05, .000625))
MAX_EVALUATIONS = 300


@dataclass(frozen=True)
class Region:
    name: str
    box: tuple[int, int, int, int]


@dataclass(frozen=True)
class Field:
    region: Region
    xy: np.ndarray
    gx: np.ndarray
    gy: np.ndarray
    ref_denominator: np.ndarray
    source_gx: np.ndarray
    source_gy: np.ndarray
    source_valid: np.ndarray
    source_eta: float


def correction_matrix(parameters: Sequence[float], shape: tuple[int, int]) -> np.ndarray:
    """Reference-grid correction, x/y pixel centers, about the image center."""
    p = np.asarray(parameters, dtype=np.float64)
    if p.shape != (4,) or not np.isfinite(p).all() or abs(p[3]) > 1:
        raise ValueError("four finite similarity parameters required")
    if len(shape) != 2 or any(type(x) is not int or x < 1 for x in shape):
        raise ValueError("positive integer raster shape required")
    tx, ty, angle, log_scale = p
    a, b = math.exp(log_scale) * math.cos(math.radians(angle)), math.exp(log_scale) * math.sin(math.radians(angle))
    cx, cy = (shape[1] - 1) / 2, (shape[0] - 1) / 2
    return np.array([[a, -b, cx + tx - a*cx + b*cy], [b, a, cy + ty - b*cx - a*cy], [0., 0., 1.]])


def _gradient(a: np.ndarray, sigma: float) -> tuple[np.ndarray, np.ndarray]:
    radius = math.ceil(3*sigma)
    smooth = cv2.GaussianBlur(a.astype(np.float32)/255, (2*radius+1, 2*radius+1), sigma,
                              borderType=cv2.BORDER_REPLICATE)
    return (cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3, borderType=cv2.BORDER_REPLICATE),
            cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3, borderType=cv2.BORDER_REPLICATE))


def prepare_fields(reference: np.ndarray, source: np.ndarray, reference_valid: np.ndarray,
                   source_valid: np.ndarray, regions: Sequence[Region], sigma: float) -> tuple[Field, ...]:
    """Crop BEFORE filtering: data outside calibration boxes cannot influence fitting."""
    if (reference.ndim != 2 or reference.dtype != np.uint8 or source.dtype != np.uint8 or
            source.shape != reference.shape or reference.size > 16_000_000):
        raise ValueError("matched uint8 2D rasters within 16 MP required")
    if any(v.shape != source.shape or v.dtype != np.bool_ for v in (reference_valid, source_valid)):
        raise ValueError("explicit matched boolean validity required")
    if sigma not in SIGMAS or not regions or len(regions) > 16 or len({r.name for r in regions}) != len(regions):
        raise ValueError("unsupported sigma or region list")
    margin = math.ceil(3*sigma) + 2
    kernel = np.ones((2*margin+1, 2*margin+1), np.uint8)
    fields = []
    for region in regions:
        box = region.box
        if len(box) != 4 or any(type(v) is not int for v in box):
            raise ValueError("integer half-open box required")
        x0, y0, x1, y1 = box
        if not (0 <= x0 < x1 <= source.shape[1] and 0 <= y0 < y1 <= source.shape[0]):
            raise ValueError("region outside raster")
        if min(x1-x0, y1-y0) < 2*margin+32:
            raise ValueError("region too small for independent filter halo")
        crop = np.s_[y0:y1, x0:x1]
        rgx, rgy = _gradient(reference[crop], sigma)
        sgx, sgy = _gradient(source[crop], sigma)
        rv, sv = [cv2.erode(v[crop].astype(np.uint8), kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)
                  for v in (reference_valid, source_valid)]
        yy, xx = np.mgrid[margin:y1-y0-margin:4, margin:x1-x0-margin:4]
        xx, yy = xx.ravel(), yy.ravel()
        ok = rv[yy, xx] != 0
        xx, yy = xx[ok], yy[ok]
        rm = np.sqrt(rgx*rgx+rgy*rgy)
        sm = np.sqrt(sgx*sgx+sgy*sgy)
        if len(xx) < 32 or not np.any(sv) or max(float(rm.max()), float(sm.max())) < 1e-5:
            raise ValueError(f"{region.name}: insufficient valid signal")
        reta = max(float(np.quantile(rm[yy, xx], .75)), 1e-5)
        seta = max(float(np.quantile(sm[sv != 0], .75)), 1e-5)
        good = rm[yy, xx] >= max(float(np.quantile(rm[yy, xx], .5)), 1e-5)
        xx, yy = xx[good], yy[good]
        if len(xx) < 32 or float(sm[sv != 0].max()) < 1e-5:
            raise ValueError(f"{region.name}: insufficient gradient samples")
        gx, gy = rgx[yy, xx], rgy[yy, xx]
        fields.append(Field(region, np.column_stack((xx+x0, yy+y0)).astype(np.float64), gx, gy,
                            gx*gx+gy*gy+reta*reta, sgx, sgy, sv, seta))
    return tuple(fields)


def field_scores(fields: Sequence[Field], parameters: Sequence[float], shape: tuple[int, int]) -> list[float]:
    matrix = correction_matrix(parameters, shape)
    theta = math.radians(float(parameters[2]))
    co, si = math.cos(theta), math.sin(theta)
    scores = []
    for field in fields:
        target = field.xy @ matrix[:2, :2].T + matrix[:2, 2]
        x0, y0, _, _ = field.region.box
        mx = (target[:, 0] - x0).astype(np.float32).reshape(1, -1)
        my = (target[:, 1] - y0).astype(np.float32).reshape(1, -1)
        # Eroded validity + strict box border forbids gathering another ROI.
        valid = cv2.remap(field.source_valid, mx, my, cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0).ravel() == 1
        sx, sy = [cv2.remap(a, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                            borderValue=0).ravel() for a in (field.source_gx, field.source_gy)]
        rx, ry = co*field.gx-si*field.gy, si*field.gx+co*field.gy
        dot = rx*sx+ry*sy
        value = dot*dot/(field.ref_denominator*(sx*sx+sy*sy+field.source_eta**2))
        # Keep the denominator/sample set fixed: leaving support cannot improve a mean by dropping points.
        scores.append(round(float(np.mean(np.where(valid, value, 0.), dtype=np.float64)), 6))
    return scores


def refine(reference: np.ndarray, source: np.ndarray, reference_valid: np.ndarray, source_valid: np.ndarray,
           regions: Sequence[Region], *, cancel_check: Callable[[], None] | None = None,
           progress: Callable[[dict], None] | None = None) -> dict:
    """One bounded deterministic candidate. Never marks physical alignment as qualified."""
    check, say = cancel_check or (lambda: None), progress or (lambda _: None)
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    p = np.zeros(4, dtype=np.float64)
    trace, stages = [], []
    for sigma in SIGMAS:
        check()
        fields = prepare_fields(reference, source, reference_valid, source_valid, regions, sigma)
        cache: dict[tuple[float, ...], tuple[float, list[float]]] = {}

        def evaluate(candidate, *, fields=fields, cache=cache, sigma=sigma):
            check()
            key = tuple(float(v) for v in np.round(candidate, 12))
            if key not in cache:
                if len(trace) >= MAX_EVALUATIONS:
                    raise ValueError("frozen objective evaluation budget exceeded")
                individual = field_scores(fields, key, source.shape)
                score = round(float(np.mean(individual)), 6)
                event = {"evaluation": len(trace)+1, "sigma": sigma, "parameters": list(key),
                         "score": score, "region_scores": individual}
                trace.append(event)
                say(event)
                cache[key] = score, individual
            return cache[key]

        start_score = evaluate(p)[0]
        best = start_score
        for steps in STEPS:
            for _ in range(4):
                moved = False
                for axis, step in enumerate(steps):
                    candidates = []
                    for sign in (-1, 1):
                        candidate = p.copy()
                        candidate[axis] = round(float(candidate[axis]+sign*step), 12)
                        if np.all(np.abs(candidate) <= BOUNDS+1e-12):
                            candidates.append((evaluate(candidate)[0], candidate))
                    # Stable tie order; a quantized tie never moves the current pose.
                    for score, candidate in candidates:
                        if score > best:
                            best, p, moved = score, candidate, True
                if not moved:
                    break
        stages.append({"sigma": sigma, "start_score": start_score, "final_score": best,
                       "parameters": p.tolist(), "samples": [len(f.xy) for f in fields]})
    check()
    return {"parameters": p.tolist(), "correction_matrix": correction_matrix(p, source.shape).tolist(),
            "stages": stages, "trace": trace, "objective_evaluations": len(trace),
            "at_boundary": bool(np.any(np.isclose(np.abs(p), BOUNDS, rtol=0, atol=1e-9))),
            "physical_alignment_qualified": False, "physical_uncertainty": "unknown",
            "scope": "reference-only diagnostic candidate; never primary registration"}
