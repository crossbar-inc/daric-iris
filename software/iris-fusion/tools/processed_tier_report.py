"""Before/after measurements of the processed fusion against the faithful composite (r3 §14.5 [r3-D2]).

Usage: uv run python tools/processed_tier_report.py <run package> [--out FILE.json] [--crops DIR]

Writes numbers only (JSON). ``--crops`` additionally writes side-by-side image crops for visual review; those contain
chip imagery, so DIR must be a private local folder outside the repository and outside cloud-synced folders.

Metrics (each on the valid composite pixels):
* noise_dn: robust spatial noise, 1.4826 x MAD of a high-pass residual (image minus Gaussian sigma 1.5) over the
  flattest 20 % of 32-px tiles, overall and by how many frames each pixel averages;
* seam_step_dn: mean |difference| across composite seams (4-neighbour pairs in different regions), and the same over
  pairs inside regions, whose ratio is the seam visibility;
* blur_sigma_px: the reblur-gradient estimate used by the deblurring stage;
* edge_gradient: mean gradient magnitude on the faithful composite's strongest edges;
* overshoot: share of near-edge pixels that leave the faithful local range by more than 5 DN (halo, ringing);
* change_dn: |processed - faithful| mean, 99th percentile and share above 10 DN; added clipping.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from iris_core.evidence import portable_path, source_state  # noqa: E402
from iris_core.imageio import read_png  # noqa: E402
from iris_core.processing import composite_regions, estimate_blur_sigma, processed_fusion_views  # noqa: E402


def noise_dn(img: np.ndarray, valid: np.ndarray, select: np.ndarray | None = None) -> float | None:
    x = img.astype(np.float32)
    res = x - cv2.GaussianBlur(x, (0, 0), 1.5)
    grad = np.hypot(*np.gradient(cv2.GaussianBlur(x, (0, 0), 2.0)))
    h, w = x.shape
    t = 32
    scores = []
    for y in range(0, h - t + 1, t):
        for xx in range(0, w - t + 1, t):
            if valid[y:y + t, xx:xx + t].all():
                scores.append((float(grad[y:y + t, xx:xx + t].mean()), y, xx))
    if not scores:
        return None
    scores.sort()
    flat = np.zeros_like(valid)
    for _, y, xx in scores[:max(1, len(scores) // 5)]:
        flat[y:y + t, xx:xx + t] = True
    sel = flat & valid & (select if select is not None else True)
    v = res[sel]
    if v.size < 500:
        return None
    return round(float(1.4826 * np.median(np.abs(v - np.median(v)))), 4)


def seam_steps(img: np.ndarray, labels: np.ndarray) -> dict:
    x = img.astype(np.float32)
    out = {}
    for name, (a, b, la, lb) in {"h": (x[:, :-1], x[:, 1:], labels[:, :-1], labels[:, 1:]),
                                  "v": (x[:-1, :], x[1:, :], labels[:-1, :], labels[1:, :])}.items():
        valid = (la >= 0) & (lb >= 0)
        out[name] = (np.abs(a - b)[valid & (la != lb)], np.abs(a - b)[valid & (la == lb)])
    seam = np.concatenate([out["h"][0], out["v"][0]])
    inner = np.concatenate([out["h"][1], out["v"][1]])
    return {"seam_mean_dn": round(float(seam.mean()), 4), "inside_mean_dn": round(float(inner.mean()), 4),
            "visibility_ratio": round(float(seam.mean() / max(inner.mean(), 1e-6)), 4), "seam_pairs": int(seam.size)}


def overshoot(img: np.ndarray, faithful: np.ndarray, edges: np.ndarray, valid: np.ndarray) -> float:
    k = np.ones((7, 7), np.uint8)
    lo = cv2.erode(faithful, k)
    hi = cv2.dilate(faithful, k)
    near = cv2.dilate(edges.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & valid
    x = img.astype(np.int16)
    out = (x > hi.astype(np.int16) + 5) | (x < lo.astype(np.int16) - 5)
    return round(float(np.mean(out[near])), 6) if near.any() else 0.0


def stage_table(run: Path, preset_params: dict, faithful: np.ndarray, valid: np.ndarray, labels: np.ndarray,
                edges: np.ndarray) -> list[dict]:
    """Cumulative stages of one preset, rendered in memory (nothing is written): what each stage changes. Ringing is
    measured against the image just before deblurring and sharpening, so harmonization offsets do not count as halo."""
    from iris_core.processing import ProcessParams, render_processed

    order = ("group_mean", "nlm", "harmonize", "deconvolve", "unsharp")
    rows, base = [], None
    for i, stage in enumerate(order):
        if stage != "group_mean" and preset_params.get(stage) in (None, False):
            continue
        kept = {k: preset_params[k] for k in order[:i + 1] if preset_params.get(k) not in (None, False)}
        img, fields, _, _ = render_processed(run, "best_region", ProcessParams(**kept))
        if stage in ("group_mean", "nlm", "harmonize"):
            base = img
        d = np.abs(img.astype(np.int16) - faithful.astype(np.int16))[valid]
        rows.append({"through": stage, "noise_dn": noise_dn(img, valid), "seam_step": seam_steps(img, labels),
                     "edge_gradient_dn_per_px": round(float(np.hypot(*np.gradient(img.astype(np.float32)))[edges].mean()), 4),
                     "ringing_fraction": overshoot(img, base, edges, valid) if stage in ("deconvolve", "unsharp") else 0.0,
                     "change_vs_faithful_dn": {"mean": round(float(d.mean()), 4), "share_above_10": round(float(np.mean(d > 10)), 6)},
                     "deconvolution_sigma_px": fields.get("deconvolution", {}).get("sigma_px")})
    return rows


def measure(run: Path, crops: Path | None, stages: bool = False, variants: dict | None = None) -> dict:
    faithful = read_png(run / "images/best_region_source.png")
    valid = read_png(run / "maps/composite_valid.png") > 0
    slot_map = np.load(run / "maps/composite_source_slot.npy", allow_pickle=False)
    labels, regions = composite_regions(slot_map)
    u8 = faithful.copy()
    sob = np.hypot(cv2.Sobel(u8, cv2.CV_32F, 1, 0), cv2.Sobel(u8, cv2.CV_32F, 0, 1))
    hi = float(np.percentile(sob[valid], 95))
    edges = (cv2.Canny(u8, hi / 2, hi, L2gradient=True) > 0) & valid
    grad_f = np.hypot(*np.gradient(faithful.astype(np.float32)))

    def describe(img: np.ndarray, frames: np.ndarray | None) -> dict:
        sigma, info = estimate_blur_sigma(img.astype(np.float32) / 255.0, valid)
        d = np.abs(img.astype(np.int16) - faithful.astype(np.int16))[valid]
        clipped = lambda a: float(np.mean((a[valid] == 0) | (a[valid] == 255)))  # noqa: E731
        res = {"noise_dn": noise_dn(img, valid), "seam_step": seam_steps(img, labels),
               "blur_sigma_px": None if sigma is None else round(sigma, 4), "blur_edge_samples": info["edge_samples"],
               "edge_gradient_dn_per_px": round(float(np.hypot(*np.gradient(img.astype(np.float32)))[edges].mean()), 4),
               "overshoot_fraction": overshoot(img, faithful, edges, valid),
               "change_dn": {"mean": round(float(d.mean()), 4), "p99": round(float(np.percentile(d, 99)), 4),
                             "share_above_10": round(float(np.mean(d > 10)), 6)},
               "clipped_fraction": round(clipped(img), 6)}
        if frames is not None:
            counts = sorted(set(np.unique(frames[valid]).tolist()))
            res["noise_dn_by_frames_averaged"] = {str(n): noise_dn(img, valid, frames == n) for n in counts}
            res["noise_dn_faithful_same_pixels"] = {str(n): noise_dn(faithful, valid, frames == n) for n in counts}
        return res

    report = {"package": run.name, "output_px": list(faithful.shape[::-1]), "regions": len(regions),
              "edge_pixels": int(edges.sum()), "faithful": describe(faithful, None),
              "faithful_edge_gradient_reference": round(float(grad_f[edges].mean()), 4), "presets": {}}
    for preset, rec in sorted(processed_fusion_views(run).items()):
        img = read_png(run / rec["outputs"]["image"]["path"])
        frames = read_png(run / rec["outputs"]["frames_averaged"]["path"])
        h = rec.get("harmonization", {})
        gains = [r["gain"] for r in h.get("regions", [])]
        offs = [r["offset_dn"] for r in h.get("regions", [])]
        report["presets"][preset] = {
            "view_id": rec["view_id"], "operation_order": rec["operation_order"], "elapsed_s": rec["elapsed_s"],
            "timing_s": rec.get("timing_s"), "groups": rec.get("groups"),
            "frames_averaged_share": {k: round(v / max(1, int(valid.sum())), 4)
                                      for k, v in rec["statistics"]["frames_averaged"].items()},
            "harmonization": {"regions": len(gains), "pairs_fitted": len(h.get("pairs_fitted", [])),
                              "pairs_rejected": h.get("pairs_rejected", []),
                              "gain_range": [min(gains), max(gains)] if gains else None,
                              "offset_range_dn": [min(offs), max(offs)] if offs else None,
                              "blended_share": round(h.get("blended_pixels", 0) / max(1, int(valid.sum())), 4)},
            "deconvolution": {k: v for k, v in rec.get("deconvolution", {}).items() if k != "suppression"},
            "file_bytes": {k: (run / o["path"]).stat().st_size for k, o in rec["outputs"].items()},
            **describe(img, frames)}
        if crops is not None:
            crops.mkdir(parents=True, exist_ok=True)
            hgt, wid = faithful.shape
            for i, (cy, cx) in enumerate(((hgt // 2, wid // 2), (hgt // 4, wid // 4), (3 * hgt // 4, 3 * wid // 4))):
                y0, x0 = max(0, cy - 160), max(0, cx - 160)
                pair = np.concatenate([faithful[y0:y0 + 320, x0:x0 + 320], np.full((320, 8), 255, np.uint8),
                                       img[y0:y0 + 320, x0:x0 + 320]], axis=1)
                cv2.imwrite(str(crops / f"{preset}_crop{i}_faithful_vs_processed.png"), cv2.resize(pair, None, fx=2, fy=2,
                                                                                                    interpolation=cv2.INTER_NEAREST))
        if stages:
            report["presets"][preset]["stages"] = stage_table(run, rec["parameters"], faithful, valid, labels, edges)
    for name, params in (variants or {}).items():  # development: candidate parameter sets, rendered in memory only
        report.setdefault("variants", {})[name] = {"parameters": params,
                                                   "stages": stage_table(run, params, faithful, valid, labels, edges)}
    return report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--crops", type=Path, default=None)
    ap.add_argument("--stages", action="store_true", help="also attribute each preset's change to its stages")
    ap.add_argument("--variants", type=Path, default=None, help="JSON {name: processing parameters} to compare (development)")
    a = ap.parse_args()
    if a.crops is not None and ROOT in a.crops.resolve().parents:
        raise SystemExit("crops contain chip imagery: choose a private folder outside the repository")
    variants = json.loads(a.variants.read_text(encoding="utf-8")) if a.variants else None
    rep = {"source_state": source_state(), "run": portable_path(a.run), **measure(a.run, a.crops, a.stages, variants)}
    text = json.dumps(rep, indent=1)
    if a.out:
        a.out.write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
