"""Difference report for IRIS-039 ([r3-D7]): how a candidate package differs from its baseline, in plain words.

Usage:
  uv run python tools/diff_packages.py <baseline> <candidate> [--out FILE] [--text FILE]

Each argument is a run package or a folder holding packages, paired as in ``tools/compare_packages.py``. Under [r3-D7]
a faster engine may choose differently (floating-point differences, other tie-breaks) as long as every package stays
faithful to its input. This report says what changed, for the owner. For each pair:
  * verification of both packages, and whether the candidate is no worse: alignment status, validated and supported
    coverage (the real-movie criteria of the IRIS-039 gate);
  * the chosen reference, the region of interest used and the selected frames (kept, added, removed);
  * the translations of the frames selected in both: applied offsets that changed, and the largest change of the fitted
    offset and of each estimator in the ensemble. When the reference changed, the baseline's translations are first
    re-expressed relative to the candidate's reference;
  * for every source product of both packages: the share of output pixels whose source sample (decoded frame, source
    row, source column) changed. Pixels are matched in the reference raster: the two output canvases differ by an
    integer shift, the baseline's own applied offset of the candidate's reference plus the difference of the origins.
    If the candidate's reference was not selected in the baseline, the products are not compared pixel by pixel.
Exit code 0 = the candidate verified and is no worse, 1 = not, 2 = usage error. The report holds counts, offsets,
ordinals and shares only.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from compare_packages import find_packages  # noqa: E402

INVALID = 65535
# Best first (r3 §13.4; orchestrator: supported needs validated coverage >= 0.70).
ALIGNMENT_RANK = ("supported", "partially_validated", "local_ambiguity", "insufficient", "unsupported_motion")
COVERAGE_TOL = 1e-9


def _json(pkg: Path, rel: str) -> dict:
    p = pkg / rel
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}


class Package:
    """The parts of a run package the report compares."""

    def __init__(self, root: Path):
        self.root = root
        self.manifest = _json(root, "manifest.json")
        self.decisions = _json(root, "decisions.json")
        self.registration = _json(root, "provenance/registration.json")
        self.verification = _json(root, "provenance/verification.json")
        frames = _json(root, "provenance/frames.json").get("frames", [])
        self.ordinal_of_slot = {int(f["source_slot"]): int(f["decoded_ordinal"]) for f in frames}
        self.geometry_status = {int(f["decoded_ordinal"]): f.get("geometry_status") for f in frames}
        self.translations = {self.ordinal_of_slot[int(t["source_slot"])]: t
                             for t in self.registration.get("translations", []) if int(t["source_slot"]) in self.ordinal_of_slot}
        geom = self.registration.get("output_geometry", {})
        self.origin = (int(geom.get("origin_x", 0)), int(geom.get("origin_y", 0)))
        self.reference = (self.decisions.get("reference") or {}).get("ordinal")

    def applied(self, ordinal: int) -> tuple[int, int]:
        t = self.translations[ordinal]
        return int(t["applied_dx"]), int(t["applied_dy"])

    def products(self) -> dict[str, dict]:
        return {p["name"]: p for p in self.manifest.get("products", []) if p.get("slot_map")}

    def sources(self, product: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Per output pixel: valid mask, decoded ordinal, source column, source row (r3 §13.3 coordinates)."""
        sm = np.load(self.root / product["slot_map"], allow_pickle=False).astype(np.int64)
        h, w = sm.shape
        lut_o, lut_dx, lut_dy = (np.full(INVALID + 1, -1, np.int64), np.zeros(INVALID + 1, np.int64),
                                 np.zeros(INVALID + 1, np.int64))
        for slot, ordinal in self.ordinal_of_slot.items():
            lut_o[slot] = ordinal
            if ordinal in self.translations:
                lut_dx[slot], lut_dy[slot] = self.applied(ordinal)
        valid = sm != INVALID
        sx = self.origin[0] + np.arange(w, dtype=np.int64)[None, :] + lut_dx[sm]
        sy = self.origin[1] + np.arange(h, dtype=np.int64)[:, None] + lut_dy[sm]
        return valid, lut_o[sm], sx, sy


def _status(pkg: Package) -> dict:
    st = pkg.decisions.get("statuses", {})
    cov = pkg.decisions.get("coverage", {})
    return {"verification": pkg.verification.get("status"), "job_status": st.get("job_status"),
            "alignment_status": st.get("alignment_status"), "selection_status": st.get("selection_status"),
            "validated_coverage": cov.get("validated"), "supported_coverage": cov.get("supported")}


def _rank(status: str | None) -> int:
    return ALIGNMENT_RANK.index(status) if status in ALIGNMENT_RANK else len(ALIGNMENT_RANK)


def no_worse(base: dict, cand: dict) -> dict:
    """The real-movie criteria of the IRIS-039 gate, one by one."""
    def cov(key: str) -> bool:
        b, c = base.get(key), cand.get(key)
        return c is not None and (b is None or c >= b - COVERAGE_TOL)

    checks = {"candidate_verified": cand.get("verification") == "passed",
              "alignment_status": _rank(cand.get("alignment_status")) <= _rank(base.get("alignment_status")),
              "validated_coverage": cov("validated_coverage"), "supported_coverage": cov("supported_coverage")}
    return {"passed": all(checks.values()), **checks}


def _canvas_shift(base: Package, cand: Package) -> tuple[int, int] | None:
    """Candidate output (x, y) = baseline output (x, y) + shift, or None when not comparable."""
    if cand.reference is None or cand.reference not in base.translations:
        return None
    dx, dy = base.applied(cand.reference)
    return base.origin[0] - cand.origin[0] + dx, base.origin[1] - cand.origin[1] + dy


def _overlap(shape_b: tuple[int, int], shape_c: tuple[int, int], shift: tuple[int, int]) -> tuple[slice, slice, slice, slice]:
    sx, sy = shift
    (hb, wb), (hc, wc) = shape_b, shape_c
    x0, x1 = max(0, -sx), min(wb, wc - sx)
    y0, y1 = max(0, -sy), min(hb, hc - sy)
    x1, y1 = max(x0, x1), max(y0, y1)
    return slice(y0, y1), slice(x0, x1), slice(y0 + sy, y1 + sy), slice(x0 + sx, x1 + sx)


def compare_product(base: Package, cand: Package, name: str, shift: tuple[int, int]) -> dict:
    vb, ob, xb, yb = base.sources(base.products()[name])
    vc, oc, xc, yc = cand.sources(cand.products()[name])
    by, bx, cy, cx = _overlap(vb.shape, vc.shape, shift)
    vb_o, vc_o = vb[by, bx], vc[cy, cx]
    same = vb_o & vc_o & (ob[by, bx] == oc[cy, cx]) & (xb[by, bx] == xc[cy, cx]) & (yb[by, bx] == yc[cy, cx])
    both = vb_o & vc_o
    n_base, n_cand = int(vb.sum()), int(vc.sum())
    n_same = int(same.sum())
    out = {"baseline_valid_pixels": n_base, "candidate_valid_pixels": n_cand,
           "same_source": n_same, "other_source": int(both.sum()) - n_same,
           "no_longer_valid": int((vb_o & ~vc_o).sum()) + (n_base - int(vb_o.sum())),
           "newly_valid": int((vc_o & ~vb_o).sum()) + (n_cand - int(vc_o.sum())),
           "canvas": {"baseline": list(vb.shape), "candidate": list(vc.shape)}}
    out["source_changed_share"] = round(1.0 - n_same / n_base, 6) if n_base else (0.0 if n_cand == 0 else 1.0)
    return out


def _translations(base: Package, cand: Package) -> dict:
    """Translations of frames selected in both, the baseline's re-expressed relative to the candidate's reference."""
    ref = cand.reference
    moved = ref != base.reference
    rd = base.applied(ref) if moved else (0, 0)
    rt = base.translations[ref] if moved else {}
    rf = (float(rt.get("fitted_dx", 0.0)), float(rt.get("fitted_dy", 0.0)))
    ens_ref = rt.get("estimator_ensemble", {})
    common = sorted(set(base.translations) & set(cand.translations))
    changed, fitted, ensemble, status = [], 0.0, {}, []
    for o in common:
        tb, tc = base.translations[o], cand.translations[o]
        ab = (int(tb["applied_dx"]) - rd[0], int(tb["applied_dy"]) - rd[1])
        ac = (int(tc["applied_dx"]), int(tc["applied_dy"]))
        if ab != ac:
            changed.append({"ordinal": o, "baseline": list(ab), "candidate": list(ac)})
        fitted = max(fitted, abs(tc["fitted_dx"] - (tb["fitted_dx"] - rf[0])), abs(tc["fitted_dy"] - (tb["fitted_dy"] - rf[1])))
        for k, vc in tc.get("estimator_ensemble", {}).items():
            vb, vr = tb.get("estimator_ensemble", {}).get(k), ens_ref.get(k, [0.0, 0.0])
            if vb is None or vc is None or vr is None:
                continue
            ensemble[k] = round(max(ensemble.get(k, 0.0), abs(vc[0] - (vb[0] - vr[0])), abs(vc[1] - (vb[1] - vr[1]))), 4)
        if base.geometry_status.get(o) != cand.geometry_status.get(o):
            status.append({"ordinal": o, "baseline": base.geometry_status.get(o), "candidate": cand.geometry_status.get(o)})
    return {"frames_compared": len(common), "re_expressed": moved,
            "applied_changed": changed, "largest_fitted_change_px": round(fitted, 4),
            "largest_estimator_change_px": ensemble, "geometry_status_changed": status}


def diff(base_root: Path, cand_root: Path) -> dict:
    base, cand = Package(base_root), Package(cand_root)
    sb, sc = _status(base), _status(cand)
    sel_b = list(base.decisions.get("selected_ordinals", []))
    sel_c = list(cand.decisions.get("selected_ordinals", []))
    rep = {
        "status": {"baseline": sb, "candidate": sc, "no_worse": no_worse(sb, sc)},
        "algorithm_id": {"baseline": base.decisions.get("algorithm_id"), "candidate": cand.decisions.get("algorithm_id")},
        "reference": {"baseline": base.reference, "candidate": cand.reference, "same": base.reference == cand.reference},
        "roi_used": {"baseline": (base.decisions.get("roi") or {}).get("used"),
                     "candidate": (cand.decisions.get("roi") or {}).get("used")},
        "selected": {"baseline": sel_b, "candidate": sel_c, "kept": sorted(set(sel_b) & set(sel_c)),
                     "added": sorted(set(sel_c) - set(sel_b)), "removed": sorted(set(sel_b) - set(sel_c))},
        "translations": _translations(base, cand) if cand.reference in base.translations else None,
    }
    shift = _canvas_shift(base, cand)
    rep["canvas_shift"] = list(shift) if shift is not None else None
    names = sorted(set(base.products()) & set(cand.products()))
    rep["products"] = {n: compare_product(base, cand, n, shift) for n in names} if shift is not None else {}
    rep["products_only_in"] = {"baseline": sorted(set(base.products()) - set(cand.products())),
                               "candidate": sorted(set(cand.products()) - set(base.products()))}
    return rep


def _pct(x: float) -> str:
    return f"{100.0 * x:.2f} %"


def plain_words(key: str, rep: dict) -> list[str]:
    """The report of one pair in plain sentences, for the owner."""
    st, nw = rep["status"], rep["status"]["no_worse"]
    b, c = st["baseline"], st["candidate"]
    lines = [f"### {key}", ""]
    lines.append(f"- **Verdict:** {'no worse' if nw['passed'] else 'WORSE'}. Verification: baseline {b['verification']}, "
                 f"candidate {c['verification']}. Alignment: {b['alignment_status']} -> {c['alignment_status']}. "
                 f"Validated coverage {b['validated_coverage']} -> {c['validated_coverage']}; supported coverage "
                 f"{b['supported_coverage']} -> {c['supported_coverage']}.")
    r = rep["reference"]
    lines.append(f"- **Reference:** frame {r['baseline']} -> {r['candidate']}" + (" (same)." if r["same"] else " (changed)."))
    if rep["roi_used"]["baseline"] != rep["roi_used"]["candidate"]:
        lines.append(f"- **Region used:** {rep['roi_used']['baseline']} -> {rep['roi_used']['candidate']}.")
    s = rep["selected"]
    sel = f"{len(s['kept'])} kept"
    if s["added"]:
        sel += f", added {s['added']}"
    if s["removed"]:
        sel += f", removed {s['removed']}"
    lines.append(f"- **Selected frames:** {sel}" + ("." if s["added"] or s["removed"] else " (the same frames)."))
    t = rep["translations"]
    if t is None:
        lines.append("- **Translations:** not compared: the candidate's reference was not selected in the baseline.")
    else:
        moved = ", ".join(f"frame {x['ordinal']} {tuple(x['baseline'])} -> {tuple(x['candidate'])}" for x in t["applied_changed"])
        lines.append(f"- **Translations** ({t['frames_compared']} frames"
                     + (", re-expressed relative to the new reference" if t["re_expressed"] else "") + "): "
                     + (f"applied offsets changed for {moved}." if moved else "every applied offset is the same.")
                     + f" Largest change of a fitted offset {t['largest_fitted_change_px']} px.")
        if t["largest_estimator_change_px"]:
            ests = ", ".join(f"{k.split('_')[0]} {v}" for k, v in sorted(t["largest_estimator_change_px"].items()))
            lines.append(f"  Largest change per estimator (px): {ests}.")
        if t["geometry_status_changed"]:
            gs = ", ".join(f"frame {x['ordinal']} {x['baseline']} -> {x['candidate']}" for x in t["geometry_status_changed"])
            lines.append(f"  Frame statuses changed: {gs}.")
    if rep["canvas_shift"] is None:
        lines.append("- **Pixels:** not compared pixel by pixel (the candidate's reference was not selected in the baseline).")
    else:
        for name, p in rep["products"].items():
            lines.append(f"- **{name}:** source changed for {_pct(p['source_changed_share'])} of the baseline's "
                         f"{p['baseline_valid_pixels']} valid pixels ({p['other_source']} another sample, "
                         f"{p['no_longer_valid']} no longer valid); {p['newly_valid']} newly valid.")
    only = rep["products_only_in"]
    if only["baseline"] or only["candidate"]:
        lines.append(f"- **Products only in one package:** baseline {only['baseline']}, candidate {only['candidate']}.")
    lines.append("")
    return lines


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("baseline", type=Path)
    ap.add_argument("candidate", type=Path)
    ap.add_argument("--out", type=Path, default=None, help="JSON report (counts, offsets, ordinals and shares only)")
    ap.add_argument("--text", type=Path, default=None, help="the same report in plain words (Markdown)")
    a = ap.parse_args()
    try:
        base, cand = find_packages(a.baseline), find_packages(a.candidate)
    except ValueError as e:
        print(str(e), file=sys.stderr)
        return 2
    if not base or not cand:
        print("no package found", file=sys.stderr)
        return 2
    pairs = {k: diff(base[k], cand[k]) for k in sorted(set(base) & set(cand))}
    report = {"packages": pairs, "only_in_baseline": sorted(set(base) - set(cand)),
              "only_in_candidate": sorted(set(cand) - set(base))}
    report["no_worse"] = (all(p["status"]["no_worse"]["passed"] for p in pairs.values())
                          and not report["only_in_baseline"] and not report["only_in_candidate"])
    text = [line for k, p in pairs.items() for line in plain_words(k, p)]
    if report["only_in_baseline"] or report["only_in_candidate"]:
        text.append(f"Unpaired packages: baseline {report['only_in_baseline']}, candidate {report['only_in_candidate']}.")
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    if a.text:
        a.text.parent.mkdir(parents=True, exist_ok=True)
        a.text.write_text("\n".join(text) + "\n", encoding="utf-8")
    print("\n".join(text))
    return 0 if report["no_worse"] else 1


if __name__ == "__main__":
    sys.exit(main())
