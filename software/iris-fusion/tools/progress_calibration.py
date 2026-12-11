"""Whole-run progress: record runs, fit the step costs, evaluate the estimate (IRIS-035).
The caller supplies a recording. Reports contain timings and stage names.

Usage:
  uv run python tools/progress_calibration.py measure <movie> <work_dir> --label NAME [--budget standard] --out FILE
  uv run python tools/progress_calibration.py steps <timeline.json>...
  uv run python tools/progress_calibration.py evaluate <timeline.json>... [--out FILE]

``measure`` runs Auto in this process, as the worker does, and records every call the run makes to its RunProgress
(update, know, expect, tick) with its time, plus the final counts and the step durations.
``steps`` prints each run's step durations beside the counts that drive their expected cost, for fitting the constants
in ``iris_core.progress.C``.
``evaluate`` replays each recorded run through RunProgress with the current constants and a replayed clock, and compares,
at every report, the whole-run fraction with the true elapsed fraction, and the time left with the true time left.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from iris_core import progress as P  # noqa: E402
from iris_core.evidence import portable_path, source_state  # noqa: E402


class Recorder(P.RunProgress):
    """A RunProgress that also logs every call the run makes, with its time."""

    log: list = []
    t0 = 0.0

    def _rec(self, *call) -> None:
        Recorder.log.append([round(time.monotonic() - Recorder.t0, 4), *call])

    def know(self, **facts) -> None:
        self._rec("know", facts)
        super().know(**facts)

    def update(self, key, stage, done=None, total=None, fraction=None) -> None:
        self._rec("update", key, stage, done, total, fraction)
        super().update(key, stage, done, total, fraction)

    def expect(self, key, **units) -> None:
        self._rec("expect", key, units)
        super().expect(key, **units)

    def tick(self, key, kind, weight=1.0) -> None:
        self._rec("tick", key, kind, weight)
        super().tick(key, kind, weight)


def measure(movie: Path, work: Path, label: str, budget: str) -> dict:
    import iris_core.orchestrator as orch

    work.mkdir(parents=True, exist_ok=True)
    limits_seen: dict = {}
    original = orch.RunProgress

    def make(progress=None, limits=None, clock=time.monotonic):
        limits_seen.update(limits or {})
        return Recorder(progress, limits, clock)

    orch.RunProgress = make
    Recorder.log, Recorder.t0 = [], time.monotonic()
    try:
        res = orch.run_auto(str(movie), str(work), {"budget": budget})
    finally:
        orch.RunProgress = original
    total = round(time.monotonic() - Recorder.t0, 3)
    starts: dict[str, float] = {}
    for t, method, *args in Recorder.log:
        if method == "update" and args[0] not in starts:
            starts[args[0]] = t
    keys = [k for k, _ in P.STEPS if k in starts]
    durations = {k: round((starts[keys[i + 1]] if i + 1 < len(keys) else total) - starts[k], 3) for i, k in enumerate(keys)}
    facts: dict = {}
    for _, method, *args in Recorder.log:
        if method == "know":
            facts.update(args[0])
    return {"label": label, "movie": movie.name, "budget": budget, "source_state": source_state(),
            "package": portable_path(res.path) if res.path else None, "status": res.status, "limits": limits_seen,
            "facts": facts, "total_s": total, "step_durations_s": durations, "timings_s": res.timings,
            "calls": Recorder.log}


STEP_FITS = {  # step -> (constant names, features from a run's counts; the forms of iris_core.progress.step_costs)
    "read": (["read_frame"], lambda f: [f["frames"] * f["mp"]], 0.8),
    "scene": (["scene_frame"], lambda f: [f["frames"]], 0.2),
    "cache": (["cache_candidate", "cache_frame"], lambda f: [f["candidates"] * f["mp"], f["frames"] * f["mp"]], 0.5),
    "roi": (["roi_base", "roi_candidate"], lambda f: [f["mp"], f["candidates"] * f["mp"]], 0.0),
    "reference": (["ref_finalist", "ref_pair"],
                  lambda f: [f["finalists"] * f["mp"], f["finalists"] * f["pool"] / f["heavy"] * f["mp"]], 0.0),
    "quality": (["quality_frame"], lambda f: [f["eligible"] * f["out_mp"] / f["quality_threads"] ** 0.5], 0.0),
    "select": (["select_frame"], lambda f: [f["selected"] * f["mp"]], 0.5),
    "build": (["build_frame"], lambda f: [f["selected"] * f["mp"]], 0.0),
    "verify": (["verify_frame"], lambda f: [f["selected"] * f["mp"]], 0.0),
    "processed": (["processed_mp"], lambda f: [f["out_mp"]], 0.0),
}


def fit(recs: list[dict]) -> dict[str, float]:
    """Least-squares step constants from the recorded step durations (nonnegative), with the step_costs forms."""
    import numpy as np

    out = {}
    for step, (names, feats, base) in STEP_FITS.items():
        a = np.array([feats(r["facts"]) for r in recs], float)
        b = np.array([r["step_durations_s"].get(step, 0.0) - base for r in recs], float)
        sol, *_ = np.linalg.lstsq(a, b, rcond=None)
        out.update({n: round(max(0.0, float(v)), 4) for n, v in zip(names, sol, strict=True)})
    # Candidates of recordings longer than the budget, beyond the budget's sixth (the reservoir's cell and group
    # quotas, r3 §7.5): what the bar predicts before the reservoir has chosen them.
    long = [r for r in recs if (r["facts"].get("frames") or 0) > r["limits"]["max_candidates"]]
    if long:
        out["cand_quotas"] = round(float(np.mean([r["facts"]["candidates"] - r["limits"]["max_candidates"] // 6 for r in long])), 1)
    return out


def replay(rec: dict) -> list[dict]:
    """Feed a recorded run's calls into a fresh RunProgress with the current constants; one row per call."""
    clock = {"t": 0.0}
    rp = P.RunProgress(None, rec["limits"], clock=lambda: clock["t"])
    rows = []
    for t, method, *args in rec["calls"]:
        clock["t"] = t
        if method == "know":
            rp.know(**args[0])
        elif method == "update":
            rp.update(*args)
        elif method == "expect":  # recomputed with the current weights, as the run would
            rp.expect(args[0], **(P.reference_units(rp.facts) if args[0] == "reference" else args[1]))
        elif method == "tick":
            rp.tick(args[0], args[1], P.reference_tick_weight(args[1]) if args[0] == "reference" else args[2])
        f = rp.fields()
        rows.append({"t": t, "step": f["step_key"], "overall": f["overall"]})
    return rows


def evaluate(rec: dict) -> dict:
    """The bar against the true elapsed fraction, and the time-left experiment: elapsed × (1 − f) / f against the true
    time left, from several shares of the run (the app does not show this estimate; see the report)."""
    total = rec["total_s"]
    rows = replay(rec)
    out = {"label": rec["label"], "movie": rec["movie"], "budget": rec["budget"], "total_s": round(total, 1),
           "counts": {k: rec["facts"].get(k) for k in ("frames", "candidates", "finalists", "pool", "heavy",
                                                       "quality_threads", "eligible", "selected")},
           "max_bar_error": round(max(abs(r["overall"] - r["t"] / total) for r in rows), 3)}
    for min_f in (0.05, 0.15, 0.25, 0.35):
        rel = [abs(r["t"] * (1 - r["overall"]) / r["overall"] - (total - r["t"])) / max(total - r["t"], 30.0)
               for r in rows if r["overall"] >= min_f and r["t"] >= 10.0 and r["overall"] < 1.0]
        if rel:
            rel.sort()
            out[f"time_left_from_{int(min_f * 100)}pct"] = {
                "median_rel_error": round(rel[len(rel) // 2], 2), "max_rel_error": round(rel[-1], 2),
                "share_within_30pct": round(sum(x <= 0.3 for x in rel) / len(rel), 2)}
    return out


def steps_report(rec: dict) -> dict:
    f = rec["facts"]
    return {"label": rec["label"], "total_s": rec["total_s"], "durations": rec["step_durations_s"],
            "counts": {k: f.get(k) for k in ("frames", "mp", "candidates", "finalists", "pool", "heavy", "quality_threads",
                                              "eligible", "selected", "products", "out_mp")}}


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    me = sub.add_parser("measure")
    me.add_argument("movie", type=Path)
    me.add_argument("work", type=Path)
    me.add_argument("--label", required=True)
    me.add_argument("--budget", default="standard")
    me.add_argument("--out", type=Path, required=True)
    st = sub.add_parser("steps")
    st.add_argument("timelines", type=Path, nargs="+")
    fi = sub.add_parser("fit")
    fi.add_argument("timelines", type=Path, nargs="+")
    ev = sub.add_parser("evaluate")
    ev.add_argument("timelines", type=Path, nargs="+")
    ev.add_argument("--out", type=Path)
    a = ap.parse_args()
    if a.cmd == "measure":
        rec = measure(a.movie, a.work, a.label, a.budget)
        a.out.write_text(json.dumps(rec, indent=1), encoding="utf-8")
        print(json.dumps({k: rec[k] for k in ("label", "total_s", "step_durations_s", "facts")}, indent=1))
        return 0
    recs = [json.loads(p.read_text(encoding="utf-8")) for p in a.timelines]
    if a.cmd == "steps":
        for rec in recs:
            print(json.dumps(steps_report(rec)))
        return 0
    if a.cmd == "fit":
        print(json.dumps(fit(recs)))
        return 0
    shipped = dict(P.C)
    loo = []
    for i, rec in enumerate(recs):  # leave one out: fit on the other runs, evaluate on this one
        P.C.update(fit([r for j, r in enumerate(recs) if j != i]) if len(recs) > 2 else shipped)
        loo.append(evaluate(rec))
        P.C.clear()
        P.C.update(shipped)
    report = {"source_state": source_state(), "shipped_constants": shipped,
              "shipped_fit_on_all": evaluate_all(recs), "leave_one_out": loo,
              "step_durations_s": {r["label"]: r["step_durations_s"] for r in recs}}
    if a.out:
        a.out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(loo, indent=1))
    return 0


def evaluate_all(recs: list[dict]) -> list[dict]:
    return [evaluate(r) for r in recs]


if __name__ == "__main__":
    raise SystemExit(main())
