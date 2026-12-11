"""Performance benchmark of Auto runs through the worker path (IRIS-037, plan P0.1 and P0.5). Needs a recording; real
recordings are private, so the report holds numbers, step names and portable paths only.

Usage:
  uv run python tools/perf_benchmark.py run <movie> <work_dir> --label B1 --out FILE
                                        [--budget standard] [--runs 5] [--warmup 1] [--keep first|all|none]
  uv run python tools/perf_benchmark.py summarize <report.json>...

``run`` starts ``python -m iris_cli analyze`` once per run, the command the desktop application's worker runs, and
records for each run:
  * wall time to the result event and to the process exit, the time to the first event (start-up), and the time to the
    package's announcement (``artifact`` ``run_package``: the verified package, shown before its processed fusion is
    built since IRIS-039 P2.1);
  * the run's ``timings_s`` and the step timeline from its progress events (IRIS-035 step keys);
  * peak memory, sampled every 0.25 s: the largest single process's working set, and the summed working set and
    private bytes of the process tree (on Windows the venv's python.exe is a launcher whose child is the interpreter;
    performance work may add worker processes; shared pages make the summed working set an upper bound);
  * CPU: the system load in the 2 s before the run (other work on the PC), the system load during the run, and the
    CPU time of the worker's process tree;
  * the package (portable path), its status and its memory plan (``decisions.json`` ``resources``).
Warm-up runs are recorded but left out of the statistics. ``--keep`` decides which run folders stay after recording:
``first`` (the default) keeps the first measured run's, the baseline for ``tools/compare_packages.py``; ``all`` keeps
every one; ``none`` keeps none. Warm-up folders are always deleted. Work folders are created by this tool only.

``summarize`` prints the medians of one or more reports and, for reports with the same label, the speed-up of each
later report against the first one.

The worker runs the code of the tree this tool belongs to (``PYTHONPATH`` = its ``src``), so a worktree of the
baseline commit can be measured next to the current tree, alternately, under the same conditions.

Protocol (plan P0.5): mains power, best-performance power mode, nothing else heavy running; compare only reports
measured the same way. The report records the facts that let a reader check that.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from iris_core.evidence import portable_path, source_state  # noqa: E402

SAMPLE_S = 0.25


def host_facts() -> dict:
    import psutil

    cpu = platform.processor()
    if sys.platform == "win32":
        try:
            import winreg

            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
                cpu = winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    plan = None
    if sys.platform == "win32":
        try:
            out = subprocess.run(["powercfg", "/getactivescheme"], capture_output=True, text=True, timeout=10).stdout
            plan = out[out.find("(") + 1:out.rfind(")")] if "(" in out else out.strip() or None
        except (OSError, subprocess.SubprocessError):
            pass
    batt = psutil.sensors_battery() if hasattr(psutil, "sensors_battery") else None
    vm = psutil.virtual_memory()
    return {"cpu": cpu, "physical_cores": psutil.cpu_count(logical=False), "logical_cpus": psutil.cpu_count(),
            "memory_total_gib": round(vm.total / 2**30, 1), "os": f"{platform.system()} {platform.release()}",
            "python": platform.python_version(), "power_plan": plan,
            "on_mains_power": None if batt is None else bool(batt.power_plugged)}


class TreeSampler(threading.Thread):
    """Samples the worker's process tree: memory peaks and CPU time (per pid, so exited children still count)."""

    def __init__(self, pid: int):
        super().__init__(daemon=True)
        import psutil

        self.psutil = psutil
        self.root = psutil.Process(pid)
        self.stop = threading.Event()
        self.peak = {"largest_process_working_set": 0, "tree_working_set": 0, "tree_private": 0, "processes": 0}
        self.cpu: dict[int, float] = {}
        self.system_cpu: list[float] = []

    def run(self) -> None:
        ps = self.psutil
        ps.cpu_percent(None)
        while not self.stop.is_set():
            try:
                procs = [self.root, *self.root.children(recursive=True)]
            except ps.Error:
                break
            ws = priv = 0
            for p in procs:
                try:
                    mi = p.memory_info()
                    ct = p.cpu_times()
                except ps.Error:
                    continue
                ws += mi.rss
                priv += getattr(mi, "private", getattr(mi, "uss", 0)) or 0
                self.cpu[p.pid] = max(self.cpu.get(p.pid, 0.0), ct.user + ct.system)
                self.peak["largest_process_working_set"] = max(self.peak["largest_process_working_set"],
                                                               getattr(mi, "peak_wset", 0) or mi.rss)
            self.peak["tree_working_set"] = max(self.peak["tree_working_set"], ws)
            self.peak["tree_private"] = max(self.peak["tree_private"], priv)
            self.peak["processes"] = max(self.peak["processes"], len(procs))
            self.system_cpu.append(ps.cpu_percent(None))
            self.stop.wait(SAMPLE_S)


def one_run(movie: Path, out: Path, budget: str) -> dict:
    import psutil

    out.mkdir(parents=True, exist_ok=True)
    load_before = psutil.cpu_percent(interval=2.0)
    cmd = [sys.executable, "-m", "iris_cli", "analyze", "--input", str(movie), "--output", str(out), "--budget", budget]
    events: list[tuple[float, dict]] = []
    env = dict(os.environ)  # this tree's engine, not whichever tree the environment's editable install points to
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT / "src"), *([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])])
    t0 = time.monotonic()
    proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL,
                            text=True, encoding="utf-8", errors="replace")
    sampler = TreeSampler(proc.pid)
    sampler.start()
    err: list[str] = []
    errt = threading.Thread(target=lambda: err.extend(proc.stderr), daemon=True)
    errt.start()
    for line in proc.stdout:
        try:
            events.append((time.monotonic() - t0, json.loads(line)))
        except json.JSONDecodeError:
            events.append((time.monotonic() - t0, {"event": "non_json_stdout"}))
    code = proc.wait()
    exit_s = time.monotonic() - t0
    sampler.stop.set()
    sampler.join()
    errt.join(timeout=5)
    result = next((e for _, e in events if e.get("event") == "result"), {})
    result_s = next((t for t, e in events if e.get("event") == "result"), None)
    package_s = next((t for t, e in events if e.get("event") == "artifact" and e.get("role") == "run_package"), None)
    steps: list[dict] = []
    for t, e in events:
        key = e.get("step_key") if e.get("event") == "progress" else None
        if key and (not steps or steps[-1]["step"] != key):
            steps.append({"step": key, "start_s": round(t, 3)})
    for i, s in enumerate(steps):
        end = steps[i + 1]["start_s"] if i + 1 < len(steps) else (result_s or exit_s)
        s["duration_s"] = round(end - s["start_s"], 3)
    rec = {"exit_code": code, "wall_to_result_s": None if result_s is None else round(result_s, 3),
           "wall_to_package_s": None if package_s is None else round(package_s, 3),
           "wall_to_exit_s": round(exit_s, 3), "first_event_s": round(events[0][0], 3) if events else None,
           "status": {k: result.get(k) for k in ("status", "source_verification", "alignment_status", "selection_status")},
           "timings_s": result.get("timings"), "steps": steps,
           "memory_gib": {k: (round(v / 2**30, 3) if k != "processes" else v) for k, v in sampler.peak.items()},
           "cpu": {"system_load_before_pct": round(load_before, 1),
                   "system_load_during_pct": round(statistics.fmean(sampler.system_cpu), 1) if sampler.system_cpu else None,
                   "tree_cpu_s": round(sum(sampler.cpu.values()), 1),
                   "non_json_stdout_lines": sum(1 for _, e in events if e.get("event") == "non_json_stdout")},
           "stderr_lines": len(err)}
    pkg = Path(result["package"]) if result.get("package") else None
    if pkg is not None and pkg.is_dir():
        rec["package"] = portable_path(pkg)
        dec = json.loads((pkg / "decisions.json").read_text(encoding="utf-8"))
        man = json.loads((pkg / "manifest.json").read_text(encoding="utf-8"))
        rec["resources"] = dec.get("resources")
        rec["runtime"] = man.get("runtime")
        rec["selected_frames"] = len(dec.get("selected_ordinals", []))
        rec["processed_views"] = sum(1 for _ in (pkg / "views").glob("*.json")) if (pkg / "views").is_dir() else 0
    return rec


def _stats(values: list[float]) -> dict | None:
    vals = [v for v in values if v is not None]
    if not vals:
        return None
    return {"median": round(statistics.median(vals), 2), "min": round(min(vals), 2), "max": round(max(vals), 2),
            "n": len(vals)}


def summary(runs: list[dict]) -> dict:
    ok = [r for r in runs if r["exit_code"] == 0]
    keys = sorted({k for r in ok for k in (r.get("timings_s") or {})})
    step_keys = []
    for r in ok:
        step_keys += [s["step"] for s in r["steps"] if s["step"] not in step_keys]
    return {"runs": len(runs), "succeeded": len(ok),
            "wall_to_result_s": _stats([r["wall_to_result_s"] for r in ok]),
            "wall_to_package_s": _stats([r.get("wall_to_package_s") for r in ok]),
            "wall_to_exit_s": _stats([r["wall_to_exit_s"] for r in ok]),
            "timings_s": {k: _stats([(r.get("timings_s") or {}).get(k) for r in ok]) for k in keys},
            "steps_s": {k: _stats([next((s["duration_s"] for s in r["steps"] if s["step"] == k), None) for r in ok])
                        for k in step_keys},
            "peak_tree_working_set_gib": max((r["memory_gib"]["tree_working_set"] for r in ok), default=None),
            "peak_tree_private_gib": max((r["memory_gib"]["tree_private"] for r in ok), default=None),
            "system_load_before_pct": _stats([r["cpu"]["system_load_before_pct"] for r in ok])}


def cmd_run(a: argparse.Namespace) -> int:
    movie, work = a.movie.resolve(), a.work.resolve()
    if not movie.is_file():
        print(f"no such recording: {movie}", file=sys.stderr)
        return 2
    report = {"tool": "tools/perf_benchmark.py", "task": "IRIS-037", "label": a.label, "budget": a.budget,
              "movie": portable_path(movie), "movie_bytes": movie.stat().st_size, "source_state": source_state(),
              "host": host_facts(), "protocol": {"runs": a.runs, "warmup": a.warmup, "sample_interval_s": SAMPLE_S,
                                                 "command": "python -m iris_cli analyze --input <movie> --output <dir> "
                                                            f"--budget {a.budget}"},
              "warmup": [], "runs": []}
    for i in range(a.warmup + a.runs):
        warm = i < a.warmup
        out = work / f"{a.label}_{'warmup' if warm else 'run'}{(i if warm else i - a.warmup) + 1}"
        if out.exists():
            print(f"{out} exists; use a new work folder", file=sys.stderr)
            return 2
        rec = one_run(movie, out, a.budget)
        (report["warmup"] if warm else report["runs"]).append(rec)
        print(f"{out.name}: exit {rec['exit_code']}, package after {rec['wall_to_package_s']} s, "
              f"result after {rec['wall_to_result_s']} s, "
              f"tree peak {rec['memory_gib']['tree_working_set']} GiB, load before {rec['cpu']['system_load_before_pct']} %",
              flush=True)
        if warm or a.keep == "none" or (a.keep == "first" and i > a.warmup):
            shutil.rmtree(out, ignore_errors=True)
    report["summary"] = summary(report["runs"])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps({k: report["summary"][k] for k in ("wall_to_result_s", "wall_to_package_s", "peak_tree_working_set_gib")},
                     indent=1))
    return 0 if report["summary"]["succeeded"] == a.runs else 1


def cmd_summarize(a: argparse.Namespace) -> int:
    reps = [json.loads(Path(p).read_text(encoding="utf-8")) for p in a.reports]
    first: dict[str, float] = {}
    for p, r in zip(a.reports, reps, strict=True):
        s = r["summary"]
        med = (s.get("wall_to_result_s") or {}).get("median")
        src = r["source_state"]
        line = (f"{r['label']:6s} {(src.get('git_commit') or '?')[:8]}{'+dirty' if src.get('git_dirty') else ''} "
                f"{r['budget']:8s} n={s['succeeded']}/{s['runs']} median {med} s "
                f"[{(s.get('wall_to_result_s') or {}).get('min')}-{(s.get('wall_to_result_s') or {}).get('max')}]")
        if med and r["label"] in first:
            line += f"  speed-up {first[r['label']] / med:.2f}x"
        elif med:
            first[r["label"]] = med
        print(line, f"({Path(p).name})")
        print("        steps: " + ", ".join(f"{k} {v['median']}" for k, v in s["steps_s"].items() if v))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Auto run performance benchmark (IRIS-037)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("movie", type=Path)
    r.add_argument("work", type=Path)
    r.add_argument("--label", required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--budget", choices=("standard", "deep"), default="standard")
    r.add_argument("--runs", type=int, default=5)
    r.add_argument("--warmup", type=int, default=1)
    r.add_argument("--keep", choices=("first", "all", "none"), default="first")
    s = sub.add_parser("summarize")
    s.add_argument("reports", nargs="+")
    a = ap.parse_args()
    return cmd_run(a) if a.cmd == "run" else cmd_summarize(a)


if __name__ == "__main__":
    sys.exit(main())
