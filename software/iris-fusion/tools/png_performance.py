"""IRIS-094 fresh-worker benchmark; private inputs/outputs stay outside tracked evidence.

Measures the GUI job contract, including managed live storage and ZIP publication.
No algorithm settings are overridden. Reports contain identities and timings only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from perf_benchmark import TreeSampler, host_facts  # noqa: E402

from iris_core import protocol  # noqa: E402
from iris_core.evidence import portable_path  # noqa: E402
from iris_core.package_storage import StorageLease  # noqa: E402


def state(tree: Path, executable: Path | None = None) -> dict:
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=tree, text=True).strip()
    if executable:
        version = json.loads(subprocess.check_output([str(executable), "version"], text=True, encoding="utf-8"))
        build = version["source_state"]
        if not version["frozen"]:
            raise ValueError("expected a frozen executable")
        return {**build, "src_tree": git("rev-parse", build["git_commit"] + ":./src"),
                "executable": portable_path(executable), "executable_sha256": hashlib.sha256(executable.read_bytes()).hexdigest(),
                "runtime": {k: version[k] for k in ("iris_fusion", "opencv", "numpy", "python", "frozen")}}
    return {"git_commit": git("rev-parse", "HEAD"),
            "git_dirty": bool(git("status", "--porcelain", "--untracked-files=normal")),
            "src_tree": git("rev-parse", "HEAD:./src")}


def run(tree: Path, images: list[Path], out: Path, mode: str, budget: str, profile: bool,
        executable: Path | None = None) -> dict:
    out.mkdir(parents=True, exist_ok=False)
    # Use the real app-owned path rule inside process-local isolated AppData.
    # The worker inherits it; the user's normal cache/settings are untouched.
    os.environ["LOCALAPPDATA"] = str(out / "appdata")
    lease = StorageLease() if mode != "folder" else None
    params = {"image_paths": [str(p) for p in images], "budget": budget}
    if lease:
        params.update(output_mode=mode, working_storage=lease.generation_descriptor())
    job = protocol.new_job("analyze", str(images[0]), str(out / "output"), **params)
    job_path = out / "job.json"
    job_path.write_text(json.dumps(job), encoding="utf-8")
    command = [str(executable)] if executable else [sys.executable]
    if profile:
        command += ["-m", "cProfile", "-o", str(out / "worker.prof")]
    command += ([] if executable else ["-m", "iris_cli"]) + ["worker", "--job", str(job_path)]
    env = {**os.environ, "PYTHONPATH": "" if executable else str(tree / "src")}
    import psutil
    load = psutil.cpu_percent(interval=1.)
    started = time.perf_counter()
    proc = subprocess.Popen(command, cwd=tree, env=env, stdout=subprocess.PIPE,
                            stderr=(out / "stderr.txt").open("w", encoding="utf-8"),
                            stdin=subprocess.DEVNULL, text=True, encoding="utf-8")
    sampler = TreeSampler(proc.pid)
    sampler.start()
    events = []
    try:
        with (out / "events.jsonl").open("w", encoding="utf-8") as stream:
            for line in proc.stdout:
                elapsed = time.perf_counter() - started
                stream.write(line)
                try:
                    events.append((elapsed, json.loads(line)))
                except ValueError:
                    continue
        code = proc.wait()
        wall = time.perf_counter() - started
    finally:
        sampler.stop.set()
        sampler.join()
        if lease:
            lease.release()  # preserve recoverable private outputs for equality checks
    result_s, result = next(((t, e) for t, e in events if e.get("event") == "result"), (None, {}))
    package = result.get("live_package", result.get("package"))
    steps = []
    for elapsed, event in events:
        if event.get("event") != "progress":
            continue
        key = event.get("step_key") or event.get("stage")
        if not steps or steps[-1]["step"] != key:
            steps.append({"step": key, "start_s": round(elapsed, 4)})
    for i, step in enumerate(steps):
        step["duration_s"] = round((steps[i + 1]["start_s"] if i + 1 < len(steps) else wall) - step["start_s"], 4)
    return {"exit_code": code, "wall_s": wall, "result_s": result_s,
            "package": portable_path(package), "archive": portable_path(result.get("package_zip")),
            "status": {k: result.get(k) for k in ("status", "source_verification", "alignment_status", "selection_status")},
            "timings_s": result.get("timings"), "steps": steps,
            "processed_views": len(result.get("summary", {}).get("processed_views", [])),
            "processed_error": result.get("summary", {}).get("processed_views_error"),
            "peak_tree_bytes": sampler.peak["tree_working_set"], "cpu_before_pct": load,
            "cpu_during_pct": sum(sampler.system_cpu) / max(1, len(sampler.system_cpu))}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--baseline-exe", type=Path)
    parser.add_argument("--candidate-exe", type=Path)
    parser.add_argument("--count", type=int)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--mode", choices=("folder", "full", "compact"), default="full")
    parser.add_argument("--budget", choices=("standard", "deep"), default="standard")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--keep-going", action="store_true", help="retain failures and finish the predeclared attempt count")
    args = parser.parse_args()
    if bool(args.baseline_exe) != bool(args.candidate_exe) or (args.baseline_exe and (not args.baseline or args.profile)):
        parser.error("frozen comparison requires both executables and --baseline, without --profile")
    from iris_core.image_inputs import ordered_images
    images = list(ordered_images(args.images.glob("*.png")))[:args.count]
    if not images:
        parser.error("no PNG inputs")
    trees = {"baseline": args.baseline.resolve(), "candidate": ROOT} if args.baseline else {"current": ROOT}
    executables = {"baseline": args.baseline_exe.resolve(), "candidate": args.candidate_exe.resolve()} if args.baseline_exe else {}
    states = {name: state(tree, executables.get(name)) for name, tree in trees.items()}
    if any(s["git_dirty"] for s in states.values()):
        parser.error("commit tracked work before producing benchmark evidence")
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=False)
    identities = [{"ordinal": i, "size": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
                  for i, p in enumerate(images)]
    report = {"task": "IRIS-094", "host": host_facts(), "source_states": states, "inputs": identities,
              "execution": "frozen" if executables else "source",
              "mode": args.mode, "budget": args.budget, "profiled": args.profile,
              "warmup": args.warmup, "keep_going": args.keep_going, "runs": []}
    failures = 0
    for index in range(args.warmup + args.runs):
        order = list(trees) if index % 2 == 0 else list(reversed(trees))
        for name in order:
            rec = run(trees[name], images, work / f"{index:02d}-{name}", args.mode, args.budget, args.profile, executables.get(name))
            rec.update(variant=name, warmup=index < args.warmup, index=index)
            report["runs"].append(rec)
            (work / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(f"{index} {name}: {rec['wall_s']:.3f}s, {rec['status']}, {rec['processed_views']} views", flush=True)
            if rec["status"]["source_verification"] != "passed" or rec["processed_views"] != 3 or rec["processed_error"]:
                failures += 1
                if not args.keep_going:
                    raise RuntimeError("benchmark run did not produce all verified outputs")
    report["inputs_unchanged"] = all(hashlib.sha256(p.read_bytes()).hexdigest() == rec["sha256"]
                                     for p, rec in zip(images, identities, strict=True))
    report["source_states_after"] = {name: state(tree, executables.get(name)) for name, tree in trees.items()}
    report["failed_runs"] = failures
    (work / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0 if report["inputs_unchanged"] and not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
