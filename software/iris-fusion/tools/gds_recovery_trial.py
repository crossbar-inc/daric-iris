"""Run one explicitly configured local private GDS trial from a clean experimental checkpoint.

Inputs/cases live in an external JSON configuration, never in production code or tracked fixtures.
This does not publish a reference pack or automatically launch a second attempt.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

from iris_core import runtime
from iris_core.hashing import file_sha256
from iris_core.layout_alignment import _object
from iris_core.layout_backend import validate_request
from iris_core.layout_process import run_backend


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8-sig"))
    _object(config, {"request", "input_sha256", "backend_cap_max_bytes", "full_base_tiles"}, "trial configuration")
    validate_request(config["request"])
    for key in ("backend_cap_max_bytes", "full_base_tiles"):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError("invalid trial budget")
    def git(*cmd):
        return subprocess.check_output(["git", *cmd], text=True).strip()
    state = {"commit": git("rev-parse", "HEAD"), "branch": git("branch", "--show-current"),
             "dirty": bool(git("status", "--porcelain"))}
    if state["dirty"]:
        raise ValueError("trial requires a clean committed checkout")
    source = Path(config["request"]["path"])
    before = file_sha256(source)
    if before != config["input_sha256"]:
        raise ValueError("input does not match frozen digest")
    args.output.mkdir()  # never overwrite evidence
    (args.output / "trial-config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    budget = min(runtime.memory_cap(), config["backend_cap_max_bytes"] + 384 * 2**20)
    runtime.memory_cap = lambda: budget
    work = args.output / "backend"
    work.mkdir()
    record = {"build": state, "input_before": before, "config_sha256": file_sha256(args.config)}
    (args.output / "trial-start.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    try:
        last_stage = None
        def progress(stage, done, total):
            nonlocal last_stage
            if stage != last_stage or done == total:
                print(f"{stage}: {done}/{total}", flush=True)
                last_stage = stage
        record["backend"] = run_backend(config["request"], work, progress=progress)
        result = record["backend"]["result"]
        if config["request"]["operation"] in ("profile_regions", "compare_preflight"):
            record["full_trial_gate"] = {"allowed": False, "reason": "comparison/profile review boundary; no full trial authorized"}
        if config["request"]["operation"] == "qualify_regions":
            times = [t for case in result["regions"] for t in case.get("completeness", {}).get("base_tile_seconds", [])]
            setup = sum(result["stage_seconds"].get(k, 0) for k in ("preflight", "loading", "input_hash", "grid"))
            estimate = setup + config["full_base_tiles"] * max(times, default=900) + 60
            record["full_trial_gate"] = {"regions_qualified": result["qualified"],
                                          "slowest_base_tile_s": max(times, default=None),
                                          "conservative_estimate_s": round(estimate, 6),
                                          "allowed": result["qualified"] and estimate <= 900}
    except Exception as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
        record["full_trial_gate"] = {"allowed": False, "reason": "regional batch did not complete"}
    finally:
        record["input_after"] = file_sha256(source)
        record["input_unchanged"] = record["input_after"] == before
        if not record["input_unchanged"]:
            record["full_trial_gate"] = {"allowed": False, "reason": "input changed"}
        (args.output / "trial-result.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in record.items() if k != "backend"}, indent=2), flush=True)
    if record.get("error") or not record["input_unchanged"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
