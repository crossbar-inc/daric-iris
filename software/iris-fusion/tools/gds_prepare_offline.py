"""Explicit offline preparation from a clean experiment checkpoint; no app integration."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

from iris_core.hashing import file_sha256
from iris_core.layout_alignment import _object
from iris_core.layout_backend import validate_request
from iris_core.layout_process import OfflineBudget, run_backend
from iris_core.layout_reference_pack import _json, _plain, _save, open_reference


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = _json(args.config)
    _object(config, {"request", "input_sha256", "total_seconds", "stall_seconds", "backend_cap_bytes", "disk_bytes"}, "offline config")
    request = config["request"]
    validate_request(request)
    if request["operation"] != "prepare_offline":
        raise ValueError("offline preparation request required")
    def git(*cmd):
        return subprocess.check_output(["git", *cmd], text=True).strip()
    build = {"commit": git("rev-parse", "HEAD"), "branch": git("branch", "--show-current"),
             "dirty": bool(git("status", "--porcelain"))}
    if build["dirty"]:
        raise ValueError("offline trial requires a clean committed checkout")
    source = Path(request["path"])
    if file_sha256(source) != config["input_sha256"]:
        raise ValueError("input differs from frozen contract")
    prior_seconds = 0.0
    seen = set()
    for value in request["resume_directories"]:
        previous = _plain(Path(value)).resolve()
        if previous in seen:
            raise ValueError("duplicate resume checkpoint")
        prior = _json(previous.parent / "supervisor-result.json")
        if prior["status"] != "cancelled":
            raise ValueError("only an interrupted preparation may be continued; correctness failures require review")
        old_request = _json(previous.parent / "backend-request.json")
        if any(Path(p).resolve() not in seen for p in old_request["resume_directories"]):
            raise ValueError("all prior attempts must be listed in chronological order for cumulative budgeting")
        seen.add(previous)
        if {k: v for k, v in old_request.items() if k != "resume_directories"} != {
                k: v for k, v in request.items() if k != "resume_directories"}:
            raise ValueError("resume request changed")
        elapsed = prior["elapsed_s"]
        if type(elapsed) not in (int, float) or not 0 <= elapsed <= 43260:
            raise ValueError("invalid prior elapsed budget")
        prior_seconds += elapsed
    remaining = config["total_seconds"] - prior_seconds
    budget = OfflineBudget(remaining, config["stall_seconds"], config["disk_bytes"], config["backend_cap_bytes"])
    budget.validate()
    if not 0 < config["total_seconds"] <= 43200 or shutil.disk_usage(args.output.parent).free < 4 * 2**30:
        raise ValueError("invalid total budget or less than 4 GiB free disk")
    args.output.mkdir()
    work = args.output / "backend"
    work.mkdir()
    _save(args.output / "config.json", config)
    record = {"build": build, "config_sha256": file_sha256(args.config), "input_before": config["input_sha256"],
              "prior_active_seconds": prior_seconds, "remaining_seconds": remaining, "status": "incomplete"}
    _save(args.output / "trial-start.json", record)
    def cancelled():
        if (args.output / "CANCEL").exists():
            raise InterruptedError("operator cancellation; verified completed tiles retained")
    def progress(stage, done, total):
        print(json.dumps({"stage": stage, "done": done, "total": total}), flush=True)
    try:
        record["backend"] = run_backend(request, work, cancel_check=cancelled, progress=progress, offline_budget=budget)
        if file_sha256(source) != config["input_sha256"]:
            raise ValueError("input changed; reference publication refused")
        candidate = (work / "reference.ready").resolve()
        destination = (args.output / "reference").resolve()
        boundary = args.output.resolve()
        if not candidate.is_relative_to(boundary) or not destination.is_relative_to(boundary):
            raise ValueError("reference publication escaped attempt directory")
        manifest, _ = open_reference(candidate)
        cancelled()
        record.update(status="verified_pending_publication", verification=manifest["verification"])
    except BaseException as exc:
        record.update(status="cancelled" if isinstance(exc, (InterruptedError, KeyboardInterrupt)) else "failed",
                      error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        record["input_after"] = file_sha256(source)
        record["input_unchanged"] = record["input_after"] == config["input_sha256"]
        if not record["input_unchanged"]:
            record.update(status="failed", error="input changed; no reference published")
        _save(args.output / "trial-result.json", record)
    if record["status"] != "verified_pending_publication":
        raise ValueError(record.get("error", "reference is incomplete"))
    candidate.rename(destination)
    record.update(status="complete", reference="reference")
    _save(args.output / "trial-result.json", record)
    print(json.dumps({"status": record["status"], "verification": record.get("verification")}), flush=True)


if __name__ == "__main__":
    main()
