"""Private bounded subprocess protocol for GDS qualification and reference rendering."""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path


def validate_request(request):
    from .layout_alignment import _number, _object

    if not isinstance(request, dict):
        raise ValueError("backend request must be an object")
    operation = request.get("operation")
    if operation == "compare_preflight":
        _object(request, {"operation", "path"}, "scanner comparison request")
        if not isinstance(request["path"], str):
            raise ValueError("path must be a string")
        return
    if operation not in ("inspect", "render", "qualify_regions", "profile_regions", "prepare_offline"):
        raise ValueError("unknown backend operation")
    keys = {"operation", "path", "cell", "layers", "pitch_um", "extent_um"}
    if operation in ("qualify_regions", "profile_regions"):
        keys.add("regions")
    if operation == "prepare_offline":
        keys.add("resume_directories")
    _object(request, keys, "backend request")
    if operation == "prepare_offline":
        previous = request["resume_directories"]
        if not isinstance(previous, list) or len(previous) > 2 or any(not isinstance(p, str) or not p for p in previous):
            raise ValueError("offline preparation accepts at most two prior checkpoint directories")
    if not isinstance(request["path"], str) or not isinstance(request["cell"], str):
        raise ValueError("path and cell must be strings")
    pairs = request["layers"]
    if (not isinstance(pairs, list) or not 1 <= len(pairs) <= 8 or
            any(not isinstance(p, list) or len(p) != 2 or
                any(type(v) is not int or not 0 <= v <= 65535 for v in p) for p in pairs) or
            len({tuple(p) for p in pairs}) != len(pairs)):
        raise ValueError("layers must be unique layer/datatype pairs")
    _number(request["pitch_um"], 1e-6, 1e6, "pitch_um")
    def extent(value):
        if value is None:
            return
        if not isinstance(value, list) or len(value) != 4:
            raise ValueError("extent must be XYXY")
        for v in value:
            _number(v, -1e9, 1e9, "extent")
        if value[0] >= value[2] or value[1] >= value[3]:
            raise ValueError("extent must be positive")
    extent(request["extent_um"])
    if operation in ("qualify_regions", "profile_regions"):
        cases = request["regions"]
        if not isinstance(cases, list) or not 1 <= len(cases) <= 16:
            raise ValueError("qualification needs 1..16 regions")
        names = set()
        for case in cases:
            _object(case, {"name", "extent_um"}, "region")
            if (not isinstance(case["name"], str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,63}", case["name"]) or
                    case["name"] in names or case["extent_um"] is None):
                raise ValueError("invalid or duplicate region name/extent")
            names.add(case["name"])
            extent(case["extent_um"])


def execute(request_path, journal):
    import time

    import cv2
    import numpy as np

    from . import runtime
    from .hashing import file_sha256
    from .layout_alignment import _save_color

    runtime.configure()
    cv2.setNumThreads(1)
    request = json.loads(request_path.read_text(encoding="utf-8"))
    validate_request(request)
    journal.emit("configuration", "clock", **vars(time.get_clock_info("perf_counter")))
    def progress(stage, done, total):
        print(json.dumps({"stage": stage, "done": done, "total": total}), flush=True)
    if request["operation"] == "prepare_offline":
        from .layout_offline import prepare_reference
        result = prepare_reference(request, request_path.parent, journal, progress)
        (request_path.parent / "backend-result.json").write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
        return
    with journal.stage("input_hash"):
        original_hash = file_sha256(Path(request["path"]))
    if request["operation"] == "compare_preflight":
        from .gds_preflight_compare import compare_preflight
        result = compare_preflight(request["path"], request_path.parent, journal, progress)
        inventory = result["inventory"]
    else:
        from .layout_preflight import native_preflight
        inventory, scanner = native_preflight(request["path"], request_path.parent, journal, progress)
        result = {"inventory": inventory, "scanner": scanner}
    result["input_sha256"] = original_hash
    if request["operation"] not in ("inspect", "compare_preflight"):
        from .layout_geometry import TileShapeLimitError, grid_for, read_selected, render_coverage

        # Never load geometry against an inventory from a different input revision.
        with journal.stage("input_hash", phase="after_preflight"):
            if file_sha256(Path(request["path"])) != original_hash:
                raise ValueError("original GDS changed during preflight; geometry loading refused")
        progress("Loading selected hierarchy", 0, 1)
        with journal.stage("loading"):
            layout, counts = read_selected(Path(request["path"]), request["layers"], inventory)
            cell = layout.cell(request["cell"])
            if cell is None:
                raise ValueError("selected GDS cell is absent")
        cases = request.get("regions", [{"name": "render", "extent_um": request["extent_um"]}])
        case_results = []
        def retain_region(item):
            case_results.append(item)
            # Append/close each outcome before starting another native call. A killed process
            # retains earlier complete regions without claiming a complete batch/reference pack.
            if request["operation"] in ("qualify_regions", "profile_regions"):
                summary = {"name": item["name"], "grid": item["grid"],
                           "render_complete": item.get("completeness", {}).get("complete", False),
                           "area_check_passed": item.get("independent_check", {}).get("passed", False),
                           "error": item.get("error"), "assets": item.get("assets", [])}
                with (request_path.parent / "regional-results.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(summary, allow_nan=False) + "\n")
                journal.emit("saved", "region", case=item["name"], render_complete=summary["render_complete"],
                             area_check_passed=summary["area_check_passed"])
        for case in cases:
            with journal.stage("grid", case=case["name"]):
                grid = grid_for(layout, cell, request["layers"], request["pitch_um"], case["extent_um"])
            try:
                masks, completeness = render_coverage(
                    layout, cell, request["layers"], grid, journal=journal, case=case["name"],
                    profile=request["operation"] == "profile_regions",
                    progress=lambda d, t, name=case["name"]: progress("Rendering " + name, d, t))
            except TileShapeLimitError as exc:
                if request["operation"] not in ("qualify_regions", "profile_regions"):
                    raise
                # One bounded batch can still diagnose the other frozen cases. Never catch parser/native errors here.
                retain_region({"name": case["name"], "grid": grid, "complete": False, "error": str(exc)})
                continue
            assets = []
            folder = request_path.parent
            if request["operation"] in ("qualify_regions", "profile_regions"):
                folder /= case["name"]
                folder.mkdir()
            with journal.stage("encoding", case=case["name"]):
                for i, mask in enumerate(masks):
                    name = "combined" if i == len(request["layers"]) else "layer_{}_{}".format(*request["layers"][i])
                    coverage, reference = name + "_coverage.png", name + "_reference.png"
                    _save_color(folder / coverage, mask)
                    rgba = np.zeros((*mask.shape, 4), np.uint8)
                    rgba[:, :, :3] = (0, 220, 255)
                    rgba[:, :, 3] = mask
                    _save_color(folder / reference, rgba)
                    assets.extend([coverage, reference])
            item = {"name": case["name"], "grid": grid, "completeness": completeness, "counts": counts, "assets": assets}
            if request["operation"] in ("qualify_regions", "profile_regions"):
                from .layout_geometry_audit import check_pixels
                (folder / "render-diagnostic.json").write_text(json.dumps(item, allow_nan=False), encoding="utf-8")
                item["independent_check"] = check_pixels(layout, cell, request["layers"], grid, masks, journal, case["name"])
                (folder / "region-result.json").write_text(json.dumps(item, allow_nan=False), encoding="utf-8")
            retain_region(item)
        if request["operation"] == "render":
            result.update(case_results[0])
        else:
            result["regions"] = case_results
            result["qualified"] = all(item.get("independent_check", {}).get("passed", False) for item in case_results)
    with journal.stage("input_hash"):
        if file_sha256(Path(request["path"])) != original_hash:
            raise ValueError("original GDS changed during reference job")
    result["stage_seconds"] = {k: round(v, 6) for k, v in journal.totals.items()}
    (request_path.parent / "backend-result.json").write_text(json.dumps(result, allow_nan=False), encoding="utf-8")


def main() -> None:
    # Attach the actual interpreter before imports or parsing; do not attach the venv redirector first.
    print(json.dumps({"ready_pid": os.getpid()}), flush=True)
    if sys.stdin.readline() != "GO\n":
        raise ValueError("backend requires the bounded supervisor")
    from .layout_diagnostics import Journal

    request_path = Path(sys.argv[1]).resolve()
    journal = Journal(request_path.parent / "stages.jsonl")
    try:
        journal.emit("start", "backend")
        execute(request_path, journal)
        journal.emit("end", "backend")
    except BaseException as exc:
        journal.emit("failed", "backend", error=f"{type(exc).__name__}: {exc}"[:3000])
        raise
    finally:
        journal.close()
        if getattr(sys, "frozen", False):
            from .runtime_audit import loaded_module_paths
            (request_path.parent / "runtime-audit.json").write_text(json.dumps({
                "frozen": True, "executable": sys.executable, "pid": os.getpid(),
                "modules": loaded_module_paths()}), encoding="utf-8")


if __name__ == "__main__":
    main()
