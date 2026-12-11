"""Opt-in scanner comparison only; never load or render geometry."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .gds_preflight import inspect_gds


def compare_preflight(path: str, folder: Path, journal, progress) -> dict:
    from iris_native import inspect_gds_native

    inventories = {}
    digests = {}
    for label, scanner in (("native", inspect_gds_native), ("python", inspect_gds)):
        stage = label + "_preflight"
        def report(done, total, stage=stage):
            journal.emit("progress", stage, bytes_done=done, total_bytes=total)
            progress(stage, done, total)
        progress(stage, 0, Path(path).stat().st_size)
        with journal.stage(stage):
            inventory = scanner(path, progress=report)
        canonical = json.dumps(inventory, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        (folder / (label + "-inventory.json")).write_bytes(canonical)
        digests[label] = hashlib.sha256(canonical).hexdigest()
        inventories[label] = inventory
        journal.emit("saved", stage, inventory_sha256=digests[label])
    equal = inventories["native"] == inventories["python"] and digests["native"] == digests["python"]
    ratio = journal.totals["python_preflight"] / journal.totals["native_preflight"]
    comparison = {"inventories_equal": equal, "inventory_sha256": digests,
                  "order": ["native", "python"], "python_over_native_seconds": ratio,
                  "speed_target": 2, "scanner_gate_passed": equal and ratio >= 2,
                  "render_qualified": False, "default_scanner": "native"}
    (folder / "scanner-comparison.json").write_text(json.dumps(comparison, indent=2, allow_nan=False), encoding="utf-8")
    if not equal:
        raise ValueError("native/Python GDS inventory mismatch; both inventories retained")
    return {"inventory": inventories["native"], "scanner_comparison": comparison}
