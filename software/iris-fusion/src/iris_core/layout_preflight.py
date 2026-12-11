"""Qualified native preflight in the bounded GDS importer; Python remains the test oracle."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


def native_preflight(path: str, folder: Path, journal, progress, *, cancel_check=None) -> tuple[dict, dict]:
    identity = {"implementation": "iris_native.inspect_gds_native", "oracle": "iris_core.gds_preflight.inspect_gds"}
    with journal.stage("preflight", **identity) as outcome:
        try:
            from iris_native import inspect_gds_native
        except ImportError as exc:
            raise RuntimeError("qualified native GDS scanner is unavailable; rebuild the pinned iris-native package") from exc
        size = Path(path).stat().st_size
        def report(done, total):
            journal.emit("progress", "preflight", bytes_done=done, total_bytes=total)
            progress("Native GDS record and hierarchy validation", done, total)
        report(0, size)
        inventory = inspect_gds_native(path, cancel_check=cancel_check, progress=report)
        report(size, size)
        outcome.update(bytes_scanned=inventory["bytes"], cell_count=inventory["cell_count"])
    canonical = json.dumps(inventory, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    asset = "preflight-inventory.json"
    (folder / asset).write_bytes(canonical)
    identity.update(inventory_asset=asset, inventory_sha256=hashlib.sha256(canonical).hexdigest())
    journal.emit("saved", "preflight", **identity)
    return inventory, identity
