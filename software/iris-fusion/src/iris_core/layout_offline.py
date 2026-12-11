"""Long offline preparation, reusing the unchanged exact tile renderer."""

from __future__ import annotations

import shutil
import time
from collections.abc import Callable
from pathlib import Path

from .hashing import file_sha256
from .layout_diagnostics import Journal
from .layout_reference_pack import (
    MAX_DISK,
    _json,
    _plain,
    _save,
    digest,
    publish_reference,
    read_tile,
    tiles,
    validate_identity,
    write_tile,
)

IDENTITY_SOURCES = ("layout_offline.py", "layout_reference_pack.py", "layout_geometry.py", "layout_geometry_audit.py",
                    "layout_preflight.py", "gds_preflight.py", "imageio.py")


class PreparationJournal(Journal):
    """Forward real stage activity, rate-limited; never heartbeat through a stalled native call."""

    def __init__(self, path: Path, notify: Callable[[str], None]):
        self.notify = notify
        self.last_notice = -float("inf")
        super().__init__(path)

    def emit(self, event: str, stage: str, **values) -> None:
        super().emit(event, stage, **values)
        now = time.monotonic()
        if now - self.last_notice >= 1:
            self.notify(stage)
            self.last_notice = now


def code_identity() -> str:
    root = Path(__file__).parent
    import iris_native
    return digest({**{name: file_sha256(root / name) for name in IDENTITY_SOURCES},
                   "native": file_sha256(Path(iris_native.iris_native.__file__))})


def prepare_reference(request: dict, folder: Path, journal: Journal, progress) -> dict:
    from .layout_geometry import grid_for, read_selected, render_coverage
    from .layout_geometry_audit import check_pixels
    from .layout_preflight import native_preflight

    source = Path(request["path"])
    with journal.stage("input_hash", phase="before"):
        before = file_sha256(source)
    inventory, scanner = native_preflight(str(source), folder, journal, progress)
    with journal.stage("input_hash", phase="after_preflight"):
        if file_sha256(source) != before:
            raise ValueError("original GDS changed during preflight")
    progress("Loading selected hierarchy", 0, 1)
    with journal.stage("loading"):
        layout, counts = read_selected(source, request["layers"], inventory)
        cell = layout.cell(request["cell"])
        if cell is None:
            raise ValueError("selected cell absent")
        grid = grid_for(layout, cell, request["layers"], request["pitch_um"], request["extent_um"])
    identity = {"schema": "iris.offline-gds-reference.v1", "source": {"sha256": before, "size": source.stat().st_size},
                "cell": request["cell"], "layers": request["layers"], "grid": grid,
                "implementation": {"klayout": "0.30.9", "gdstk": "1.0.1", "rasterizer": "iris.klayout-region-area.v2",
                                   "code_sha256": code_identity()}, "inventory_sha256": scanner["inventory_sha256"]}
    validate_identity(identity)
    checkpoint = folder / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "tiles").mkdir()
    _save(checkpoint / "identity.json", identity)
    previous = []
    for value in request["resume_directories"]:
        old = _plain(Path(value))
        if _json(old / "identity.json") != identity:
            raise ValueError("resume source/settings/grid/build identity mismatch")
        _plain(old / "tiles")
        previous.append(old)
    diagnostic_root = folder / "tile-diagnostics"
    diagnostic_root.mkdir()
    cases = list(tiles(grid))
    resumed, samples, maximum_error = 0, 0, 0.0
    stage_seconds: dict[str, float] = {}
    costs = []
    for index, left, bottom, sub in cases:
        started = time.perf_counter()
        name = f"tile_{index:06d}"
        target = checkpoint / "tiles" / name
        progress(f"Preparing tile {index + 1}/{len(cases)}", index, len(cases))
        found = next((old / "tiles" / name for old in reversed(previous) if (old / "tiles" / name).exists()), None)
        if found:
            _, meta = read_tile(found, identity, index, sub)
            # Old evidence is never changed; copying checked data avoids dangling references.
            shutil.copytree(found, target)
            read_tile(target, identity, index, sub)
            resumed += 1
        else:
            tile_journal = PreparationJournal(diagnostic_root / (name + ".jsonl"),
                lambda stage, index=index: progress(f"Tile {index + 1}: {stage}", index, len(cases)))
            try:
                tile_journal.emit("start", "tile", global_index=index, global_pixel_bottom_up=[left, bottom],
                                  extent_dbu=sub["extent_dbu"], grid_identity=digest(identity))
                masks, complete = render_coverage(layout, cell, request["layers"], sub, journal=tile_journal,
                                                   case=name, profile=True)
                progress(f"Checking tile {index + 1}/{len(cases)}", index, len(cases))
                audit = check_pixels(layout, cell, request["layers"], sub, masks, tile_journal, name)
                if not audit["passed"]:
                    raise ValueError(f"independent area check failed in {name}: {audit['max_error_codes']}")
                write_tile(target, identity, index, sub, masks, complete, audit)
                meta = {"audit": audit}
                tile_journal.emit("complete", "tile", global_index=index, complete=True)
            finally:
                for key, value in tile_journal.totals.items():
                    stage_seconds[key] = stage_seconds.get(key, 0) + value
                tile_journal.close()
        samples += meta["audit"]["sample_count"]
        maximum_error = max(maximum_error, meta["audit"]["max_error_codes"])
        costs.append(round(time.perf_counter() - started, 6))
        summary = {"completed_tiles": index + 1, "expected_tiles": len(cases), "resumed_tiles": resumed,
                   "samples": samples, "max_error_codes": maximum_error, "tile_seconds": costs,
                   "stage_seconds": {k: round(v, 6) for k, v in stage_seconds.items()}, "complete": False}
        _save(folder / "preparation-progress.json", summary)
        journal.emit("saved", "base_tile", index=index, extent_dbu=sub["extent_dbu"], reused=found is not None)
        progress("Completed checked tiles", index + 1, len(cases))
    with journal.stage("input_hash", phase="after_render"):
        if file_sha256(source) != before or code_identity() != identity["implementation"]["code_sha256"]:
            raise ValueError("source or implementation changed during preparation")
    # Publication duplicates the checkpoints. Preflight that space before copying, not after filling disk.
    used = sum(p.stat().st_size for p in folder.rglob("*") if p.is_file())
    copies = sum(p.stat().st_size for p in checkpoint.rglob("*") if p.is_file()) + grid["width"] * grid["height"] * 12
    if used + copies > MAX_DISK * .94 or shutil.disk_usage(folder).free < copies + 128 * 2**20:
        raise ValueError("insufficient bounded disk space for complete reference publication")
    progress("Verifying complete reference", len(cases), len(cases))
    with journal.stage("reference_publication"):
        manifest = publish_reference(checkpoint, folder / "reference.ready", identity)
    summary["complete"] = True
    _save(folder / "preparation-progress.json", summary)
    return {"input_sha256": before, "scanner": scanner, "counts": counts, "grid": grid,
            "reference": "reference.ready", "reference_identity_sha256": digest(identity),
            "verification": manifest["verification"], "preparation": summary,
            "setup_stage_seconds": {k: round(v, 6) for k, v in journal.totals.items()}}
