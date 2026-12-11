"""Strict offline reference data and checked tile recovery; no primary-image or GUI path.

Reopening uses PNG/JSON only. Geometry imports occur solely in preparation.
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import struct
import threading
from concurrent.futures import ThreadPoolExecutor
from itertools import batched
from pathlib import Path

import numpy as np

from . import runtime
from .hashing import file_sha256
from .imageio import atomic_write_bytes, decode_png, encode_png
from .layout_alignment import _number, _object

SCHEMA = "iris.offline-gds-reference.v1"
TILE_SCHEMA = "iris.offline-gds-tile.v1"
TILE_SIZE = 64
PROBES = (0, 7, 8, 15, 16, 31, 32, 47, 48, 55, 56, 63)
MAX_DISK = 2 * 2**30
GRID_KEYS = {"width", "height", "pitch_dbu", "extent_dbu", "dbu_um", "requested_extent_um", "scope",
             "pixel_center_to_design_um", "row_order", "tile_pixels"}
COMPLETE_KEYS = {"complete", "completed_tiles", "expected_tiles", "leaf_tiles", "subdivisions", "maximum_depth",
                 "covered_pixels", "base_tile_seconds", "maximum_tile_shapes_per_layer", "tile_shape_limit",
                 "coverage", "backend", "backend_version", "profile_expansion", "rasterizer", "annotations"}
AUDIT_KEYS = {"passed", "max_error_codes", "rms_error_codes", "sample_count", "tolerance_codes", "samples", "boundary"}


def canonical(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def digest(value: object) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


def _plain(path: Path) -> Path:
    if path.is_symlink() or path.is_junction():
        raise ValueError("reference links/junctions are forbidden")
    return path


def _json(path: Path, limit: int = 2**20) -> dict:
    _plain(path)
    if path.stat().st_size > limit:
        raise ValueError("reference metadata size limit")
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("duplicate reference metadata key")
            result[key] = value
        return result
    def constant(value):
        raise ValueError(f"nonfinite reference metadata: {value}")
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=pairs, parse_constant=constant)


def _save(path: Path, value: object) -> None:
    atomic_write_bytes(path, canonical(value))


def _mask(path: Path, width: int, height: int, *, expected_hash: str,
          hash_error="reference asset hash mismatch", cancel_check=None) -> np.ndarray:
    if cancel_check:
        cancel_check()
    _plain(path)
    limit = width * height * 2 + 65536
    if path.stat().st_size > limit:
        raise ValueError("reference PNG size limit")
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError("reference PNG size limit")
    # Hash the same bounded byte snapshot that is decoded; avoid a second file read
    # and a hash/decode race while retaining every original validation check.
    if hashlib.sha256(data).hexdigest() != expected_hash:
        raise ValueError(hash_error)
    if cancel_check:
        cancel_check()
    if (len(data) < 33 or data[:8] != b"\x89PNG\r\n\x1a\n" or data[12:16] != b"IHDR" or
            struct.unpack(">II", data[16:24]) != (width, height) or data[24:26] != b"\x08\x00"):
        raise ValueError("reference PNG dimensions/type disagree")
    a = decode_png(data)
    if a.shape != (height, width) or a.dtype != np.uint8:
        raise ValueError("reference mask must be uint8 grayscale")
    return a


def validate_grid(grid: dict) -> None:
    _object(grid, GRID_KEYS, "reference grid")
    for key in ("width", "height", "pitch_dbu"):
        if type(grid[key]) is not int or grid[key] <= 0:
            raise ValueError("positive integer grid required")
    if grid["width"] * grid["height"] > 16_000_000:
        raise ValueError("reference exceeds 16 MP")
    e = grid["extent_dbu"]
    if not isinstance(e, list) or len(e) != 4 or any(type(v) is not int or abs(v) > 2**30 for v in e):
        raise ValueError("invalid database extent")
    p = grid["pitch_dbu"]
    if e[2] - e[0] != grid["width"] * p or e[3] - e[1] != grid["height"] * p:
        raise ValueError("grid/extent mismatch")
    dbu = _number(grid["dbu_um"], 1e-12, 1e6, "database unit")
    expected = [[p * dbu, 0, e[0] * dbu + p * dbu / 2], [0, -p * dbu, e[3] * dbu - p * dbu / 2]]
    if grid["pixel_center_to_design_um"] != expected or grid["row_order"] != "top_to_bottom":
        raise ValueError("pixel coordinate convention mismatch")
    if grid["tile_pixels"] != TILE_SIZE or grid["scope"] not in ("roi", "selected_cell_extent"):
        raise ValueError("unsupported reference grid convention")
    requested = grid["requested_extent_um"]
    if not isinstance(requested, list) or len(requested) != 4:
        raise ValueError("invalid requested extent")
    for v in requested:
        _number(v, -1e9, 1e9, "requested extent")
    if requested[0] >= requested[2] or requested[1] >= requested[3]:
        raise ValueError("invalid requested extent order")


def validate_identity(identity: dict) -> None:
    _object(identity, {"schema", "source", "cell", "layers", "grid", "implementation", "inventory_sha256"}, "identity")
    if identity["schema"] != SCHEMA or not isinstance(identity["cell"], str) or not identity["cell"]:
        raise ValueError("unsupported reference identity")
    _object(identity["source"], {"sha256", "size"}, "source")
    if type(identity["source"]["size"]) is not int or identity["source"]["size"] <= 0:
        raise ValueError("invalid source size")
    for value in (identity["source"]["sha256"], identity["inventory_sha256"]):
        if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
            raise ValueError("invalid reference digest")
    pairs = identity["layers"]
    if (not isinstance(pairs, list) or not 1 <= len(pairs) <= 8 or
            any(not isinstance(p, list) or len(p) != 2 or any(type(v) is not int or not 0 <= v <= 65535 for v in p) for p in pairs) or
            len({tuple(p) for p in pairs}) != len(pairs)):
        raise ValueError("invalid reference layers")
    implementation = identity["implementation"]
    _object(implementation, {"klayout", "gdstk", "rasterizer", "code_sha256"}, "implementation")
    if (implementation["klayout"] != "0.30.9" or implementation["gdstk"] != "1.0.1" or
            implementation["rasterizer"] != "iris.klayout-region-area.v2" or
            not isinstance(implementation["code_sha256"], str) or len(implementation["code_sha256"]) != 64 or
            any(c not in "0123456789abcdef" for c in implementation["code_sha256"])):
        raise ValueError("unsupported preparation implementation")
    validate_grid(identity["grid"])


def tiles(grid: dict):
    """Deterministic base-grid traversal, with exact end tiles and physical coordinates."""
    validate_grid(grid)
    p, dbu = grid["pitch_dbu"], grid["dbu_um"]
    x0, y0, _, _ = grid["extent_dbu"]
    index = 0
    for bottom in range(0, grid["height"], TILE_SIZE):
        for left in range(0, grid["width"], TILE_SIZE):
            w, h = min(TILE_SIZE, grid["width"] - left), min(TILE_SIZE, grid["height"] - bottom)
            extent = [x0 + left * p, y0 + bottom * p, x0 + (left + w) * p, y0 + (bottom + h) * p]
            subgrid = {**grid, "width": w, "height": h, "extent_dbu": extent, "scope": "roi",
                       "requested_extent_um": [v * dbu for v in extent],
                       "pixel_center_to_design_um": [[p * dbu, 0, extent[0] * dbu + p * dbu / 2],
                                                     [0, -p * dbu, extent[3] * dbu - p * dbu / 2]]}
            yield index, left, bottom, subgrid
            index += 1


def read_tile(folder: Path, identity: dict, index: int, grid: dict, *, cancel_check=None) -> tuple[list[np.ndarray], dict]:
    if cancel_check:
        cancel_check()
    _plain(folder)
    meta = _json(folder / "tile.json")
    _object(meta, {"schema", "identity_sha256", "index", "grid", "assets", "completeness", "audit"}, "tile")
    if (meta["schema"] != TILE_SCHEMA or meta["identity_sha256"] != digest(identity) or
            type(meta["index"]) is not int or meta["index"] != index or meta["grid"] != grid):
        raise ValueError("checkpoint tile identity/grid mismatch")
    names = [f"mask_{i}.png" for i in range(len(identity["layers"]) + 1)]
    _object(meta["assets"], set(names), "tile assets")
    if {p.name for p in folder.iterdir()} != {*names, "tile.json"}:
        raise ValueError("unexpected or missing tile files")
    arrays = []
    for name in names:
        arrays.append(_mask(folder / name, grid["width"], grid["height"], expected_hash=meta["assets"][name],
                            hash_error="checkpoint mask hash mismatch", cancel_check=cancel_check))
    complete = _object(meta["completeness"], COMPLETE_KEYS, "tile completeness")
    if (complete["complete"] is not True or complete["completed_tiles"] != 1 or complete["expected_tiles"] != 1 or
            complete["covered_pixels"] != grid["width"] * grid["height"] or complete["tile_shape_limit"] != 250000 or
            type(complete["maximum_depth"]) is not int or not 0 <= complete["maximum_depth"] <= 3 or
            complete["backend"] != "KLayout" or complete["backend_version"] != "0.30.9" or
            complete["rasterizer"] != identity["implementation"]["rasterizer"]):
        raise ValueError("incomplete or incompatible checkpoint tile")
    audit = _object(meta["audit"], AUDIT_KEYS, "tile area audit")
    expected_positions = {(i, x, grid["height"] - 1 - y) for y in PROBES for x in PROBES
                          if y < grid["height"] and x < grid["width"] for i in range(len(arrays))}
    if not isinstance(audit["samples"], list) or len(audit["samples"]) != len(expected_positions):
        raise ValueError("missing independent samples")
    seen, errors = set(), []
    for sample in audit["samples"]:
        _object(sample, {"layer_index", "col", "row", "observed", "expected", "absolute_error"}, "area sample")
        key = tuple(sample[k] for k in ("layer_index", "col", "row"))
        if any(type(v) is not int for v in key) or key not in expected_positions or key in seen:
            raise ValueError("invalid or duplicate area sample")
        i, x, y = key
        expected = _number(sample["expected"], 0, 255.000001, "sample area")
        error = abs(int(arrays[i][y, x]) - expected)
        if sample["observed"] != int(arrays[i][y, x]) or abs(sample["absolute_error"] - error) > 1.1e-6 or error > 2.000001:
            raise ValueError("independent area sample disagrees")
        seen.add(key)
        errors.append(error)
    if (audit["passed"] is not True or audit["sample_count"] != len(errors) or audit["tolerance_codes"] != 2 or
            abs(audit["max_error_codes"] - max(errors)) > 1.1e-6 or
            abs(audit["rms_error_codes"] - math.sqrt(sum(e * e for e in errors) / len(errors))) > 1.1e-6):
        raise ValueError("independent audit summary mismatch")
    return arrays, meta


def write_tile(folder: Path, identity: dict, index: int, grid: dict, arrays: list[np.ndarray], complete: dict, audit: dict) -> None:
    temporary = folder.with_name(folder.name + ".partial")
    temporary.mkdir()
    assets = {}
    for i, a in enumerate(arrays):
        name = f"mask_{i}.png"
        atomic_write_bytes(temporary / name, encode_png(a))
        assets[name] = file_sha256(temporary / name)
    _save(temporary / "tile.json", {"schema": TILE_SCHEMA, "identity_sha256": digest(identity), "index": index,
                                   "grid": grid, "assets": assets, "completeness": complete, "audit": audit})
    read_tile(temporary, identity, index, grid)
    temporary.rename(folder)


def assemble(checkpoint: Path, identity: dict, *, cancel_check=None, progress=None, parallel=False) -> tuple[list[np.ndarray], list[dict]]:
    validate_identity(identity)
    _plain(checkpoint)
    if _json(checkpoint / "identity.json") != identity:
        raise ValueError("checkpoint identity mismatch")
    grid = identity["grid"]
    arrays = [np.zeros((grid["height"], grid["width"]), np.uint8) for _ in range(len(identity["layers"]) + 1)]
    ledger = []
    tile_root = _plain(checkpoint / "tiles")
    expected_names = set()
    stopped = threading.Event()

    def check():
        if stopped.is_set():
            raise InterruptedError("reference verification stopped")
        if cancel_check:
            cancel_check()

    def read(entry):
        index, _, _, sub = entry
        folder = tile_root / f"tile_{index:06d}"
        masks, meta = read_tile(folder, identity, index, sub, cancel_check=check)
        return masks, meta, file_sha256(folder / "tile.json", cancel_check=check)

    # Independent IO/checks overlap; assembly, ledger and progress keep fixed tile order.
    # At most eight tiny tiles are in flight, including cancellation/error cleanup.
    workers = runtime.file_threads(8) if parallel else 1
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="iris-reference-check") as pool:
        try:
            for batch in batched(tiles(grid), workers):
                check()
                futures = [pool.submit(read, entry) for entry in batch]
                for (index, left, bottom, sub), future in zip(batch, futures, strict=True):
                    check()
                    masks, meta, tile_hash = future.result()
                    expected_names.add(f"tile_{index:06d}")
                    top = grid["height"] - bottom - sub["height"]
                    for dest, block in zip(arrays, masks, strict=True):
                        dest[top:top + sub["height"], left:left + sub["width"]] = block
                    ledger.append({"index": index, "tile_sha256": tile_hash,
                                   "samples": meta["audit"]["sample_count"], "max_error_codes": meta["audit"]["max_error_codes"]})
                    if progress:
                        progress("Verifying reference tiles", index + 1,
                                 math.ceil(grid["width"] / TILE_SIZE) * math.ceil(grid["height"] / TILE_SIZE))
        finally:
            stopped.set()
    if {p.name for p in tile_root.iterdir()} != expected_names:
        raise ValueError("incomplete/unexpected checkpoint tiles")
    return arrays, ledger


def open_reference(folder: Path, *, cancel_check=None, progress=None) -> tuple[dict, list[np.ndarray]]:
    """Independent strict reopen, without original GDS or a parser/renderer import."""
    if cancel_check:
        cancel_check()
    _plain(folder)
    manifest = _json(folder / "manifest.json", 4 * 2**20)
    _object(manifest, {"schema", "status", "identity", "identity_sha256", "assets", "tiles", "verification"}, "reference manifest")
    identity = manifest["identity"]
    validate_identity(identity)
    if manifest["schema"] != SCHEMA or manifest["status"] != "verified_complete" or manifest["identity_sha256"] != digest(identity):
        raise ValueError("reference is not complete")
    expected, ledger = assemble(folder, identity, cancel_check=cancel_check, progress=progress, parallel=True)
    if manifest["tiles"] != ledger:
        raise ValueError("reference tile ledger mismatch")
    names = [f"layer_{a}_{b}.png" for a, b in identity["layers"]] + ["combined.png"]
    _object(manifest["assets"], set(names), "reference assets")
    if {p.name for p in folder.iterdir()} != {*names, "manifest.json", "identity.json", "tiles"}:
        raise ValueError("unexpected reference contents")
    arrays = []
    for name, target in zip(names, expected, strict=True):
        a = _mask(folder / name, identity["grid"]["width"], identity["grid"]["height"],
                  expected_hash=manifest["assets"][name], cancel_check=cancel_check)
        if not np.array_equal(a, target):
            raise ValueError("reference pixels disagree with verified tile coordinates")
        arrays.append(a)
        if progress:
            progress("Verifying assembled reference masks", len(arrays), len(names))
    verification = {"tile_count": len(ledger), "pixel_count_per_mask": expected[0].size,
                    "sample_count": sum(t["samples"] for t in ledger),
                    "max_error_codes": max(t["max_error_codes"] for t in ledger),
                    "scope": "exhaustive assets/grid; sampled GDSTK area; shared KLayout parser"}
    if manifest["verification"] != verification:
        raise ValueError("reference verification summary mismatch")
    if cancel_check:
        cancel_check()
    return manifest, arrays


def publish_reference(checkpoint: Path, destination: Path, identity: dict) -> dict:
    arrays, ledger = assemble(checkpoint, identity)
    temporary = destination.with_name(destination.name + ".partial")
    temporary.mkdir()
    _save(temporary / "identity.json", identity)
    shutil.copytree(checkpoint / "tiles", temporary / "tiles", symlinks=False)
    assets = {}
    names = [f"layer_{a}_{b}.png" for a, b in identity["layers"]] + ["combined.png"]
    for name, a in zip(names, arrays, strict=True):
        atomic_write_bytes(temporary / name, encode_png(a))
        assets[name] = file_sha256(temporary / name)
    manifest = {"schema": SCHEMA, "status": "verified_complete", "identity": identity, "identity_sha256": digest(identity),
                "assets": assets, "tiles": ledger,
                "verification": {"tile_count": len(ledger), "pixel_count_per_mask": arrays[0].size,
                                 "sample_count": sum(t["samples"] for t in ledger),
                                 "max_error_codes": max(t["max_error_codes"] for t in ledger),
                                 "scope": "exhaustive assets/grid; sampled GDSTK area; shared KLayout parser"}}
    _save(temporary / "manifest.json", manifest)
    open_reference(temporary)
    temporary.rename(destination)
    return manifest
