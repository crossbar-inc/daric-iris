"""Independent verification of a persisted run package (r3 §13.3; I02, I05, I06, I10; IRIS-006).

Independence rules (enforced by tests/unit/test_verifier_independence.py):
* Imports only the standard library, NumPy, ``imageio`` (PNG reader), ``hashing`` and, for scope B, ``decoders``.
  Never the renderer, registration, validation, selection, consensus, composite or any shared coordinate helper.
* Reads everything from disk; trusts no in-memory engine object.
* Uses different algorithms from the engine: per-pixel coordinate arrays with explicit bounds checks and fancy-index
  gathers (the engine slices rectangles); consensus recomputed by float sort + equality scan (the engine sorts
  packed integer keys).

Scopes:
  A "canonical": file hashes, frame raster hashes, map dtypes/shapes, sentinel/mask consistency, exact sample
    identity of every valid primary pixel, and independent recomputation of the consensus order statistic and tie rule.
  B "original": re-decode the embedded/linked original with the declared decoder, compare selected canonical raster
    hashes, then run A.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from .hashing import file_sha256, raster_sha256
from .imageio import decode_png
from .map_registry import validate_maps

INVALID = 65535
HASH_INDEX = "provenance/file_hashes.json"
HASH_EXCLUDED = ("manifest.json", HASH_INDEX, ".iris-run-marker")
HASH_EXCLUDED_PREFIXES = ("logs/", "views/")
PROCESSED_COPIES = {"gentle": "gentle_processed", "strong": "medium_processed"}
NAMED_PROCESSED_FILES = {f"images/{stem}.{ext}" for stem in PROCESSED_COPIES.values() for ext in ("png", "json")}
# Files, frames and products are checked on parallel threads; their checks are recorded in the sequential order, so the
# report is the same (IRIS-037 P1.6). Standard-library threads only.
THREADS = max(1, min(8, os.cpu_count() or 1))


class _Report:
    def __init__(self, scope: str):
        self.scope = scope
        self.checks: list[dict[str, Any]] = []
        self.counts: dict[str, dict[str, int]] = {}
        self.incomplete = False

    def check(self, name: str, passed: bool, **detail: Any) -> bool:
        self.checks.append({"check": name, "passed": bool(passed), **detail})
        return bool(passed)

    def merge(self, other: _Report) -> None:
        """Append another report's checks and counts, as if its checks had been made here."""
        self.checks.extend(other.checks)
        for key, value in other.counts.items():
            self.counts.setdefault(key, {}).update(value)
        self.incomplete = self.incomplete or other.incomplete

    def to_dict(self, started: float) -> dict[str, Any]:
        passed = (not self.incomplete) and bool(self.checks) and all(c["passed"] for c in self.checks)
        return {
            "verification_scope": self.scope,
            "claim": "SOURCE PROVENANCE AND ARITHMETIC ONLY — not geometric accuracy or physical chip correctness",
            "status": "passed" if passed else ("partial" if self.incomplete else "failed"),
            "passed": passed,
            "incomplete": self.incomplete,
            "elapsed_s": round(time.time() - started, 3),
            "counts": self.counts,
            "checks": self.checks,
        }


def _load_json(root: Path, rel: str) -> Any:
    with open(root / rel, encoding="utf-8") as f:
        return json.load(f)


def _load_npy(root: Path, rel: str, dtype: str) -> np.ndarray:
    arr = np.load(root / rel, allow_pickle=False)
    if arr.dtype != np.dtype(dtype) or arr.dtype.byteorder not in ("<", "=", "|"):
        raise ValueError(f"{rel}: expected {dtype} little-endian, got {arr.dtype}")
    return arr


def _check_file_hashes(root: Path, rep: _Report, cancel_check=None) -> None:
    manifest = _load_json(root, "manifest.json")
    index_rel = manifest.get("file_hash_index", HASH_INDEX)
    rep.check("hash index referenced by manifest matches", file_sha256(root / index_rel) == manifest.get("file_hash_index_sha256"))
    index = _load_json(root, index_rel)
    listed = {e["path"]: e["sha256"] for e in index["files"]}
    actual_files = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    expected = {f for f in actual_files if f not in HASH_EXCLUDED and f not in NAMED_PROCESSED_FILES
                and not f.startswith(HASH_EXCLUDED_PREFIXES)}
    unlisted = sorted(expected - set(listed))
    missing = sorted(set(listed) - actual_files)
    present = [p for p in listed if p in actual_files]
    with ThreadPoolExecutor(min(THREADS, max(1, len(present)))) as pool:
        digests = dict(zip(present, pool.map(lambda p: file_sha256(root / p, cancel_check), present), strict=True))
    bad = sorted(p for p in present if digests[p] != listed[p])
    rep.check("every package file is listed in the hash index", not unlisted, unlisted=unlisted[:20])
    rep.check("no listed file is missing", not missing, missing=missing[:20])
    rep.check("all listed file hashes match", not bad, mismatched=bad[:20])


def check_package_files(root: Path, *, cancel_check=None) -> None:
    """Check bytes only; this never creates a source-verification report (IRIS-070)."""
    rep = _Report("canonical")
    _check_file_hashes(root, rep, cancel_check)
    failed = [c["check"] for c in rep.checks if not c["passed"]]
    if failed:
        raise ValueError("changed verified package: " + "; ".join(failed))


def check_package_views(root: Path, *, cancel_check=None) -> None:
    """Independently check post-publication derivatives; never qualifies primary pixels."""
    if cancel_check:
        cancel_check()
    rep = _Report("canonical")
    _verify_views(root, rep)
    failed = [c["check"] for c in rep.checks if not c["passed"]]
    if failed:
        raise ValueError("invalid processed views: " + "; ".join(failed))
    if cancel_check:
        cancel_check()


def _load_frames(root: Path, rep: _Report) -> tuple[dict[int, np.ndarray], dict[int, dict], tuple[int, int]]:
    meta = _load_json(root, "provenance/frames.json")
    hw = (int(meta["raster"]["height"]), int(meta["raster"]["width"]))
    frames: dict[int, np.ndarray] = {}
    records: dict[int, dict] = {}
    bad = []

    def load(rec: dict) -> tuple[np.ndarray, bool]:
        arr = decode_png((root / rec["png"]).read_bytes())
        return arr, not (arr.dtype != np.uint8 or arr.shape != hw or raster_sha256(arr) != rec["canonical_raster_sha256"])

    with ThreadPoolExecutor(min(THREADS, max(1, len(meta["frames"])))) as pool:
        loaded = pool.map(load, meta["frames"])
        for rec, (arr, ok) in zip(meta["frames"], loaded, strict=True):
            slot = int(rec["source_slot"])
            if not ok:
                bad.append(slot)
            frames[slot] = arr
            records[slot] = rec
    rep.check("canonical frame rasters match their recorded hashes, dtype and shape", not bad, bad_slots=bad)
    ordinals = [records[s]["decoded_ordinal"] for s in sorted(records)]
    rep.check("source slots are dense and in ascending decoded ordinal", sorted(records) == list(range(len(records)))
              and ordinals == sorted(ordinals) and len(set(ordinals)) == len(ordinals))
    return frames, records, hw


def _source_coordinates(slot_map: np.ndarray, geom: dict, offsets: dict[int, tuple[int, int]], rows: slice):
    """Per-pixel source coordinates for rows of the output (independent of the engine's rectangle slicing)."""
    sm = slot_map[rows].astype(np.int64)
    h, w = sm.shape
    ys = np.arange(rows.start, rows.start + h, dtype=np.int64)[:, None]
    xs = np.arange(w, dtype=np.int64)[None, :]
    lut_dx = np.zeros(INVALID + 1, dtype=np.int64)
    lut_dy = np.zeros(INVALID + 1, dtype=np.int64)
    for s, (dx, dy) in offsets.items():
        lut_dx[s], lut_dy[s] = dx, dy
    sx = int(geom["origin_x"]) + xs + lut_dx[sm]
    sy = int(geom["origin_y"]) + ys + lut_dy[sm]
    return sm, sx, sy


def _verify_product(root: Path, prod: dict, frames, hw, geom, offsets, rep: _Report, block: int = 256) -> None:
    name = prod["name"]
    image = decode_png((root / prod["image"]).read_bytes())
    slot_map = _load_npy(root, prod["slot_map"], "<u2")
    valid = decode_png((root / prod["valid"]).read_bytes())
    shape = (int(geom["height"]), int(geom["width"]))
    if not rep.check(f"{name}: image, slot map and validity mask have the output shape and dtypes",
                     image.shape == slot_map.shape == valid.shape == shape and image.dtype == np.uint8 and valid.dtype == np.uint8):
        rep.incomplete = True
        return
    vals_ok = np.isin(valid, (0, 255)).all()
    sentinel_ok = bool(np.array_equal(valid == 255, slot_map != INVALID))
    invalid_zero = bool(np.all(image[slot_map == INVALID] == 0))
    rep.check(f"{name}: validity mask is 0/255 and agrees with the sentinel slot", bool(vals_ok and sentinel_ok))
    rep.check(f"{name}: invalid pixels store 0 (not evidence)", invalid_zero)
    unknown = sorted(set(np.unique(slot_map).tolist()) - set(frames) - {INVALID})
    rep.check(f"{name}: every slot in the map has a canonical frame and translation",
              not unknown and all(s in offsets for s in np.unique(slot_map).tolist() if s != INVALID), unknown_slots=unknown[:20])
    if unknown:
        rep.incomplete = True
        return
    checked = mismatches = coord_fail = 0
    first_bad: list[dict] = []
    hs, ws = hw
    for r0 in range(0, shape[0], block):
        rows = slice(r0, min(r0 + block, shape[0]))
        sm, sx, sy = _source_coordinates(slot_map, geom, offsets, rows)
        out = image[rows].astype(np.int64)
        for s in np.unique(sm).tolist():
            if s == INVALID:
                continue
            sel = sm == s
            px, py = sx[sel], sy[sel]
            inb = (px >= 0) & (px < ws) & (py >= 0) & (py < hs)
            coord_fail += int((~inb).sum())
            gathered = np.full(px.shape, -1, dtype=np.int64)
            gathered[inb] = frames[s][py[inb], px[inb]]
            bad = (gathered != out[sel]) | ~inb
            n_bad = int(bad.sum())
            if n_bad and len(first_bad) < 10:
                yy, xx = np.nonzero(sel)
                for i in np.nonzero(bad)[0][: 10 - len(first_bad)]:
                    first_bad.append({"x": int(xx[i]), "y": int(rows.start + yy[i]), "slot": s, "source_x": int(px[i]),
                                      "source_y": int(py[i]), "output_value": int(out[sel][i]),
                                      "source_value": None if not inb[i] else int(gathered[i])})
            mismatches += n_bad
            checked += int(sel.sum())
    total = shape[0] * shape[1]
    n_valid = int((slot_map != INVALID).sum())
    rep.counts[name] = {"total_pixels": total, "valid_pixels": n_valid, "invalid_pixels": total - n_valid,
                        "pixels_checked": checked, "source_mismatches": mismatches, "coordinate_failures": coord_fail}
    rep.check(f"{name}: every valid pixel equals its named source sample at its recorded coordinate",
              checked == n_valid and mismatches == 0 and coord_fail == 0, first_failures=first_bad)


def _excluded(rects, rows: slice, width: int) -> np.ndarray:
    m = np.zeros((rows.stop - rows.start, width), dtype=bool)
    for x0, y0, x1, y1 in rects:
        for y in range(max(y0, rows.start), min(y1, rows.stop)):
            m[y - rows.start, max(x0, 0):min(x1, width)] = True
    return m


def _verify_consensus(root: Path, prod: dict, cons: dict, frames, hw, geom, offsets, rep: _Report, block: int = 128,
                      slots_override: list[int] | None = None) -> None:
    """Recompute the observed order statistic and tie rule from the recorded eligible set (r3 §11.2). Appearance-group
    views use the same rule over their group's slots (``slots_override``)."""
    name = prod["name"]
    image = decode_png((root / prod["image"]).read_bytes())
    slot_map = _load_npy(root, prod["slot_map"], "<u2")
    count_map = _load_npy(root, prod["sample_count"], "<u2")
    slots = [int(s) for s in (cons["eligible_slots"] if slots_override is None else slots_override)]
    excluded = {int(k): [tuple(r) for r in v] for k, v in cons.get("excluded_rects", {}).items()}
    min_obs = int(cons["min_observations"])
    h, w = int(geom["height"]), int(geom["width"])
    hs, ws = hw
    value_bad = prov_bad = count_bad = 0
    for r0 in range(0, h, block):
        rows = slice(r0, min(r0 + block, h))
        bh = rows.stop - rows.start
        stack = np.full((len(slots), bh, w), np.nan, dtype=np.float32)
        ys = np.arange(rows.start, rows.stop)[:, None] + int(geom["origin_y"])
        xs = np.arange(w)[None, :] + int(geom["origin_x"])
        for i, s in enumerate(slots):
            dx, dy = offsets[s]
            py = np.broadcast_to(ys + dy, (bh, w))
            px = np.broadcast_to(xs + dx, (bh, w))
            inb = (px >= 0) & (px < ws) & (py >= 0) & (py < hs)
            if s in excluded:
                inb &= ~_excluded(excluded[s], rows, w)
            stack[i][inb] = frames[s][py[inb], px[inb]]
        n = np.sum(~np.isnan(stack), axis=0)
        srt = np.sort(stack, axis=0)  # NaN sorts last
        ok = n >= min_obs
        k = np.where(ok, (n - 1) // 2, 0)
        med = np.take_along_axis(srt, k[None], axis=0)[0]
        # earliest slot (ascending ordinal) whose value equals the selected order statistic
        hit = stack == med[None]
        first = np.argmax(hit, axis=0)
        exp_slot = np.where(ok, np.asarray(slots)[first], INVALID)
        exp_val = np.where(ok, med, 0)
        value_bad += int(np.sum(ok & (image[rows] != exp_val)))
        prov_bad += int(np.sum(slot_map[rows] != exp_slot))
        count_bad += int(np.sum(count_map[rows] != n))
    rep.counts.setdefault(name, {}).update({"recomputed_value_mismatches": value_bad,
                                            "tie_rule_or_support_mismatches": prov_bad,
                                            "sample_count_mismatches": count_bad})
    rep.check(f"{name}: values equal an independently recomputed lower observed median", value_bad == 0)
    rep.check(f"{name}: source map follows the earliest-ordinal tie rule and the minimum-support rule", prov_bad == 0)
    rep.check(f"{name}: sample-count map equals the recomputed eligible counts", count_bad == 0)
    bpath = prod.get("support_boundaries")
    if bpath:
        b = decode_png((root / bpath).read_bytes()) == 255
        c = count_map
        exp = np.zeros_like(b)
        d = c[:, 1:] != c[:, :-1]
        exp[:, 1:] |= d
        exp[:, :-1] |= d
        d = c[1:, :] != c[:-1, :]
        exp[1:, :] |= d
        exp[:-1, :] |= d
        rep.check(f"{name}: support-boundary map marks every count change", bool(np.array_equal(b, exp)))


def verify_run(run_dir: str | Path, scope: str = "canonical", movie_path: str | Path | None = None,
               progress=None) -> dict[str, Any]:
    """``progress(stage, done, total)``, if given, counts the checks as they complete (progress only)."""
    root = Path(run_dir)
    started = time.time()
    rep = _Report(scope)
    checked = [0, 0]  # done, total

    def step_done() -> None:
        checked[0] += 1
        if progress is not None:
            progress("verifying the package", min(checked[0], checked[1]), checked[1])

    try:
        if scope not in ("canonical", "original"):
            raise ValueError(f"unknown verification scope {scope!r}")
        manifest = _load_json(root, "manifest.json")
        if manifest.get("schema") != "iris.run.v1":
            raise ValueError("not an IRIS run package")
        if manifest.get("input", {}).get("kind", "video") not in ("video", "image_set"):
            raise ValueError("unknown input source kind")
        checked[1] = 3 + (scope == "original") + sum(1 for p in manifest.get("products", [])
                                                     if p.get("output_class") in ("SOURCE_REFERENCE", "SOURCE_COMPOSITE"))
        _check_file_hashes(root, rep)
        step_done()
        frames, records, hw = _load_frames(root, rep)
        step_done()
        reg = _load_json(root, "provenance/registration.json")
        geom = reg["output_geometry"]
        rep.check("mapping direction and rounding rule are the declared conventions",
                  reg.get("mapping_direction") == "reference_to_source" and reg.get("rounding_rule") == "nearest_ties_away_from_zero")
        offsets = {int(t["source_slot"]): (int(t["applied_dx"]), int(t["applied_dy"])) for t in reg["translations"]}
        int_ok = all(isinstance(t["applied_dx"], int) and isinstance(t["applied_dy"], int) for t in reg["translations"])
        rep.check("applied offsets are integers", int_ok)
        if manifest.get("input", {}).get("kind") == "image_set":
            _verify_images(root, manifest, records, rep)
        elif scope == "original":
            _verify_original(root, manifest, records, movie_path, rep)
            step_done()
        prods = [p for p in manifest["products"] if p.get("output_class") in ("SOURCE_REFERENCE", "SOURCE_COMPOSITE")]

        def one(prod: dict) -> tuple[_Report, Exception | None]:
            sub = _Report(scope)
            try:
                _verify_one_product(root, prod, reg, frames, hw, geom, offsets, sub)
            except Exception as exc:  # re-raised below at its place in the sequence, as if checked sequentially
                return sub, exc
            return sub, None

        with ThreadPoolExecutor(min(THREADS, max(1, len(prods)))) as pool:
            for sub, exc in pool.map(one, prods):  # in product order
                rep.merge(sub)
                if exc is not None:
                    raise exc
                step_done()
        for c in validate_maps(root, int(geom["height"]), int(geom["width"]), len(records)):  # r3 §13.2.1 registry
            rep.check(c.pop("check"), c.pop("passed"), **c)
        _verify_views(root, rep)
        step_done()
    except Exception as exc:  # any failure to complete a required check makes the report partial, never passed
        rep.incomplete = True
        rep.check("verification completed", False, error=f"{type(exc).__name__}: {exc}")
    return rep.to_dict(started)


def _verify_one_product(root: Path, prod: dict, reg: dict, frames, hw, geom, offsets, rep: _Report) -> None:
    """Every check of one primary product, in their order."""
    _verify_product(root, prod, frames, hw, geom, offsets, rep)
    if prod["name"] == "consensus":
        _verify_consensus(root, prod, reg["consensus"], frames, hw, geom, offsets, rep)
    elif "appearance_group" in prod:  # r3 §10.3 group view: same rule over the recorded group slots
        rec = reg["consensus"].get("group_views", {}).get(str(prod["appearance_group"]))
        gslots = [int(s) for s in rec["eligible_slots"]] if rec is not None else []
        main = {int(s) for s in reg["consensus"]["eligible_slots"]}
        ok = (rec is not None and gslots == [int(s) for s in prod.get("group_slots", [])] and set(gslots) <= main
              and len(gslots) >= int(reg["consensus"]["min_observations"]))
        if rep.check(f"{prod['name']}: recorded group slots are main-consensus sources, at least the minimum support", ok):
            _verify_consensus(root, prod, reg["consensus"], frames, hw, geom, offsets, rep, slots_override=gslots)


def _inside(root: Path, rel: Any) -> bool:
    """A record's path names a file inside the package (no absolute paths, no '..')."""
    if not isinstance(rel, str) or not rel or rel.startswith(("/", "\\")) or ":" in rel or "\\" in rel:
        return False
    return ".." not in Path(rel).parts and (root / rel).is_file()


def _verify_views(root: Path, rep: _Report) -> None:
    """Derivatives are outside the primary hash index; their own lineage claims are checked (I07, I12). A viewing aid
    (iris.view.v1) names one parent image; a processed view (iris.view.v2) names every file it read, including each
    source frame it averaged, and each output it wrote. Every image under views/ must be claimed by a record."""
    for preset, stem in PROCESSED_COPIES.items():
        if any((root / f"images/{stem}.{ext}").exists() for ext in ("png", "json")):
            rep.check(f"named preset {stem}: matching image, canonical metadata and unchanged parents",
                      check_processed_copy(lambda rel: (root / rel).read_bytes(), preset, stem))
    vdir = root / "views"
    if not vdir.is_dir():
        return
    claimed: set[str] = set()
    for meta in sorted(vdir.glob("*.json")):
        rec = json.loads(meta.read_text(encoding="utf-8"))
        schema = rec.get("schema")
        if schema == "iris.view.v1":
            parent, output = rec.get("parent", {}), rec.get("output", {})
            claimed.add(output.get("path", ""))
            ok = (rec.get("class") == "NUMERICAL_VIEW" and _inside(root, parent.get("path"))
                  and file_sha256(root / parent["path"]) == parent.get("sha256")
                  and _inside(root, output.get("path")) and file_sha256(root / output["path"]) == output.get("sha256"))
            rep.check(f"view {meta.stem}: NUMERICAL_VIEW with an unchanged parent and matching output hash", ok)
        elif schema == "iris.view.v2":
            parents = rec.get("parents") or []
            outputs = rec.get("outputs") or {}
            claimed.update(o.get("path", "") for o in outputs.values())
            bad_parents = [p.get("path") for p in parents
                           if not _inside(root, p.get("path")) or file_sha256(root / p["path"]) != p.get("sha256")]
            bad_outputs = [o.get("path") for o in outputs.values()
                           if not _inside(root, o.get("path")) or file_sha256(root / o["path"]) != o.get("sha256")]
            frames = {p["path"] for p in parents if p.get("role") == "source_frame"}
            listed = {int(s) for g in (rec.get("groups") or {}).values() for s in g.get("slots", [])}
            frame_slots = {int(p["slot"]) for p in parents if p.get("role") == "source_frame" and "slot" in p}
            ok = (rec.get("class") == "NUMERICAL_VIEW" and bool(parents) and "image" in outputs and not bad_parents
                  and not bad_outputs and rec.get("output", {}).get("path") == outputs["image"].get("path")
                  and listed <= frame_slots and str(rec.get("label", "")).startswith("Processed "))  # [r3-D5]
            rep.check(f"view {meta.stem}: NUMERICAL_VIEW processed view with {len(parents)} unchanged parents "
                      f"({len(frames)} source frames) and matching outputs", ok, changed_parents=bad_parents[:10],
                      mismatched_outputs=bad_outputs[:10])
        else:
            rep.check(f"view {meta.stem}: known view schema", False, schema=schema)
    for png in sorted(vdir.glob("*.png")):
        rep.check(f"view image {png.name} has lineage metadata", f"views/{png.name}" in claimed)


def check_processed_copy(read_bytes: Callable[[str], bytes], preset: str, stem: str) -> bool:
    """Independent lineage check shared with ZIP verification; never imports the producer (I07, I12)."""
    def read(rel: Any) -> bytes:
        if not isinstance(rel, str) or not rel or rel.startswith(("/", "\\")) or ":" in rel or "\\" in rel or ".." in Path(rel).parts:
            raise ValueError("unsafe processed-copy path")
        return read_bytes(rel)

    try:
        named = json.loads(read(f"images/{stem}.json"))
        vid = named["view_id"]
        if not isinstance(vid, str) or "/" in vid or "\\" in vid or ":" in vid or vid in ("", ".", ".."):
            return False
        rec = json.loads(read(f"views/{vid}.json"))
        if not (rec["schema"] == "iris.view.v2" and rec["class"] == "NUMERICAL_VIEW"
                and rec["kind"] == "processed_fusion" and rec["preset"] == preset and rec["view_id"] == vid
                and rec["parents"] and rec["output"] == rec["outputs"]["image"]):
            return False
        for p in [*rec["parents"], *rec["outputs"].values()]:
            if hashlib.sha256(read(p["path"])).hexdigest() != p["sha256"]:
                return False
        expected = json.loads(json.dumps(rec))
        expected["label"] = "Gentle processed" if preset == "gentle" else "Medium processed"
        expected["outputs"]["image"]["path"] = f"images/{stem}.png"
        expected["output"] = expected["outputs"]["image"]
        return named == expected and hashlib.sha256(read(expected["output"]["path"])).hexdigest() == rec["output"]["sha256"]
    except (KeyError, TypeError, ValueError, OSError, AttributeError):
        return False


def _verify_images(root: Path, manifest: dict, records: dict[int, dict], rep: _Report) -> None:
    # Only the declared decoder/identity format is shared; no rendering or coordinate helpers.
    from .archive_paths import member
    from .image_inputs import png_gray, validate_image_input

    inp = validate_image_input(manifest["input"])
    wanted = {int(r["decoded_ordinal"]): r for r in records.values()}
    checked = set()
    dimensions = set()
    for f in inp["files"]:
        path = member(root, f["embedded_relpath"])
        data = path.read_bytes()
        import hashlib

        rep.check(f"original image {f['ordinal'] + 1} unchanged", len(data) == f["size"] and
                  hashlib.sha256(data).hexdigest() == f["sha256"])
        gray, _ = png_gray(data, f["filename"])
        dimensions.add(gray.shape)
        if f["ordinal"] in wanted:
            r = wanted[f["ordinal"]]
            rep.check(f"image {f['ordinal'] + 1} canonical reproduction", raster_sha256(gray) == r["canonical_raster_sha256"]
                      and r["original_input_sha256"] == f["sha256"] and r["time_ms"] is None
                      and r["timestamp_source"] == "image_order")
            checked.add(f["ordinal"])
    rep.check("image collection dimensions agree", len(dimensions) == 1)
    rep.check("every selected image reproduced", checked == set(wanted))
    rep.counts["original_images"] = {"files": len(inp["files"]), "selected_reproduced": len(checked)}


def _verify_original(root: Path, manifest: dict, records: dict[int, dict], movie_path, rep: _Report) -> None:
    from .decoders import make_decoder  # scope B only: decoding is the declared process being verified

    inp = manifest["input"]
    path = Path(movie_path) if movie_path else (root / inp["embedded_relpath"] if inp.get("embedded_relpath") else None)
    if path is None or not path.is_file():
        rep.incomplete = True
        rep.check("original container available for scope B", False, reason="original not embedded or linked")
        return
    rep.check("original container hash matches the recorded input hash", file_sha256(path) == inp["sha256"])
    wanted = {int(r["decoded_ordinal"]): r["canonical_raster_sha256"] for r in records.values()}
    found: dict[int, str] = {}
    with make_decoder(path, manifest.get("decoder", {}).get("backend", "opencv_ffmpeg")) as dec:
        for fr in dec.frames(wanted=wanted):  # every frame is decoded; only the selected ones are converted
            found[fr.ordinal] = raster_sha256(fr.gray)
            if len(found) == len(wanted):
                break
    drift = sorted(o for o, h in wanted.items() if found.get(o) != h)
    rep.counts["original_container"] = {"selected_frames": len(wanted), "frames_reproduced": len(wanted) - len(drift),
                                         "drifting_frames": len(drift)}
    rep.check("re-decoded selected frames reproduce their canonical raster hashes (no decoder drift)", not drift,
              drifting_ordinals=drift[:20])
