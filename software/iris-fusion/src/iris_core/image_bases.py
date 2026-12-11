"""Named scan-only bases shared by desktop inspection workflows (IRIS-061).

Legacy Light/Medium and primary packages remain immutable. New derivatives are
published into a separate content-bound directory; only complete descriptors reopen.
"""
from __future__ import annotations

import hashlib
import json
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from . import gds_inspection as gi
from . import runtime
from .hashing import file_sha256
from .imageio import encode_png
from .layout_reference_pack import digest
from .strong_enhancement import StrongConfig, render

VERSION = "scan-bases-v1"
CLEANUP_TITLE = "Noise & Seam Cleanup"
TITLES = {
    "D-strong": "Contrast & Sharpen",
    "R-strong": "Contrast & Deblur",
}
DESCRIPTIONS = {
    "D-strong": "Edge-preserving denoising, local contrast and medium sharpening. No GDS contribution.",
    "R-strong": "Local contrast and 10 restoration iterations with an assumed blur model. No GDS contribution.",
}
PREFIX = "scan-base/"


def virtual_choices(scan: gi.Scan) -> tuple[gi.ImageChoice, ...]:
    if scan.review is not None:
        return ()
    if not any(c.key == "gentle_processed" for c in scan.choices):
        return ()
    saved = {r.get("parameters", {}).get("scan_base_recipe") for r in records(scan.root) if r.get("kind") == "saved_scan_base"}
    return tuple(gi.ImageChoice(PREFIX + key, label, scan.source.path) for key, label in TITLES.items() if key not in saved)


def menu_choices(scan: gi.Scan) -> tuple[gi.ImageChoice, ...]:
    if scan.review is not None:
        return scan.choices
    return (scan.source, *(c for c in scan.choices if c.key == "medium_processed" or c.key.startswith("saved-base-")),
            *virtual_choices(scan))


def default_choice(scan: gi.Scan) -> gi.ImageChoice:
    """Prefer retained cleanup for inspection; never generate a missing derivative."""
    return next((choice for choice in menu_choices(scan) if choice.label == CLEANUP_TITLE), scan.source)


def records(root: Path, *, legacy: bool = False) -> list[dict]:
    from .processing import list_views, processed_fusion_views

    presets = processed_fusion_views(root)
    saved = [r for r in list_views(root) if r.get("kind") == "saved_scan_base"]
    recipes = {r.get("parameters", {}).get("scan_base_recipe") for r in saved}
    result = [presets["strong"]] if "strong" in presets else []
    if "gentle" in presets:
        result.extend({"view_id": PREFIX + key, "kind": "scan_base", "recipe": key,
                       "class": "NUMERICAL_VIEW", "label": label} for key, label in TITLES.items() if key not in recipes)
        if legacy:
            result.append(presets["gentle"])
    return result + saved


def result_title(record: dict) -> str:
    """The same names in live/full/compact menus; never rewrite historical records."""
    recipe = record.get("parameters", {}).get("scan_base_recipe", record.get("recipe"))
    if record.get("preset") == "strong":
        return CLEANUP_TITLE
    return TITLES.get(recipe, record.get("label", "Saved processed image"))


def create_standard_views(root: Path, *, cancel_check=None, progress=None) -> list[dict]:
    """Produce all three demo results. The Light intermediate exists only in memory.

    Medium recipe bytes are unchanged. Each result records the entire upstream
    processing recipe and all immutable files it read, including source frames.
    """
    from .processing import (
        LayerCache,
        ProcessParams,
        create_processed_view,
        list_views,
        processed_fusion_views,
    )

    runtime.configure()  # initialize OpenCV before either independent branch starts
    root = Path(root)
    cache = LayerCache()
    saved = {r["parameters"]["scan_base_recipe"]: r for r in list_views(root)
             if r.get("kind") == "saved_scan_base" and r.get("parameters", {}).get("scan_base_recipe") in TITLES}
    cleanup = processed_fusion_views(root).get("strong")
    for rec in [*saved.values(), *([cleanup] if cleanup else [])]:
        for p in [*rec["parents"], *rec["outputs"].values()]:
            gi._check(cancel_check)
            if file_sha256(root / p["path"]) != p["sha256"]:
                raise ValueError("saved processed result or parent changed")
    lock = threading.Lock()
    fractions = [0., 0.]

    def reporting(branch):
        def report(message, done=None, total=None):
            if progress:
                with lock:
                    if done is not None and total:
                        fractions[branch] = max(fractions[branch], min(1., done / total))
                    progress(message, round(sum(fractions) * 1000), 2000)
        return report

    def make_cleanup():
        result = cleanup if cleanup is not None else create_processed_view(
            root, "best_region", ProcessParams.preset("strong"), "strong",
            cancel_check=cancel_check, progress=reporting(0), layer_cache=cache, image_title=CLEANUP_TITLE)
        reporting(0)("Noise & Seam Cleanup ready", 1, 1)
        return result

    if all(recipe in saved for recipe in TITLES):
        return [make_cleanup(), *(saved[recipe] for recipe in TITLES)]
    if _parallel_standard_views(root):
        # Shared layers are locked and read-only. Each branch writes distinct
        # files and checks its own parent hashes. Join before propagating errors.
        with ThreadPoolExecutor(2, thread_name_prefix="iris-standard") as pool:
            cleanup_future = pool.submit(make_cleanup)
            derivatives = _create_strong_views(root, saved, cache, cancel_check, reporting(1))
            return [cleanup_future.result(), *derivatives]
    return [make_cleanup(), *_create_strong_views(root, saved, cache, cancel_check, reporting(1))]


def _parallel_standard_views(root: Path) -> bool:
    geometry = gi._json(root / "provenance/registration.json")["output_geometry"]
    frames = gi._json(root / "provenance/frames.json")["frames"]
    pixels = int(geometry["width"]) * int(geometry["height"])
    # Conservative two-branch envelope: interpreter, working arrays, and all
    # cached/group-denoised layers. Fall back to serial when it does not fit.
    required = 512 * 2**20 + pixels * (256 + 12 * len(frames))
    return runtime.file_threads(2) == 2 and required <= runtime.memory_cap()


def _create_strong_views(root, saved, cache, cancel_check, progress):
    from .imageio import atomic_write_bytes, read_png
    from .processing import SCHEMA, ProcessParams, named_image_path, render_processed

    parent_params = ProcessParams.preset("gentle")
    base, fields, _, package = render_processed(root, "best_region", parent_params, cancel_check, progress, cache)
    source = next(p for p in gi._json(root / "manifest.json")["products"] if p["name"] == "best_region")
    valid = read_png(root / source["valid"]) > 0
    parents = sorted(package.parents.values(), key=lambda p: (p["role"] != "parent_image", p["path"]))
    parent_hash = file_sha256(root / source["image"])
    intermediate = {"recipe": parent_params.canonical(), "operation_order": fields["operation_order"],
                    "sha256": hashlib.sha256(encode_png(base)).hexdigest(), "retained": False}
    results = []
    for recipe, title in TITLES.items():
        if recipe in saved:
            results.append(saved[recipe])
            continue
        gi._check(cancel_check)
        if progress:
            progress(f"Preparing {title}…", None, None)
        output = render(base, valid, StrongConfig(recipe), cancel_check=cancel_check)
        data = encode_png(output)
        sha = hashlib.sha256(data).hexdigest()
        vid = "saved-base-" + recipe + "-" + sha[:20]
        image = {"path": named_image_path(root, title, sha), "sha256": sha}
        rec = {"schema": SCHEMA, "view_id": vid, "class": "NUMERICAL_VIEW", "kind": "saved_scan_base", "preset": None,
               "label": "Processed " + title, "parameters": {"scan_base_recipe": recipe},
               "operation_order": [*fields["operation_order"], "scan_only_enhancement"],
               "processing_metadata": {"version": VERSION, "recipe": recipe, "intermediate": intermediate,
                                       "parent_processing": fields, "gds_contribution": 0},
               "parent": {"product": "best_region", "path": source["image"], "sha256": parent_hash},
               "parents": parents, "output": image, "outputs": {"image": image}, "statistics": {}}
        for p in parents:
            gi._check(cancel_check)
            if file_sha256(root / p["path"]) != p["sha256"]:
                raise ValueError("processing parent changed")
        for relative, payload in ((image["path"], data),
                                  (f"views/{vid}.json", (json.dumps(rec, indent=2, allow_nan=False) + "\n").encode())):
            path = root / relative
            if path.exists():
                if path.read_bytes() != payload:
                    raise FileExistsError(f"Refusing to replace an existing processed result: {path}")
            else:
                atomic_write_bytes(path, payload)
        results.append(rec)
    return results


def retain_saved_base(scan: gi.Scan, image: gi.InspectionImage) -> dict:
    """Retain an already produced scan-only base inside a portable full package.

    No computation, relabeling, or changes to primary bytes. The v2 record binds all
    original parents by relative path and preserves the original processing metadata.
    """
    from .imageio import atomic_write_bytes
    from .processing import SCHEMA, named_image_path
    if scan.review is not None or image.choice.metadata is None:
        raise ValueError("saving a new base requires a complete full package")
    verified = gi.load_image(scan, image.choice)
    lineage_path = image.choice.path.parent / "lineage.json"
    lineage = gi._json(lineage_path)
    if lineage.get("schema") != "iris.scan-base.v1" or lineage.get("class") != "NUMERICAL_VIEW":
        raise ValueError("not a saved scan-only base")
    parents = []
    for absolute, sha in lineage["parents"].items():
        rel = Path(absolute).resolve().relative_to(scan.root).as_posix()
        if file_sha256(scan.root / rel) != sha:
            raise ValueError("saved base parent changed")
        parents.append({"path": rel, "sha256": sha, "role": "processing_parent"})
    vid = "saved-base-" + lineage["recipe"] + "-" + verified.sha256[:20]
    metadata = scan.root / "views" / f"{vid}.json"
    existing = gi._json(metadata) if metadata.is_file() else None
    if existing is not None:
        rel = existing["output"]["path"]
        gi._safe_member(scan.root, rel)  # retain historical names only inside this package
    else:
        rel = named_image_path(scan.root, TITLES[lineage["recipe"]], verified.sha256)
    output = {"path": rel, "sha256": verified.sha256}
    rec = {"schema": SCHEMA, "view_id": vid, "class": "NUMERICAL_VIEW", "kind": "saved_scan_base", "preset": None,
           "label": "Processed " + image.choice.label, "parameters": {"scan_base_recipe": lineage["recipe"]},
           "operation_order": ["scan_only_enhancement"], "processing_metadata": lineage,
           "parent": {"product": "best_region", "path": scan.source.path.relative_to(scan.root).as_posix(),
                      "sha256": file_sha256(scan.source.path)}, "parents": parents, "output": output,
           "outputs": {"image": output}, "statistics": {}}
    if existing is not None:
        if existing != rec:
            raise ValueError("saved base record collision")
        if file_sha256(scan.root / rel) != verified.sha256:
            raise ValueError("saved base image changed")
        return existing  # keep historical filenames and JSON bytes, including formatting
    for relative, data in ((rel, image.choice.path.read_bytes()),
                           (f"views/{vid}.json", (json.dumps(rec, indent=2) + "\n").encode())):
        target = scan.root / relative
        if target.exists() and target.read_bytes() != data:
            raise ValueError("saved base record collision")
        if not target.exists():
            atomic_write_bytes(target, data)
    return rec


def prepare(scan: gi.Scan, recipe: str, destination: Path, *, cancel_check=None, progress=None) -> gi.InspectionImage:
    """Read/verify parents, compute once, publish atomically and reopen independently.

    Same function is called by both GUI workers; no sample-specific identities or grids.
    An existing result with changed bytes is an explicit failure, never silently replaced.
    """
    if recipe not in TITLES:
        raise ValueError("unknown scan base recipe")
    runtime.configure()
    cv2.setNumThreads(1)
    gi._check(cancel_check)
    gi.check_scan(scan, cancel_check)
    light = next((c for c in scan.choices if c.key == "gentle_processed"), None)
    if light is None or light.metadata is None:
        raise ValueError("Light parent is unavailable; create the processed presets first")
    if progress:
        progress("Verifying seam-treated parent…")
    meta_hash = file_sha256(light.metadata, cancel_check=cancel_check)
    meta = gi._json(light.metadata, 4 * 2**20)
    parent = gi.load_image(scan, light, cancel_check=cancel_check)
    parents = {str(gi._safe_member(scan.root, p["path"])): p["sha256"] for p in meta["parents"]}
    parents.update({str(scan.root / rel): sha for rel, sha in scan.binding.items()})
    parents.update({str(light.path): parent.sha256, str(light.metadata): meta_hash})
    gi._absolute_hashes(parents, cancel_check)
    binding = {"version": VERSION, "recipe": recipe, "parents": parents, "grid_id": parent.grid_id}
    destination = Path(destination).resolve()
    if destination == scan.root or scan.root in destination.parents:
        raise ValueError("save new bases outside the original run package")
    target = destination / digest(binding)
    descriptor = target / "descriptor.json"
    if descriptor.is_file():
        if progress:
            progress("Reopening verified saved base…")
        existing = gi._json(target / "lineage.json")
        gi._object(existing, {"schema", "class", "version", "recipe", "parents", "grid_id", "primary_parent",
                              "primary_sha256", "output_sha256", "enhancement_seconds", "gds_contribution"}, "base lineage")
        if (any(existing[k] != v for k, v in binding.items()) or existing["schema"] != "iris.scan-base.v1"
                or existing["class"] != "NUMERICAL_VIEW" or existing["gds_contribution"] != 0):
            raise ValueError("saved base recipe/parent mismatch")
        choice = gi.descriptor_choice(descriptor)
        if choice.label not in (TITLES[recipe], TITLES[recipe] + " — Medium") or choice.path != target / "image.png":
            raise ValueError("saved base descriptor mismatch")
        image = gi.load_image(scan, choice, cancel_check=cancel_check)
        if image.grid_id != parent.grid_id or image.sha256 != existing["output_sha256"]:
            raise ValueError("saved base output/grid mismatch")
        return image
    if target.exists():
        raise ValueError("incomplete base directory; preserve it and select another output folder")
    if progress:
        progress(f"Preparing {TITLES[recipe]}…")
    started = time.perf_counter()
    output = render(parent.pixels, parent.valid, StrongConfig(recipe), cancel_check=cancel_check)
    compute_s = time.perf_counter() - started
    gi._absolute_hashes(parents, cancel_check)
    gi.check_scan(scan, cancel_check)
    data = encode_png(output)
    output_hash = hashlib.sha256(data).hexdigest()
    lineage = {"schema": "iris.scan-base.v1", "class": "NUMERICAL_VIEW", **binding,
               "primary_parent": str(scan.source.path), "primary_sha256": file_sha256(scan.source.path),
               "output_sha256": output_hash, "enhancement_seconds": compute_s, "gds_contribution": 0}
    lineage_data = (json.dumps(lineage, indent=2, allow_nan=False) + "\n").encode()
    rec = {"schema": gi.IMAGE_SCHEMA, "label": TITLES[recipe], "class": "NUMERICAL_VIEW",
           "image": {"path": str(target / "image.png"), "sha256": output_hash}, "scan_binding": scan.binding,
           "grid": gi._grid(scan.width, scan.height, np.eye(3)),
           "parents": {**parents, str(target / "lineage.json"): hashlib.sha256(lineage_data).hexdigest()}}
    destination.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".incomplete-", dir=destination))
    (staging / "image.png").write_bytes(data)
    (staging / "lineage.json").write_bytes(lineage_data)
    (staging / "descriptor.json").write_text(json.dumps(rec, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    gi._absolute_hashes(parents, cancel_check)
    gi._check(cancel_check)
    try:
        staging.rename(target)  # publish a complete directory, never overwrite files
    except OSError:
        if not descriptor.is_file():
            raise
        # Another worker may have published the same immutable result. Verify it.
    return gi.load_image(scan, gi.descriptor_choice(descriptor), cancel_check=cancel_check)
