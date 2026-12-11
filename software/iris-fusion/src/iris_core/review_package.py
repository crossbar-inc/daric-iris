"""Distinct compact review inventory and integrity checks; never source verification.

Retained primary/derivative bytes and classes are immutable. Generation records may
refer to deliberately omitted parents; these are historical hashes, not live files.
"""

from __future__ import annotations

import hashlib
import json
import re
import struct
from pathlib import Path

import cv2
import numpy as np

from .archive_paths import MAX_JSON_BYTES, member, relative_path
from .hashing import file_sha256
from .imageio import decode_png

SCHEMA = "iris.review.v1"
SCHEMAS = (SCHEMA, "iris.review.v2")
CLASSES = {"SOURCE_REFERENCE", "SOURCE_COMPOSITE", "NUMERICAL_VIEW", "GENERATIVE_ILLUSTRATION"}
LIMITATION = ("Lightweight review: canonical source frames and detailed provenance maps are omitted. "
              "Exact pixel-to-source inspection, canonical-frame browsing, full source verification and "
              "processing that requires those files are unavailable. Retained-file integrity is not pixel-source verification.")
OMITTED = ["canonical_source_frames", "detailed_provenance_maps"]
MAX_PIXELS = 16_000_000


def _json(data: bytes):
    if len(data) > MAX_JSON_BYTES:
        raise ValueError("JSON exceeds size limit")

    def pairs(items):
        obj = {}
        for key, value in items:
            if key in obj:
                raise ValueError("duplicate JSON key")
            obj[key] = value
        return obj

    return json.loads(data, object_pairs_hook=pairs, parse_constant=lambda _: (_ for _ in ()).throw(ValueError("non-finite JSON")))


def _object(obj, keys, label):
    if not isinstance(obj, dict) or set(obj) != set(keys):
        raise ValueError(f"invalid {label} fields")
    return obj


def _sha(value):
    if not isinstance(value, str) or re.fullmatch("[0-9a-f]{64}", value) is None:
        raise ValueError("invalid SHA-256")


def image_dimensions(data: bytes) -> tuple[int, int]:
    if data.startswith(b"\x89PNG\r\n\x1a\n") and len(data) >= 24:
        w, h = struct.unpack(">II", data[16:24])
    elif data[:2] == b"\xff\xd8":
        pos, w, h = 2, 0, 0
        while pos + 4 <= len(data):
            if data[pos] != 255:
                raise ValueError("invalid JPEG header")
            tag = data[pos + 1]
            if tag == 255:
                pos += 1
                continue
            size = int.from_bytes(data[pos + 2:pos + 4], "big")
            if tag in (0xC0, 0xC1, 0xC2) and size >= 7 and pos + 9 <= len(data):
                h, w = struct.unpack(">HH", data[pos + 5:pos + 9])
                break
            if size < 2:
                raise ValueError("invalid JPEG segment")
            pos += 2 + size
    else:
        raise ValueError("unsupported review image")
    if not 0 < w * h <= MAX_PIXELS:
        raise ValueError("review image exceeds pixel budget")
    return w, h


def decode_image(data: bytes) -> np.ndarray:
    w, h = image_dimensions(data)
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None or image.dtype != np.uint8 or image.shape[:2] != (h, w) or image.ndim not in (2, 3):
        raise ValueError("invalid review image raster")
    if image.ndim == 3:
        if image.shape[2] != 3:
            raise ValueError("unsupported image channels")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return image


def validate_manifest(m: dict) -> dict:
    source_key = "source" if m.get("schema") == "iris.review.v2" else "source_video"
    _object(m, {"schema", "run_id", "generation", source_key, "geometry", "display_rotation",
                "alignment_status", "warnings", "omitted", "images", "files"}, "compact manifest")
    if m["schema"] not in SCHEMAS or m["omitted"] != OMITTED or not isinstance(m["run_id"], str):
        raise ValueError("unsupported compact package")
    _object(m["generation"], {"manifest", "manifest_sha256", "verification_report", "verification_sha256"}, "generation")
    if source_key == "source":
        from .image_inputs import validate_image_input
        validate_image_input(m["source"])
    else:
        _object(m["source_video"], {"path", "sha256", "filename"}, "source video")
    if m["display_rotation"] not in (0, 90, 180, 270) or type(m["display_rotation"]) is not int:
        raise ValueError("invalid display rotation")
    if (not isinstance(m["alignment_status"], str) or not isinstance(m["warnings"], list)
            or not all(isinstance(w, str) for w in m["warnings"])):
        raise ValueError("invalid alignment/warnings")
    g = _object(m["geometry"], {"width", "height", "origin_x", "origin_y"}, "run geometry")
    if any(type(v) is not int for v in g.values()) or not 0 < g["width"] * g["height"] <= MAX_PIXELS or min(g["width"], g["height"]) < 1:
        raise ValueError("invalid run geometry")
    if not isinstance(m["files"], list) or not 1 <= len(m["files"]) < 20_000:
        raise ValueError("invalid retained file index")
    files, folded = {}, set()
    for f in m["files"]:
        _object(f, {"path", "sha256", "bytes"}, "retained file")
        relative_path(f["path"])
        _sha(f["sha256"])
        if type(f["bytes"]) is not int or f["bytes"] < 0 or f["path"].casefold() in folded or f["path"] == "manifest.json":
            raise ValueError("invalid or duplicate retained file")
        files[f["path"]] = f
        folded.add(f["path"].casefold())

    def bound(path, sha=None):
        if path not in files or (sha is not None and files[path]["sha256"] != sha):
            raise ValueError(f"unbound retained file: {path}")
    if source_key == "source":
        for f in m["source"]["files"]:
            bound(f["embedded_relpath"], f["sha256"])
            if files[f["embedded_relpath"]]["bytes"] != f["size"]:
                raise ValueError("source image size mismatch")
    else:
        bound(m["source_video"]["path"], m["source_video"]["sha256"])
    for path, sha in (("manifest", "manifest_sha256"), ("verification_report", "verification_sha256")):
        bound(m["generation"][path], m["generation"][sha])
    if not isinstance(m["images"], list) or not m["images"] or len(m["images"]) > 2000:
        raise ValueError("invalid review image list")
    seen = set()
    for im in m["images"]:
        _object(im, {"path", "sha256", "label", "class", "width", "height", "valid", "valid_sha256",
                     "image_to_run", "metadata", "parents"}, "review image")
        bound(im["path"], im["sha256"])
        if im["path"] in seen or im["class"] not in CLASSES or not isinstance(im["label"], str):
            raise ValueError("invalid image identity/class")
        seen.add(im["path"])
        if any(type(im[k]) is not int or im[k] < 1 for k in ("width", "height")) or im["width"] * im["height"] > MAX_PIXELS:
            raise ValueError("invalid image geometry")
        if im["valid"] is not None:
            bound(im["valid"], im["valid_sha256"])
        elif im["valid_sha256"] is not None:
            raise ValueError("mask hash without a mask")
        if im["image_to_run"] is not None:
            a = np.asarray(im["image_to_run"], dtype=float)
            if a.shape != (3, 3) or not np.isfinite(a).all() or not np.array_equal(a[2], [0, 0, 1]) or abs(np.linalg.det(a[:2, :2])) < 1e-9:
                raise ValueError("invalid image-to-run geometry")
            if im["valid"] is None:
                raise ValueError("scan images require validity")
        if im["class"].startswith("SOURCE_") and im["image_to_run"] is None:
            raise ValueError("source image requires explicit geometry")
        if not isinstance(im["metadata"], list) or not isinstance(im["parents"], list):
            raise ValueError("invalid image metadata/parents")
        for rel in im["metadata"]:
            bound(rel)
        for parent in im["parents"]:
            _object(parent, {"path", "sha256", "retained"}, "image parent")
            relative_path(parent["path"])
            _sha(parent["sha256"])
            if type(parent["retained"]) is not bool or parent["retained"] != (parent["path"] in files):
                raise ValueError("incorrect retained-parent declaration")
            if parent["retained"]:
                bound(parent["path"], parent["sha256"])
    return m


def inventory(root: Path, *, cancel_check=lambda: None) -> tuple[dict, dict[str, Path]]:
    """Build a compact manifest after full verification; no image generation or copying."""
    from .review import package_warnings

    root = root.resolve()
    m = _json(member(root, "manifest.json").read_bytes())
    registration = _json(member(root, "provenance/registration.json").read_bytes())
    video = m["input"].get("embedded_relpath")
    image_set = m["input"].get("kind") == "image_set"
    if not image_set and (not video or file_sha256(member(root, video), cancel_check) != m["input"]["sha256"]):
        raise ValueError("compact export requires the unchanged embedded original video")
    files: dict[str, Path] = {}

    def include(rel, *, as_path=None):
        p = member(root, rel)
        if not p.is_file():
            raise ValueError(f"missing retained file: {rel}")
        files[as_path or rel] = p
        return as_path or rel

    if image_set:
        from .image_inputs import validate_image_input
        for source in validate_image_input(m["input"])["files"]:
            include(source["embedded_relpath"])
            if file_sha256(files[source["embedded_relpath"]], cancel_check) != source["sha256"]:
                raise ValueError("original input image changed")
    else:
        include(video)
    include("manifest.json", as_path="metadata/generation-manifest.json")
    include("provenance/file_hashes.json", as_path="metadata/generation-index.json")
    for path in sorted(root.rglob("*.json")):
        rel = path.relative_to(root).as_posix()
        if rel not in ("manifest.json", "provenance/file_hashes.json") and not rel.startswith(("logs/", ".")):
            include(rel)
    products = {p["name"]: p for p in m["products"]}
    images = {}

    def add(rel, label, cls, valid, meta, parents, on_grid=True):
        cancel_check()
        include(rel)
        w, h = image_dimensions(files[rel].read_bytes())
        if on_grid and (w, h) != (registration["output_geometry"]["width"], registration["output_geometry"]["height"]):
            raise ValueError("result image disagrees with run geometry")
        if valid:
            include(valid)
        images[rel] = {"path": rel, "sha256": file_sha256(files[rel], cancel_check), "label": label,
                       "class": cls, "width": w, "height": h, "valid": valid,
                       "valid_sha256": file_sha256(files[valid], cancel_check) if valid else None,
                       "image_to_run": np.eye(3, dtype=int).tolist() if on_grid else None,
                       "metadata": meta, "parents": parents}
    for product in products.values():
        add(product["image"], product["label"], product["output_class"], product["valid"], [],
            [{"path": "metadata/generation-manifest.json", "sha256": file_sha256(root / "manifest.json")}])
        for key in ("source_boundaries", "support_boundaries"):
            if product.get(key) and member(root, product[key]).is_file():
                include(product[key])
    for rel, path in list(files.items()):
        if not rel.startswith(("images/", "views/")) or not rel.endswith(".json"):
            continue
        rec = _json(path.read_bytes())
        if rec.get("schema") not in ("iris.view.v1", "iris.processed-view.v1"):
            # Keep the actual processing schema pinned to its implementation.
            from .processing import SCHEMA as processing_schema
            if rec.get("schema") != processing_schema:
                continue
        p = products[rec["parent"]["product"]]
        parents = [{"path": v["path"], "sha256": v["sha256"]} for v in rec.get("parents", [rec["parent"]])]
        outputs = rec.get("outputs") or {"image": rec["output"]}
        for output in outputs.values():
            include(output["path"])
            if file_sha256(files[output["path"]], cancel_check) != output["sha256"]:
                raise ValueError("processed output changed")
        add(rec["output"]["path"], rec.get("label", Path(rel).stem), rec["class"], p["valid"], [rel], parents)
    # Preserve diagnostic/color images, too; they have no fabricated scan geometry.
    for path in sorted((root / "images").iterdir()):
        rel = path.relative_to(root).as_posix()
        if path.suffix.lower() in (".png", ".jpg", ".jpeg") and rel not in images:
            add(rel, path.stem.replace("_", " "), "NUMERICAL_VIEW", None, [],
                [{"path": "metadata/generation-manifest.json", "sha256": file_sha256(root / "manifest.json")}], False)
    entries = []
    for rel, path in sorted(files.items()):
        cancel_check()
        entries.append({"path": rel, "sha256": file_sha256(path, cancel_check), "bytes": path.stat().st_size})
    for im in images.values():
        for parent in im["parents"]:
            parent["retained"] = parent["path"] in files
    geometry = {k: registration["output_geometry"][k] for k in ("width", "height", "origin_x", "origin_y")}
    rec = {"schema": SCHEMA, "run_id": m.get("run_id", root.name),
           "generation": {"manifest": "metadata/generation-manifest.json", "manifest_sha256": file_sha256(root / "manifest.json"),
                          "verification_report": "provenance/verification.json",
                          "verification_sha256": file_sha256(root / "provenance/verification.json")},
           "source_video": {"path": video, "sha256": m["input"]["sha256"], "filename": m["input"]["filename"]},
           "geometry": geometry, "display_rotation": int(round(float(m.get("decoder", {}).get("orientation_meta_deg") or 0) / 90)) % 4 * 90,
           "alignment_status": m["status"].get("alignment_status", "unknown"),
           "warnings": [*package_warnings(root), LIMITATION], "omitted": OMITTED,
           "images": list(images.values()), "files": entries}
    if image_set:
        rec["schema"] = "iris.review.v2"
        del rec["source_video"]
        rec["source"] = m["input"]
    return validate_manifest(rec), files


def _check_contents(m, read, present, *, cancel_check=lambda: None):
    validate_manifest(m)
    expected = {f["path"] for f in m["files"]} | {"manifest.json"}
    if expected != present:
        raise ValueError("compact package has missing or unlisted files")
    for im in m["images"]:
        cancel_check()
        data = read(im["path"])
        if image_dimensions(data) != (im["width"], im["height"]):
            raise ValueError("image geometry mismatch")
        if im["valid"]:
            mask_data = read(im["valid"])
            if image_dimensions(mask_data) != (im["width"], im["height"]):
                raise ValueError("validity mask geometry mismatch")
            mask = decode_png(mask_data)
            if mask.dtype != np.uint8 or not np.isin(mask, (0, 255)).all():
                raise ValueError("invalid validity mask")
            img = decode_image(data)
            if im["class"].startswith("SOURCE_") and np.any(img[mask == 0] != 0):
                raise ValueError("invalid primary pixels must store zero")
    generation = _json(read(m["generation"]["manifest"]))
    verification = _json(read(m["generation"]["verification_report"]))
    if generation.get("schema") != "iris.run.v1" or verification.get("passed") is not True or verification.get("incomplete") is not False:
        raise ValueError("missing complete generation-time verification record")
    if m["schema"] == "iris.review.v2":
        if generation["input"] != m["source"]:
            raise ValueError("source collection disagrees with generation record")
    elif generation["input"]["sha256"] != m["source_video"]["sha256"]:
        raise ValueError("source video disagrees with generation record")
    if m["alignment_status"] != generation["status"].get("alignment_status", "unknown"):
        raise ValueError("alignment status disagrees with generation record")
    primary = {p["image"]: p for p in generation["products"]}
    for im in m["images"]:
        p = primary.get(im["path"])
        if p:
            if im["class"] != p["output_class"] or im["valid"] != p["valid"]:
                raise ValueError("immutable primary class/validity mismatch")
        elif im["class"].startswith("SOURCE_"):
            raise ValueError("derivative cannot be relabeled as primary")
        for rel in im["metadata"]:
            metadata = _json(read(rel))
            if (metadata.get("class") != im["class"] or metadata.get("output") != {"path": im["path"], "sha256": im["sha256"]}):
                raise ValueError("processing metadata disagrees with retained image")


def check_archive(z, root, *, cancel_check=None) -> dict:
    check = cancel_check or (lambda: None)
    def read(rel):
        if z.getinfo(f"{root}/{rel}").file_size > 64 * 2**20:
            raise ValueError("review metadata/image exceeds size limit")
        return z.read(f"{root}/{rel}")
    m = validate_manifest(_json(read("manifest.json")))
    for f in m["files"]:
        check()
        info = z.getinfo(f"{root}/{f['path']}")
        h = hashlib.sha256()
        with z.open(info) as source:
            for block in iter(lambda: source.read(1 << 20), b""):
                check()
                h.update(block)
        if info.file_size != f["bytes"] or h.hexdigest() != f["sha256"]:
            raise ValueError(f"retained file integrity mismatch: {f['path']}")
    present = {n[len(root) + 1:] for n in z.namelist() if not n.endswith("/")}
    _check_contents(m, read, present, cancel_check=check)
    return {"zip": str(z.filename), "passed": True, "scope": "retained_files", "full_source_verification": "unavailable",
            "checked": len(m["files"]), "members": len(present), "problems": []}


def verify_review(root: str | Path, *, cancel_check=None) -> dict:
    root = Path(root).resolve()
    check = cancel_check or (lambda: None)
    m = validate_manifest(_json(member(root, "manifest.json").read_bytes()))
    for f in m["files"]:
        p = member(root, f["path"])
        if p.stat().st_size != f["bytes"] or file_sha256(p, check) != f["sha256"]:
            raise ValueError(f"retained file integrity mismatch: {f['path']}")
    present = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    _check_contents(m, lambda rel: member(root, rel).read_bytes(), present, cancel_check=check)
    return m


def load_image(root: Path, im: dict) -> tuple[np.ndarray, np.ndarray | None]:
    data = member(root, im["path"]).read_bytes()
    if hashlib.sha256(data).hexdigest() != im["sha256"]:
        raise ValueError("review image changed")
    pixels = decode_image(data)
    valid = None
    if im["valid"]:
        mask = member(root, im["valid"]).read_bytes()
        if hashlib.sha256(mask).hexdigest() != im["valid_sha256"]:
            raise ValueError("review validity mask changed")
        valid = decode_png(mask) > 0
    return pixels, valid
