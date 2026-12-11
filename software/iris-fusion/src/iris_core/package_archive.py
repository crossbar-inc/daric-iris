"""Shared full/compact ZIP publication and managed opening (r3 §21.4x)."""

from __future__ import annotations

import json
import os
import uuid
import zipfile
from dataclasses import dataclass
from pathlib import Path

from .archive_paths import MAX_JSON_BYTES, member, package_root, relative_path
from .export import archive_member, export_zip, safe_extract, verify_zip
from .hashing import file_sha256
from .package_storage import MARKER, StorageLease
from .review_package import SCHEMAS, _json, inventory, verify_review

MODES = {"full": "Full package (ZIP)", "compact": "Images + video (ZIP)"}


def validate_full_references(root: Path):
    """Validate all file locators consumed by the independent verifier before calling it."""
    for p in root.rglob("*.json"):
        rel = p.relative_to(root).as_posix()
        member(root, rel)
        if p.stat().st_size > MAX_JSON_BYTES:
            raise ValueError("package JSON exceeds size limit")
        obj = _json(p.read_bytes())
        def walk(value):
            if isinstance(value, list):
                for item in value:
                    walk(item)
            elif isinstance(value, dict):
                for key, child in value.items():
                    if (key in {"path", "png", "embedded_relpath", "file_hash_index"} and isinstance(child, str)):
                        member(root, child)
                    walk(child)
        walk(obj)
    manifest = _json(member(root, "manifest.json").read_bytes())
    if manifest.get("schema") != "iris.run.v1":
        raise ValueError("not a full IRIS package")
    for product in manifest["products"]:
        for value in product.values():
            if isinstance(value, str) and value.endswith((".png", ".npy")):
                member(root, value)


def publish_archive(run: str | Path, destination: str | Path, mode: str, *, cancel_check=None, progress=None,
                    verified_publication=None) -> dict:
    """Publish verified bytes. Only the producing worker may supply its live receipt."""
    from .verification_reuse import VerifiedPublication
    from .verify import check_package_views, verify_run
    check = cancel_check or (lambda: None)
    if mode not in MODES:
        raise ValueError("unknown output mode")
    root, destination = Path(run).resolve(), Path(destination).resolve()
    if root == destination or root in destination.parents:
        raise ValueError("archive must be outside the run folder")
    if any((p / MARKER).is_file() and (p == destination or p in destination.parents) for p in root.parents):
        raise ValueError("permanent archive must be outside managed temporary storage")
    if destination.exists():
        raise FileExistsError("archive already exists; choose a new filename")
    validate_full_references(root)
    def report(stage, done=None, total=None):
        check()
        if progress:
            progress(stage, done, total)
    report("Verifying complete source package before export")
    if verified_publication is None:
        verified = verify_run(root, progress=report)
        if not verified["passed"] or verified["incomplete"]:
            raise ValueError("complete independent source verification is required before archive publication")
    else:
        if not isinstance(verified_publication, VerifiedPublication):
            raise ValueError("archive reuse requires a live worker publication")
        verified_publication.check(root, cancel_check=check)
        check_package_views(root, cancel_check=check)
    check()
    manifest = _json((root / "manifest.json").read_bytes())
    video = manifest["input"].get("embedded_relpath")
    if manifest["input"].get("kind") != "image_set" and (
            not video or file_sha256(member(root, video), check) != manifest["input"]["sha256"]):
        raise ValueError("ZIP output requires the unchanged original video")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if mode == "full":
        result = export_zip(root, destination, cancel_check=check, progress=report)
    else:
        compact, files = inventory(root, cancel_check=check)
        tmp = destination.with_name(destination.name + "." + uuid.uuid4().hex + ".partial")
        owned_tmp = False
        try:
            with zipfile.ZipFile(tmp, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
                owned_tmp = True
                z.writestr("IRIS/manifest.json", json.dumps(compact, indent=2, allow_nan=False).encode())
                for n, (rel, path) in enumerate(sorted(files.items()), 1):
                    check()
                    # Chunking bounds cancellation latency even for large source videos.
                    with path.open("rb") as src, z.open(archive_member(f"IRIS/{relative_path(rel)}"),
                                                      "w", force_zip64=True) as out:
                        for block in iter(lambda: src.read(1 << 20), b""):
                            check()
                            out.write(block)
                    report("Writing compact archive", n, len(files))
            result = verify_zip(tmp, cancel_check=check)
            if not result["passed"]:
                raise ValueError("compact archive failed retained-file verification")
            check()
            os.link(tmp, destination)
        finally:
            if owned_tmp:
                tmp.unlink(missing_ok=True)
    label = "Images + source files (ZIP)" if mode == "compact" and manifest["input"].get("kind") == "image_set" else MODES[mode]
    return {**result, "zip": str(destination), "mode": mode, "label": label, "bytes": destination.stat().st_size,
            "sha256": file_sha256(destination), "generation_verification": "passed"}


@dataclass
class OpenedArchive:
    """An owned active result; mode describes its permanent ZIP, not live capabilities."""
    archive: Path
    root: Path
    mode: str
    lease: StorageLease
    report: dict
    live: bool = False


def accept_live_archive(lease: StorageLease, event: dict, job: dict, *, cancel_check=None) -> OpenedArchive:
    """Bind the worker's verified full result to the GUI lease, without extracting its ZIP."""
    from .verification_reuse import from_publication_event
    check = cancel_check or (lambda: None)
    receipt = from_publication_event(event, job)
    mode = job["params"]["output_mode"]
    if (receipt is None or job["params"].get("working_storage") != lease.generation_descriptor()
            or receipt.root.parent != lease.path / "work" or mode not in MODES):
        raise ValueError("live result does not belong to this active job")
    path = Path(event["package_zip"]).resolve()
    expected = Path(job["output_dir"]).resolve() / (receipt.root.name + f"-{mode}.zip")
    if path != expected or file_sha256(path, check) != event["archive"]["sha256"]:
        raise ValueError("live result archive does not match the completed job")
    check()
    validate_full_references(receipt.root)
    receipt.check(receipt.root, cancel_check=check)
    check()
    lease.archived(path)
    return OpenedArchive(path, receipt.root, mode, lease, event["archive"], live=True)


def open_archive(path: str | Path, *, cancel_check=None, progress=None, storage_base=None) -> OpenedArchive:
    from .verify import verify_run
    check = cancel_check or (lambda: None)
    archive = Path(path).resolve(strict=True)
    before = file_sha256(archive, check)
    report = verify_zip(archive, cancel_check=check)
    if not report["passed"]:
        raise ValueError("archive integrity failed: " + "; ".join(report["problems"]))
    with zipfile.ZipFile(archive) as z:
        root_name = package_root(z)
    lease = StorageLease(base=storage_base, purpose="extraction")
    try:
        if progress:
            progress("Extracting verified package into managed storage")
        safe_extract(archive, lease.path / "work", cancel_check=check)
        root = lease.path / "work" / root_name
        m = _json((root / "manifest.json").read_bytes())
        mode = "compact" if m.get("schema") in SCHEMAS else "full"
        if mode == "compact":
            verify_review(root, cancel_check=check)
        else:
            validate_full_references(root)
            def stage(name, done=None, total=None):
                check()
                if progress:
                    progress(name, done, total)
            full_report = verify_run(root, progress=stage)
            check()
            if not full_report["passed"]:
                raise ValueError("extracted full package failed independent source verification")
            report["source_verification"] = "passed"
        if file_sha256(archive, check) != before:
            raise ValueError("archive changed while opening")
        lease.archived(archive)
        return OpenedArchive(archive, root, mode, lease, report)
    except BaseException:
        lease.release(discard=True)  # rejected extraction only; original ZIP is never changed
        raise
