"""Package export and safe extraction (r3 §13.2, §13.5, §17.4; IRIS-017; T33).

The ZIP is written OUTSIDE the run folder (so it never packages itself). It is then re-opened, and every member is
checked against the package's hash index. Extraction of untrusted packages rejects absolute paths, '..',
drive letters, links, duplicates and oversized content.
"""

from __future__ import annotations

import hashlib
import json
import os
import uuid
import zipfile
from pathlib import Path

from .archive_paths import MAX_JSON_BYTES, member, package_root, relative_path, validate_members

MAX_MEMBERS = 20000
MAX_TOTAL_BYTES = 64 * 1024**3


def archive_member(name: str) -> zipfile.ZipInfo:
    """Store compressed media unchanged; compress maps/JSON at the fast level.

    This changes only the ZIP container. Every extracted member is identical and
    still checked by the independent archive verifier before publication.
    """
    info = zipfile.ZipInfo(name)
    info.compress_type = (zipfile.ZIP_STORED if Path(name).suffix.lower() in {".png", ".mp4", ".mov", ".mkv", ".avi"}
                          else zipfile.ZIP_DEFLATED)
    info._compresslevel = 1  # Python 3.12 ZipInfo exposes this field for per-member streaming compression.
    return info


def export_zip(run_dir: str | Path, zip_path: str | Path, *, allow_unverified: bool = False, cancel_check=None,
               progress=None) -> dict:
    """Write ``zip_path`` (never overwriting) from a published run folder, then re-open and verify it."""
    run_dir, zip_path = Path(run_dir).resolve(), Path(zip_path).resolve()
    if run_dir == zip_path or run_dir in zip_path.parents:
        raise ValueError("the export ZIP must be written outside the run folder")
    if not (run_dir / "manifest.json").is_file():
        raise ValueError("not a run package")
    if (run_dir / ".iris-run-marker").exists() or run_dir.name.startswith(".partial-"):
        raise ValueError("the run is still being written")
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("status", {}).get("source_verification") != "passed" and not allow_unverified:
        raise ValueError("source verification did not pass for this run; it is not exported as a complete package")
    if zip_path.exists():
        raise FileExistsError(f"{zip_path.name} already exists; exports never overwrite files")
    tmp = zip_path.with_name(zip_path.name + f".{uuid.uuid4().hex}.partial")
    root = "IRIS"
    files = [p for p in sorted(run_dir.rglob("*")) if p.is_file()]
    owned_tmp = False
    try:
        with zipfile.ZipFile(tmp, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            owned_tmp = True
            for i, p in enumerate(files):
                if cancel_check is not None:
                    cancel_check()
                rel = p.relative_to(run_dir).as_posix()
                with member(run_dir, rel).open("rb") as src, z.open(archive_member(f"{root}/{rel}"), "w", force_zip64=True) as out:
                    for block in iter(lambda: src.read(1 << 20), b""):
                        if cancel_check:
                            cancel_check()
                        out.write(block)
                if progress is not None:
                    progress("exporting", i + 1, len(files))
        report = verify_zip(tmp, root, cancel_check=cancel_check)
        if not report["passed"]:
            raise ValueError(f"archive verification failed: {report['problems']}")
        if cancel_check:
            cancel_check()
        os.link(tmp, zip_path)  # exclusive atomic publication; never replace a racing destination
        tmp.unlink()
    except BaseException:
        if owned_tmp:
            tmp.unlink(missing_ok=True)
        raise
    report["zip"] = str(zip_path)
    report["bytes"] = zip_path.stat().st_size
    report["original_embedded"] = bool(manifest.get("input", {}).get("embedded_relpath"))
    return report


def verify_zip(zip_path: str | Path, root: str | None = None, *, cancel_check=None) -> dict:
    """Re-open the exported ZIP and check its members against the embedded hash index (not the source folder)."""
    from .verify import NAMED_PROCESSED_FILES, PROCESSED_COPIES, check_processed_copy

    with zipfile.ZipFile(zip_path) as z:
        actual_root = package_root(z)
        if root is not None and root != actual_root:
            raise ValueError("archive root mismatch")
        names = z.namelist()
        root = actual_root
        if z.getinfo(f"{root}/manifest.json").file_size > 4 * 2**20:
            raise ValueError("manifest exceeds size limit")
        manifest = json.loads(z.read(f"{root}/manifest.json"))
        if manifest.get("schema") in ("iris.review.v1", "iris.review.v2"):
            from .review_package import check_archive

            return check_archive(z, root, cancel_check=cancel_check)
        if manifest.get("schema") != "iris.run.v1":
            raise ValueError("unsupported package schema")
        index_rel = manifest.get("file_hash_index", "provenance/file_hashes.json")
        relative_path(index_rel)
        if z.getinfo(f"{root}/{index_rel}").file_size > MAX_JSON_BYTES:
            raise ValueError("hash index exceeds size limit")
        index_bytes = z.read(f"{root}/{index_rel}")
        problems = []
        if hashlib.sha256(index_bytes).hexdigest() != manifest.get("file_hash_index_sha256"):
            problems.append("hash index does not match the manifest")
        index = json.loads(index_bytes)
        listed = {e["path"]: e["sha256"] for e in index["files"]}
        present = {n[len(root) + 1:] for n in names if not n.endswith("/")}
        for rel, digest in listed.items():
            relative_path(rel)
            if cancel_check:
                cancel_check()
            if rel not in present:
                problems.append(f"missing member {rel}")
                continue
            h = hashlib.sha256()
            with z.open(f"{root}/{rel}") as f:
                for block in iter(lambda: f.read(1 << 20), b""):
                    if cancel_check:
                        cancel_check()
                    h.update(block)
            if h.hexdigest() != digest:
                problems.append(f"hash mismatch {rel}")
        extra = sorted(present - set(listed) - {"manifest.json", index_rel})
        if any(e not in NAMED_PROCESSED_FILES and not e.startswith(("logs/", "views/")) for e in extra):
            problems.append(f"unlisted members {extra[:10]}")
        for preset, stem in PROCESSED_COPIES.items():
            if any(f"images/{stem}.{ext}" in present for ext in ("png", "json")):
                if not check_processed_copy(lambda rel: z.read(f"{root}/{rel}"), preset, stem):
                    problems.append(f"invalid named preset {stem}")
        # Derivative views are outside the hash index: each image must be claimed by a view record, with its hash.
        claimed: dict[str, str] = {}
        for rel in (e for e in extra if e.startswith("views/") and e.endswith(".json")):
            if z.getinfo(f"{root}/{rel}").file_size > MAX_JSON_BYTES:
                raise ValueError("view metadata exceeds size limit")
            rec = json.loads(z.read(f"{root}/{rel}"))
            outs = rec.get("outputs") or {"image": rec.get("output", {})}
            claimed.update({o.get("path", ""): o.get("sha256", "") for o in outs.values()})
        for rel in (e for e in extra if e.startswith("views/") and e.endswith(".png")):
            if rel not in claimed:
                problems.append(f"view image without a record {rel}")
            elif hashlib.sha256(z.read(f"{root}/{rel}")).hexdigest() != claimed[rel]:
                problems.append(f"view image hash mismatch {rel}")
        # Logs and other permitted extras still require a complete CRC/decompression
        # check; no partially read member counts as verified archive content.
        for rel in extra:
            with z.open(f"{root}/{rel}") as source:
                for _block in iter(lambda: source.read(1 << 20), b""):
                    if cancel_check:
                        cancel_check()
    return {"zip": str(zip_path), "members": len(names), "checked": len(listed), "problems": problems, "passed": not problems}


def safe_extract(zip_path: str | Path, dest: str | Path, *, cancel_check=None) -> Path:
    """Extract an untrusted package ZIP. Raises ValueError on any unsafe member; nothing is executed."""
    dest = Path(dest)
    if dest.is_symlink() or dest.is_junction():
        raise ValueError("extraction destination is a link")
    dest = dest.resolve()
    if dest.exists() and any(dest.iterdir()):
        raise ValueError("extraction destination must be empty")
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        infos = validate_members(z, max_members=MAX_MEMBERS, max_bytes=MAX_TOTAL_BYTES)
        for i in infos:
            if cancel_check:
                cancel_check()
            if i.is_dir():
                continue
            target = member(dest, i.filename)
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(i) as src, open(target, "xb") as out:
                remaining = i.file_size
                for block in iter(lambda: src.read(1 << 20), b""):
                    if cancel_check:
                        cancel_check()
                    remaining -= len(block)
                    if remaining < 0:
                        raise ValueError(f"member {i.filename!r} is larger than declared")
                    out.write(block)
    return dest
