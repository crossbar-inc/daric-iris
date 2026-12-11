"""Run package writer with verify-before-publish (r3 §13.2, §13.5; I10; IRIS-017).

Lifecycle: everything is written into ``<out>/.partial-<run_id>/``. Then scope-A verification runs on the persisted
files. ``verification.json`` and the file-hash index are written, and ``manifest.json`` is written last. Only then is
the folder atomically renamed to ``<out>/<run_id>/``. A failed verification is renamed ``<run_id>.FAILED`` and never
looks complete.

Hash-index rule (declared, so there are no circular hashes): ``provenance/file_hashes.json`` lists every file except
itself, ``manifest.json`` and anything under ``logs/`` or ``views/``. The manifest records the index's own SHA-256.
``views/`` holds NUMERICAL_VIEW derivatives created on request after publication; each carries its own parent and
output hashes, which the verifier checks (r3 §14, [r3-M4]).
"""

from __future__ import annotations

import datetime as _dt
import json
import os
import re
import shutil
import uuid
from pathlib import Path
from typing import Any

import numpy as np

from . import ALGORITHM_ID, __version__
from .evidence import source_state
from .hashing import file_sha256
from .imageio import atomic_write_bytes, write_png

SCHEMA = "iris.run.v1"
HASH_INDEX = "provenance/file_hashes.json"


def new_run_id(source_name: str | None = None) -> str:
    # Capture folders already carry an ordinal; repeating exposure/timestamps in
    # every output path can exceed Explorer's path budget when extracted.
    name = re.sub(r'[\x00-\x1f<>:"/\\|?*]', "_", source_name or "")
    capture = re.match(r"^(\d{4})_", name)
    name = capture[1] if capture else Path(name).stem[:16].strip(" ._")
    name = name or "iris"
    if re.match(r"(?i)^(CON|PRN|AUX|NUL|COM[1-9¹²³]|LPT[1-9¹²³])(?:\.|$)", name):
        name = "iris"
    return f"{name}-{uuid.uuid4().hex[:8]}"


def jsonable(o: Any) -> Any:
    """Strict-JSON form: NumPy scalars/arrays -> Python, NaN/inf -> null (absent measurement, never a fake number)."""
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, np.generic):
        return jsonable(o.item())
    if isinstance(o, float) and not np.isfinite(o):
        return None
    if isinstance(o, Path):
        return o.as_posix()
    if hasattr(o, "to_json_dict"):
        return jsonable(o.to_json_dict())
    return o


MARKER = ".iris-run-marker"


def remove_owned_folder(folder: Path) -> bool:
    """Delete an app-owned folder; its marker is removed last, only after everything else is gone.

    On Windows a file still mapped into memory cannot be deleted. A failed attempt therefore keeps the marker, so the
    folder stays recognisable as app-owned and a later sweep can finish the job. Returns True when fully removed."""
    folder = Path(folder)
    if not (folder / MARKER).is_file():
        return False
    for p in folder.iterdir():
        if p.name == MARKER:
            continue
        if p.is_dir():
            shutil.rmtree(p, ignore_errors=True)
        else:
            try:
                p.unlink()
            except OSError:
                pass
    if any(p.name != MARKER for p in folder.iterdir()):
        return False
    (folder / MARKER).unlink(missing_ok=True)
    try:
        folder.rmdir()
    except OSError:
        return False
    return True


def _safe_rel(rel: str) -> str:
    p = Path(rel)
    if p.is_absolute() or ".." in p.parts or "\\" in rel:
        raise ValueError(f"package paths must be relative POSIX paths without '..': {rel!r}")
    return p.as_posix()


class RunWriter:
    def __init__(self, out_root: str | Path, run_id: str | None = None, *, source_name: str | None = None):
        self.out_root = Path(out_root)
        self.run_id = run_id or new_run_id(source_name)
        self.partial = self.out_root / f".partial-{self.run_id}"
        if self.partial.exists():
            raise FileExistsError(self.partial)
        self.partial.mkdir(parents=True)
        (self.partial / ".iris-run-marker").write_text(f"{self.run_id} pid={os.getpid()}", encoding="utf-8")  # app-owned
        self.products: list[dict[str, Any]] = []
        self.app_build = source_state()  # commit + dirty flag of the producing code (embedded in frozen builds)

    def path(self, rel: str) -> Path:
        return self.partial / _safe_rel(rel)

    def write_json(self, rel: str, obj: Any) -> str:
        text = json.dumps(jsonable(obj), indent=1, ensure_ascii=False, sort_keys=False, allow_nan=False)
        atomic_write_bytes(self.path(rel), text.encode("utf-8"))
        return _safe_rel(rel)

    def write_png(self, rel: str, arr: np.ndarray) -> str:
        write_png(self.path(rel), arr)
        return _safe_rel(rel)

    def write_bytes(self, rel: str, data: bytes) -> str:
        """Write already encoded file contents (for example a PNG encoded on another thread)."""
        atomic_write_bytes(self.path(rel), data)
        return _safe_rel(rel)

    def write_mask(self, rel: str, mask: np.ndarray) -> str:
        return self.write_png(rel, np.where(mask, np.uint8(255), np.uint8(0)).astype(np.uint8))

    def write_npy(self, rel: str, arr: np.ndarray) -> str:
        arr = np.ascontiguousarray(arr)
        if arr.dtype.kind == "O":
            raise ValueError("object arrays are never written")
        le = arr.astype(arr.dtype.newbyteorder("<")) if arr.dtype.byteorder == ">" else arr
        p = self.path(rel)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".tmp")
        with open(tmp, "wb") as f:
            np.save(f, le, allow_pickle=False)
        os.replace(tmp, p)
        return _safe_rel(rel)

    def copy_file(self, rel: str, src: str | Path) -> str:
        dst = self.path(rel)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        return _safe_rel(rel)

    def add_product(self, **entry: Any) -> None:
        self.products.append(entry)

    # -- publication -------------------------------------------------------------------------------------------------
    def _write_hash_index(self) -> str:
        files = []
        for p in sorted(self.partial.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(self.partial).as_posix()
            if rel in ("manifest.json", HASH_INDEX, ".iris-run-marker") or rel.startswith(("logs/", "views/")):
                continue
            files.append({"path": rel, "sha256": file_sha256(p), "size": p.stat().st_size})
        self.write_json(HASH_INDEX, {"schema": "iris.file_hashes.v1",
                                     "rule": "all files except manifest.json, this index, .iris-run-marker, logs/ and views/",
                                     "files": files})
        return file_sha256(self.path(HASH_INDEX))

    def publish(self, manifest_fields: dict[str, Any], verify_fn) -> tuple[Path, dict[str, Any]]:
        """Verify the persisted package, then publish it atomically. Returns (final path, verification report)."""
        # A provisional manifest lets the verifier read products; it is rewritten after verification.
        self._write_manifest(manifest_fields, status={"job_status": "running", "source_verification": "not_run"}, index_sha="")
        index_sha = self._write_hash_index()
        self._write_manifest(manifest_fields, status={"job_status": "running", "source_verification": "not_run"},
                             index_sha=index_sha)
        report = verify_fn(self.partial)
        self.write_json("provenance/verification.json", report)
        index_sha = self._write_hash_index()
        ok = bool(report.get("passed"))
        status = dict(manifest_fields.get("status", {}))
        status.update({"source_verification": report["status"], "job_status": status.get("job_status", "complete") if ok else "failed"})
        self._write_manifest(manifest_fields, status=status, index_sha=index_sha)
        (self.partial / ".iris-run-marker").unlink(missing_ok=True)
        final = self.out_root / (self.run_id if ok else f"{self.run_id}.FAILED")
        os.replace(self.partial, final)
        return final, report

    def _write_manifest(self, fields: dict[str, Any], status: dict[str, Any], index_sha: str) -> None:
        manifest = {
            "schema": SCHEMA,
            "run_id": self.run_id,
            "app_version": __version__,
            "algorithm_id": ALGORITHM_ID,
            "app_build": self.app_build,
            "created_utc": _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds"),
            **{k: v for k, v in fields.items() if k != "status"},
            "status": status,
            "products": self.products,
            "file_hash_index": HASH_INDEX,
            "file_hash_index_sha256": index_sha,
        }
        self.write_json("manifest.json", manifest)

    def abandon(self) -> None:
        """Remove an unpublished partial run (only folders carrying our marker are ever removed)."""
        remove_owned_folder(self.partial)
