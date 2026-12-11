"""Owned temporary package storage with leases and conservative crash recovery.

Only UUID children created here can be removed. A live file lock protects readers
across processes. Completed unpublished work is always recoverable, never swept.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
import threading
import uuid
from pathlib import Path

from .hashing import file_sha256
from .imageio import atomic_write_bytes

MARKER = ".iris-package-storage.json"


def cache_root() -> Path:
    base = Path(os.environ.get("LOCALAPPDATA") or tempfile.gettempdir())
    return base / "IRIS Fusion" / "package-storage-v1"


def _lock(path: Path):
    stream = open(path, "a+b")
    if path.stat().st_size == 0:
        stream.write(b"0")
        stream.flush()
    stream.seek(0)
    try:
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BaseException:
        stream.close()
        raise
    return stream


def _remove(path: Path, base: Path, token: str) -> bool:
    """No deletion is delegated to a shell. Reject links/junctions before walking."""
    if path.parent != base or path.name != "package-" + token or path.is_symlink() or path.is_junction():
        return False
    try:
        rec = json.loads((path / MARKER).read_text(encoding="utf-8"))
        if rec.get("token") != token or rec.get("schema") != "iris.package-storage.v1":
            return False
        for p in path.rglob("*"):
            if p.is_symlink() or p.is_junction() or path not in p.resolve().parents:
                return False
        # Remove the marker last so interrupted cleanup remains recognizable.
        for p in path.iterdir():
            if p.name == MARKER:
                continue
            shutil.rmtree(p) if p.is_dir() else p.unlink()
        (path / MARKER).unlink()
        path.rmdir()
        return True
    except (OSError, ValueError):
        return False


class StorageLease:
    def __init__(self, *, base: Path | None = None, purpose: str = "generation"):
        self.base = (base or cache_root()).resolve()
        self.base.mkdir(parents=True, exist_ok=True)
        self.token = uuid.uuid4().hex
        self.path = self.base / ("package-" + self.token)
        self.path.mkdir()
        # Windows packaged hosts may virtualize a newly created AppData child
        # while exposing its parent as a merged directory. Bind the actual child.
        self.path = self.path.resolve()
        self.base = self.path.parent
        self.lock = _lock(self.path / ".lock")
        self.readers = 1
        self.revision = 0
        self._state_lock = threading.Lock()
        self.record = {"schema": "iris.package-storage.v1", "token": self.token, "purpose": purpose,
                       "state": "recoverable", "archive": None, "archive_sha256": None}
        self._save()

    def _save(self):
        atomic_write_bytes(self.path / MARKER, json.dumps(self.record, indent=2).encode())

    def generation_descriptor(self) -> dict:
        """The GUI holds the lock throughout the worker job and active review."""
        return {"path": str(self.path), "token": self.token}

    def acquire(self):
        if self.readers < 1:
            raise RuntimeError("storage lease is closed")
        self.readers += 1
        return self

    def modified(self):
        with self._state_lock:
            self.revision += 1
            self.record["state"] = "recoverable"
            self._save()

    def archived(self, archive: Path, *, revision: int | None = None):
        from .export import verify_zip
        archive = archive.resolve()
        if archive == self.path or self.path in archive.parents:
            raise ValueError("permanent archive must be outside managed temporary storage")
        before = file_sha256(archive)
        report = verify_zip(archive)
        if not report["passed"]:
            raise ValueError("cannot release storage without a verified archive")
        if file_sha256(archive) != before:
            raise ValueError("archive changed during verification; working results remain recoverable")
        with self._state_lock:
            if revision is not None and revision != self.revision:
                raise ValueError("working results changed during export; newer work remains recoverable")
            self.record.update(state="archived", archive=str(archive), archive_sha256=before)
            self._save()

    def release(self, *, discard=False) -> bool:
        if self.readers < 1:
            return False
        self.readers -= 1
        if self.readers:
            return False
        safe = discard
        if self.record["state"] == "archived":
            try:
                safe = file_sha256(self.record["archive"]) == self.record["archive_sha256"]
            except OSError:
                safe = False
        # After the last reader closes, the lock is released. Sweep uses the same
        # ownership checks; all deletions are idempotent and conservative on errors.
        self.lock.close()
        return _remove(self.path, self.base, self.token) if safe else False


def generation_workspace(descriptor: dict) -> Path:
    """Validate a fresh GUI-owned workspace; the worker never owns its cleanup."""
    if (not isinstance(descriptor, dict) or set(descriptor) != {"path", "token"}
            or not isinstance(descriptor["path"], str) or not isinstance(descriptor["token"], str)
            or re.fullmatch("[0-9a-f]{32}", descriptor["token"]) is None):
        raise ValueError("invalid generation storage descriptor")
    path = Path(descriptor["path"])
    expected = cache_root() / ("package-" + descriptor["token"])
    if (not path.is_absolute() or path.is_symlink() or path.is_junction()
            or expected.is_symlink() or expected.is_junction() or path.resolve() != expected.resolve()
            or path.name != "package-" + descriptor["token"]):
        raise ValueError("generation storage must be app-owned")
    rec = json.loads((path / MARKER).read_text(encoding="utf-8"))
    if (rec.get("schema") != "iris.package-storage.v1" or rec.get("token") != descriptor["token"]
            or rec.get("purpose") != "generation" or rec.get("state") != "recoverable"
            or (path / "work").exists() or (path / "work").is_symlink()):
        raise ValueError("generation storage must be a fresh owned workspace")
    # A crashed/closed GUI cannot accept a new live result. Its work is recoverable.
    try:
        stream = _lock(path / ".lock")
    except OSError:
        return path.resolve() / "work"
    stream.close()
    raise ValueError("generation storage has no active owner")


def recoverable(base: Path | None = None) -> list[Path]:
    base = (base or cache_root()).resolve()
    results = []
    if not base.is_dir():
        return results
    for path in base.glob("package-*"):
        if path.is_symlink() or path.is_junction():
            continue
        path = path.resolve()
        try:
            rec = json.loads((path / MARKER).read_text(encoding="utf-8"))
            if rec.get("schema") == "iris.package-storage.v1" and rec.get("state") == "recoverable":
                results.extend(p.parent for p in path.glob("work/*/manifest.json"))
        except (OSError, ValueError):
            continue
    return results


def sweep_archived(base: Path | None = None) -> int:
    """Reclaim only inactive owned storage with its unchanged, verified permanent ZIP."""
    from .export import verify_zip
    base = (base or cache_root()).resolve()
    removed = 0
    if not base.is_dir():
        return removed
    for path in base.glob("package-*"):
        if path.is_symlink() or path.is_junction():
            continue
        path = path.resolve()
        stream = None
        try:
            rec = json.loads((path / MARKER).read_text(encoding="utf-8"))
            if (rec.get("schema") != "iris.package-storage.v1" or rec.get("state") != "archived"
                    or path.name != "package-" + rec.get("token", "")):
                continue
            stream = _lock(path / ".lock")
            archive = Path(rec["archive"])
            if file_sha256(archive) != rec["archive_sha256"] or not verify_zip(archive)["passed"]:
                continue
            stream.close()
            stream = None
            removed += int(_remove(path, path.parent, rec["token"]))
        except (OSError, ValueError, KeyError):
            continue
        finally:
            if stream is not None:
                stream.close()
    return removed
