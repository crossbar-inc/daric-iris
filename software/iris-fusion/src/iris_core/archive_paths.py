"""Platform-independent ZIP path rules, including Windows aliases (r3 §21.4x)."""

from __future__ import annotations

import re
import stat
import zipfile
from pathlib import Path

MAX_MEMBERS = 20_000
MAX_TOTAL_BYTES = 64 * 1024**3
MAX_JSON_BYTES = 32 * 1024**2
_DEVICE = re.compile(r"^(CON|PRN|AUX|NUL|COM[1-9¹²³]|LPT[1-9¹²³])(?:\.|$)", re.I)


def relative_path(name: str) -> str:
    if not isinstance(name, str) or not name or len(name) > 1024:
        raise ValueError("invalid member path")
    parts = name.split("/")
    if any(not p or p in (".", "..") or p.endswith((".", " ")) or _DEVICE.match(p)
           or any(ord(c) < 32 or c in '\\:<>"|?*' for c in p) for p in parts):
        raise ValueError(f"unsafe member path {name!r}")
    return name


def member(root: Path, rel: str) -> Path:
    relative_path(rel)
    root = root.resolve()
    path = root / rel
    for p in (path, *path.parents):
        if p == root:
            break
        if p.is_symlink() or p.is_junction():
            raise ValueError(f"link in package: {rel}")
    if root not in path.resolve().parents:
        raise ValueError("member escapes package")
    return path


def validate_members(z: zipfile.ZipFile, *, max_members=MAX_MEMBERS, max_bytes=MAX_TOTAL_BYTES) -> list:
    infos = z.infolist()
    if not infos or len(infos) > max_members:
        raise ValueError("empty archive or too many members")
    if sum(i.file_size for i in infos) > max_bytes:
        raise ValueError("archive expands beyond the size limit")
    seen, files = set(), set()
    for info in infos:
        name = info.filename[:-1] if info.is_dir() else info.filename
        relative_path(name)
        if info.orig_filename != info.filename or info.flag_bits & 1:
            raise ValueError("truncated or encrypted archive member")
        mode = stat.S_IFMT(info.external_attr >> 16)
        if mode not in (0, stat.S_IFREG, stat.S_IFDIR) or (mode == stat.S_IFDIR and not info.is_dir()):
            raise ValueError("link or special archive member")
        if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
            raise ValueError("unsupported ZIP compression")
        key = name.casefold()
        if key in seen:
            raise ValueError(f"duplicate member {name}")
        seen.add(key)
        if not info.is_dir():
            files.add(key)
    for key in seen:
        parts = key.split("/")
        if any("/".join(parts[:n]) in files for n in range(1, len(parts))):
            raise ValueError("archive file/directory collision")
    return infos


def package_root(z: zipfile.ZipFile) -> str:
    infos = validate_members(z)
    roots = {i.filename.split("/")[0] for i in infos}
    if len(roots) != 1:
        raise ValueError("package ZIP must contain exactly one root folder")
    root = roots.pop()
    if f"{root}/manifest.json" not in z.namelist():
        raise ValueError("package manifest is missing")
    return root
