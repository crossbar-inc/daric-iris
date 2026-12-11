"""Include exact, hash-checked upstream GDS source archives in the offline installer.

Build-time network access only. Runtime conversion never downloads components.
The PyPI sdists contain the upstream C++ sources and build scripts for the pinned
Python wheels. No upstream source is modified by this application.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import tarfile
import tomllib
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def checked_source(package: dict, cache: Path) -> Path:
    spec = package["sdist"]
    name = f"{package['name']}-{package['version']}.tar.gz"
    target = cache / name
    cache.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        partial = target.with_suffix(".partial")
        try:
            with urllib.request.urlopen(spec["url"], timeout=120) as source, partial.open("wb") as out:
                shutil.copyfileobj(source, out)
            verify_archive(partial, spec)
            partial.replace(target)
        finally:
            partial.unlink(missing_ok=True)
    verify_archive(target, spec)
    return target


def verify_archive(path: Path, spec: dict) -> None:
    if path.stat().st_size != spec["size"] or "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest() != spec["hash"]:
        raise ValueError(f"GDS source archive does not match uv.lock: {path.name}")
    with tarfile.open(path) as archive:
        names = archive.getnames()
    if not any(n.endswith(("/setup.py", "/pyproject.toml")) for n in names) or not any(n.endswith((".cc", ".cpp")) for n in names):
        raise ValueError("GDS source archive must include build scripts and C++ sources")


def collect_sources(out: Path) -> list[str]:
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    dest = out / "gds-sources"
    dest.mkdir()
    entries = []
    for name in ("klayout", "gdstk"):
        package = next(p for p in lock["package"] if p["name"] == name)
        source = checked_source(package, ROOT / "build" / "gds-source-cache")
        shutil.copy2(source, dest / source.name)
        wheel = next(w for w in package["wheels"] if w["url"].endswith("cp312-cp312-win_amd64.whl"))
        entries.append({"name": name, "version": package["version"], "source": package["sdist"], "wheel": wheel,
                        "archive": source.name, "modifications": "none"})
    (dest / "provenance.json").write_text(json.dumps(entries, indent=2, default=str), encoding="utf-8")
    return [p.relative_to(out).as_posix() for p in sorted(dest.iterdir())]
