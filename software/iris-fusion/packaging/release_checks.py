"""Release checks for the one-folder bundle (r3 §18.2, §18.5; IRIS-031; audit AUD-07).

* Fails if any GPL-flagged FFmpeg build, x264/x265 library or PyAV package is present.
* Fails if required runtime pieces are missing (both executables, Qt platform plugin, OpenCV's LGPL decoder).
* Writes a file inventory (path, size, SHA-256) as an SBOM-lite and collects licence texts + third-party notices.
This is engineering evidence for the distribution-licence review (audit E-01), not a legal opinion.

Usage:
  python packaging/release_checks.py --bundle "dist/IRIS Fusion" --licenses-out dist/licenses \
      --report dist/release_check_report.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FORBIDDEN_FLAGS = (b"--enable-gpl", b"--enable-nonfree")
FORBIDDEN_NAME = re.compile(r"(^|[\\/])(lib)?x26[45][^\\/]*\.dll$|(^|[\\/])av[\\/]|(^|[\\/])av\.libs[\\/]", re.IGNORECASE)
REQUIRED = [
    "IRIS Fusion.exe",
    "iris-cli.exe",
    "iris-gds.exe",
    "_internal/python312.dll",
    "_internal/PySide6/plugins/platforms/qwindows.dll",
    "_internal/iris_core/assets/viewer.html",
]
REQUIRED_GLOB = {"OpenCV FFmpeg decoder": "_internal/cv2/opencv_videoio_ffmpeg*_64.dll"}
BUNDLED_DISTS = ["numpy", "opencv-python-headless", "pyside6-essentials", "shiboken6", "klayout", "gdstk"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check_bundle(bundle: Path) -> dict:
    problems: list[str] = []
    inventory = []
    for p in sorted(bundle.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(bundle).as_posix()
        entry = {"path": rel, "size": p.stat().st_size, "sha256": sha256(p)}
        if FORBIDDEN_NAME.search(rel):
            problems.append(f"forbidden component present: {rel}")
        if p.suffix.lower() in (".dll", ".pyd", ".exe"):
            data = p.read_bytes()
            flags = [f.decode() for f in FORBIDDEN_FLAGS if f in data]
            if flags and b"--prefix=" in data:
                problems.append(f"{rel} embeds an FFmpeg configuration with {flags}")
            lic = re.search(rb"((?:L?GPL) version [0-9.]+ or later)", data) if b"--prefix=" in data else None
            if lic:
                entry["ffmpeg_license_string"] = lic.group(1).decode()
        inventory.append(entry)
    for req in REQUIRED:
        if not (bundle / req).is_file():
            problems.append(f"required file missing: {req}")
    for source in sorted((ROOT / "src/iris_gui/assets").glob("*.png")):
        included = bundle / "_internal/iris_gui/assets" / source.name
        if not included.is_file() or sha256(included) != sha256(source):
            problems.append(f"GUI asset missing or stale: {source.name}")
    sys.path.insert(0, str(ROOT / "src"))
    from iris_core.layout_offline import IDENTITY_SOURCES
    for name in IDENTITY_SOURCES:
        source, included = ROOT / "src/iris_core" / name, bundle / "_internal/iris_core" / name
        if not included.is_file() or sha256(included) != sha256(source):
            problems.append(f"GDS implementation identity source missing or stale: {name}")
    for name in ("klayout", "gdstk", "iris_native"):
        if not list((bundle / "_internal").glob(f"{name}-*.dist-info/METADATA")):
            problems.append(f"GDS runtime metadata absent: {name}")
    if not list((bundle / "_internal/klayout").rglob("*.pyd")) or not list((bundle / "_internal/gdstk").rglob("*.pyd")):
        problems.append("GDS native geometry libraries absent")
    viewer = bundle / "_internal/iris_core/assets/viewer.html"
    if viewer.is_file() and viewer.read_bytes() != (ROOT / "src/iris_core/assets/viewer.html").read_bytes():
        problems.append("bundled portable viewer differs from the source asset")
    for label, pattern in REQUIRED_GLOB.items():
        hits = list(bundle.glob(pattern))
        if not hits:
            problems.append(f"required component missing: {label} ({pattern})")
        for h in hits:
            data = h.read_bytes()
            if b"LGPL version 2.1 or later" not in data:
                problems.append(f"{h.name} does not identify itself as an LGPL 2.1+ FFmpeg build")
    return {"problems": problems, "inventory": inventory, "file_count": len(inventory),
            "total_bytes": sum(e["size"] for e in inventory)}


def collect_licenses(out: Path) -> list[str]:
    # Never delete an earlier release's redistribution evidence.
    out.mkdir(parents=True, exist_ok=False)
    copied = []
    for dist_name in BUNDLED_DISTS:
        dist = metadata.distribution(dist_name)
        target = out / f"{dist.metadata['Name']}-{dist.version}"
        for f in dist.files or []:
            name = f.name.lower()
            if "licen" in name or "copying" in name or f.parts[-2:-1] == ("licenses",) or "licenses" in f.parts:
                src = Path(f.locate())
                if src.is_file():
                    dst = target / Path(*[p for p in f.parts if not p.endswith(".dist-info")])
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, dst)
                    copied.append(dst.relative_to(out).as_posix())
    py_license = Path(sys.base_prefix) / "LICENSE.txt"
    if py_license.is_file():
        shutil.copy2(py_license, out / "Python-LICENSE.txt")
        copied.append("Python-LICENSE.txt")
    for txt in sorted((ROOT / "packaging" / "licenses").glob("*.txt")):
        shutil.copy2(txt, out / txt.name)
        copied.append(txt.name)
    notices = (ROOT / "packaging" / "THIRD_PARTY_NOTICES.txt")
    shutil.copy2(notices, out / notices.name)
    copied.append(notices.name)
    from gds_distribution import collect_sources
    copied.extend(collect_sources(out))
    return copied


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True, type=Path)
    ap.add_argument("--licenses-out", required=True, type=Path)
    ap.add_argument("--report", required=True, type=Path)
    a = ap.parse_args()
    sys.path.insert(0, str(ROOT / "src"))
    from iris_core.evidence import portable_path, source_state

    result = check_bundle(a.bundle)
    result["bundle"] = portable_path(a.bundle)
    result["source_state"] = source_state()
    info = a.bundle / "_internal" / "iris_core" / "build_info.json"
    result["bundle_build_info"] = json.loads(info.read_text(encoding="utf-8")) if info.is_file() else None
    if result["bundle_build_info"] is None:
        result["problems"].append("bundle has no iris_core/build_info.json (build identity unknown)")
    elif result["bundle_build_info"].get("git_commit") != result["source_state"]["git_commit"]:
        result["problems"].append("bundle was built from a different commit than the checked-out tree")
    elif result["bundle_build_info"].get("git_dirty") is not False:
        result["problems"].append("bundle must be built from a clean checkpoint")
    result["licenses_collected"] = collect_licenses(a.licenses_out)
    result["build_environment"] = {d: metadata.version(d) for d in BUNDLED_DISTS + ["pyinstaller"]}
    result["build_environment"]["python"] = sys.version.split()[0]
    result["passed"] = not result["problems"]
    a.report.parent.mkdir(parents=True, exist_ok=True)
    a.report.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"release checks: {'PASSED' if result['passed'] else 'FAILED'}; files={result['file_count']} "
          f"bytes={result['total_bytes']}; licences collected={len(result['licenses_collected'])}")
    for p in result["problems"]:
        print("  PROBLEM:", p)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
