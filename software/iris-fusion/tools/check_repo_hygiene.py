"""Check staged or tracked Git blobs for private data, unexpected images and large binaries."""

from __future__ import annotations

import argparse
import hashlib
import re
import subprocess
import sys
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[3]
PRIVATE_DIRS = ("private_fixtures", "software/iris-fusion/private_fixtures", "iris-implementation-agent-handoff/reference")
PRIVATE_PREFIXES = tuple(d + "/" for d in PRIVATE_DIRS)
FORBIDDEN_EXT = {
    # video
    ".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v", ".wmv", ".mpg", ".mpeg", ".h264", ".h265", ".hevc", ".264", ".265", ".ts",
    # archives
    ".zip", ".7z", ".rar", ".tar", ".gz", ".tgz", ".bz2", ".xz", ".zst", ".cab",
    # arrays / binary data
    ".npy", ".npz", ".pkl", ".pickle", ".h5", ".hdf5", ".mat",
    # executables / libraries / installers
    ".exe", ".dll", ".pyd", ".so", ".dylib", ".msi", ".msix", ".sys", ".lib", ".obj", ".bin",
    # signing material and keys
    ".pfx", ".p12", ".key", ".pem", ".snk", ".cer", ".crt", ".der", ".pvk", ".spc", ".jks", ".keystore", ".pwd",
}
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".tif", ".tiff", ".webp", ".ico", ".icns", ".svg", ".heic",
             ".avif", ".jxl", ".psd", ".raw", ".dng", ".pgm", ".ppm", ".pbm", ".exr"}
SECRET_NAME = re.compile(r"(password|passwd|secret|credential|\.env$)", re.IGNORECASE)
# Reviewed tutorial screenshot, branding and code-generated UI glyphs.
IMAGE_ALLOW: set[str] = {
    # Docs site photos (resized to 1600 px) and diagrams, reviewed with the rig documentation.
    "docs/img/automated-rig.svg",
    "docs/img/baseplate-top-bearing.jpg",
    "docs/img/biggear-arms-harness.jpg",
    "docs/img/control-box-lid.jpg",
    "docs/img/control-box-pcb.jpg",
    "docs/img/crossbar-logo.svg",
    "docs/img/flashlight-assembled.jpg",
    "docs/img/full-setup.jpg",
    "docs/img/lighting-coordinates.svg",
    "docs/img/manual-setup.svg",
    "docs/img/optics-geometry.svg",
    "docs/img/rig-under-camera.jpg",
    "assets/screenshots/processed-fusion.png",  # tutorial screenshot of the generated capture
    "software/iris-fusion/src/iris_gui/assets/crossbar.png",
    "software/iris-fusion/src/iris_gui/assets/chevron-up-dark.png", "software/iris-fusion/src/iris_gui/assets/chevron-down-dark.png",
    "software/iris-fusion/src/iris_gui/assets/chevron-up-light.png", "software/iris-fusion/src/iris_gui/assets/chevron-down-light.png",
    "software/iris-fusion/src/iris_gui/assets/check-light.png", "software/iris-fusion/src/iris_gui/assets/check-dark.png",
}
REFERENCE_ZIP = "gds/daric-gds.zip"
REFERENCE_SHA256 = "b6bdcb5e571bf5847b85d1d322b29af5569fecacdb2df2b6d0e630add9e119d3"
SIZE_ALLOW = {REFERENCE_ZIP}
MAX_BYTES = 2 * 1024 * 1024


def git(*args: str, data: bytes | None = None) -> bytes:
    r = subprocess.run(["git", *args], cwd=ROOT, input=data, capture_output=True)
    if r.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {r.stderr.decode(errors='replace').strip()}")
    return r.stdout


def index_entries(staged_only: bool) -> list[tuple[str, str, str]]:
    """(mode, blob sha, path) for the files to check, from the index."""
    entries = []
    for rec in git("ls-files", "-s", "-z").split(b"\0"):
        if not rec:
            continue
        meta, path = rec.split(b"\t", 1)
        mode, sha, _stage = meta.decode().split()
        entries.append((mode, sha, path.decode("utf-8")))
    if staged_only:
        names = {p.decode("utf-8") for p in git("diff", "--cached", "--name-only", "--diff-filter=ACMRT", "-z").split(b"\0") if p}
        entries = [e for e in entries if e[2] in names]
    return entries


def read_blobs(shas: list[str]) -> dict[str, bytes]:
    """Blob contents via one `git cat-file --batch` call."""
    if not shas:
        return {}
    out = git("cat-file", "--batch", data=("\n".join(shas) + "\n").encode())
    blobs, pos = {}, 0
    for _ in shas:
        nl = out.index(b"\n", pos)
        sha, kind, size = out[pos:nl].decode().split()
        size = int(size)
        blobs[sha] = out[nl + 1:nl + 1 + size]
        pos = nl + 1 + size + 1
    return blobs


def private_hashes(root: Path = ROOT) -> dict[str, str]:
    """SHA-256 -> private location, for every non-empty private file and every member of private zip archives."""
    found: dict[str, str] = {}

    def add(data_iter, label):
        h = hashlib.sha256()
        n = 0
        for block in data_iter:
            h.update(block)
            n += len(block)
        if n:
            found.setdefault(h.hexdigest(), label)

    for d in PRIVATE_DIRS:
        base = root / d
        if not base.is_dir():
            continue
        for p in sorted(base.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(root).as_posix()
            with open(p, "rb") as f:
                add(iter(lambda f=f: f.read(1 << 20), b""), rel)
            if p.suffix.lower() == ".zip":
                try:
                    with zipfile.ZipFile(p) as z:
                        for info in z.infolist():
                            if not info.is_dir():
                                with z.open(info) as m:
                                    add(iter(lambda m=m: m.read(1 << 20), b""), f"{rel}!{info.filename}")
                except zipfile.BadZipFile:
                    pass
    return found


def check(entries: list[tuple[str, str, str]], blobs: dict[str, bytes], forbidden: dict[str, str]) -> list[str]:
    problems = []
    for mode, sha, path in entries:
        p = PurePosixPath(path)
        low = path.lower()
        ext = p.suffix.lower()
        if low.startswith("software/iris-fusion/native/target/"):
            problems.append(f"{path}: generated Rust build output")
        if any(low.startswith(pre) for pre in PRIVATE_PREFIXES):
            problems.append(f"{path}: private location")
        if mode == "120000":
            problems.append(f"{path}: symbolic link")
            continue
        if mode == "160000":
            problems.append(f"{path}: submodule")
            continue
        if path == REFERENCE_ZIP and hashlib.sha256(blobs[sha]).hexdigest() != REFERENCE_SHA256:
            problems.append(f"{path}: reference ZIP differs from the reviewed archive")
        if ext in FORBIDDEN_EXT and path != REFERENCE_ZIP:
            problems.append(f"{path}: forbidden file type {ext}")
        if SECRET_NAME.search(p.name):
            problems.append(f"{path}: looks like a password/secret file")
        if ext in IMAGE_EXT and path not in IMAGE_ALLOW:
            problems.append(f"{path}: image not on the allow-list")
        data = blobs.get(sha, b"")
        if len(data) > MAX_BYTES and path not in SIZE_ALLOW:
            problems.append(f"{path}: {len(data)} bytes exceeds {MAX_BYTES} (not allow-listed)")
        if data:
            digest = hashlib.sha256(data).hexdigest()
            if digest in forbidden:
                problems.append(f"{path}: identical to private file {forbidden[digest]}")
    return problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--staged", action="store_true", help="check files staged for commit")
    mode.add_argument("--all", action="store_true", help="check every tracked file")
    a = ap.parse_args(argv)
    try:
        entries = index_entries(staged_only=a.staged)
        blobs = read_blobs(sorted({sha for mode_, sha, _ in entries if mode_ not in ("120000", "160000")}))
    except RuntimeError as exc:
        print(f"hygiene: {exc}", file=sys.stderr)
        return 2
    forbidden = private_hashes()
    problems = check(entries, blobs, forbidden)
    scope = "staged" if a.staged else "tracked"
    if problems:
        print(f"hygiene: {len(problems)} problem(s) in {len(entries)} {scope} file(s):", file=sys.stderr)
        for p in problems:
            print(f"  - {p}", file=sys.stderr)
        print("Fix the cause (unstage/remove the file or extend an explicit allow-list with a reason). "
              "Never bypass with --no-verify.", file=sys.stderr)
        return 1
    print(f"hygiene: OK ({len(entries)} {scope} file(s) checked; {len(forbidden)} private hashes compared)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
