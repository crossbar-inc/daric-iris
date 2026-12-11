"""Byte-identity gate for performance work (IRIS-037, plan P0.2): compare run packages file by file.

Usage:
  uv run python tools/compare_packages.py <baseline> <candidate> [--out FILE]

Each argument is a run package (a folder with ``manifest.json``) or a folder holding packages, such as a
``tools/benchmark_variants.py`` work folder (``runs/<name>/iris_run_*``) or a ``tools/perf_benchmark.py`` work folder.
Packages are paired by their location below the argument, with the run folder's own name left out; ``.FAILED``
folders are paired like the others, so a run that newly fails is reported.

Every file is compared byte for byte, except fields that are volatile by nature (``VOLATILE``): run identity, build
commit, runtime facts, timings, resources and elapsed times. Those are removed from the JSON before comparing; the rest
of the JSON must then serialize identically (same keys, same order, same values). ``provenance/file_hashes.json`` is
derived (it hashes files that carry timings) and ``logs/`` is operator activity, so both are left out. A PNG or NPY that
differs is also decoded, to report whether only the bytes or also the values differ (a PNG compression change keeps the
pixels). Exit code 0 = identical, 1 = differences, 2 = usage error. The report holds relative paths and counts only.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path, PurePosixPath

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from iris_core.imageio import decode_png  # noqa: E402

SKIPPED_FILES = {"provenance/file_hashes.json", ".iris-run-marker"}
SKIPPED_PREFIXES = ("logs/",)
# JSON keys removed before comparing, by file (glob over the package-relative path).
VOLATILE: dict[str, tuple[str, ...]] = {
    "manifest.json": ("run_id", "created_utc", "app_build", "runtime", "file_hash_index_sha256"),
    "decisions.json": ("timings_s", "resources"),
    "provenance/verification.json": ("elapsed_s",),
    "views/*.json": ("elapsed_s", "timing_s", "processing_metadata.parent_processing.timing_s"),
}


def find_packages(arg: Path) -> dict[str, Path]:
    """Packages below ``arg`` keyed by their parent location relative to ``arg`` ('.' for ``arg`` itself)."""
    if (arg / "manifest.json").is_file():
        return {".": arg}
    found: dict[str, Path] = {}
    for m in sorted(arg.rglob("manifest.json")):
        pkg = m.parent
        if any(part.startswith(".") for part in pkg.relative_to(arg).parts):  # scratch and unpublished partial runs
            continue
        key = pkg.parent.relative_to(arg).as_posix()
        if key in found:
            raise ValueError(f"more than one package under {key!r}; compare single packages instead")
        found[key] = pkg
    return found


def _files(pkg: Path) -> dict[str, Path]:
    out = {}
    for p in pkg.rglob("*"):
        if p.is_file():
            rel = p.relative_to(pkg).as_posix()
            if rel not in SKIPPED_FILES and not rel.startswith(SKIPPED_PREFIXES):
                out[rel] = p
    return out


def _volatile_keys(rel: str) -> tuple[str, ...]:
    keys: tuple[str, ...] = ()
    for pattern, names in VOLATILE.items():
        if PurePosixPath(rel).match(pattern):
            keys += names
    return keys


def _normalised_json(path: Path, drop: tuple[str, ...]) -> str:
    obj = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(obj, dict):
        for k in drop:
            parent = obj
            parts = k.split(".")
            for part in parts[:-1]:
                parent = parent.get(part, {}) if isinstance(parent, dict) else {}
            if isinstance(parent, dict):
                parent.pop(parts[-1], None)
    return json.dumps(obj, indent=1, ensure_ascii=False)


def _value_detail(rel: str, a: Path, b: Path) -> dict:
    """For a PNG or NPY whose bytes differ: do the decoded values differ too?"""
    try:
        if rel.endswith(".png"):
            x, y = decode_png(a.read_bytes()), decode_png(b.read_bytes())
        elif rel.endswith(".npy"):
            x, y = np.load(a, allow_pickle=False), np.load(b, allow_pickle=False)
        else:
            return {}
    except (OSError, ValueError) as exc:
        return {"values": f"not decodable: {type(exc).__name__}"}
    if x.shape != y.shape or x.dtype != y.dtype:
        return {"values": "differ", "shape": [list(x.shape), list(y.shape)], "dtype": [str(x.dtype), str(y.dtype)]}
    same = (x == y) | ((x != x) & (y != y)) if x.dtype.kind == "f" else (x == y)
    n = int(np.size(same) - np.count_nonzero(same))
    return {"values": "equal" if n == 0 else "differ", "differing_values": n}


def compare_package(a: Path, b: Path) -> list[dict]:
    """Differences between packages ``a`` (baseline) and ``b`` (candidate); empty when identical."""
    fa, fb = _files(a), _files(b)
    diffs: list[dict] = []
    for rel in sorted(set(fa) - set(fb)):
        diffs.append({"path": rel, "kind": "missing in candidate"})
    for rel in sorted(set(fb) - set(fa)):
        diffs.append({"path": rel, "kind": "extra in candidate"})
    for rel in sorted(set(fa) & set(fb)):
        drop = _volatile_keys(rel)
        if drop and rel.endswith(".json"):
            if _normalised_json(fa[rel], drop) != _normalised_json(fb[rel], drop):
                diffs.append({"path": rel, "kind": "json differs", "ignoring": list(drop)})
            continue
        if fa[rel].read_bytes() != fb[rel].read_bytes():
            diffs.append({"path": rel, "kind": "bytes differ", **_value_detail(rel, fa[rel], fb[rel])})
    state = {p: "failed" if p.name.endswith(".FAILED") else "published" for p in (a, b)}
    if state[a] != state[b]:
        diffs.append({"path": ".", "kind": "publication differs", "baseline": state[a], "candidate": state[b]})
    return diffs


def compare(baseline: Path, candidate: Path) -> dict:
    pa, pb = find_packages(baseline), find_packages(candidate)
    if not pa or not pb:
        raise ValueError("no run package found in " + ("the baseline" if not pa else "the candidate"))
    report: dict = {"packages": {}, "unpaired": {"baseline_only": sorted(set(pa) - set(pb)),
                                                 "candidate_only": sorted(set(pb) - set(pa))}}
    for key in sorted(set(pa) & set(pb)):
        d = compare_package(pa[key], pb[key])
        report["packages"][key] = {"identical": not d, "files_compared": len(set(_files(pa[key])) | set(_files(pb[key]))),
                                   "differences": d}
    report["identical"] = (all(p["identical"] for p in report["packages"].values())
                           and not report["unpaired"]["baseline_only"] and not report["unpaired"]["candidate_only"])
    report["rules"] = {"skipped_files": sorted(SKIPPED_FILES), "skipped_prefixes": list(SKIPPED_PREFIXES),
                       "volatile_json_keys": {k: list(v) for k, v in VOLATILE.items()}}
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("baseline", type=Path)
    ap.add_argument("candidate", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    try:
        rep = compare(a.baseline, a.candidate)
    except ValueError as exc:
        print(f"compare_packages: {exc}", file=sys.stderr)
        return 2
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(rep, indent=1), encoding="utf-8", newline="\n")
    for key, p in rep["packages"].items():
        state = "identical" if p["identical"] else f"{len(p['differences'])} difference(s)"
        print(f"{key}: {p['files_compared']} files, {state}")
        for d in p["differences"][:20]:
            print("   ", json.dumps(d))
    for side, keys in rep["unpaired"].items():
        if keys:
            print(f"unpaired ({side}): {keys}")
    print("IDENTICAL" if rep["identical"] else "DIFFERENT")
    return 0 if rep["identical"] else 1


if __name__ == "__main__":
    sys.exit(main())
