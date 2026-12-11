"""Normative map registry and package-map schema validation (r3 §13.2.1; IRIS-017).

Every file under ``maps/`` must be registered here. ``validate_maps`` checks each map in a package:
- NPY files: format version 1.0, C order, little-endian dtype exactly as registered, never object;
- PNG maps: single-channel 8-bit;
- shape equal to the output geometry;
- value domain, and the documented NaN/sentinel rules, including slot-map/validity-mask consistency.

This is a declarative schema module. The independent verifier may import it: it contains no engine logic (r3 §13.3).
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from numpy.lib import format as npy_format

from .imageio import decode_png

INVALID_SLOT = 65535

# kind: slot (<u2, 65535 invalid) | mask (PNG 0/255) | codes (PNG, listed values) | count (unsigned, <= source count)
#       | f4 (float32, finite values >= 0, NaN allowed where documented)
REGISTRY: dict[str, dict] = {
    "maps/reference_source_slot.npy": {"kind": "slot", "dtype": "<u2", "valid_mask": "maps/reference_valid.png",
                                       "semantics": "reference frame slot supplying the recorded-source sample"},
    "maps/consensus_source_slot.npy": {"kind": "slot", "dtype": "<u2", "valid_mask": "maps/consensus_valid.png",
                                       "semantics": "source slot supplying the consensus sample"},
    "maps/composite_source_slot.npy": {"kind": "slot", "dtype": "<u2", "valid_mask": "maps/composite_valid.png",
                                       "semantics": "source slot supplying the best-region sample"},
    "maps/reference_valid.png": {"kind": "mask", "semantics": "255 = valid reference sample"},
    "maps/consensus_valid.png": {"kind": "mask", "semantics": "255 = valid consensus sample"},
    "maps/composite_valid.png": {"kind": "mask", "semantics": "255 = valid best-region sample"},
    "maps/consensus_sample_count.npy": {"kind": "count", "dtype": "<u2",
                                        "semantics": "eligible non-identical observations; 0 where none"},
    "maps/consensus_validated_count.npy": {"kind": "count", "dtype": "<u1", "le": "maps/consensus_sample_count.npy",
                                           "semantics": "contributing frames with geometry_status reference/validated"},
    "maps/appearance_group_count.npy": {"kind": "count", "dtype": "<u2", "le": "maps/consensus_sample_count.npy",
                                        "semantics": "distinct appearance groups among eligible observations"},
    "maps/consensus_support_boundaries.png": {"kind": "mask", "semantics": "255 where the eligible count changes"},
    "maps/composite_source_boundaries.png": {"kind": "mask", "semantics": "255 where the composite source changes"},
    "maps/local_alignment_status.png": {"kind": "codes", "allowed": (0, 1, 2, 3, 4),
                                        "semantics": "0 no data, 1 measured, 2 inferred, 3 contradiction, 4 ambiguous"},
    "maps/local_alignment_residual.npy": {"kind": "f4", "dtype": "<f4",
                                          "semantics": "held-out residual (px); NaN where unmeasured, never 0 as stand-in"},
    "maps/selection_margin.npy": {"kind": "f4", "dtype": "<f4",
                                  "semantics": "Q(winner) - Q(runner-up); NaN where fewer than 2 eligible sources"},
    "maps/single_source_fallback.png": {"kind": "mask", "semantics": "255 where single-source fallback was used"},
    "maps/selected_quality.npy": {"kind": "f4s", "dtype": "<f4", "nan_where_invalid": "maps/composite_valid.png",
                                  "semantics": "Q of the source supplying each best-region pixel (bounded quality scale, may be "
                                               "negative); NaN where invalid or unscored (r3 §12.5, [r3-A3])"},
    "maps/appearance_spread.npy": {"kind": "f4", "dtype": "<f4", "nan_where_count_below": 3,
                                   "semantics": "p90 - p10 of eligible observation values (DN); NaN where count < 3"},
    "maps/localized_alternative.png": {"kind": "mask",
                                       "semantics": "255 where another source shows localized fine detail (T23)"},
}


# Appearance-group consensus views (r3 §2.4, §10.3): one set of maps per group g, named by pattern.
GROUP_PATTERN = re.compile(r"^maps/group_consensus_g(\d+)_(slot\.npy|valid\.png|sample_count\.npy|support_boundaries\.png)$")


def _spec(rel: str) -> dict | None:
    """Registry entry for a map path; group-view maps are registered by pattern."""
    if rel in REGISTRY:
        return REGISTRY[rel]
    m = GROUP_PATTERN.match(rel)
    if not m:
        return None
    base = f"maps/group_consensus_g{m.group(1)}_"
    return {"slot.npy": {"kind": "slot", "dtype": "<u2", "valid_mask": base + "valid.png",
                         "semantics": "source slot supplying the appearance-group consensus sample"},
            "valid.png": {"kind": "mask", "semantics": "255 = valid appearance-group consensus sample"},
            "sample_count.npy": {"kind": "count", "dtype": "<u2", "le": "maps/consensus_sample_count.npy",
                                 "semantics": "eligible observations of this appearance group"},
            "support_boundaries.png": {"kind": "mask", "semantics": "255 where the group's eligible count changes"}}[m.group(2)]


def _read_npy(path: Path) -> tuple[np.ndarray | None, list[str]]:
    problems = []
    with open(path, "rb") as f:
        version = npy_format.read_magic(f)
        if version != (1, 0):
            problems.append(f"NPY format version {version}, expected (1, 0)")
            return None, problems
        shape, fortran, dtype = npy_format.read_array_header_1_0(f)
        if fortran:
            problems.append("Fortran order")
        if dtype.hasobject:
            problems.append("object dtype")
            return None, problems
    arr = np.load(path, allow_pickle=False)
    return arr, problems


def validate_maps(root: str | Path, height: int, width: int, source_count: int) -> list[dict]:
    """Return verifier-style checks ({"check", "passed", ...}) for every file under ``maps/``."""
    root = Path(root)
    checks: list[dict] = []
    loaded: dict[str, np.ndarray] = {}

    def check(name, passed, **detail):
        checks.append({"check": name, "passed": bool(passed), **detail})

    present = sorted(p.relative_to(root).as_posix() for p in (root / "maps").rglob("*") if p.is_file()) if (root / "maps").is_dir() else []
    specs: dict[str, dict] = {}
    for rel in present:
        spec = _spec(rel)
        if spec is None:
            check(f"map {rel} is registered (r3 §13.2.1)", False)
            continue
        problems: list[str] = []
        if rel.endswith(".npy"):
            arr, problems = _read_npy(root / rel)
            if arr is not None and arr.dtype != np.dtype(spec["dtype"]):  # '|u1' == '<u1'; '>u2' != '<u2'
                problems.append(f"dtype {arr.dtype.str}, expected {spec['dtype']}")
        else:
            arr = decode_png((root / rel).read_bytes())
            if arr.ndim != 2 or arr.dtype != np.uint8:
                problems.append(f"PNG is {arr.dtype} with shape {arr.shape}, expected single-channel 8-bit")
        if arr is not None and arr.shape != (height, width):
            problems.append(f"shape {arr.shape}, expected {(height, width)}")
        if arr is not None and not problems:
            loaded[rel] = arr
            specs[rel] = spec
            kind = spec["kind"]
            if kind == "slot":
                bad = int(np.count_nonzero((arr != INVALID_SLOT) & (arr >= source_count)))
                if bad:
                    problems.append(f"{bad} slots outside 0..{source_count - 1} and not the 65535 sentinel")
            elif kind == "mask":
                vals = set(np.unique(arr).tolist()) - {0, 255}
                if vals:
                    problems.append(f"mask values {sorted(vals)[:5]} outside {{0, 255}}")
            elif kind == "codes":
                vals = set(np.unique(arr).tolist()) - set(spec["allowed"])
                if vals:
                    problems.append(f"codes {sorted(vals)[:5]} outside {spec['allowed']}")
            elif kind == "count":
                if int(arr.max(initial=0)) > source_count:
                    problems.append(f"count {int(arr.max())} exceeds the {source_count} sources")
            elif kind == "f4":
                finite = arr[np.isfinite(arr)]
                if np.isinf(arr).any() or (finite.size and float(finite.min()) < 0):
                    problems.append("infinite or negative values")
            elif kind == "f4s":  # signed score: any finite value or NaN
                if np.isinf(arr).any():
                    problems.append("infinite values")
        check(f"map {rel} matches the registry", not problems, problems=problems[:5])
    # cross-map rules
    for rel, spec in specs.items():
        if spec["kind"] == "slot" and spec.get("valid_mask") in loaded:
            mask = loaded[spec["valid_mask"]] > 0
            mismatch = int(np.count_nonzero((loaded[rel] == INVALID_SLOT) == mask))
            check(f"map {rel}: sentinel 65535 exactly where {spec['valid_mask']} is 0", mismatch == 0, mismatched_pixels=mismatch)
        if spec.get("le") in loaded:
            over = int(np.count_nonzero(loaded[rel].astype(np.int64) > loaded[spec["le"]].astype(np.int64)))
            check(f"map {rel} <= {spec['le']}", over == 0, violations=over)
        if spec.get("nan_where_invalid") in loaded:
            invalid = loaded[spec["nan_where_invalid"]] == 0
            wrong = int(np.count_nonzero(invalid & ~np.isnan(loaded[rel])))
            check(f"map {rel}: NaN wherever {spec['nan_where_invalid']} is 0", wrong == 0, violations=wrong)
        if "nan_where_count_below" in spec and "maps/consensus_sample_count.npy" in loaded:
            low = loaded["maps/consensus_sample_count.npy"] < spec["nan_where_count_below"]
            nan = np.isnan(loaded[rel])
            wrong = int(np.count_nonzero(low != nan))
            check(f"map {rel}: NaN exactly where the sample count < {spec['nan_where_count_below']}", wrong == 0, violations=wrong)
    return checks
