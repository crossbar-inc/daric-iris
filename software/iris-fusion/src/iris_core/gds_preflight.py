"""Bounded GDS record/structure validation; geometry belongs to the qualified backend."""

from __future__ import annotations

import collections
import math
import mmap
import struct
from pathlib import Path

MAX_FILE_BYTES = 4 * 2**30
MAX_CELLS = 100_000
MAX_GRAPH_EDGES = 2_000_000
ELEMENTS = {8: "BOUNDARY", 9: "PATH", 10: "SREF", 11: "AREF", 12: "TEXT", 45: "BOX"}
# Supported standard records. Obsolete NODE/TEXTNODE and unknown records are refused, never skipped as geometry.
DTYPES = {0: 2, 1: 2, 2: 6, 3: 5, 4: 0, 5: 2, 6: 6, 7: 0,
          **dict.fromkeys(ELEMENTS, 0), 13: 2, 14: 2, 15: 3, 16: 3, 17: 0, 18: 6, 19: 2,
          22: 2, 23: 1, 25: 6, 26: 1, 27: 5, 28: 5, 31: 6, 32: 6, 33: 2, 34: 2, 35: 6,
          37: 2, 38: 1, 43: 2, 44: 6, 46: 2, 47: 3, 48: 3, 49: 3, 52: 1, 54: 2, 55: 6,
          56: 0, 57: 2, 58: 6, 59: 2}


def real8(data: bytes) -> float:
    if len(data) != 8:
        raise ValueError("GDS real needs eight bytes")
    if data == b"\0" * 8:
        return 0.0
    value = math.ldexp(int.from_bytes(data[1:], "big") / 2**56, 4 * ((data[0] & 127) - 64))
    return -value if data[0] & 128 else value


def _name(data: bytes) -> str:
    value = data.rstrip(b"\0").decode("ascii")
    if not value or len(value) > 256 or "\0" in value:
        raise ValueError("unsupported GDS name")
    return value


class _WindowedMap:
    """At most 64 MiB of file-backed pages, including the largest legal record."""

    def __init__(self, file, size: int):
        self.file, self.size = file, size
        self.data = None
        self.base = 0

    def __enter__(self):
        return self

    def __exit__(self, *_):
        if self.data is not None:
            self.data.close()

    def buffer_at(self, offset: int):
        needed = min(self.size, offset + 65536)
        if self.data is None or needed > self.base + len(self.data):
            if self.data is not None:
                self.data.close()
            self.base = offset // mmap.ALLOCATIONGRANULARITY * mmap.ALLOCATIONGRANULARITY
            self.data = mmap.mmap(self.file.fileno(), min(64 * 2**20, self.size - self.base),
                                  access=mmap.ACCESS_READ, offset=self.base)
        return self.data, offset - self.base


def inspect_gds(path: str | Path, *, cancel_check=None, progress=None) -> dict:
    """Inspect all records without keeping vertices or one Python object per reference."""
    path = Path(path)
    size = path.stat().st_size
    if size < 30 or size > MAX_FILE_BYTES:
        raise ValueError("GDS file must be nonempty and at most 4 GiB in this experiment")
    check = cancel_check or (lambda: None)
    say = progress or (lambda *_: None)
    records, elements, layers, path_types, transforms = (collections.Counter() for _ in range(5))
    cells: dict[str, set[str]] = {}
    names: dict[str, str] = {}
    current = None
    elem = None
    pending_structure = False
    units = None
    ended = False
    edges = 0
    last_progress = 0
    with path.open("rb") as file, _WindowedMap(file, size) as reader:
        offset = 0
        while offset < size:
            if offset - last_progress >= 4 * 2**20:
                check()
                say(offset, size)
                last_progress = offset
            if offset + 4 > size:
                raise ValueError("truncated GDS record header")
            data, local = reader.buffer_at(offset)
            length, kind, dtype = struct.unpack_from(">HBB", data, local)
            if length < 4 or length % 2 or offset + length > size:
                raise ValueError(f"invalid GDS record length at byte {offset}")
            if kind not in DTYPES or dtype != DTYPES[kind]:
                raise ValueError(f"unsupported GDS record/type {kind}/{dtype} at byte {offset}")
            n = length - 4
            start, end = local + 4, local + length
            file_end = offset + length
            if dtype == 0 and n or dtype in (1, 2) and n % 2 or dtype == 3 and n % 4 or dtype == 5 and n % 8:
                raise ValueError("invalid GDS payload length")
            records[kind] += 1
            if kind == 0:
                if offset or n != 2:
                    raise ValueError("HEADER must be the first GDS record")
            elif kind == 3:
                if units is not None or n != 16 or current is not None:
                    raise ValueError("invalid GDS UNITS")
                first, second = real8(data[start:start+8]), real8(data[start+8:end])
                if not 0 < first <= 1 or not 0 < second <= 1:
                    raise ValueError("invalid positive GDS database units")
                units = {"db_in_user": first, "db_meters": second, "user_unit_meters": second / first}
            elif kind == 5:
                if current is not None or pending_structure or elem is not None or n != 24:
                    raise ValueError("invalid nested GDS structure")
                pending_structure = True
            elif kind == 6:
                if not pending_structure or current is not None:
                    raise ValueError("STRNAME outside BGNSTR")
                current = _name(data[start:end])
                if current in cells or len(cells) >= MAX_CELLS:
                    raise ValueError("duplicate structure or cell-count limit exceeded")
                current = names.setdefault(current, current)
                cells[current] = set()
                pending_structure = False
            elif kind in ELEMENTS:
                if current is None or elem is not None:
                    raise ValueError("element outside structure or nested element")
                elem = {"kind": kind, "seen": set(), "path_type": 0, "width": 0}
                elements[ELEMENTS[kind]] += 1
            elif kind == 17:
                if elem is None:
                    raise ValueError("ENDEL without an element")
                ek = elem["kind"]
                required = {16, 18} if ek in (10, 11) else {13, 16, 22 if ek == 12 else 46 if ek == 45 else 14}
                if ek == 11:
                    required.add(19)
                if not required <= elem["seen"]:
                    raise ValueError("incomplete GDS element")
                if ek == 9:
                    if elem["width"] <= 0:
                        raise ValueError("zero/absolute negative PATH width is not qualified; geometry refused")
                    if elem["path_type"] == 4 and not {48, 49} <= elem["seen"]:
                        raise ValueError("custom PATH requires both end extensions")
                    path_types[elem["path_type"]] += 1
                if ek in (8, 9, 45):
                    layers[(elem["layer"], elem["datatype"], ELEMENTS[ek])] += 1
                if ek in (10, 11):
                    target = elem["target"]
                    if target not in cells[current]:
                        cells[current].add(target)
                        edges += 1
                        if edges > MAX_GRAPH_EDGES:
                            raise ValueError("unique reference-graph edge limit exceeded")
                elem = None
            elif kind == 7:
                if current is None or elem is not None or pending_structure:
                    raise ValueError("incomplete structure before ENDSTR")
                current = None
            elif kind == 4:
                if current is not None or pending_structure or elem is not None or file_end != size:
                    raise ValueError("incomplete library or trailing GDS bytes")
                ended = True
            elif elem is not None:
                if kind in (13, 14, 15, 16, 18, 19, 22, 26, 27, 28, 33, 46, 48, 49):
                    if kind in elem["seen"]:
                        raise ValueError("duplicate element field or unsupported multiple XY records")
                    elem["seen"].add(kind)
                if kind in (13, 14, 22, 33, 46):
                    if n != 2:
                        raise ValueError("invalid layer/type field")
                    value = struct.unpack_from(">H", data, start)[0]
                    if kind == 13:
                        elem["layer"] = value
                    elif kind in (14, 22, 46):
                        elem["datatype"] = value
                    else:
                        if value not in (0, 1, 2, 4):
                            raise ValueError("unsupported PATH end style")
                        elem["path_type"] = value
                elif kind == 15:
                    if n != 4:
                        raise ValueError("invalid PATH width")
                    elem["width"] = struct.unpack_from(">i", data, start)[0]
                elif kind == 16:
                    ek = elem["kind"]
                    if n % 8 or (ek in (10, 12) and n != 8) or (ek == 11 and n != 24):
                        raise ValueError("invalid XY point count")
                    if ek in (8, 45) and (n < 32 or data[start:start+8] != data[end-8:end]):
                        raise ValueError("BOUNDARY/BOX is not closed")
                    if ek == 9 and n < 16:
                        raise ValueError("PATH needs at least two points")
                    if ek == 45 and n != 40:
                        raise ValueError("BOX needs exactly five closed points")
                elif kind == 18:
                    value = _name(data[start:end])
                    if len(names) >= MAX_CELLS and value not in names:
                        raise ValueError("referenced-cell name limit exceeded")
                    elem["target"] = names.setdefault(value, value)
                elif kind == 19:
                    if n != 4 or min(struct.unpack_from(">hh", data, start)) <= 0:
                        raise ValueError("invalid AREF column/row count")
                elif kind == 26:
                    if n != 2:
                        raise ValueError("invalid STRANS")
                    flags = struct.unpack_from(">H", data, start)[0]
                    if elem["kind"] != 12 and flags & ~0x8000:
                        raise ValueError("absolute/reserved STRANS flags are not qualified; reference refused")
                    transforms[flags] += 1
                elif kind in (27, 28):
                    value = real8(data[start:end])
                    if not math.isfinite(value) or (kind == 27 and not 0 < value <= 1e6):
                        raise ValueError("invalid magnification/angle")
                elif kind in (48, 49) and n != 4:
                    raise ValueError("invalid PATH extension")
            elif kind in (13, 14, 15, 16, 17, 18, 19, 22, 26, 27, 28, 33, 46, 48, 49):
                raise ValueError("element field outside an element")
            offset = file_end
    check()
    if not ended or units is None or records[0] != 1 or records[1] != 1 or records[2] != 1 or not cells:
        raise ValueError("incomplete GDS library")
    referenced = set().union(*cells.values())
    if referenced - cells.keys():
        raise ValueError("unresolved GDS cell references")
    # Iterative DFS: cycles cannot hide in an unselected top or an empty layer.
    color: dict[str, int] = {}
    depth: dict[str, int] = {}
    for root in cells:
        if color.get(root) == 2:
            continue
        stack = [(root, False)]
        while stack:
            node, leaving = stack.pop()
            if leaving:
                color[node] = 2
                depth[node] = 1 + max((depth[c] for c in cells[node]), default=0)
                if depth[node] > 64:
                    raise ValueError("GDS hierarchy exceeds the qualified depth of 64")
            elif color.get(node) == 1:
                raise ValueError("cyclic GDS hierarchy")
            elif color.get(node) != 2:
                color[node] = 1
                stack.append((node, True))
                stack.extend((child, False) for child in sorted(cells[node], reverse=True))
        check()
    return {"schema": "iris.gds-inventory.v1", "bytes": size, "units": units, "cell_count": len(cells),
            "top_cells": sorted(cells.keys() - referenced), "cell_names": sorted(cells),
            "records": {str(k): v for k, v in sorted(records.items())}, "elements": dict(sorted(elements.items())),
            "layers": [{"layer": l, "datatype": d, "kind": k, "count": count} for (l, d, k), count in sorted(layers.items())],
            "path_types": {str(k): v for k, v in sorted(path_types.items())},
            "strans_flags": {str(k): v for k, v in sorted(transforms.items())},
            "unique_reference_edges": edges, "annotation_policy": "TEXT is inventoried, not physical geometry",
            "max_hierarchy_depth": max(depth.values()),
            "unsupported_policy": "reject unknown records, absolute STRANS, zero/negative PATH widths and multiple XY"}
