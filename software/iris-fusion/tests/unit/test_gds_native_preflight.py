"""IRIS-050 public differential corpus; Python scanner is unchanged and independent."""
from __future__ import annotations

import json
import random
import struct

import pytest
from iris_native import inspect_gds_native

from iris_core.gds_preflight import DTYPES, inspect_gds
from iris_core.layout_backend import execute, validate_request
from iris_core.layout_diagnostics import Journal
from iris_core.layout_process import run_backend


def rec(kind, payload=b"", dtype=None):
    return struct.pack(">HBB", len(payload) + 4, kind, DTYPES[kind] if dtype is None else dtype) + payload


def short(kind, value):
    return rec(kind, struct.pack(">H", value))


def xy(*points):
    return rec(16, b"".join(struct.pack(">ii", *p) for p in points))


def text(kind, value):
    data = value.encode("ascii")
    return rec(kind, data + b"\0" * (len(data) % 2))


def cell(name, *elements):
    return rec(5, bytes(24)) + text(6, name) + b"".join(elements) + rec(7)


def library(*cells):
    return (short(0, 600) + rec(1, bytes(24)) + text(2, "PUBLIC") +
            rec(3, bytes.fromhex("3e4189374bc6a7f03944b82fa09b5a54")) + b"".join(cells) + rec(4))


def ref(name):
    return rec(10) + text(18, name) + xy((-123, 456)) + rec(17)


def polygon(kind=8):
    return (rec(kind) + short(13, 65535) + short(46 if kind == 45 else 14, 65535) +
            xy((-9, -3), (7, -3), (7, 11), (-9, 11), (-9, -3)) + rec(17))


def fixture():
    paths = []
    for style in (0, 1, 2, 4):
        paths.append(rec(9) + short(13, 0) + short(14, style) + short(33, style) +
                     rec(15, struct.pack(">i", 100)) +
                     (rec(48, struct.pack(">i", -20)) + rec(49, struct.pack(">i", 30)) if style == 4 else b"") +
                     xy((-10, -20), (20, 30)) + rec(17))
    transformed = (rec(11) + text(18, "C") + short(26, 0x8000) +
                   rec(27, bytes.fromhex("4120000000000000")) + rec(28, bytes.fromhex("425a000000000000")) +
                   rec(19, struct.pack(">hh", 3, 2)) + xy((0, 0), (300, 0), (0, 200)) + rec(17))
    annotation = rec(12) + short(13, 7) + short(22, 3) + short(26, 0xffff) + xy((0, 0)) + text(25, "PUBLIC") + rec(17)
    return library(cell("A", polygon(), polygon(45), *paths, ref("B"), transformed, annotation),
                   cell("B", ref("D")), cell("C", ref("D")), cell("D"), cell("Z"))


def compare(path, data):
    path.write_bytes(data)
    try:
        expected = inspect_gds(path)
    except ValueError:
        with pytest.raises(ValueError):
            inspect_gds_native(str(path))
        return False
    assert inspect_gds_native(str(path)) == expected
    return True


def split(data):
    records = []
    while data:
        length = struct.unpack_from(">H", data)[0]
        records.append(data[:length])
        data = data[length:]
    return records


def test_all_elements_units_transforms_and_annotation_inventory(tmp_path):
    path = tmp_path / "public.gds"
    assert compare(path, fixture())
    inventory = inspect_gds_native(str(path))
    assert inventory["elements"] == {"AREF": 1, "BOUNDARY": 1, "BOX": 1, "PATH": 4, "SREF": 3, "TEXT": 1}
    assert inventory["top_cells"] == ["A", "Z"]
    assert inventory["max_hierarchy_depth"] == 3
    assert inventory["unique_reference_edges"] == 4
    assert set(inventory["path_types"]) == {"0", "1", "2", "4"}
    assert inventory["strans_flags"] == {"32768": 1, "65535": 1}
    assert inspect_gds_native(str(path)) == inventory  # deterministic repeated result


def test_supported_metadata_records_and_extreme_real_encodings(tmp_path):
    used = {r[2] for r in split(fixture())}
    metadata = b"".join(rec(k, bytes({0: 0, 1: 2, 2: 2, 3: 4, 5: 8, 6: 2}[dt]))
                        for k, dt in DTYPES.items() if k not in used)
    # Metadata is ignored exactly where the Python policy permits it, not silently tightened.
    assert compare(tmp_path / "metadata.gds", library(cell("A"))[:-4] + metadata + rec(4))
    for exponent in (0, 1, 32, 63, 64, 65, 96, 127, 128, 255):
        for mantissa in (0, 1, 2**55-1, 2**56-1):
            records = split(fixture())
            idx = next(i for i, r in enumerate(records) if r[2] == 28)
            records[idx] = rec(28, bytes([exponent]) + mantissa.to_bytes(7, "big"))
            assert compare(tmp_path / "real.gds", b"".join(records))


BAD_CASES = ["length_zero", "length_odd", "length_overrun", "header_tail", "unknown", "wrong_dtype", "payload",
             "duplicate_header", "duplicate_units", "bad_units", "units_length", "nested_structure", "orphan_name",
             "empty_name", "embedded_nul", "nonascii", "long_name", "duplicate_cell", "nested_element",
             "orphan_endel", "missing_layer", "zero_width", "negative_width", "custom_extension_missing",
             "path_style", "layer_length", "width_length", "open_boundary", "path_short", "xy_multiple",
             "xy_bad_count", "box_short", "sref_xy", "aref_xy", "aref_columns", "strans_absolute",
             "strans_length", "mag_zero", "real_length", "extension_length", "orphan_field", "missing_endlib",
             "trailing_bytes", "missing_library_name", "unresolved", "cycle", "depth65"]


@pytest.mark.parametrize("bad", BAD_CASES)
def test_targeted_malformed_refusals(tmp_path, bad):
    records = split(fixture())
    def index(kind):
        return next(i for i, r in enumerate(records) if r[2] == kind)
    def replace(kind, value):
        records[index(kind)] = value
    match bad:
        case "length_zero":
            records[0] = b"\0\0\0\2"
        case "length_odd":
            records[0] = b"\0\5\0\2\0"
        case "length_overrun":
            records[0] = b"\xff\xfe\0\2"
        case "header_tail":
            records[-1] = b"\0"
        case "unknown":
            replace(8, rec(99, dtype=0))
        case "wrong_dtype":
            replace(8, rec(8, dtype=2))
        case "payload":
            replace(15, rec(15, b"\0\0"))
        case "duplicate_header":
            records.insert(1, records[0])
        case "duplicate_units":
            records.insert(index(3), records[index(3)])
        case "bad_units":
            replace(3, rec(3, bytes(16)))
        case "units_length":
            replace(3, rec(3, bytes(8)))
        case "nested_structure":
            records.insert(index(6)+1, rec(5, bytes(24)))
        case "orphan_name":
            records.insert(index(5), text(6, "X"))
        case "empty_name":
            replace(6, rec(6, bytes(2)))
        case "embedded_nul":
            replace(6, rec(6, b"A\0B\0"))
        case "nonascii":
            replace(6, rec(6, b"\xff\0"))
        case "long_name":
            replace(6, rec(6, b"A"*258))
        case "duplicate_cell":
            records[-1:-1] = split(cell("A"))
        case "nested_element":
            records.insert(index(8)+1, rec(9))
        case "orphan_endel":
            records.insert(index(8), rec(17))
        case "missing_layer":
            del records[index(13)]
        case "zero_width":
            replace(15, rec(15, bytes(4)))
        case "negative_width":
            replace(15, rec(15, struct.pack(">i", -1)))
        case "custom_extension_missing":
            del records[index(48)]
        case "path_style":
            replace(33, short(33, 3))
        case "layer_length":
            replace(13, rec(13, bytes(4)))
        case "width_length":
            replace(15, rec(15, bytes(8)))
        case "open_boundary":
            replace(16, xy((0, 0), (1, 0), (1, 1), (0, 1)))
        case "path_short":
            i = index(9)
            j = next(j for j in range(i, len(records)) if records[j][2] == 16)
            records[j] = xy((0, 0))
        case "xy_multiple":
            records.insert(index(16), records[index(16)])
        case "xy_bad_count":
            replace(16, rec(16, bytes(4)))
        case "box_short":
            i = index(45)
            j = next(j for j in range(i, len(records)) if records[j][2] == 16)
            records[j] = xy((0, 0), (1, 0), (1, 1), (0, 0))
        case "sref_xy" | "aref_xy":
            i = index(10 if bad == "sref_xy" else 11)
            j = next(j for j in range(i, len(records)) if records[j][2] == 16)
            records[j] = xy((0, 0), (0, 0))
        case "aref_columns":
            replace(19, rec(19, bytes(4)))
        case "strans_absolute":
            replace(26, short(26, 4))
        case "strans_length":
            replace(26, rec(26, bytes(4)))
        case "mag_zero":
            replace(27, rec(27, bytes(8)))
        case "real_length":
            replace(28, rec(28, bytes(16)))
        case "extension_length":
            replace(48, rec(48, bytes(8)))
        case "orphan_field":
            records.insert(index(5), short(13, 1))
        case "missing_endlib":
            records.pop()
        case "trailing_bytes":
            records.append(b"\0\0")
        case "missing_library_name":
            del records[index(2)]
        case "unresolved":
            records = split(library(cell("A", ref("MISSING"))))
        case "cycle":
            records = split(library(cell("A", ref("B")), cell("B", ref("A"))))
        case "depth65":
            records = split(library(*(cell(f"C{i}", ref(f"C{i+1}")) for i in range(64)), cell("C64")))
    path = tmp_path / "bad.gds"
    assert not compare(path, b"".join(records))
    if bad != "nonascii":
        with pytest.raises(ValueError) as python_error:
            inspect_gds(path)
        with pytest.raises(ValueError) as native_error:
            inspect_gds_native(str(path))
        assert str(native_error.value) == str(python_error.value)


def test_frozen_mutation_and_every_truncation_corpus(tmp_path):
    original = fixture()
    path = tmp_path / "mutation.gds"
    accepted = refused = 0
    for end in range(len(original)):
        assert not compare(path, original[:end])
        refused += 1
    rng = random.Random(50050)
    for _ in range(512):
        data = bytearray(original)
        data[rng.randrange(len(data))] = rng.randrange(256)
        if compare(path, data):
            accepted += 1
        else:
            refused += 1
    assert accepted > 0 and refused > len(original)


def test_depth64_accepted_and_malformed_unselected_graph_rejected(tmp_path):
    assert compare(tmp_path / "depth.gds", library(*(cell(f"C{i}", ref(f"C{i+1}")) for i in range(63)), cell("C63")))
    assert not compare(tmp_path / "cycle.gds", library(cell("GOOD", polygon()), cell("BAD", ref("BAD"))))


@pytest.mark.parametrize("size", [4*2**20, 64*2**20])
def test_stream_boundaries_progress_and_callback_exceptions(tmp_path, size):
    path = tmp_path / "boundary.gds"
    with path.open("wb") as stream:
        stream.write(library(cell("A"))[:-4])
        block = rec(31, b"P"*65530)
        for _ in range(size // len(block) + 2):
            stream.write(block)
        stream.write(rec(4))
    python_progress, native_progress = [], []
    expected = inspect_gds(path, progress=lambda *args: python_progress.append(args))
    actual = inspect_gds_native(str(path), progress=lambda *args: native_progress.append(args))
    assert actual == expected and native_progress == python_progress and native_progress
    def fail(*_):
        raise InterruptedError("user cancellation")
    for key in ("cancel_check", "progress"):
        with pytest.raises(InterruptedError, match="user cancellation"):
            inspect_gds_native(str(path), **{key: fail})


@pytest.mark.parametrize("size", [0, 29, 4*2**30+1])
def test_file_size_ceiling_before_scan(tmp_path, size):
    path = tmp_path / "size.gds"
    with path.open("wb") as stream:
        stream.truncate(size)
    for scanner in (inspect_gds, inspect_gds_native):
        with pytest.raises(ValueError, match="at most 4 GiB"):
            scanner(str(path))


@pytest.mark.parametrize("names", [False, True])
def test_cell_and_referenced_name_ceiling(tmp_path, names):
    path = tmp_path / "limit.gds"
    data = library(cell("ROOT", *(ref(f"N{i}") for i in range(100_000)))) if names else library(
        *(cell(f"N{i}") for i in range(100_001)))
    assert not compare(path, data)
    for scanner in (inspect_gds, inspect_gds_native):
        with pytest.raises(ValueError, match="name limit|cell-count limit"):
            scanner(str(path))


def test_unique_edge_ceiling_with_repeated_references(tmp_path):
    # Generated public data: exactly 2M unique edges in a shallow DAG, duplicates count once.
    path = tmp_path / "edges.gds"
    targets = b"".join(ref(f"L{i}") for i in range(2000))
    with path.open("wb") as stream:
        stream.write(library()[:-4])
        for i in range(1000):
            stream.write(cell(f"P{i}", targets, ref("L0")))
        for i in range(2001):
            stream.write(cell(f"L{i}"))
        stream.write(rec(4))
    expected = inspect_gds(path)
    assert expected["unique_reference_edges"] == 2_000_000
    assert inspect_gds_native(str(path)) == expected
    with path.open("r+b") as stream:
        stream.seek(-4, 2)
        stream.write(cell("OVER", ref("L2000")) + rec(4))
    for scanner in (inspect_gds, inspect_gds_native):
        with pytest.raises(ValueError, match="unique reference-graph edge limit"):
            scanner(str(path))


def request(path):
    return {"operation": "compare_preflight", "path": str(path)}


def test_comparison_protocol_never_loads_geometry_and_retains_both_inventories(tmp_path, monkeypatch):
    from iris_core import layout_geometry
    def forbidden(*_, **__):
        pytest.fail("scanner comparison must not load/render geometry")
    monkeypatch.setattr(layout_geometry, "read_selected", forbidden)
    monkeypatch.setattr(layout_geometry, "render_coverage", forbidden)
    path = tmp_path / "public.gds"
    path.write_bytes(fixture())
    req = tmp_path / "request.json"
    req.write_text(json.dumps(request(path)))
    journal = Journal(tmp_path / "stages.jsonl")
    try:
        execute(req, journal)
    finally:
        journal.close()
    result = json.loads((tmp_path / "backend-result.json").read_text())
    assert result["scanner_comparison"]["inventories_equal"]
    assert not result["scanner_comparison"]["render_qualified"]
    assert result["scanner_comparison"]["default_scanner"] == "native"
    assert (tmp_path / "native-inventory.json").read_bytes() == (tmp_path / "python-inventory.json").read_bytes()
    assert set(result["stage_seconds"]) == {"input_hash", "native_preflight", "python_preflight"}
    for extra in ({"layers": [[1, 0]]}, {"extra": True}, {"path": 42}):
        with pytest.raises(ValueError):
            validate_request({**request(path), **extra})


def test_supervised_compare_completion_failure_cancel_timeout(tmp_path, monkeypatch):
    from iris_core import layout_process
    path = tmp_path / "public.gds"
    path.write_bytes(fixture())
    work = tmp_path / "complete"
    work.mkdir()
    result = run_backend(request(path), work)
    assert result["result"]["scanner_comparison"]["inventories_equal"]
    assert result["resources"]["backend_job_membership_verified"]
    assert result["resources"]["deadline_s"] == 900
    for mode in ("cancel", "parser", "timeout"):
        work = tmp_path / mode
        work.mkdir()
        if mode == "timeout":
            monkeypatch.setattr(layout_process, "RENDER_TIMEOUT_S", .01)
        if mode == "parser":
            path.write_bytes(library(cell("A", ref("MISSING"))))
        def check(mode=mode, work=work):
            if mode == "cancel" and (work / "stages.jsonl").exists():
                raise InterruptedError("test cancellation")
        with pytest.raises((InterruptedError, ValueError)):
            run_backend(request(path), work, cancel_check=check)
        state = json.loads((work / "supervisor-result.json").read_text())
        assert state["status"] == ("cancelled" if mode == "cancel" else "failed")
        assert not (work / "backend-result.json").exists()
        if mode != "timeout":
            assert state["backend_job_membership_verified"]
            events = [json.loads(s) for s in (work / "stages.jsonl").read_text().splitlines()]
            if mode == "parser":
                assert any(e["stage"] == "native_preflight" and e["event"] == "failed" for e in events)
            else:
                # Cancellation is requested on file creation, which precedes the first
                # Journal.emit/flush. An empty journal is valid at that exact boundary;
                # the supervisor must still retain the verified-job cancellation receipt.
                assert state["error"] == "InterruptedError: test cancellation"


@pytest.mark.parametrize("failure", ["mismatch", "python_failure"])
def test_comparison_retains_candidate_on_oracle_failure(tmp_path, monkeypatch, failure):
    from iris_core import gds_preflight_compare
    path = tmp_path / "public.gds"
    path.write_bytes(fixture())
    def oracle(*args, **kwargs):
        if failure == "python_failure":
            raise ValueError("injected oracle failure")
        result = inspect_gds(*args, **kwargs)
        result["cell_count"] += 1
        return result
    monkeypatch.setattr(gds_preflight_compare, "inspect_gds", oracle)
    journal = Journal(tmp_path / "stages.jsonl")
    try:
        with pytest.raises(ValueError, match="oracle failure|inventory mismatch"):
            gds_preflight_compare.compare_preflight(str(path), tmp_path, journal, lambda *_: None)
    finally:
        journal.close()
    assert (tmp_path / "native-inventory.json").is_file()
    assert not (tmp_path / "backend-result.json").exists()
    if failure == "mismatch":
        assert (tmp_path / "python-inventory.json").is_file()
        assert not json.loads((tmp_path / "scanner-comparison.json").read_text())["scanner_gate_passed"]
    else:
        events = [json.loads(s) for s in journal.path.read_text().splitlines()]
        assert events[-1]["event"] == "failed" and events[-1]["stage"] == "python_preflight"
