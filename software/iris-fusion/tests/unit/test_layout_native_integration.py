"""IRIS-051 integration, failure retention and unchanged geometry; public data only."""
from __future__ import annotations

import hashlib
import json
import math

import gdstk
import iris_native
import pytest

from iris_core import gds_preflight, layout_geometry
from iris_core.layout_backend import execute
from iris_core.layout_diagnostics import Journal
from iris_core.layout_preflight import native_preflight
from iris_core.layout_process import run_backend


def fixture(tmp_path, *, angle=math.pi/2):
    path = tmp_path / "synthetic.gds"
    leaf, top = gdstk.Cell("LEAF"), gdstk.Cell("TOP")
    for a, b in [((0, 0), (12, 3)), ((0, 9), (12, 12)), ((0, 0), (3, 12)), ((9, 0), (12, 12))]:
        leaf.add(gdstk.rectangle(a, b, layer=1))
    leaf.add(gdstk.Polygon([(0, 0), (15, 2), (8, 13)], layer=2))
    leaf.add(gdstk.FlexPath([(1, 1), (10, 8)], .5, ends=(.2, .4), simple_path=True, layer=2))
    top.add(gdstk.Reference(leaf, (-8, 4), rotation=angle, magnification=1.3,
                            x_reflection=True, columns=2, rows=2, spacing=(20, 20)))
    gdstk.Library().add(leaf, top).write_gds(path)
    return path


def request(path, operation="profile_regions"):
    req = {"operation": operation, "path": str(path), "cell": "TOP", "layers": [[1, 0], [2, 0]],
           "pitch_um": 1, "extent_um": [-32, -32, 64, 64]}
    if operation in ("qualify_regions", "profile_regions"):
        req["regions"] = [{"name": "full_tile", "extent_um": [-32, -32, 32, 32]},
                          {"name": "partial_edge", "extent_um": [32, 32, 39, 66]}]
    return req


def direct(req, work):
    work.mkdir()
    path = work / "request.json"
    path.write_text(json.dumps(req), encoding="utf-8")
    journal = Journal(work / "stages.jsonl")
    try:
        execute(path, journal)
    finally:
        journal.close()
    return json.loads((work / "backend-result.json").read_text())


def forbidden(*_, **__):
    pytest.fail("unexpected oracle fallback or geometry loading")


@pytest.mark.parametrize("operation", ["inspect", "render", "qualify_regions", "profile_regions"])
def test_production_routes_select_native_and_save_inventory(tmp_path, monkeypatch, operation):
    path = fixture(tmp_path)
    expected = gds_preflight.inspect_gds(path)
    monkeypatch.setattr(gds_preflight, "inspect_gds", forbidden)
    work = tmp_path / operation
    result = direct(request(path, operation), work)
    assert result["inventory"] == expected
    assert result["scanner"]["implementation"] == "iris_native.inspect_gds_native"
    saved = (work / "preflight-inventory.json").read_bytes()
    assert hashlib.sha256(saved).hexdigest() == result["scanner"]["inventory_sha256"]
    assert json.loads(saved) == expected
    events = [json.loads(s) for s in (work / "stages.jsonl").read_text().splitlines()]
    saved_event = next(e for e in events if e["stage"] == "preflight" and e["event"] == "saved")
    if operation != "inspect":
        loading = next(e for e in events if e["stage"] == "loading")
        assert saved_event["sequence"] < loading["sequence"]
    if operation in ("qualify_regions", "profile_regions"):
        rows = [json.loads(s) for s in (work / "regional-results.jsonl").read_text().splitlines()]
        assert len(rows) == 2 and all(r["render_complete"] and r["area_check_passed"] for r in rows)
        assert (rows[1]["grid"]["width"], rows[1]["grid"]["height"]) == (7, 34)


def test_native_and_python_fed_geometry_are_byte_identical(tmp_path, monkeypatch):
    path = fixture(tmp_path)
    req = request(path)
    candidate = direct(req, tmp_path / "native")
    def oracle(source, *, cancel_check=None, progress=None):
        return gds_preflight.inspect_gds(source, cancel_check=cancel_check, progress=progress)
    monkeypatch.setattr(iris_native, "inspect_gds_native", oracle)
    reference = direct(req, tmp_path / "python")
    assert candidate["inventory"] == reference["inventory"]
    for a, b in zip(candidate["regions"], reference["regions"], strict=True):
        assert a["grid"] == b["grid"] and a["independent_check"] == b["independent_check"]
        for asset in a["assets"]:
            assert (tmp_path / "native" / a["name"] / asset).read_bytes() == (tmp_path / "python" / b["name"] / asset).read_bytes()


@pytest.mark.parametrize("failure", ["missing_extension", "native_parser"])
def test_native_failure_never_falls_back_or_loads_geometry(tmp_path, monkeypatch, failure):
    path = fixture(tmp_path)
    monkeypatch.setattr(gds_preflight, "inspect_gds", forbidden)
    monkeypatch.setattr(layout_geometry, "read_selected", forbidden)
    if failure == "missing_extension":
        monkeypatch.delattr(iris_native, "inspect_gds_native")
        error = "qualified native GDS scanner is unavailable"
    else:
        def fail(*_, **__):
            raise ValueError("unsupported synthetic native record")
        monkeypatch.setattr(iris_native, "inspect_gds_native", fail)
        error = "unsupported synthetic native record"
    work = tmp_path / "failed"
    with pytest.raises((ValueError, RuntimeError), match=error):
        direct(request(path), work)
    assert not (work / "backend-result.json").exists()
    assert not (work / "preflight-inventory.json").exists()
    events = [json.loads(s) for s in (work / "stages.jsonl").read_text().splitlines()]
    assert any(e["event"] == "failed" and e["stage"] == "preflight" for e in events)


def test_native_callback_cancellation_retains_failed_stage(tmp_path):
    path = fixture(tmp_path)
    journal = Journal(tmp_path / "stages.jsonl")
    def cancel():
        raise InterruptedError("cancel native preflight")
    try:
        with pytest.raises(InterruptedError, match="cancel native preflight"):
            native_preflight(str(path), tmp_path, journal, lambda *_: None, cancel_check=cancel)
    finally:
        journal.close()
    assert not (tmp_path / "preflight-inventory.json").exists()
    assert json.loads(journal.path.read_text().splitlines()[-1])["event"] == "failed"


@pytest.mark.parametrize("when", ["preflight", "after_load"])
def test_input_change_rejects_result_and_stale_inventory_loading(tmp_path, monkeypatch, when):
    path = fixture(tmp_path)
    original_native = iris_native.inspect_gds_native
    original_load = layout_geometry.read_selected
    def change():
        data = bytearray(path.read_bytes())
        data[5] ^= 1  # change only synthetic HEADER version, same file length
        path.write_bytes(data)
    if when == "preflight":
        def scan(*args, **kwargs):
            inventory = original_native(*args, **kwargs)
            change()
            return inventory
        monkeypatch.setattr(iris_native, "inspect_gds_native", scan)
        monkeypatch.setattr(layout_geometry, "read_selected", forbidden)
    else:
        def load(*args, **kwargs):
            result = original_load(*args, **kwargs)
            change()
            return result
        monkeypatch.setattr(layout_geometry, "read_selected", load)
    work = tmp_path / "changed"
    with pytest.raises(ValueError, match="original GDS changed"):
        direct(request(path), work)
    assert (work / "preflight-inventory.json").is_file()
    assert not (work / "backend-result.json").exists()
    events = [json.loads(s) for s in (work / "stages.jsonl").read_text().splitlines()]
    assert events[-1]["event"] == "failed" and events[-1]["stage"] == "input_hash"


def test_later_native_failure_preserves_previous_region_outcome(tmp_path, monkeypatch):
    path = fixture(tmp_path)
    original = layout_geometry.render_coverage
    def render(*args, **kwargs):
        if kwargs["case"] == "partial_edge":
            raise RuntimeError("synthetic native failure on second region")
        return original(*args, **kwargs)
    monkeypatch.setattr(layout_geometry, "render_coverage", render)
    work = tmp_path / "failed"
    with pytest.raises(RuntimeError, match="second region"):
        direct(request(path), work)
    rows = [json.loads(s) for s in (work / "regional-results.jsonl").read_text().splitlines()]
    assert len(rows) == 1 and rows[0]["name"] == "full_tile" and rows[0]["area_check_passed"]
    assert (work / "full_tile/region-result.json").is_file()
    assert not (work / "backend-result.json").exists()


def test_shape_limit_failure_is_not_a_complete_region(tmp_path, monkeypatch):
    path = fixture(tmp_path)
    req = request(path)
    req["regions"][1]["extent_um"] = [128, 128, 135, 162]  # empty control, same partial grid dimensions
    monkeypatch.setattr(layout_geometry, "MAX_TILE_SHAPES", 1)
    work = tmp_path / "shape_failure"
    result = direct(req, work)
    rows = [json.loads(s) for s in (work / "regional-results.jsonl").read_text().splitlines()]
    assert not result["qualified"] and len(rows) == 2
    assert not rows[0]["render_complete"] and not rows[0]["assets"] and "minimum subdivision" in rows[0]["error"]
    assert rows[1]["render_complete"] and rows[1]["area_check_passed"]


def test_supervised_native_inspection_identity_and_membership(tmp_path):
    path = fixture(tmp_path)
    work = tmp_path / "supervised"
    work.mkdir()
    result = run_backend(request(path, "inspect"), work)
    assert result["result"]["scanner"]["implementation"] == "iris_native.inspect_gds_native"
    assert result["resources"]["backend_job_membership_verified"]
    assert result["resources"]["peak_backend_job_private_bytes"] < result["resources"]["backend_job_cap_bytes"]
    assert not list(work.glob("*.png"))


def test_off_grid_array_refusal_is_preserved(tmp_path):
    # The original 30-degree integration fixture creates off-grid AREF vectors.
    # KLayout splits those arrays and fails the existing stored-instance count check.
    # Native/Python inventories still agree; do not weaken the guard to accept it.
    path = fixture(tmp_path, angle=math.pi/6)
    assert iris_native.inspect_gds_native(str(path)) == gds_preflight.inspect_gds(path)
    work = tmp_path / "off_grid"
    with pytest.raises(ValueError, match="reference count disagrees"):
        direct(request(path), work)
    assert (work / "preflight-inventory.json").is_file()
    assert not (work / "backend-result.json").exists()
