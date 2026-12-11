"""Public synthetic recovery, protocol and retained-failure checks."""

from __future__ import annotations

import json

import gdstk
import numpy as np
import pytest

from iris_core import layout_geometry as geometry
from iris_core.gds_preflight import inspect_gds
from iris_core.layout_backend import validate_request
from iris_core.layout_diagnostics import Journal
from iris_core.layout_process import run_backend


def fixture(tmp_path):
    leaf, top = gdstk.Cell("LEAF"), gdstk.Cell("TOP")
    ring = gdstk.boolean(gdstk.rectangle((0, 0), (2, 2)), gdstk.rectangle((.5, .5), (1.5, 1.5)), "not")
    leaf.add(*[gdstk.Polygon(p.points, layer=1) for p in ring])
    top.add(gdstk.Reference(leaf, (-2, -2), columns=17, rows=17, spacing=(4, 4)))
    top.add(gdstk.rectangle((7.25, -2), (7.75, 65), layer=2))
    top.add(gdstk.rectangle((-2, 15.5), (65, 16.5), layer=2))
    top.add(gdstk.rectangle((31.5, 30.5), (32.5, 33.5), layer=2))
    path = tmp_path / "fixture.gds"
    gdstk.Library().add(leaf, top).write_gds(path)
    return path


def loaded(path):
    layout, _ = geometry.read_selected(path, [[1, 0], [2, 0]], inspect_gds(path))
    top = layout.cell("TOP")
    grid = geometry.grid_for(layout, top, [[1, 0], [2, 0]], 1, [-2, -2, 65, 65])
    return layout, top, grid


def test_adaptive_matches_untiled_holes_overlap_hierarchy_and_edges(tmp_path, monkeypatch):
    path = fixture(tmp_path)
    layout, top, grid = loaded(path)
    monkeypatch.setattr(geometry, "TILE_PIXELS", 128)
    untiled, _ = geometry.render_coverage(layout, top, [[1, 0], [2, 0]], grid)
    monkeypatch.setattr(geometry, "TILE_PIXELS", 64)
    monkeypatch.setattr(geometry, "MAX_TILE_SHAPES", 12)
    journal = Journal(tmp_path / "adaptive.jsonl")
    try:
        adaptive, complete = geometry.render_coverage(layout, top, [[1, 0], [2, 0]], grid, journal=journal)
    finally:
        journal.close()
    for a, b in zip(untiled, adaptive, strict=True):
        np.testing.assert_array_equal(a, b)
    assert complete["maximum_depth"] == 3
    assert complete["subdivisions"] > 0
    assert complete["covered_pixels"] == 67**2
    records = [json.loads(s) for s in journal.path.read_text().splitlines()]
    assert any(r["event"] == "subdivide" for r in records)
    assert all("memory" in r for r in records)
    assert any(r.get("shape_count") == 13 and r["count_exact"] is False for r in records)


@pytest.mark.parametrize("angle,mirror", [(0, False), (90, True), (30, True)])
def test_rotated_boundaries_match_untiled(tmp_path, monkeypatch, angle, mirror):
    import math

    leaf, top = gdstk.Cell("LEAF"), gdstk.Cell("TOP")
    leaf.add(gdstk.Polygon([(0, 0), (52, 17), (9, 45)], layer=1))
    top.add(gdstk.Reference(leaf, (5, 20), rotation=math.radians(angle), magnification=1.3, x_reflection=mirror))
    path = tmp_path / "transforms.gds"
    gdstk.Library().add(leaf, top).write_gds(path)
    layout, _ = geometry.read_selected(path, [[1, 0]], inspect_gds(path))
    top = layout.cell("TOP")
    grid = geometry.grid_for(layout, top, [[1, 0]], .5, [-70, -70, 90, 90])
    monkeypatch.setattr(geometry, "TILE_PIXELS", 512)
    whole, _ = geometry.render_coverage(layout, top, [[1, 0]], grid)
    monkeypatch.setattr(geometry, "TILE_PIXELS", 8)
    tiled, _ = geometry.render_coverage(layout, top, [[1, 0]], grid)
    np.testing.assert_array_equal(whole, tiled)


def test_minimum_tile_failure_is_precise_and_persistent(tmp_path, monkeypatch):
    path = fixture(tmp_path)
    layout, top, grid = loaded(path)
    monkeypatch.setattr(geometry, "MAX_TILE_SHAPES", 1)
    journal = Journal(tmp_path / "failed.jsonl")
    try:
        with pytest.raises(ValueError, match="minimum subdivision.*extent_um.*depth.*counts_lower_bounds"):
            geometry.render_coverage(layout, top, [[1, 0], [2, 0]], grid, journal=journal)
    finally:
        journal.close()
    records = [json.loads(s) for s in journal.path.read_text().splitlines()]
    assert any(r.get("depth") == 3 and r.get("count_exact") is False for r in records)
    assert records[-1]["event"] == "failed"


def request(path):
    return {"operation": "render", "path": str(path), "cell": "TOP", "layers": [[1, 0], [2, 0]],
            "pitch_um": 1, "extent_um": None}


def test_regional_protocol_oracle_and_retained_cancellation(tmp_path):
    path = fixture(tmp_path)
    req = request(path)
    req.update(operation="qualify_regions", regions=[{"name": "small", "extent_um": [0, 0, 16, 16]}])
    work = tmp_path / "regions"
    work.mkdir()
    result = run_backend(req, work)
    region = result["result"]["regions"][0]
    assert region["independent_check"]["passed"]
    assert region["independent_check"]["sample_count"] == 48
    assert (work / "supervisor-result.json").is_file()
    assert (work / "small" / "region-result.json").is_file()
    cancelled = tmp_path / "cancelled"
    cancelled.mkdir()
    def check():
        if (cancelled / "stages.jsonl").exists():
            raise InterruptedError("cancel after journal creation")
    with pytest.raises(InterruptedError):
        run_backend(req, cancelled, cancel_check=check)
    state = json.loads((cancelled / "supervisor-result.json").read_text())
    assert state["status"] == "cancelled" and state["backend_job_membership_verified"]
    assert (cancelled / "stages.jsonl").stat().st_size > 0
    with pytest.raises(ValueError, match="fresh empty"):
        run_backend(req, cancelled)


def test_timeout_retains_budget_and_failure_diagnostics(tmp_path, monkeypatch):
    from iris_core import layout_process

    path = fixture(tmp_path)
    work = tmp_path / "timeout"
    work.mkdir()
    monkeypatch.setattr(layout_process, "RENDER_TIMEOUT_S", .01)
    with pytest.raises(ValueError, match="limit"):
        run_backend(request(path), work)
    state = json.loads((work / "supervisor-result.json").read_text())
    assert state["status"] == "failed" and state["deadline_s"] == .01
    assert (work / "supervisor-memory.jsonl").exists()


@pytest.mark.parametrize("change", [{"extra": 1}, {"pitch_um": float("nan")}, {"layers": [[True, 0]]},
                                    {"layers": [[1, 0], [1, 0]]}, {"extent_um": [0, 0, 0, 1]}])
def test_request_rejects_invalid_values(tmp_path, change):
    req = request(tmp_path / "unused.gds")
    req.update(change)
    with pytest.raises(ValueError):
        validate_request(req)


def test_journal_failed_native_stage_is_retained(tmp_path):
    journal = Journal(tmp_path / "stage.jsonl")
    try:
        with pytest.raises(ValueError, match="native failure"), journal.stage("union", layer=[31, 0], depth=2):
            raise ValueError("native failure")
    finally:
        journal.close()
    entries = [json.loads(s) for s in journal.path.read_text().splitlines()]
    assert [s["event"] for s in entries] == ["start", "failed"]
    assert entries[-1]["duration_s"] >= 0 and entries[-1]["depth"] == 2


def test_parser_failure_retains_preflight_and_supervisor_evidence(tmp_path):
    path = tmp_path / "malformed.gds"
    path.write_bytes(b"\x00\x06\x00\x02")
    work = tmp_path / "parser"
    work.mkdir()
    with pytest.raises(ValueError, match="backend failed"):
        run_backend(request(path), work)
    entries = [json.loads(s) for s in (work / "stages.jsonl").read_text().splitlines()]
    assert any(s["stage"] == "preflight" and s["event"] == "failed" for s in entries)
    state = json.loads((work / "supervisor-result.json").read_text())
    assert state["status"] == "failed" and state["backend_job_membership_verified"]
    assert not (work / "backend-result.json").exists()


def test_startup_refusal_retains_evidence(tmp_path, monkeypatch):
    from iris_core import layout_process

    def fail(*args, **kwargs):
        raise OSError("test executable refusal")
    monkeypatch.setattr(layout_process.subprocess, "Popen", fail)
    with pytest.raises(OSError, match="executable refusal"):
        run_backend(request(tmp_path / "unused.gds"), tmp_path)
    state = json.loads((tmp_path / "supervisor-result.json").read_text())
    assert state["status"] == "failed" and not state["backend_job_membership_verified"]
