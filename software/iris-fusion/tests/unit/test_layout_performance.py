"""Exactness gates for the one experimental hierarchical rendering candidate."""
from __future__ import annotations

import json
import math

import gdstk
import numpy as np
import pytest

from iris_core import layout_geometry as geometry
from iris_core.gds_preflight import inspect_gds
from iris_core.layout_diagnostics import Journal


def load(path, pairs, extent, pitch=1):
    layout, _ = geometry.read_selected(path, pairs, inspect_gds(path))
    cell = layout.cell("TOP")
    return layout, cell, geometry.grid_for(layout, cell, pairs, pitch, extent)


@pytest.mark.parametrize("angle,mirror,scale", [(0, False, 1), (90, True, 2), (30, True, 1.3), (270, False, .7)])
@pytest.mark.parametrize("ending", ["flush", "round", "extended", (.25, .75)])
def test_profile_exact_hierarchy_transforms_paths_overlaps_and_holes(tmp_path, angle, mirror, scale, ending):
    leaf, mid, top = (gdstk.Cell(n) for n in ("LEAF", "MID", "TOP"))
    ring = gdstk.boolean(gdstk.rectangle((0, 0), (6, 6)), gdstk.rectangle((1, 1), (5, 5)), "not")
    leaf.add(*[gdstk.Polygon(p.points, layer=1) for p in ring])
    leaf.add(gdstk.Polygon([(0, 0), (11.3, 3.7), (4.3, 13.1)], layer=1))
    leaf.add(gdstk.FlexPath([(1, 2), (9, 2), (9, 6)], .7, ends=ending, simple_path=True, layer=2))
    mid.add(gdstk.Reference(leaf, (1, -1), columns=3, rows=2, spacing=(4.5, 7),
                            rotation=math.radians(angle), magnification=scale, x_reflection=mirror))
    top.add(gdstk.Reference(mid, (-20, 13), rotation=math.pi/2, x_reflection=True))
    top.add(gdstk.Reference(mid, (-17, 15)))
    top.add(gdstk.rectangle((-40, -1), (40, 1), layer=2))
    path = tmp_path / "transforms.gds"
    gdstk.Library().add(leaf, mid, top).write_gds(path)
    pairs = [[1, 0], [2, 0]]
    layout, cell, grid = load(path, pairs, [-45, -45, 45, 45])
    original, _ = geometry.render_coverage(layout, cell, pairs, grid)
    observed, result = geometry.render_coverage(layout, cell, pairs, grid, profile=True)
    np.testing.assert_array_equal(observed, original)
    assert result["complete"] and result["covered_pixels"] == 8100


def test_profile_subdivision_seams_and_empty_layers(tmp_path, monkeypatch):
    leaf, top = gdstk.Cell("LEAF"), gdstk.Cell("TOP")
    leaf.add(gdstk.rectangle((0, 0), (1.5, 1.5), layer=1))
    top.add(gdstk.Reference(leaf, (-2, -2), columns=17, rows=17, spacing=(4, 4)))
    top.add(gdstk.rectangle((100, 100), (101, 101), layer=2))  # absent within this ROI
    top.add(gdstk.rectangle((-2, 15.5), (65, 16.5), layer=1))
    path = tmp_path / "seams.gds"
    gdstk.Library().add(leaf, top).write_gds(path)
    pairs = [[1, 0], [2, 0]]
    layout, cell, grid = load(path, pairs, [-2, -2, 65, 65])
    monkeypatch.setattr(geometry, "TILE_PIXELS", 128)
    original, _ = geometry.render_coverage(layout, cell, pairs, grid)
    monkeypatch.setattr(geometry, "TILE_PIXELS", 64)
    monkeypatch.setattr(geometry, "MAX_TILE_SHAPES", 12)
    journal = Journal(tmp_path / "deep.jsonl")
    try:
        actual, result = geometry.render_coverage(layout, cell, pairs, grid, profile=True, journal=journal)
    finally:
        journal.close()
    np.testing.assert_array_equal(actual, original)
    assert result["maximum_depth"] == 3
    events = [json.loads(line) for line in journal.path.read_text().splitlines()]
    assert any(e["stage"] == "hierarchy_expansion" for e in events)
    assert all(e["random_access"] for e in events if e["stage"] == "hierarchy_expansion" and e["event"] == "end")
    monkeypatch.setattr(geometry, "MAX_TILE_SHAPES", 1)
    with pytest.raises(geometry.TileShapeLimitError, match="minimum subdivision"):
        geometry.render_coverage(layout, cell, pairs, grid, profile=True)


def test_profiled_flat_forces_expansion_before_union(tmp_path):
    top = gdstk.Cell("TOP")
    top.add(gdstk.rectangle((0, 0), (3, 4), layer=1))
    path = tmp_path / "simple.gds"
    gdstk.Library().add(top).write_gds(path)
    layout, cell, grid = load(path, [[1, 0]], [0, 0, 4, 4])
    journal = Journal(tmp_path / "profile.jsonl")
    try:
        geometry.render_coverage(layout, cell, [[1, 0]], grid, profile=True, journal=journal)
    finally:
        journal.close()
    events = [json.loads(line) for line in journal.path.read_text().splitlines()]
    expansion = next(e for e in events if e["stage"] == "hierarchy_expansion" and e["event"] == "end")
    union = next(e for e in events if e["stage"] == "union" and e["event"] == "start")
    assert expansion["random_access"] and expansion["materialized_shapes"] == 1
    assert expansion["sequence"] < union["sequence"] and expansion["duration_s"] > 0



def test_hierarchical_union_is_not_an_exact_flat_replacement():
    # IRIS-049 rejection evidence, not an accepted output tolerance. Same raw geometry,
    # different local-vs-world integer intersection rounding after magnification.
    import klayout.db as db

    layout = db.Layout()
    layout.dbu = .001
    leaf, top = layout.create_cell("LEAF"), layout.create_cell("TOP")
    layer = layout.layer(1, 0)
    leaf.shapes(layer).insert(db.Polygon([db.Point(0, 0), db.Point(9, 3), db.Point(0, 6)]))
    leaf.shapes(layer).insert(db.Box(0, 2, 7, 4))
    top.insert(db.CellInstArray(leaf.cell_index(), db.ICplxTrans(2, 90, False, 0, 0)))
    raw = db.Region(top.begin_shapes_rec(layer))
    raw.flatten()
    store = db.DeepShapeStore()
    store.threads = 1
    store.max_vertex_count = 0
    store.max_area_ratio = 0
    store.reject_odd_polygons = True
    deep = db.Region(top.begin_shapes_rec(layer), store, 0, 0)
    assert (db.Region(list(deep.each())) ^ raw).area() == 0
    flat_merged, deep_merged = raw.merged(), deep.merged()
    assert (flat_merged ^ deep_merged).area() == 4
    box = top.bbox(layer)
    def pixels(region):
        area = np.asarray(region.rasterize(box.p1, db.Vector(2, 2), 6, 9))
        return np.floor(area / 4 * 255 + .5).astype(np.int16)
    difference = pixels(flat_merged) - pixels(deep_merged)
    assert np.count_nonzero(difference) == 4
    assert abs(difference).max() == 95
    # Candidate is not selectable in the production renderer.
    grid = geometry.grid_for(layout, top, [[1, 0]], .002, None)
    with pytest.raises(TypeError, match="strategy"):
        geometry.render_coverage(layout, top, [[1, 0]], grid, strategy="deep")


def test_profile_protocol_retains_checks_and_rejects_candidate(tmp_path):
    from iris_core.layout_backend import validate_request
    from iris_core.layout_process import run_backend

    top = gdstk.Cell("TOP")
    top.add(gdstk.rectangle((0, 0), (3, 4), layer=1))
    path = tmp_path / "protocol.gds"
    gdstk.Library().add(top).write_gds(path)
    request = {"operation": "profile_regions", "path": str(path), "cell": "TOP", "layers": [[1, 0]],
               "pitch_um": 1, "extent_um": None, "regions": [{"name": "sample", "extent_um": [0, 0, 8, 8]}]}
    with pytest.raises(ValueError, match="expected exactly"):
        validate_request({**request, "strategy": "deep"})
    work = tmp_path / "profile"
    work.mkdir()
    result = run_backend(request, work)
    assert result["resources"]["deadline_s"] == 900
    assert result["resources"]["backend_job_membership_verified"]
    assert result["result"]["qualified"]
    assert result["result"]["regions"][0]["completeness"]["profile_expansion"]
    assert result["result"]["stage_seconds"]["hierarchy_expansion"] > 0
    events = [json.loads(line) for line in (work / "stages.jsonl").read_text().splitlines()]
    clock = next(e for e in events if e["stage"] == "clock")
    assert clock["monotonic"] and not clock["adjustable"]
    assert clock["resolution"] < .001
