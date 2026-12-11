"""Public synthetic geometry only. GDSTK supplies an independent bounded oracle."""

from __future__ import annotations

import math
import struct

import gdstk
import numpy as np
import pytest

from iris_core.gds_preflight import inspect_gds, real8
from iris_core.layout_geometry import grid_for, read_selected, render_coverage


def save(tmp_path, *cells, unit=1e-6, precision=1e-9):
    lib = gdstk.Library(unit=unit, precision=precision)
    lib.add(*cells)
    path = tmp_path / "synthetic.gds"
    lib.write_gds(path)
    return path


def raster(path, pairs, pitch=1, extent=None, cell="TOP"):
    inv = inspect_gds(path)
    layout, counts = read_selected(path, pairs, inv)
    top = layout.cell(cell)
    grid = grid_for(layout, top, pairs, pitch, extent)
    masks, complete = render_coverage(layout, top, pairs, grid)
    return masks, grid, complete, counts


def test_area_union_and_negative_coordinates(tmp_path):
    top = gdstk.Cell("TOP")
    top.add(gdstk.rectangle((-1, -1), (.5, 1), layer=1), gdstk.rectangle((-.5, -1), (1, 1), layer=2))
    masks, grid, complete, counts = raster(save(tmp_path, top), [[1, 0], [2, 0]])
    np.testing.assert_array_equal(masks[0], [[255, 128], [255, 128]])
    np.testing.assert_array_equal(masks[1], [[128, 255], [128, 255]])
    np.testing.assert_array_equal(masks[2], [[255, 255], [255, 255]])
    assert grid["pixel_center_to_design_um"] == [[1, 0, -.5], [0, -1, .5]]
    assert complete["completed_tiles"] == complete["expected_tiles"] == 1
    assert counts["stored_layer_shapes"] == [1, 1]


def test_overlaps_and_hole_do_not_double_count(tmp_path):
    # Rectangles enclosing a central hole, with intentionally duplicated overlap.
    top = gdstk.Cell("TOP")
    for a, b in [((0, 0), (3, 1)), ((0, 2), (3, 3)), ((0, 0), (1, 3)), ((2, 0), (3, 3)), ((0, 0), (1, 1))]:
        top.add(gdstk.rectangle(a, b, layer=1))
    masks, *_ = raster(save(tmp_path, top), [[1, 0]])
    np.testing.assert_array_equal(masks[0], [[255, 255, 255], [255, 0, 255], [255, 255, 255]])


@pytest.mark.parametrize("ending", ["flush", "round", "extended", (.25, .75)])
def test_path_ends_against_independent_area_oracle(tmp_path, ending):
    top = gdstk.Cell("TOP")
    top.add(gdstk.FlexPath([(0, 0), (3, 0), (3, 2)], .5, ends=ending, simple_path=True, layer=1))
    path = save(tmp_path, top)
    masks, grid, *_ = raster(path, [[1, 0]], .5, [-1, -1, 4, 3])
    independent = gdstk.read_gds(path).top_level()[0].get_polygons()
    x0, y0, _, _ = grid["extent_dbu"]
    p = grid["pitch_dbu"] * grid["dbu_um"]
    errors = []
    for row in range(grid["height"]):
        for col in range(grid["width"]):
            x = x0 * grid["dbu_um"] + col*p
            y = y0 * grid["dbu_um"] + (grid["height"]-1-row)*p
            pieces = gdstk.boolean(independent, gdstk.rectangle((x, y), (x+p, y+p)), "and", precision=.001)
            expected = sum(p.area() for p in pieces) / (p*p) * 255
            errors.append(abs(int(masks[0][row, col]) - expected))
    # Two independent polygon approximations to round caps differ within two coverage codes at this grid.
    assert max(errors) <= 2 if ending == "round" else max(errors) <= 1


@pytest.mark.parametrize("angle,mirror", [(0, False), (90, True), (180, False), (270, True), (30, True)])
def test_nested_arrays_relative_transform_oracle(tmp_path, angle, mirror):
    leaf, middle, top = (gdstk.Cell(n) for n in ("LEAF", "MID", "TOP"))
    leaf.add(gdstk.rectangle((0, 0), (.4, .8), layer=2, datatype=5))
    middle.add(gdstk.Reference(leaf, (-1, .5), rotation=math.radians(angle), magnification=2,
                              x_reflection=mirror, columns=3, rows=2, spacing=(1.5, 2)))
    top.add(gdstk.Reference(middle, (0, 0), rotation=math.pi/2, x_reflection=True))
    path = save(tmp_path, leaf, middle, top)
    masks, grid, *_ = raster(path, [[2, 5]], .25)
    polys = gdstk.read_gds(path).top_level()[0].get_polygons()
    # Whole area checks replication/relative transforms; non-right rotations quantize to the database grid.
    observed_area = masks[0].sum() / 255 * .25**2
    exact_area = sum(p.area() for p in gdstk.boolean(polys, [], "or", precision=.001))
    assert abs(observed_area - exact_area) < .02
    # Compare asymmetric spatial samples, not only area (a misplaced/reflected shape can have equal area).
    x0, y0, _, _ = grid["extent_dbu"]
    for row in range(0, grid["height"], 3):
        for col in range(0, grid["width"], 3):
            x, y = x0*.001+col*.25, y0*.001+(grid["height"]-1-row)*.25
            pieces = gdstk.boolean(polys, gdstk.rectangle((x, y), (x+.25, y+.25)), "and", precision=.001)
            value = sum(p.area() for p in pieces) / .25**2 * 255
            assert abs(int(masks[0][row, col])-value) <= 3


def test_grid_units_and_tile_boundaries(tmp_path):
    top = gdstk.Cell("TOP")
    top.add(gdstk.rectangle((0, 0), (130, 1.5), layer=1))
    # User unit is 2 micrometers; database precision remains a nanometer.
    masks, grid, complete, *_ = raster(save(tmp_path, top, unit=2e-6), [[1, 0]], 1)
    assert grid["width"] == 260 and grid["height"] == 3
    assert complete["completed_tiles"] == 5
    assert np.all(masks[0] == 255)


@pytest.mark.parametrize("bad", ["cycle", "missing", "negative_width", "absolute_strans", "unknown_record", "truncated"])
def test_preflight_refuses_unqualified_or_incomplete_geometry(tmp_path, bad):
    top = gdstk.Cell("TOP")
    leaf = gdstk.Cell("LEAF")
    leaf.add(gdstk.FlexPath([(0, 0), (1, 0)], .2, simple_path=True, layer=1))
    top.add(gdstk.Reference(leaf, x_reflection=True))
    if bad == "cycle":
        leaf.add(gdstk.Reference(top))
    path = save(tmp_path, top, *([] if bad == "missing" else [leaf]))
    data = bytearray(path.read_bytes())
    if bad in ("negative_width", "absolute_strans", "unknown_record"):
        offset = 0
        while offset < len(data):
            length, kind, _ = struct.unpack_from(">HBB", data, offset)
            if bad == "negative_width" and kind == 15:
                struct.pack_into(">i", data, offset+4, -200)
                break
            if bad == "absolute_strans" and kind == 26:
                struct.pack_into(">H", data, offset+4, 0x8004)
                break
            if bad == "unknown_record" and kind == 9:
                data[offset+2] = 99
                break
            offset += length
    if bad == "truncated":
        data = data[:-2]
    path.write_bytes(data)
    with pytest.raises(ValueError):
        inspect_gds(path)


def test_diamond_dag_and_real_encoding(tmp_path):
    a, b, c, d = (gdstk.Cell(n) for n in ("A", "B", "C", "D"))
    a.add(gdstk.Reference(b), gdstk.Reference(c))
    b.add(gdstk.Reference(d))
    c.add(gdstk.Reference(d))
    d.add(gdstk.rectangle((0, 0), (1, 1)))
    inv = inspect_gds(save(tmp_path, a, b, c, d))
    assert inv["max_hierarchy_depth"] == 3
    assert real8(bytes.fromhex("4110000000000000")) == 1


def test_invalid_pitch_or_excessive_grid(tmp_path):
    top = gdstk.Cell("TOP").add(gdstk.rectangle((0, 0), (10, 10), layer=1))
    path = save(tmp_path, top)
    for pitch in [.0005, .001]:
        with pytest.raises(ValueError):
            raster(path, [[1, 0]], pitch)


def test_bounded_backend_success_and_cancellation(tmp_path):
    from iris_core.layout_process import run_backend

    path = save(tmp_path, gdstk.Cell("TOP").add(gdstk.rectangle((0, 0), (1, 1), layer=1)))
    request = {"operation": "render", "path": str(path), "cell": "TOP", "layers": [[1, 0]],
               "pitch_um": .5, "extent_um": None}
    work = tmp_path / "work"
    work.mkdir()
    result = run_backend(request, work)
    assert result["result"]["completeness"]["complete"]
    assert result["resources"]["peak_backend_job_private_bytes"] > 0
    assert result["resources"]["peak_backend_job_private_bytes"] < result["resources"]["backend_job_cap_bytes"]
    assert result["resources"]["backend_job_membership_verified"] is True
    cancelled = tmp_path / "cancelled"
    cancelled.mkdir()
    def cancel():
        raise InterruptedError("test cancellation")
    with pytest.raises(InterruptedError, match="test cancellation"):
        run_backend(request, cancelled, cancel_check=cancel)
    assert not (cancelled / "backend-result.json").exists()


def test_memory_preflight_refuses_before_start(tmp_path, monkeypatch):
    from iris_core import runtime
    from iris_core.layout_process import run_backend

    monkeypatch.setattr(runtime, "memory_cap", lambda: 400 * 2**20)
    with pytest.raises(ValueError, match="insufficient available memory"):
        run_backend({"operation": "inspect"}, tmp_path)
    assert not (tmp_path / "backend-request.json").exists()


def test_job_covers_preexisting_venv_interpreter():
    import subprocess
    import sys

    from iris_core.layout_process import MemoryJob

    # Force the venv child to exist before job creation; do not rely on startup timing.
    code = ("import os,sys; print(os.getpid(),flush=True); sys.stdin.readline(); "
            "allocation=bytearray(32*2**20); print('allocated',flush=True); sys.stdin.readline()")
    process = subprocess.Popen([sys.executable, "-c", code], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    job = None
    try:
        interpreter = int(process.stdout.readline())
        job = MemoryJob(None, 256 * 2**20)
        job.include(interpreter)
        process.stdin.write("GO\n")
        process.stdin.flush()
        assert process.stdout.readline().strip() == "allocated"
        assert job.peak() >= 32 * 2**20  # proves the actual allocation is accounted, not only the tiny launcher
        job.close()
        # The child is blocked on a second read and stdin is still open. Job close must end it;
        # Windows can report exit code zero for JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE.
        process.wait(timeout=10)
    finally:
        if job:
            job.close()
        process.stdin.close()
        if process.poll() is None:
            process.kill()
        process.wait(timeout=10)
        process.stdout.close()


def test_shape_limit_refuses_instead_of_publishing_partial_geometry(tmp_path, monkeypatch):
    from iris_core import layout_geometry

    top = gdstk.Cell("TOP")
    for i in range(4):
        top.add(gdstk.rectangle((i, 0), (i+1, 1), layer=1))
    path = save(tmp_path, top)
    monkeypatch.setattr(layout_geometry, "MAX_TILE_SHAPES", 3)
    with pytest.raises(ValueError, match="shape limit"):
        raster(path, [[1, 0]])
