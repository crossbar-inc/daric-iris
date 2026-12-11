"""Offline reference publication/recovery on public geometry, never private chip data."""

from __future__ import annotations

import builtins
import importlib.util
import math
import shutil
import sys
from pathlib import Path

import gdstk
import numpy as np
import pytest

from iris_core.gds_preflight import inspect_gds
from iris_core.hashing import file_sha256
from iris_core.imageio import atomic_write_bytes, encode_png
from iris_core.layout_backend import validate_request
from iris_core.layout_geometry import grid_for, read_selected, render_coverage
from iris_core.layout_process import OfflineBudget, run_backend
from iris_core.layout_reference_pack import _json, _save, open_reference, publish_reference, validate_grid


def fixture(tmp_path, angle=30, mirror=True, *, rotated_array=False):
    leaf, top = gdstk.Cell("LEAF"), gdstk.Cell("TOP")
    ring = gdstk.boolean(gdstk.rectangle((0, 0), (8, 8)), gdstk.rectangle((2, 2), (6, 6)), "not")
    leaf.add(*[gdstk.Polygon(p.points, layer=1) for p in ring])
    leaf.add(gdstk.Polygon([(0, 0), (9, 3), (2, 9)], layer=2))
    # Arbitrary-angle AREFs are rounded by GDS writers and may be expanded by the
    # parser. Keep their inventory rejection explicit in a separate test.
    array = {"columns": 4, "rows": 5, "spacing": (17, 13)} if angle % 90 == 0 or rotated_array else {}
    top.add(gdstk.Reference(leaf, (-2, 3), rotation=math.radians(angle), magnification=1.3,
                          x_reflection=mirror, **array))
    top.add(gdstk.FlexPath([(-5, 15), (66, 15), (66, 70)], .75, simple_path=True, layer=2))
    top.add(gdstk.rectangle((60, 60), (68, 68), layer=1), gdstk.rectangle((62, 62), (70, 70), layer=1))
    path = tmp_path / "public.gds"
    gdstk.Library().add(leaf, top).write_gds(path)
    return path


def request(path):
    return {"operation": "prepare_offline", "path": str(path), "cell": "TOP", "layers": [[1, 0], [2, 0]],
            "pitch_um": 1, "extent_um": [-6, -6, 75, 77], "resume_directories": []}


def prepared(tmp_path, *, angle=30, mirror=True):
    source = fixture(tmp_path, angle, mirror)
    work = tmp_path / "attempt"
    work.mkdir()
    result = run_backend(request(source), work, offline_budget=OfflineBudget(seconds=120))
    return source, work, result


@pytest.mark.parametrize("angle,mirror", [(0, False), (90, True), (30, True)])
def test_full_reference_equals_exact_renderer_and_reopens_without_geometry(tmp_path, monkeypatch, angle, mirror):
    source, work, result = prepared(tmp_path, angle=angle, mirror=mirror)
    assert result["resources"]["backend_job_membership_verified"]
    assert result["resources"]["deadline_s"] == 120
    assert result["result"]["verification"]["tile_count"] == 4
    inv = inspect_gds(source)
    layout, _ = read_selected(source, [[1, 0], [2, 0]], inv)
    grid = grid_for(layout, layout.cell("TOP"), [[1, 0], [2, 0]], 1, [-6, -6, 75, 77])
    oracle, _ = render_coverage(layout, layout.cell("TOP"), [[1, 0], [2, 0]], grid)
    assert (work / "checkpoint/tiles/tile_000003/tile.json").exists()
    original_import = builtins.__import__
    def forbidden(name, *args, **kwargs):
        if name.startswith(("klayout", "gdstk", "iris_core.layout_geometry", "iris_core.layout_offline")):
            raise AssertionError("reopen must not parse or render geometry")
        return original_import(name, *args, **kwargs)
    monkeypatch.setattr(builtins, "__import__", forbidden)
    manifest, masks = open_reference(work / "reference.ready")
    assert manifest["verification"]["pixel_count_per_mask"] == 81 * 83
    for a, b in zip(masks, oracle, strict=True):
        np.testing.assert_array_equal(a, b)
    assert file_sha256(source) == manifest["identity"]["source"]["sha256"]


def test_cancellation_retains_completed_tiles_and_resume_is_exact(tmp_path):
    source = fixture(tmp_path)
    interrupted = tmp_path / "interrupted"
    interrupted.mkdir()
    def stop(stage, done, total):
        if stage == "Completed checked tiles" and done >= 1:
            raise InterruptedError("public cancellation after a checked tile")
    with pytest.raises(InterruptedError):
        run_backend(request(source), interrupted, progress=stop, offline_budget=OfflineBudget(seconds=120))
    state = _json(interrupted / "supervisor-result.json")
    assert state["status"] == "cancelled" and state["backend_job_membership_verified"]
    first = interrupted / "checkpoint/tiles/tile_000000/tile.json"
    before = file_sha256(first)
    req = request(source)
    req["resume_directories"] = [str(interrupted / "checkpoint")]
    resumed = tmp_path / "resumed"
    resumed.mkdir()
    result = run_backend(req, resumed, offline_budget=OfflineBudget(seconds=120))
    assert result["result"]["preparation"]["resumed_tiles"] >= 1
    assert file_sha256(first) == before
    manifest, masks = open_reference(resumed / "reference.ready")
    layout, _ = read_selected(source, req["layers"], inspect_gds(source))
    expected, _ = render_coverage(layout, layout.cell("TOP"), req["layers"], manifest["identity"]["grid"])
    for a, b in zip(masks, expected, strict=True):
        np.testing.assert_array_equal(a, b)
    assert (interrupted / "tile-diagnostics/tile_000000.jsonl").stat().st_size > 0


@pytest.mark.parametrize("damage", ["missing", "png", "extra", "grid", "sample", "status", "assembled"])
def test_corrupt_or_partial_reference_refused(tmp_path, damage):
    _, work, _ = prepared(tmp_path)
    pack = work / "reference.ready"
    tile = pack / "tiles/tile_000000"
    if damage == "missing":
        (tile / "mask_0.png").rename(tile / "mask_0.missing")
    elif damage == "png":
        (tile / "mask_0.png").write_bytes(b"not a PNG")
    elif damage == "extra":
        data = _json(pack / "manifest.json")
        data["extra"] = 1
        _save(pack / "manifest.json", data)
    elif damage in ("grid", "sample"):
        data = _json(tile / "tile.json")
        if damage == "grid":
            data["grid"]["extent_dbu"][0] += 1
        else:
            data["audit"]["samples"][0]["expected"] = 255
        _save(tile / "tile.json", data)
    elif damage == "status":
        data = _json(pack / "manifest.json")
        data["status"] = "partial"
        _save(pack / "manifest.json", data)
    else:
        data, masks = open_reference(pack)
        masks[0][3, 3] ^= 1
        atomic_write_bytes(pack / "layer_1_0.png", encode_png(masks[0]))
        data["assets"]["layer_1_0.png"] = file_sha256(pack / "layer_1_0.png")
        _save(pack / "manifest.json", data)
    with pytest.raises((ValueError, FileNotFoundError)):
        open_reference(pack)


@pytest.mark.parametrize("field", ["source", "grid", "implementation"])
def test_resume_identity_changes_refused_and_old_data_preserved(tmp_path, field):
    source, work, _ = prepared(tmp_path)
    checkpoint = tmp_path / "altered"
    shutil.copytree(work / "checkpoint", checkpoint)
    identity = _json(checkpoint / "identity.json")
    if field == "source":
        identity["source"]["sha256"] = "f" * 64
    elif field == "grid":
        identity["grid"]["width"] += 1
    else:
        identity["implementation"]["code_sha256"] = "f" * 64
    _save(checkpoint / "identity.json", identity)
    before = file_sha256(checkpoint / "identity.json")
    req = request(source)
    req["resume_directories"] = [str(checkpoint)]
    attempt = tmp_path / "bad_resume"
    attempt.mkdir()
    with pytest.raises(ValueError, match="identity mismatch"):
        run_backend(req, attempt, offline_budget=OfflineBudget(seconds=120))
    assert not (attempt / "reference.ready").exists()
    assert file_sha256(checkpoint / "identity.json") == before


def test_unfinished_tile_cannot_be_published(tmp_path):
    _, work, _ = prepared(tmp_path)
    checkpoint = work / "checkpoint"
    (checkpoint / "tiles/tile_000003").rename(checkpoint / "tiles/tile_000003.partial")
    with pytest.raises(FileNotFoundError):
        publish_reference(checkpoint, tmp_path / "not_published", _json(checkpoint / "identity.json"))
    assert not (tmp_path / "not_published").exists()


@pytest.mark.parametrize("kwargs", [{"seconds": float("nan")}, {"seconds": 43201}, {"stall_seconds": 901},
                                   {"disk_bytes": 2**32}, {"backend_cap_bytes": 2**32}])
def test_offline_budgets_are_not_unbounded(kwargs):
    with pytest.raises(ValueError):
        OfflineBudget(**kwargs).validate()


def test_offline_timeout_and_budget_separation(tmp_path):
    source = fixture(tmp_path)
    with pytest.raises(ValueError, match="explicit separate budget"):
        run_backend(request(source), tmp_path)
    work = tmp_path / "timeout"
    work.mkdir()
    with pytest.raises(ValueError, match="limit"):
        run_backend(request(source), work, offline_budget=OfflineBudget(seconds=.01))
    assert _json(work / "supervisor-result.json")["status"] == "failed"
    assert not (work / "reference.ready").exists()


def test_protocol_and_grid_unknowns_rejected(tmp_path):
    req = request(tmp_path / "none.gds")
    req["resume_directories"] = ["a", "b", "c"]
    with pytest.raises(ValueError):
        validate_request(req)
    with pytest.raises(ValueError):
        validate_grid({"width": 1, "unknown": 2})
    # Duplicate JSON keys cannot hide an unsupported field/version.
    from iris_core.layout_reference_pack import _json
    path = tmp_path / "duplicate.json"
    path.write_text('{"schema":1,"schema":2}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        _json(path)
    path.write_text('{"sample":NaN}', encoding="utf-8")
    with pytest.raises(ValueError, match="nonfinite"):
        _json(path)


@pytest.mark.parametrize("budget", [OfflineBudget(disk_bytes=1024), OfflineBudget(stall_seconds=.01)])
def test_offline_resource_guards_retain_failure_without_publication(tmp_path, budget):
    source = fixture(tmp_path)
    work = tmp_path / "guard"
    work.mkdir()
    with pytest.raises(ValueError, match="disk|stall"):
        run_backend(request(source), work, offline_budget=budget)
    state = _json(work / "supervisor-result.json")
    assert state["status"] == "failed"
    # A completed candidate may survive a final resource refusal. Only the
    # driver can publish it, after the supervisor succeeds (tested below).
    assert not (work / "reference").exists()


@pytest.mark.parametrize("mode", ["complete", "disk", "cancel"])
def test_driver_publishes_only_after_successful_supervision(tmp_path, monkeypatch, mode):
    spec = importlib.util.spec_from_file_location("offline_driver", Path(__file__).parents[2] / "tools/gds_prepare_offline.py")
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    source = fixture(tmp_path)
    config = tmp_path / "config.json"
    output = tmp_path / "publication"
    _save(config, {"request": request(source), "input_sha256": file_sha256(source), "total_seconds": 120,
                   "stall_seconds": 900, "backend_cap_bytes": 2462714675,
                   "disk_bytes": 1024 if mode == "disk" else 2 * 2**30})
    # Synthetic test only: avoid depending on the developer's current Git dirt.
    monkeypatch.setattr(driver.subprocess, "check_output", lambda cmd, **_: (
        "codex/gds-inspection-experiment" if cmd[1] == "branch" else "" if cmd[1] == "status" else "a" * 40))
    monkeypatch.setattr(sys, "argv", ["gds_prepare_offline", "--config", str(config), "--output", str(output)])
    original = driver.run_backend
    def supervised(*args, **kwargs):
        result = original(*args, **kwargs)
        if mode == "cancel":
            (output / "CANCEL").touch()
        return result
    monkeypatch.setattr(driver, "run_backend", supervised)
    if mode == "complete":
        driver.main()
        assert open_reference(output / "reference")[0]["verification"]["tile_count"] == 4
        assert _json(output / "trial-result.json")["status"] == "complete"
    else:
        with pytest.raises((ValueError, InterruptedError)):
            driver.main()
        assert not (output / "reference").exists()
        assert _json(output / "trial-result.json")["status"] == ("failed" if mode == "disk" else "cancelled")
    assert _json(output / "trial-result.json")["input_unchanged"]


def test_parser_inventory_disagreement_stays_an_explicit_failure(tmp_path):
    source = fixture(tmp_path, rotated_array=True)
    # Check the parser/inventory guard independently of subprocess teardown.
    # KLayout also writes a native warning into stdout for this fixture. The
    # supervisor must reject that protocol violation immediately, and can kill
    # the worker before its Python traceback has finished flushing to stderr.
    with pytest.raises(ValueError, match="reference count disagrees"):
        read_selected(source, [[1, 0], [2, 0]], inspect_gds(source))
    work = tmp_path / "unsupported"
    work.mkdir()
    with pytest.raises(ValueError):
        run_backend(request(source), work, offline_budget=OfflineBudget(seconds=120))
    assert not (work / "reference.ready").exists()
    state = _json(work / "supervisor-result.json")
    assert state["status"] == "failed"
    stderr = (work / "backend-stderr.txt").read_text(encoding="utf-8")
    assert ("reference count disagrees" in stderr or
            any("non-JSON backend output" in error and "Warning:" in error for error in state["protocol_errors"]))


def test_stage_progress_is_real_and_rate_limited(tmp_path, monkeypatch):
    from iris_core import layout_offline
    clock, notices = [100.0], []
    monkeypatch.setattr(layout_offline.time, "monotonic", lambda: clock[0])
    journal = layout_offline.PreparationJournal(tmp_path / "events.jsonl", notices.append)
    try:
        journal.emit("start", "tile")
        clock[0] += .5
        journal.emit("start", "geometry_query_count")
        assert notices == ["tile"]
        clock[0] += .6
        journal.emit("end", "geometry_query_count")
        assert notices == ["tile", "geometry_query_count"]
        clock[0] += 1000
        # No event => no timer/heartbeat that could hide stalled native work.
        assert len(notices) == 2
    finally:
        journal.close()
