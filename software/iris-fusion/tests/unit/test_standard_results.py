"""Three automatic visual results, unchanged Medium recipes, both ZIP formats."""
import json

import numpy as np
import pytest

from iris_core import image_bases as bases
from iris_core import processing as processing
from iris_core.hashing import file_sha256
from iris_core.imageio import read_png
from iris_core.package_archive import open_archive, publish_archive
from iris_core.strong_enhancement import StrongConfig, render
from iris_core.verify import verify_run

from .test_package_archive import archive_source  # noqa: F401
from .test_package_verify import _build


def test_exact_three_results_match_previous_medium_recipes_and_reuse(tmp_path):
    root, _ = _build(tmp_path, contiguous_composite=True, extra_files={"provenance/seams.json": b"[]"})
    original = {p: file_sha256(p) for p in root.rglob("*") if p.is_file()}
    results = processing.create_processed_fusion(root)
    assert [bases.result_title(r) for r in results] == [bases.CLEANUP_TITLE, *bases.TITLES.values()]
    assert [r["output"]["path"] for r in results] == [
        "views/Noise & Seam Cleanup.png", "views/Contrast & Sharpen.png", "views/Contrast & Deblur.png"]
    assert len(processing.list_views(root)) == 3
    assert not list((root / "images").glob("*_processed.*"))
    valid = read_png(root / "maps/composite_valid.png") > 0
    cleanup = processing.render_processed(root, "best_region", processing.ProcessParams.preset("strong"))[0]
    light = processing.render_processed(root, "best_region", processing.ProcessParams.preset("gentle"))[0]
    np.testing.assert_array_equal(read_png(root / results[0]["output"]["path"]), cleanup)
    for result, recipe in zip(results[1:], bases.TITLES, strict=True):
        image = read_png(root / result["output"]["path"])
        np.testing.assert_array_equal(image, render(light, valid, StrongConfig(recipe)))
        assert (image[~valid] == 0).all()
        assert result["class"] == "NUMERICAL_VIEW" and result["processing_metadata"]["intermediate"]["retained"] is False
        assert {p["role"] for p in result["parents"]} >= {"source_frame", "parent_image", "source_map"}
    assert verify_run(root)["passed"]
    assert all(file_sha256(p) == h for p, h in original.items())
    saved = {p: (file_sha256(p), p.stat().st_mtime_ns) for p in (root / "views").iterdir()}
    assert processing.create_processed_fusion(root) == results
    assert all((file_sha256(p), p.stat().st_mtime_ns) == h for p, h in saved.items())


@pytest.mark.parametrize("mode", ["full", "compact"])
def test_all_standard_results_are_in_archive_without_dropdown_selection(archive_source, tmp_path, mode):  # noqa: F811
    zip_path = tmp_path / f"{mode}.zip"
    publish_archive(archive_source, zip_path, mode)
    opened = open_archive(zip_path, storage_base=tmp_path / "storage")
    try:
        results = bases.records(opened.root)
        assert [bases.result_title(r) for r in results] == [bases.CLEANUP_TITLE, *bases.TITLES.values()]
        for result in results:
            assert file_sha256(opened.root / result["output"]["path"]) == result["output"]["sha256"]
            assert result["output"]["path"] == f"views/{bases.result_title(result)}.png"
            assert (opened.root / result["output"]["path"]).read_bytes() == (archive_source / result["output"]["path"]).read_bytes()
        if mode == "compact":
            manifest = json.loads((opened.root / "manifest.json").read_text())
            paths = {im["path"] for im in manifest["images"]}
            assert {"images/best_region_source.png", "images/source_region_map.png"} <= paths
            assert {r["output"]["path"] for r in results} <= paths
    finally:
        assert opened.lease.release()


def test_historical_views_are_reused_without_renaming_or_rewriting(tmp_path):
    root, _ = _build(tmp_path, contiguous_composite=True, extra_files={"provenance/seams.json": b"[]"})
    legacy = processing.create_processed_fusion(root, ("gentle", "strong"))
    before = {p: (file_sha256(p), p.stat().st_mtime_ns) for p in root.rglob("*") if p.is_file()}
    results = processing.create_processed_fusion(root)
    assert results[0] == legacy[1]
    assert all((file_sha256(p), p.stat().st_mtime_ns) == h for p, h in before.items())
    assert verify_run(root)["passed"]


def test_friendly_filename_does_not_replace_a_different_saved_image(tmp_path):
    path = tmp_path / "views" / "Contrast & Sharpen.png"
    path.parent.mkdir()
    path.write_bytes(b"historical result")
    assert processing.named_image_path(tmp_path, "Contrast & Sharpen", file_sha256(path)) == "views/Contrast & Sharpen.png"
    assert processing.named_image_path(tmp_path, "Contrast & Sharpen", "a" * 64) == "views/Contrast & Sharpen-aaaaaaaaaaaaaaaaaaaa.png"
    assert path.read_bytes() == b"historical result"


@pytest.mark.parametrize("legacy", [False, True])
def test_resaving_a_retained_base_preserves_names_bytes_and_metadata(tmp_path, legacy):
    from iris_core import gds_inspection as gi

    root, _ = _build(tmp_path, contiguous_composite=True, extra_files={"provenance/seams.json": b"[]"})
    processing.create_processed_fusion(root, ("gentle", "strong"))
    scan = gi.load_scan(root)
    image = bases.prepare(scan, "D-strong", tmp_path / "external-base")
    record = bases.retain_saved_base(scan, image)
    metadata = root / "views" / f"{record['view_id']}.json"
    if legacy:
        previous = f"views/{record['view_id']}.png"
        (root / record["output"]["path"]).rename(root / previous)
        record["output"]["path"] = previous
        metadata.write_text(json.dumps(record, indent=2) + "\n")
    before = {p: (file_sha256(p), p.stat().st_mtime_ns) for p in root.rglob("*") if p.is_file()}
    assert bases.retain_saved_base(scan, image) == record
    assert all((file_sha256(p), p.stat().st_mtime_ns) == sha for p, sha in before.items())
    assert verify_run(root)["passed"]
    record["class"] = "SOURCE_COMPOSITE"
    metadata.write_text(json.dumps(record, indent=2) + "\n")
    with pytest.raises(ValueError, match="record collision"):
        bases.retain_saved_base(scan, image)
    record["class"] = "NUMERICAL_VIEW"
    metadata.write_text(json.dumps(record, indent=2) + "\n")
    (root / record["output"]["path"]).write_bytes(b"changed retained image")
    with pytest.raises(ValueError, match="image changed"):
        bases.retain_saved_base(scan, image)


def test_standard_cancellation_and_changed_parent_do_not_publish_success(tmp_path):
    root, _ = _build(tmp_path, contiguous_composite=True, extra_files={"provenance/seams.json": b"[]"})
    def cancel():
        raise InterruptedError("cancel standard results")
    with pytest.raises(InterruptedError):
        processing.create_processed_fusion(root, cancel_check=cancel)
    assert not processing.list_views(root)
    results = processing.create_processed_fusion(root)
    parent = root / results[1]["parent"]["path"]
    parent.write_bytes(parent.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="changed"):
        processing.create_processed_fusion(root)


def test_parallel_and_serial_standard_views_are_exact_and_progress_is_monotonic(tmp_path, monkeypatch):
    import shutil

    root, _ = _build(tmp_path / "source", contiguous_composite=True, extra_files={"provenance/seams.json": b"[]"})
    serial = tmp_path / "serial"
    shutil.copytree(root, serial)
    monkeypatch.setattr(bases, "_parallel_standard_views", lambda _: False)
    expected = processing.create_processed_fusion(serial)
    monkeypatch.setattr(bases, "_parallel_standard_views", lambda _: True)
    progress = []
    actual = processing.create_processed_fusion(root, progress=lambda msg, done, total: progress.append(done / total))
    assert progress and progress == sorted(progress)
    for a, b in zip(actual, expected, strict=True):
        assert a["outputs"] == b["outputs"] and a["parents"] == b["parents"]
        assert a["parameters"] == b["parameters"] and a["operation_order"] == b["operation_order"]
        for out in a["outputs"].values():
            assert (root / out["path"]).read_bytes() == (serial / out["path"]).read_bytes()
    assert verify_run(root)["passed"]


def test_standard_parallelism_respects_memory_and_cpu_caps(tmp_path, monkeypatch):
    root, _ = _build(tmp_path, contiguous_composite=True, extra_files={"provenance/seams.json": b"[]"})
    monkeypatch.setattr(bases.runtime, "file_threads", lambda n: 2)
    monkeypatch.setattr(bases.runtime, "memory_cap", lambda: 4 * 2**30)
    assert bases._parallel_standard_views(root)
    monkeypatch.setattr(bases.runtime, "memory_cap", lambda: 512 * 2**20)
    assert not bases._parallel_standard_views(root)
    monkeypatch.setattr(bases.runtime, "memory_cap", lambda: 4 * 2**30)
    monkeypatch.setattr(bases.runtime, "file_threads", lambda n: 1)
    assert not bases._parallel_standard_views(root)


@pytest.mark.parametrize("presets", [("standard",), ("gentle", "strong")])
def test_parallel_view_creators_configure_opencv_before_starting_work(tmp_path, monkeypatch, presets):
    import threading

    import cv2

    root, _ = _build(tmp_path, contiguous_composite=True, extra_files={"provenance/seams.json": b"[]"})
    before, original = cv2.getNumThreads(), cv2.setNumThreads
    monkeypatch.setattr(bases, "_parallel_standard_views", lambda _: True)
    monkeypatch.setattr(bases.runtime, "OPENCV_THREADS_MAX", 2)
    monkeypatch.setattr(bases.runtime.os, "cpu_count", lambda: 8)
    calls = []
    def set_threads(n):
        assert threading.current_thread() is threading.main_thread()
        calls.append(n)
        original(n)
    try:
        original(1)
        monkeypatch.setattr(cv2, "setNumThreads", set_threads)
        results = processing.create_processed_fusion(root, presets)
        assert len(results) == (3 if presets == ("standard",) else 2)
        assert calls == [2]
        assert verify_run(root)["passed"]
    finally:
        original(before)


@pytest.mark.parametrize("mode", ["full", "compact"])
def test_worker_retains_recoverable_result_if_standard_images_fail(archive_source, tmp_path, monkeypatch, mode):  # noqa: F811
    import io
    import shutil
    from pathlib import Path
    from types import SimpleNamespace

    from iris_core import orchestrator, package_archive, package_storage, protocol
    from iris_worker.main import run_job
    monkeypatch.setattr(package_storage, "cache_root", lambda: tmp_path / "managed")
    def failed_images(movie, output, *args, **kwargs):
        root = Path(shutil.copytree(archive_source, Path(output) / archive_source.name))
        return SimpleNamespace(path=root, summary={"processed_views_error": "render failed"})
    monkeypatch.setattr(orchestrator, "run_auto", failed_images)
    monkeypatch.setattr(package_archive, "publish_archive", lambda *a, **k: pytest.fail("Must not publish incomplete results"))
    log = io.StringIO()
    job = protocol.new_job("analyze", str(tmp_path / "input.mp4"), str(tmp_path / "out"), output_mode=mode)
    assert run_job(job, log) == protocol.EXIT_FAILED
    assert "Required processed results were not completed" in log.getvalue()
    recovered = package_storage.recoverable()
    assert len(recovered) == 1 and verify_run(recovered[0])["passed"]
    assert not list((tmp_path / "out").glob("*.zip"))
