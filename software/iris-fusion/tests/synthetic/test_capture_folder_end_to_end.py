"""Real worker path: automatic PNG capture, verified archives and external GDS review."""

import io
import json
import os
from pathlib import Path

import pytest

from iris_core import capture_inputs, gds_inspection, package_storage, processing, protocol
from iris_core.hashing import file_sha256
from iris_core.imageio import write_png
from iris_core.package_archive import open_archive
from iris_core.verify import verify_run
from iris_testkit.chipclip import black, chip_frames
from iris_worker.main import run_job
from tests.unit.test_layout_offline import prepared
from tests.unit.test_run_inputs import Clock


@pytest.fixture
def capture(tmp_path, monkeypatch):
    parent = tmp_path / "captures"
    folder = parent / "0002_capture"
    folder.mkdir(parents=True)
    paths = []
    for i, image in enumerate([black()] + chip_frames([(0, 0), (3, -2), (-4, 1), (2, 3), (-1, -4)])):
        path = folder / f"image{i}.png"
        write_png(path, image)
        paths.append(path)
    (folder / "image.tif").write_bytes(b"ignored TIF")
    (folder / "capture.json").write_text("{}")
    older = parent / "0001_capture"
    older.mkdir()
    (older / "wrong.png").write_bytes(b"lower capture number must not be selected")
    unrelated = parent / "unrelated"
    unrelated.mkdir()
    (unrelated / "wrong.png").write_bytes(b"unrelated folder must not be selected")
    os.utime(folder, (1, 1))  # highest ordinal wins even though its mtime is oldest
    monkeypatch.setattr(capture_inputs, "time", Clock())
    monkeypatch.setattr(package_storage, "cache_root", lambda: tmp_path / "cache")
    return parent, paths


@pytest.mark.parametrize("mode", ["full", "compact"])
def test_worker_capture_archive_originals_restart_gds(capture, tmp_path, mode):
    parent, paths = capture
    original = {p.name: file_sha256(p) for p in paths}
    output = io.StringIO()
    job = protocol.new_job("analyze", str(parent), str(tmp_path / "out"), latest_images=True, output_mode=mode)
    assert run_job(job, output) == protocol.EXIT_COMPLETE, output.getvalue()
    result = next(json.loads(line) for line in output.getvalue().splitlines()
                  if json.loads(line).get("event") == "result")
    archive = Path(result["package_zip"])
    assert archive.is_file()
    assert not list((tmp_path / "cache").glob("*/.iris-package-storage.json"))
    ref_root = tmp_path / "gds"
    ref_root.mkdir()
    _, work, _ = prepared(ref_root)
    reference = gds_inspection.load_reference(work / "reference.ready")
    for _ in range(2):
        opened = open_archive(archive, storage_base=tmp_path / "reopen")
        try:
            m = json.loads((opened.root / "manifest.json").read_text())
            inp = m["input"] if mode == "full" else m["source"]
            assert {f["filename"]: file_sha256(opened.root / f["embedded_relpath"]) for f in inp["files"]} == original
            if mode == "full":
                assert verify_run(opened.root, "original")["passed"]
            else:
                assert opened.report["scope"] == "retained_files" and opened.report["full_source_verification"] == "unavailable"
            scan = gds_inspection.load_scan(opened.root)
            assert len(scan.choices) >= 4 and reference.masks
            assert any("Sharpen" in choice.label for choice in scan.choices)
            assert any("Deblur" in choice.label for choice in scan.choices)
            for choice in scan.choices:
                image = gds_inspection.load_image(scan, choice)
                assert image.pixels.shape[:2] == image.valid.shape
        finally:
            opened.lease.release()
        assert not opened.lease.path.exists()
    assert {p.name: file_sha256(p) for p in paths} == original


def test_late_png_during_processing_prevents_successful_archive(capture, tmp_path, monkeypatch):
    parent, paths = capture
    original = processing.create_processed_fusion
    def changed(*args, **kwargs):
        result = original(*args, **kwargs)
        write_png(paths[0].parent / "late.png", black())
        return result
    monkeypatch.setattr(processing, "create_processed_fusion", changed)
    output = io.StringIO()
    job = protocol.new_job("analyze", str(parent), str(tmp_path / "out"), latest_images=True, output_mode="compact")
    assert run_job(job, output) == protocol.EXIT_FAILED
    assert "changed during the run" in output.getvalue() and "recoverable_work" in output.getvalue()
    assert not list((tmp_path / "out").rglob("*.zip")) and all(p.exists() for p in paths)


def test_invalid_png_in_latest_capture_does_not_fall_back(tmp_path, monkeypatch):
    folder = tmp_path / "captures/0001_new"
    folder.mkdir(parents=True)
    (folder / "bad.png").write_bytes(b"not PNG")
    monkeypatch.setattr(capture_inputs, "time", Clock())
    output = io.StringIO()
    job = protocol.new_job("analyze", str(folder.parent), str(tmp_path / "out"), latest_images=True)
    assert run_job(job, output) == protocol.EXIT_FAILED
    assert "not a PNG" in output.getvalue()
