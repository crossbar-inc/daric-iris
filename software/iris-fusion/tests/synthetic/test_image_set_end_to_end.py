"""Video/PNG equivalence, unchanged originals and both permanent review modes."""

import io
import json
import shutil
import zipfile
from pathlib import Path

import numpy as np
import pytest

from iris_core import gds_inspection as gi
from iris_core.decoders import OpenCVDecoder
from iris_core.hashing import file_sha256
from iris_core.image_inputs import PinnedImages
from iris_core.imageio import write_png
from iris_core.orchestrator import run_auto
from iris_core.package_archive import open_archive, publish_archive
from iris_core.review_package import verify_review
from iris_core.verify import verify_run
from iris_testkit.chipclip import black, chip_frames, write_clip
from tests.unit.test_layout_offline import prepared


@pytest.fixture(scope="module")
def capture(tmp_path_factory):
    d = tmp_path_factory.mktemp("png-capture")
    movie = write_clip(d / "capture.mp4", [black()] + chip_frames([(0, 0), (3, -2), (-4, 1), (2, 3), (-1, -4)]))
    paths = []
    with OpenCVDecoder(movie) as dec:
        for frame in dec.frames():
            # Deliberately identical basenames in separate folders. The first input is screened out.
            path = d / f"input{frame.ordinal:04d}" / "capture.png"
            path.parent.mkdir()
            write_png(path, frame.gray)
            paths.append(path)
    protected = {p: file_sha256(p) for p in paths}
    video = run_auto(movie, d / "video")
    images = run_auto(paths[::-1], d / "images")
    assert video.path.name.startswith("capture-")
    assert images.path.name.startswith(f"{len(paths)}-images-")
    assert images.path is not None, images.status
    assert images.verification["passed"], images.verification
    return d, paths, protected, video, images


def test_worker_names_zip_and_root_after_actual_capture_folder(capture, tmp_path, monkeypatch):
    from iris_core import package_storage, protocol
    from iris_worker.main import run_job

    monkeypatch.setattr(package_storage, "cache_root", lambda: tmp_path / "managed")
    folder = tmp_path / "0042_exposure_gain_capture"
    folder.mkdir()
    paths = [shutil.copyfile(p, folder / f"{i:04d}.png") for i, p in enumerate(capture[1])]
    for mode in ("full", "compact"):
        stream = io.StringIO()
        job = protocol.new_job("analyze", str(paths[0]), str(tmp_path / "outputs"),
                               image_paths=[str(p) for p in paths], output_mode=mode)
        assert run_job(job, stream, None) == 0, stream.getvalue()
        result = next(json.loads(line) for line in stream.getvalue().splitlines() if json.loads(line)["event"] == "result")
        archive = Path(result["package_zip"])
        assert archive.name.startswith("0042-") and archive.name.endswith(f"-{mode}.zip")
        assert len(archive.name) <= 25
        with zipfile.ZipFile(archive) as z:
            roots = {name.split("/")[0] for name in z.namelist()}
            assert roots == {"IRIS"}
            assert max(map(len, z.namelist())) < 80


def test_equivalent_canonical_inputs_produce_identical_fusion(capture):
    _, paths, protected, video, images = capture
    assert images.status == video.status
    for key in ("reference_ordinal", "selected_ordinals", "geometry", "validated", "inferred", "excluded"):
        assert images.summary[key] == video.summary[key], key
    for rel in ("images/reference_source.png", "images/consensus_source.png", "images/best_region_source.png",
                "maps/consensus_source_slot.npy", "maps/composite_source_slot.npy", "provenance/registration.json"):
        assert (images.path / rel).read_bytes() == (video.path / rel).read_bytes(), rel
    for a, b in zip(images.summary["processed_views"], video.summary["processed_views"], strict=True):
        assert a["preset"] == b["preset"]
        assert (images.path / a["path"]).read_bytes() == (video.path / b["path"]).read_bytes()
    assert all(file_sha256(p) == protected[p] for p in paths)
    m = json.loads((images.path / "manifest.json").read_text())
    assert m["input"] == PinnedImages.pin(paths).manifest()
    assert 0 in images.summary["excluded"]
    assert len(m["input"]["files"]) == len(paths)
    for p, f in zip(paths, m["input"]["files"], strict=True):
        assert (images.path / f["embedded_relpath"]).read_bytes() == p.read_bytes()
    report = json.loads((images.path / "provenance/input_decode_report.json").read_text())
    assert report["possible_truncation"] is None and report["container_duration_ms"] is None
    assert all(f["time_ms"] is None and f["source_filename"] == "capture.png" for f in report["frames"])
    assert verify_run(images.path, "original")["passed"]


@pytest.mark.parametrize("mode", ["full", "compact"])
def test_archive_restart_images_masks_processed_and_gds(capture, tmp_path, mode):
    _, paths, _, _, images = capture
    archive = tmp_path / f"{mode}.zip"
    report = publish_archive(images.path, archive, mode)
    assert report["passed"] and report["bytes"] == archive.stat().st_size
    if mode == "compact":
        assert report["label"] == "Images + source files (ZIP)"
    first = open_archive(archive, storage_base=tmp_path / "first-session")
    first_root = first.lease.path
    first.lease.release()
    assert not first_root.exists()
    opened = open_archive(archive, storage_base=tmp_path / "restart")
    try:
        if mode == "compact":
            m = verify_review(opened.root)
            assert m["schema"] == "iris.review.v2"
            source = m["source"]
            assert not list((opened.root / "maps").glob("*.npy"))
            from iris_gui.review_model import ReviewModel
            model = ReviewModel(opened.root)
        else:
            assert verify_run(opened.root, "original")["passed"]
            from iris_gui.run_model import RunModel
            model = RunModel(opened.root)
            source = model.manifest["input"]
        for p, f in zip(paths, source["files"], strict=True):
            assert (opened.root / f["embedded_relpath"]).read_bytes() == p.read_bytes()
        for product in ("consensus", "best_region"):
            assert model.image(product).shape == model.valid_mask(product).shape
            assert not np.any(model.image(product)[~model.valid_mask(product)])
        scan = gi.load_scan(opened.root)
        assert len(scan.choices) >= 4
        (tmp_path / "gds").mkdir()
        _, work, _ = prepared(tmp_path / "gds")
        reference = gi.load_reference(work / "reference.ready")
        assert reference.masks and scan.width > 0
        assert any("Sharpen" in c.label for c in scan.choices)
        assert any("Deblur" in c.label for c in scan.choices)
    finally:
        opened.lease.release()


def test_insufficient_images_and_time_constraints(tmp_path):
    path = tmp_path / "blank.png"
    write_png(path, black())
    result = run_auto([path], tmp_path / "runs")
    assert result.status["job_status"] == "needs_review"
    with pytest.raises(ValueError, match="Time intervals"):
        run_auto([path], tmp_path / "runs", user_constraints={"time_interval_ms": [0, 1]})


@pytest.mark.parametrize("mode", ["full", "compact"])
def test_worker_direct_png_export_and_failure_recovery(capture, tmp_path, monkeypatch, mode):
    from iris_core import package_archive, package_storage, protocol
    from iris_worker.main import run_job

    monkeypatch.setattr(package_storage, "cache_root", lambda: tmp_path / "managed")
    paths = [str(p) for p in capture[1]]
    job = protocol.new_job("analyze", paths[0], str(tmp_path / "outputs"), image_paths=paths, output_mode=mode)
    stream = io.StringIO()
    assert run_job(job, stream, None) == 0, stream.getvalue()
    events = [json.loads(line) for line in stream.getvalue().splitlines()]
    result = next(e for e in events if e["event"] == "result")
    archive = result["package_zip"]
    assert not list((tmp_path / "managed").glob("*/work/*/manifest.json"))
    opened = open_archive(archive, storage_base=tmp_path / "reopen")
    opened.lease.release()

    def fail(*args, **kwargs):
        raise OSError("injected archive write failure")
    monkeypatch.setattr(package_archive, "publish_archive", fail)
    stream = io.StringIO()
    assert run_job(job, stream, None) == 1
    events = [json.loads(line) for line in stream.getvalue().splitlines()]
    assert any(e.get("code") == "recoverable_work" for e in events)
    assert list((tmp_path / "managed").glob("*/work/*/manifest.json"))
    assert all(file_sha256(p) == h for p, h in capture[2].items())


@pytest.mark.parametrize("damage", ["original", "escape", "schema"])
def test_compact_rejects_corrupt_sources_and_unsafe_paths(capture, tmp_path, damage):
    archive = tmp_path / "compact.zip"
    publish_archive(capture[4].path, archive, "compact")
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(archive) as src, zipfile.ZipFile(bad, "w") as dst:
        for item in src.infolist():
            data = src.read(item)
            if damage == "original" and item.filename.endswith("/sources/0000.png"):
                data += b"changed"
            if damage in ("escape", "schema") and item.filename.count("/") == 1 and item.filename.endswith("manifest.json"):
                manifest = json.loads(data)
                if damage == "escape":
                    manifest["source"]["files"][0]["embedded_relpath"] = "../outside.png"
                else:
                    manifest["source"]["invented"] = True
                data = json.dumps(manifest).encode()
            dst.writestr(item, data)
    with pytest.raises(ValueError):
        open_archive(bad, storage_base=tmp_path / "rejected")
    assert not list((tmp_path / "rejected").glob("*/work"))


def test_cancel_export_preserves_completed_png_run(capture, tmp_path):
    from iris_worker.main import Cancelled

    root = capture[4].path
    before = file_sha256(root / "manifest.json")
    def cancel(stage, *_):
        if "Writing" in stage or "writing" in stage:
            raise Cancelled()
    # Cancellation after independent verification, while ZIP members are being written.
    with pytest.raises(Cancelled):
        publish_archive(root, tmp_path / "cancelled.zip", "compact", progress=cancel)
    assert not (tmp_path / "cancelled.zip").exists()
    assert not list(tmp_path.glob("*.partial"))
    assert file_sha256(root / "manifest.json") == before


def test_late_input_change_prevents_success(capture, tmp_path):
    from iris_core.decoders import UnsupportedInputError

    paths = []
    for i, original in enumerate(capture[1]):
        path = tmp_path / f"image{i}.png"
        path.write_bytes(original.read_bytes())
        paths.append(path)
    def change_after_primary_publication(*_):
        paths[0].unlink()  # excluded input still belongs to this capture
    with pytest.raises(UnsupportedInputError, match="disappeared"):
        run_auto(paths, tmp_path / "runs", on_published=change_after_primary_publication)
    # The completed immutable result contains the original input, despite its external deletion.
    manifests = list((tmp_path / "runs").glob("*/manifest.json"))
    assert len(manifests) == 1 and verify_run(manifests[0].parent)["passed"]
