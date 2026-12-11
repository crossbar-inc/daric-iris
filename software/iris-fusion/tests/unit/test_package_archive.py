"""Full/compact archives, explicit review semantics, path safety and owned lifetimes."""

import json
import stat
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest

from iris_core import package_archive as archives
from iris_core import review_package as compact
from iris_core.enhance import ViewParams, create_view
from iris_core.export import safe_extract, verify_zip
from iris_core.hashing import file_sha256
from iris_core.package_storage import StorageLease, recoverable, sweep_archived
from iris_core.processing import create_processed_fusion
from iris_core.verify import verify_run

from .test_package_verify import _build, _rehash


@pytest.fixture(scope="module")
def archive_source(tmp_path_factory):
    root, _ = _build(tmp_path_factory.mktemp("archive-source"), contiguous_composite=True,
                     extra_files={"sources/original_video.mp4": b"synthetic original container bytes", "provenance/seams.json": b"[]"},
                     groups={0: 0, 1: 0, 2: 0, 3: 1, 4: 1})
    m = json.loads((root / "manifest.json").read_text())
    m["input"].update(embedded_relpath="sources/original_video.mp4", sha256=file_sha256(root / "sources/original_video.mp4"))
    (root / "manifest.json").write_text(json.dumps(m))
    frames_path = root / "provenance/frames.json"
    frames = json.loads(frames_path.read_text())
    for fr in frames["frames"]:
        fr["original_input_sha256"] = m["input"]["sha256"]
    frames_path.write_text(json.dumps(frames))
    from iris_core.diagnostics import source_region_map
    composite = next(p for p in m["products"] if p["name"] == "best_region")
    slots = np.load(root / composite["slot_map"], allow_pickle=False)
    image = source_region_map(slots, {f["source_slot"]: f["decoded_ordinal"] for f in frames["frames"]},
                              {f["source_slot"]: None for f in frames["frames"]})
    ok, encoded = cv2.imencode(".png", image[..., ::-1])
    assert ok
    (root / "images/source_region_map.png").write_bytes(encoded.tobytes())
    index_path = root / "provenance/file_hashes.json"
    index = json.loads(index_path.read_text())
    index["files"].append({"path": "images/source_region_map.png", "sha256": file_sha256(root / "images/source_region_map.png")})
    index_path.write_text(json.dumps(index))
    _rehash(root)
    assert verify_run(root)["passed"], verify_run(root)
    create_processed_fusion(root)
    create_view(root, "reference", ViewParams(gamma=1.2))
    return root


@pytest.mark.parametrize("mode", ["full", "compact"])
def test_archive_reopens_with_correct_capabilities_and_original(archive_source, tmp_path, mode):
    before = {p.relative_to(archive_source): file_sha256(p) for p in archive_source.rglob("*") if p.is_file()}
    path = tmp_path / f"{mode}.zip"
    report = archives.publish_archive(archive_source, path, mode)
    assert report["passed"] and report["bytes"] == path.stat().st_size and report["mode"] == mode
    opened = archives.open_archive(path, storage_base=tmp_path / "cache")
    assert opened.mode == mode
    if mode == "full":
        assert verify_run(opened.root)["passed"]
        assert (opened.root / "sources/selected").is_dir()
    else:
        m = compact.verify_review(opened.root)
        assert m["schema"] == "iris.review.v1"
        assert not list(opened.root.glob("sources/selected/*")) and not list(opened.root.glob("maps/*.npy"))
        assert opened.report["scope"] == "retained_files" and opened.report["full_source_verification"] == "unavailable"
        produced = {p.relative_to(archive_source).as_posix() for p in (archive_source / "images").glob("*.png")}
        produced |= {json.loads(p.read_text())["output"]["path"] for p in (archive_source / "views").glob("*.json")}
        assert produced == {im["path"] for im in m["images"]}
        im = next(im for im in m["images"] if im["path"] == "images/best_region_source.png")
        pixels, valid = compact.load_image(opened.root, im)
        assert (~valid[:, :3]).all() and (pixels[~valid] == 0).all()
        assert any(p["retained"] is False for im in m["images"] for p in im["parents"])
    assert file_sha256(opened.root / "sources/original_video.mp4") == before[Path("sources/original_video.mp4")]
    location = opened.lease.path
    assert opened.lease.release() and not location.exists()
    assert path.exists() and verify_zip(path)["passed"]
    assert before == {p.relative_to(archive_source): file_sha256(p) for p in archive_source.rglob("*") if p.is_file()}


@pytest.mark.parametrize("mode", ["full", "compact"])
def test_cancellation_export_failure_and_existing_destination_preserve_source(archive_source, tmp_path, mode, monkeypatch):
    target = tmp_path / "result.zip"
    def cancel():
        raise InterruptedError("cancelled")
    with pytest.raises(InterruptedError):
        archives.publish_archive(archive_source, target, mode, cancel_check=cancel)
    assert not target.exists() and (archive_source / "manifest.json").is_file()
    target.write_bytes(b"existing output")
    with pytest.raises(FileExistsError):
        archives.publish_archive(archive_source, target, mode)
    assert target.read_bytes() == b"existing output"
    def fail(*args, **kwargs):
        raise OSError("disk full at publication")
    monkeypatch.setattr(archives.os, "link", fail)
    with pytest.raises(OSError, match="disk full"):
        archives.publish_archive(archive_source, tmp_path / "failure.zip", mode)
    assert not list(tmp_path.glob("*.partial"))
    assert verify_run(archive_source)["passed"]


@pytest.mark.parametrize("name", ["pkg/CON.png", "pkg/file. ", "pkg/a/../b", "pkg//b", "pkg/./b", "pkg/a:b",
                                  "pkg/COM¹.txt", "pkg/a\\b", "pkg/a\x00b", "C:/foo", "/root/file"])
def test_windows_aliases_and_traversal_rejected(tmp_path, name):
    path = tmp_path / "bad.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(name, b"unsafe")
    if "\0" in name:  # ZipFile itself truncates NUL names on writing; this resulting ZIP is safe.
        return
    if "\\" in name:  # Windows ZipInfo normalizes backslashes when writing.
        from iris_core.archive_paths import relative_path
        with pytest.raises(ValueError):
            relative_path(name)
        return
    with pytest.raises(ValueError):
        safe_extract(path, tmp_path / "out")


def test_collisions_special_members_and_existing_extraction_refused(tmp_path):
    for i, names in enumerate((("pkg/file", "pkg/file/child"), ("pkg/A", "pkg/a"))):
        path = tmp_path / f"bad{i}.zip"
        with zipfile.ZipFile(path, "w") as z:
            for name in names:
                z.writestr(name, b"x")
        with pytest.raises(ValueError):
            safe_extract(path, tmp_path / f"out{i}")
    path = tmp_path / "device.zip"
    info = zipfile.ZipInfo("pkg/device")
    info.external_attr = (stat.S_IFCHR | 0o600) << 16
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(info, b"x")
    with pytest.raises(ValueError):
        safe_extract(path, tmp_path / "out")
    user_dir = tmp_path / "existing"
    user_dir.mkdir()
    (user_dir / "keep").write_bytes(b"keep")
    with pytest.raises(ValueError, match="empty"):
        safe_extract(path, user_dir)
    assert (user_dir / "keep").read_bytes() == b"keep"


def test_compact_corruption_unknown_fields_and_invalid_masks_refused(archive_source, tmp_path):
    from iris_core.imageio import encode_png
    path = tmp_path / "good.zip"
    archives.publish_archive(archive_source, path, "compact")
    for kind in ("bytes", "schema", "mask"):
        bad = tmp_path / f"{kind}.zip"
        with zipfile.ZipFile(path) as src, zipfile.ZipFile(bad, "w") as out:
            data = {n: src.read(n) for n in src.namelist()}
            name = next(n for n in data if n.endswith("/manifest.json") and "/metadata/" not in n)
            m = json.loads(data[name])
            root = name.rsplit("/", 1)[0]
            if kind == "schema":
                m["unexpected"] = True
            else:
                f = next(f for f in m["files"] if f["path"] == "maps/composite_valid.png")
                value = b"broken" if kind == "bytes" else encode_png(np.ones((58, 70), np.uint8))
                data[root + "/" + f["path"]] = value
                if kind == "mask":
                    import hashlib
                    f.update(sha256=hashlib.sha256(value).hexdigest(), bytes=len(value))
                    for im in m["images"]:
                        if im["valid"] == f["path"]:
                            im["valid_sha256"] = f["sha256"]
            data[name] = json.dumps(m).encode()
            for n, value in data.items():
                out.writestr(n, value)
        with pytest.raises((ValueError, KeyError)):
            archives.open_archive(bad, storage_base=tmp_path / "cache")
        assert not list((tmp_path / "cache").glob("package-*"))


def test_leases_preserve_active_readers_recovery_and_changed_archive(archive_source, tmp_path):
    path = tmp_path / "result.zip"
    archives.publish_archive(archive_source, path, "compact")
    opened = archives.open_archive(path, storage_base=tmp_path / "cache")
    lease = opened.lease.acquire()
    assert sweep_archived(tmp_path / "cache") == 0
    assert not lease.release() and lease.path.exists()
    lease.modified()
    assert not lease.release() and lease.path.exists()
    assert opened.root in recoverable(tmp_path / "cache")
    assert sweep_archived(tmp_path / "cache") == 0
    other = archives.open_archive(path, storage_base=tmp_path / "cache")
    path.write_bytes(b"changed")
    assert not other.lease.release() and other.root.exists()
    assert sweep_archived(tmp_path / "cache") == 0


def test_unowned_storage_never_removed(tmp_path):
    fake = tmp_path / "cache" / "package-unowned"
    fake.mkdir(parents=True)
    (fake / "keep").write_bytes(b"keep")
    assert sweep_archived(tmp_path / "cache") == 0 and (fake / "keep").exists()
    lease = StorageLease(base=tmp_path / "cache")
    assert not lease.release() and lease.path.exists()  # no verified ZIP: recoverable


@pytest.mark.parametrize("mode", ["full", "compact"])
def test_real_worker_publishes_only_zip_and_preserves_movie(tmp_path, monkeypatch, mode):
    import io

    from iris_core import package_storage, protocol
    from iris_testkit.chipclip import black, chip_frames, write_clip
    from iris_worker.main import run_job
    monkeypatch.setattr(package_storage, "cache_root", lambda: tmp_path / "cache")
    movie = write_clip(tmp_path / "video.mp4", [black()] + chip_frames(
        [(0, 0), (3, -2), (-4, 1), (2, 3), (-1, -4), (5, 2)], gains=[1., .9, 1.1, .95, 1.05, .85]))
    digest = file_sha256(movie)
    output = tmp_path / "output"
    log = io.StringIO()
    assert run_job(protocol.new_job("analyze", str(movie), str(output), output_mode=mode), log) == protocol.EXIT_COMPLETE
    events = [json.loads(line) for line in log.getvalue().splitlines()]
    result = next(e for e in events if e["event"] == "result")
    assert result["archive"]["mode"] == mode and result["archive"]["bytes"] > 0
    assert not any(e.get("role") == "run_package" for e in events)  # no reader of the generation workspace
    assert [p.suffix for p in output.iterdir()] == [".zip"]
    assert not list((tmp_path / "cache").glob("package-*"))
    opened = archives.open_archive(result["package_zip"], storage_base=tmp_path / "cache")
    assert file_sha256(opened.root / "sources/original_video.mp4") == digest == file_sha256(movie)
    opened.lease.release()


@pytest.mark.parametrize("cancelled", [False, True])
@pytest.mark.parametrize("live", [False, True])
def test_worker_export_failure_keeps_completed_work_recoverable(archive_source, tmp_path, monkeypatch, cancelled, live):
    import io
    import shutil
    from types import SimpleNamespace

    from iris_core import orchestrator, package_storage, protocol
    from iris_worker.main import Cancelled, run_job
    monkeypatch.setattr(package_storage, "cache_root", lambda: tmp_path / "cache")
    def auto(movie, output, *_args, **_kwargs):
        root = Path(output) / "IRIS"
        shutil.copytree(archive_source, root)
        return SimpleNamespace(path=root, summary={})
    monkeypatch.setattr(orchestrator, "run_auto", auto)
    failure = Cancelled() if cancelled else OSError("disk full")
    monkeypatch.setattr(archives, "publish_archive", lambda *a, **k: (_ for _ in ()).throw(failure))
    log = io.StringIO()
    lease = StorageLease() if live else None
    params = {"working_storage": lease.generation_descriptor()} if lease else {}
    code = run_job(protocol.new_job("analyze", str(tmp_path / "input.mp4"), str(tmp_path / "out"),
                                    output_mode="compact", **params), log)
    if lease:
        assert lease.readers == 1 and not lease.lock.closed  # the worker cannot release its GUI owner's lease
        assert not lease.release()
    assert code == (protocol.EXIT_CANCELLED if cancelled else protocol.EXIT_FAILED)
    recovered = recoverable(tmp_path / "cache")
    assert len(recovered) == 1 and verify_run(recovered[0])["passed"]
    assert '"code": "recoverable_work"' in log.getvalue()
    assert not list((tmp_path / "out").glob("*.zip"))


def test_saved_external_variant_becomes_portable_in_both_formats(archive_source, tmp_path):
    import shutil

    from iris_core import gds_inspection as gi
    from iris_core import image_bases
    source = tmp_path / "source"
    # Exercise a historical package with a retained Light parent and no saved bases.
    shutil.copytree(archive_source, source, ignore=lambda directory, names: ["views"] if Path(directory) == archive_source else [])
    create_processed_fusion(source, ("gentle", "strong"))
    scan = gi.load_scan(source)
    produced = image_bases.prepare(scan, "D-strong", tmp_path / "derived")
    rec = image_bases.retain_saved_base(scan, produced)
    assert image_bases.retain_saved_base(scan, produced) == rec
    assert verify_run(source)["passed"]
    for mode in ("full", "compact"):
        target = tmp_path / f"variant-{mode}.zip"
        archives.publish_archive(source, target, mode)
        opened = archives.open_archive(target, storage_base=tmp_path / "cache")
        portable = gi.load_scan(opened.root)
        choice = next(c for c in portable.choices if c.path == opened.root / rec["output"]["path"])
        restored = gi.load_image(portable, choice)
        assert restored.sha256 == produced.sha256
        assert np.array_equal(restored.pixels, produced.pixels)
        assert np.array_equal(restored.valid, produced.valid)
        assert opened.lease.release()


@pytest.mark.parametrize("mode", ["full", "compact"])
def test_mid_export_cancel_removes_only_owned_partial(archive_source, tmp_path, mode):
    target = tmp_path / "cancel.zip"
    def progress(stage, *_args):
        if stage in ("exporting", "Writing compact archive"):
            raise InterruptedError("cancel during ZIP write")
    with pytest.raises(InterruptedError):
        archives.publish_archive(archive_source, target, mode, progress=progress)
    assert not target.exists() and not list(tmp_path.glob("*.partial"))
    assert verify_run(archive_source)["passed"]


@pytest.mark.parametrize("mode", ["full", "compact"])
def test_preexisting_temporary_filename_is_never_deleted(archive_source, tmp_path, mode, monkeypatch):
    from types import SimpleNamespace
    monkeypatch.setattr(archives.uuid, "uuid4", lambda: SimpleNamespace(hex="collision"))
    target = tmp_path / "result.zip"
    existing = tmp_path / "result.zip.collision.partial"
    existing.write_bytes(b"pre-existing user output")
    with pytest.raises(FileExistsError):
        archives.publish_archive(archive_source, target, mode)
    assert existing.read_bytes() == b"pre-existing user output" and not target.exists()


def test_cancelled_open_and_crashed_archived_workspace_cleanup(archive_source, tmp_path):
    target = tmp_path / "good.zip"
    archives.publish_archive(archive_source, target, "compact")
    def progress(*_args):
        raise InterruptedError("cancel opening")
    with pytest.raises(InterruptedError):
        archives.open_archive(target, storage_base=tmp_path / "cache", progress=progress)
    assert not list((tmp_path / "cache").glob("package-*"))
    opened = archives.open_archive(target, storage_base=tmp_path / "cache")
    # Simulate process termination: the OS releases its lock; the persisted marker remains.
    opened.lease.lock.close()
    assert sweep_archived(tmp_path / "cache") == 1
    assert target.exists() and not opened.root.exists()


def test_retained_mask_change_and_class_relabel_are_rejected(archive_source, tmp_path):
    target = tmp_path / "good.zip"
    archives.publish_archive(archive_source, target, "compact")
    opened = archives.open_archive(target, storage_base=tmp_path / "cache")
    m = compact.verify_review(opened.root)
    im = next(i for i in m["images"] if i["path"] == "images/best_region_source.png")
    mask = opened.root / im["valid"]
    original = mask.read_bytes()
    mask.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
    with pytest.raises(ValueError, match="mask changed"):
        compact.load_image(opened.root, im)
    mask.write_bytes(original)
    derivative = next(i for i in m["images"] if i["class"] == "NUMERICAL_VIEW")
    derivative["class"] = "SOURCE_REFERENCE"
    (opened.root / "manifest.json").write_text(json.dumps(m))
    with pytest.raises(ValueError, match="relabeled"):
        compact.verify_review(opened.root)
    opened.lease.release()


def test_permanent_zip_cannot_be_placed_inside_its_working_storage(archive_source, tmp_path):
    import shutil
    lease = StorageLease(base=tmp_path / "cache")
    run = lease.path / "work" / "run"
    shutil.copytree(archive_source, run)
    with pytest.raises(ValueError, match="temporary storage"):
        archives.publish_archive(run, lease.path / "result.zip", "compact")
    with pytest.raises(ValueError, match="temporary storage"):
        lease.archived(lease.path / "result.zip")
    assert lease.release(discard=True)


def test_newer_edits_cannot_be_deleted_by_an_older_export(archive_source, tmp_path):
    target = tmp_path / "good.zip"
    archives.publish_archive(archive_source, target, "full")
    lease = StorageLease(base=tmp_path / "cache")
    revision = lease.revision
    lease.modified()  # a new saved view starts while the earlier export is running
    with pytest.raises(ValueError, match="newer work remains recoverable"):
        lease.archived(target, revision=revision)
    assert not lease.release() and lease.path.exists()


def test_archive_change_during_release_verification_preserves_work(archive_source, tmp_path, monkeypatch):
    from iris_core import export
    target = tmp_path / "good.zip"
    archives.publish_archive(archive_source, target, "compact")
    lease = StorageLease(base=tmp_path / "cache")
    original_verify = export.verify_zip
    def changing(path):
        result = original_verify(path)
        with path.open("ab") as out:
            out.write(b"changed while verifying")
        return result
    monkeypatch.setattr(export, "verify_zip", changing)
    with pytest.raises(ValueError, match="archive changed during verification"):
        lease.archived(target)
    assert not lease.release() and lease.path.exists()
