"""One newest capture, stable PNG-only membership and preserved original bytes."""

import dataclasses
import io
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from iris_core import capture_inputs as capture
from iris_core import protocol
from iris_core.decoders import UnsupportedInputError
from iris_core.image_inputs import ImageSetDecoder
from iris_core.imageio import write_png
from iris_core.run_inputs import RunPreferences
from iris_worker.main import Cancelled, run_job

from .test_run_inputs import Clock


def png(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    write_png(path, np.full((64, 64), 70, np.uint8))
    return path


def stamp(path, seconds):
    os.utime(path, ns=(seconds * 10**9, seconds * 10**9))


def ready(root, monkeypatch):
    monkeypatch.setattr(capture, "time", Clock())
    return capture.prepare_latest_images(root).images


@pytest.mark.parametrize("schema", ["iris.run_preferences.v1", "iris.run_preferences.v2"])
def test_settings_migrate_without_losing_video_gds_or_output(tmp_path, schema):
    rec = {"schema": schema, "latest_video": True, "video_folder": str(tmp_path), "default_gds": True,
           "gds_folder": str(tmp_path / "layout")}
    if schema.endswith("v2"):
        rec["output_mode"] = "full"
    migrated = RunPreferences.from_json(json.dumps(rec))
    assert migrated.latest_video and migrated.default_gds and not migrated.latest_images
    assert migrated.output_mode == ("full" if schema.endswith("v2") else "compact")
    assert RunPreferences.from_json(migrated.to_json()) == migrated


@pytest.mark.parametrize("change", [{"latest_images": "yes"}, {"images_folder": 5}, {"latest_images": True},
                                    {"images_folder": "relative"}, {"unknown": True}])
def test_strict_capture_preferences(change):
    with pytest.raises(ValueError):
        RunPreferences.from_json(json.dumps(json.loads(RunPreferences().to_json()) | change))


def test_only_one_automatic_input_mode(tmp_path):
    prefs = RunPreferences(latest_video=True, video_folder=str(tmp_path), latest_images=True, images_folder=str(tmp_path))
    with pytest.raises(ValueError, match="either"):
        RunPreferences.from_json(prefs.to_json())


def test_numbered_directory_tie_and_nonrecursive_png_order(tmp_path, monkeypatch):
    for name, when in (("0000_old", 30), ("0001_A", 20), ("0001_b", 10)):
        directory = tmp_path / name
        for filename in ("shot10.PNG", "shot2.png", "shot1.png"):
            png(directory / filename)
        (directory / "shot0.tif").write_bytes(b"ignored")
        (directory / "capture.json").write_text("{}")
        png(directory / "nested/shot0.png")
        stamp(directory, when)
    png(tmp_path / "parent.png")
    selected = ready(tmp_path, monkeypatch)
    assert selected.folder.name == "0001_b"
    assert [s.path.name for s in selected.sources] == ["shot1.png", "shot2.png", "shot10.PNG"]
    assert len(list(ImageSetDecoder(selected).__enter__().frames())) == 3


def test_numeric_prefix_beats_mtime_and_exposure_suffix(tmp_path):
    names = ["0000_exp946ms_gain896pct_20261022_110209",
             "0001_exp946ms_gain716pct_20261022_110251",
             "0002_exp946ms_gain1118pct_20261022_110329"]
    for index, name in enumerate(names):
        directory = tmp_path / name
        directory.mkdir()
        stamp(directory, 100 - index)
    chosen, identity, mtime_ns = capture.newest_capture(tmp_path)
    assert chosen.name == names[-1]
    assert identity == (chosen.stat().st_dev, chosen.stat().st_ino)
    assert mtime_ns == 98 * 10**9  # actual mtime, never the capture ordinal
    for name in ("0009_z", "0010_a", "0100_z", "0999_z", "1000_a", "9999_a"):
        directory = tmp_path / name
        directory.mkdir()
        stamp(directory, 1)
        assert capture.newest_capture(tmp_path)[0] == directory


@pytest.mark.parametrize("name", ["run9999", "0003", "0003-capture", "003_capture", "10000_capture",
                                "abcd_capture", "１２３４_capture", "metadata"])
def test_unrelated_names_do_not_qualify_or_override_numbered_captures(tmp_path, name):
    (tmp_path / name).mkdir()
    with pytest.raises(UnsupportedInputError, match="four digits and an underscore"):
        capture.newest_capture(tmp_path)
    numbered = tmp_path / "0000_capture"
    numbered.mkdir()
    stamp(numbered, 1)
    assert capture.newest_capture(tmp_path)[0] == numbered


@pytest.mark.parametrize("missing", [False, True])
def test_no_or_missing_capture_folder(tmp_path, missing):
    with pytest.raises(UnsupportedInputError) as err:
        capture.newest_capture(tmp_path / "missing" if missing else tmp_path)
    assert err.value.code == ("capture_folder_unavailable" if missing else "no_capture")


def test_empty_newest_never_falls_back(tmp_path, monkeypatch):
    png(tmp_path / "0000_old/1.png")
    stamp(tmp_path / "0000_old", 100)
    newest = tmp_path / "0001_new"
    newest.mkdir()
    (newest / "data.tif").write_bytes(b"not a PNG")
    stamp(newest, 2)
    monkeypatch.setattr(capture, "time", Clock())
    with pytest.raises(UnsupportedInputError, match="Older captures were not selected"):
        capture.prepare_latest_images(tmp_path, timeout_seconds=.3)


def test_waits_for_membership_and_bytes_to_settle_and_pins_one_capture(tmp_path, monkeypatch):
    first = png(tmp_path / "0000_chosen/1.png")
    clock = Clock()
    calls = []
    def tick():
        if not calls:
            calls.append(True)
            png(first.parent / "2.png")
            png(tmp_path / "0001_arrived-later/99.png")
    clock.tick = tick
    monkeypatch.setattr(capture, "time", clock)
    result = capture.prepare_latest_images(tmp_path, stable_seconds=.2)
    assert result.images.folder == first.parent and len(result.images.sources) == 2
    assert clock.now >= .3


def test_changing_png_times_out_and_cancellation_is_immediate(tmp_path, monkeypatch):
    path = png(tmp_path / "0000_capture/1.png")
    clock = Clock()
    clock.tick = lambda: stamp(path, int(clock.now * 10) + 1)
    monkeypatch.setattr(capture, "time", clock)
    with pytest.raises(UnsupportedInputError) as err:
        capture.prepare_latest_images(tmp_path, stable_seconds=.2, timeout_seconds=.5)
    assert err.value.code == "capture_not_ready"
    def cancel():
        raise Cancelled()
    with pytest.raises(Cancelled):
        capture.prepare_latest_images(tmp_path, cancel_check=cancel)


@pytest.mark.parametrize("change", ["add", "remove", "bytes", "replace_directory"])
def test_pinned_capture_detects_changed_inputs(tmp_path, monkeypatch, change):
    path = png(tmp_path / "0000_capture/1.png")
    selected = ready(tmp_path, monkeypatch)
    if change == "add":
        png(path.parent / "2.png")
    elif change == "remove":
        path.unlink()
    elif change == "bytes":
        path.write_bytes(b"changed")
    else:
        path.parent.rename(tmp_path / "moved")
        png(tmp_path / "0000_capture/1.png")
    with pytest.raises(UnsupportedInputError):
        selected.check()


def test_non_png_changes_and_newer_sibling_do_not_change_pinned_input(tmp_path, monkeypatch):
    path = png(tmp_path / "0000_capture/1.png")
    selected = ready(tmp_path, monkeypatch)
    (path.parent / "metadata.json").write_text('{"done":true}')
    (path.parent / "image.tif").write_bytes(b"tif")
    png(tmp_path / "0001_later/2.png")
    selected.check()
    assert len(selected.sources) == 1 and selected.sources[0].path == path


def test_linked_capture_ignored_and_linked_png_rejected(tmp_path, monkeypatch):
    path = png(tmp_path / "0000_capture/1.png")
    original = capture._linked
    # Portable simulation of lstat reparse detection; no administrator symlink privilege required.
    directory_inode = path.parent.stat().st_ino
    monkeypatch.setattr(capture, "_linked", lambda info: info.st_ino == directory_inode or original(info))
    with pytest.raises(UnsupportedInputError) as err:
        capture.newest_capture(tmp_path)
    assert err.value.code == "no_capture"
    monkeypatch.setattr(capture, "_linked", lambda info: info.st_ino == path.stat().st_ino or original(info))
    with pytest.raises(UnsupportedInputError, match="Linked PNG"):
        capture.prepare_latest_images(tmp_path)


def test_worker_selects_each_newest_capture_and_emits_pinned_order(tmp_path, monkeypatch):
    from iris_core import orchestrator
    monkeypatch.setattr(capture, "time", Clock())
    calls = []
    def auto(source, *a, **kw):
        source.check()
        calls.append(source)
        return SimpleNamespace(path=None, status={"job_status": "needs_review"}, timings={})
    monkeypatch.setattr(orchestrator, "run_auto", auto)
    for i in range(2):
        png(tmp_path / f"{i:04d}_capture/shot10.png")
        png(tmp_path / f"{i:04d}_capture/shot2.png")
        stamp(tmp_path / f"{i:04d}_capture", 10 - i)
        output = io.StringIO()
        job = protocol.new_job("analyze", str(tmp_path), str(tmp_path / "out"), latest_images=True)
        assert run_job(job, output) == protocol.EXIT_NEEDS_REVIEW
        event = next(json.loads(s)["input_selection"] for s in output.getvalue().splitlines() if "input_selection" in s)
        assert event["path"] == str(tmp_path / f"{i:04d}_capture")
        assert [Path(s).name for s in event["image_paths"]] == ["shot2.png", "shot10.png"]
    assert calls[0].folder != calls[1].folder


@pytest.mark.parametrize("params", [{"latest_images": "yes"}, {"latest_images": True, "latest_video": True},
                                    {"latest_images": True, "user_constraints": {}},
                                    {"latest_images": True, "expected_input_sha256": "0" * 64}])
def test_worker_refuses_conflicting_or_bound_requests(tmp_path, params):
    output = io.StringIO()
    assert run_job(protocol.new_job("analyze", str(tmp_path), str(tmp_path / "out"), **params), output) == protocol.EXIT_FAILED
    assert '"code": "bad_parameter"' in output.getvalue()


def test_worker_protocol_refuses_manual_list_with_automatic_mode(tmp_path):
    job = protocol.new_job("analyze", str(tmp_path), str(tmp_path / "out"), latest_images=True,
                           image_paths=[str(tmp_path / "1.png")])
    with pytest.raises(protocol.JobError):
        protocol.validate_job(job)


def test_modification_while_hashing_is_detected(tmp_path, monkeypatch):
    path = png(tmp_path / "0000_capture/1.png")
    monkeypatch.setattr(capture, "time", Clock())
    original = capture.PinnedImages.pin.__func__
    def pin(cls, paths, check):
        pinned = original(cls, paths, check)
        png(path.parent / "late.png")
        return pinned
    monkeypatch.setattr(capture.PinnedImages, "pin", classmethod(pin))
    with pytest.raises(UnsupportedInputError, match="changed"):
        capture.prepare_latest_images(tmp_path)


def test_capture_schema_stays_compatible(tmp_path, monkeypatch):
    png(tmp_path / "0000_capture/1.png")
    selected = ready(tmp_path, monkeypatch)
    assert selected.manifest() == capture.PinnedImages.pin([selected.sources[0].path]).manifest()
    prefs = dataclasses.replace(RunPreferences(), latest_images=True, images_folder=str(tmp_path))
    assert RunPreferences.from_json(prefs.to_json()).latest_images
