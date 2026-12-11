"""Latest-file pinning, readiness, immutable input binding and strict preference records."""

import dataclasses
import io
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from iris_core import protocol, run_inputs
from iris_core.decoders import UnsupportedInputError
from iris_core.hashing import file_sha256
from iris_core.run_inputs import RunPreferences, newest_video, prepare_latest_video
from iris_worker.main import Cancelled, JobContext, run_analyze, run_job


class Clock:
    def __init__(self, tick=lambda: None):
        self.now = 0.0
        self.tick = tick

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds
        self.tick()


def test_preferences_round_trip_and_disabled_paths(tmp_path):
    prefs = RunPreferences(True, str(tmp_path), True, str(tmp_path / "GDS 레이아웃"))
    assert RunPreferences.from_json(prefs.to_json()) == prefs
    assert RunPreferences.from_json(RunPreferences().to_json()) == RunPreferences()


@pytest.mark.parametrize("change", [{"unknown": 1}, {"latest_video": "false"}, {"gds_folder": 5},
                                    {"schema": "future"}, {"latest_video": True}, {"video_folder": "relative"}])
def test_preferences_reject_invalid_records(change):
    record = json.loads(RunPreferences().to_json()) | change
    with pytest.raises(ValueError):
        RunPreferences.from_json(json.dumps(record))


def test_newest_uses_mtime_then_filename_and_ignores_subdirectories(tmp_path):
    for name, stamp in (("a.mp4", 20), ("B.MOV", 20), ("newest-name.m4v", 10), ("partial.mp4.tmp", 30)):
        path = tmp_path / name
        path.write_bytes(b"x")
        os.utime(path, ns=(stamp * 10**9, stamp * 10**9))
    (tmp_path / "nested.mp4").mkdir()
    (tmp_path / "nested.mp4/other.mp4").write_bytes(b"x")
    assert newest_video(tmp_path)[0].name == "B.MOV"


@pytest.mark.parametrize("missing", [False, True])
def test_empty_or_missing_folder_is_actionable(tmp_path, missing):
    with pytest.raises(UnsupportedInputError) as exc:
        newest_video(tmp_path / "missing" if missing else tmp_path)
    assert exc.value.code == ("video_folder_unavailable" if missing else "no_video")


def test_newest_empty_file_never_falls_back_to_older_clip(tmp_path, clip_factory, monkeypatch):
    clip_factory("old.mp4")
    new = tmp_path / "new.mp4"
    new.touch()
    os.utime(new, ns=(10**18 * 2, 10**18 * 2))
    monkeypatch.setattr(run_inputs, "time", Clock())
    with pytest.raises(UnsupportedInputError) as exc:
        prepare_latest_video(tmp_path, timeout_seconds=.3)
    assert exc.value.code == "video_not_ready"


def test_ready_real_clip_is_pinned_hashed_and_unchanged(tmp_path, clip_factory, monkeypatch):
    import cv2

    movie = clip_factory()
    digest = file_sha256(movie)
    clock = Clock()
    monkeypatch.setattr(run_inputs, "time", clock)
    cv2.setNumThreads(32)

    class GuardedDecoder(run_inputs.OpenCVDecoder):
        def open(self):
            assert not cv2.ocl.useOpenCL()
            assert 1 <= cv2.getNumThreads() <= run_inputs.runtime.OPENCV_THREADS_MAX
            return super().open()

    monkeypatch.setattr(run_inputs, "OpenCVDecoder", GuardedDecoder)
    selected = prepare_latest_video(tmp_path)
    assert selected.path == movie and selected.sha256 == digest == file_sha256(movie)
    assert clock.now >= 2 and selected.snapshot.size == movie.stat().st_size


def test_wait_for_writer_and_do_not_switch_to_a_later_arrival(tmp_path, clip_factory, monkeypatch):
    movie = clip_factory()
    payload = movie.read_bytes()
    movie.write_bytes(b"")
    ticked = []

    def tick():
        if ticked:
            return
        ticked.append(True)
        movie.write_bytes(payload)
        (tmp_path / "later.mp4").write_bytes(b"incomplete")
        os.utime(tmp_path / "later.mp4", ns=(2 * 10**18, 2 * 10**18))

    monkeypatch.setattr(run_inputs, "time", Clock(tick))
    result = prepare_latest_video(tmp_path)
    assert result.path == movie and result.sha256 == file_sha256(movie)


def test_source_change_while_hashing_fails(tmp_path, clip_factory, monkeypatch):
    movie = clip_factory()
    monkeypatch.setattr(run_inputs, "time", Clock())

    def changed(path, **kwargs):
        digest = file_sha256(path)
        with Path(path).open("ab") as f:
            f.write(b"changed")
        return digest

    monkeypatch.setattr(run_inputs, "file_sha256", changed)
    with pytest.raises(UnsupportedInputError) as exc:
        prepare_latest_video(tmp_path)
    assert exc.value.code == "input_changed" and movie.exists()


def test_disappeared_file_during_wait_is_not_replaced(tmp_path, clip_factory, monkeypatch):
    movie = clip_factory()
    monkeypatch.setattr(run_inputs, "time", Clock(lambda: movie.unlink(missing_ok=True)))
    with pytest.raises(UnsupportedInputError) as exc:
        prepare_latest_video(tmp_path)
    assert exc.value.code == "video_unavailable"


def test_replaced_candidate_is_rejected(tmp_path, clip_factory, monkeypatch):
    clip_factory()
    clock = Clock()
    original_read = run_inputs.FileSnapshot.read

    def reading(path):
        snapshot = original_read(path)
        return dataclasses.replace(snapshot, inode=snapshot.inode + (clock.now > 0))

    monkeypatch.setattr(run_inputs, "time", clock)
    monkeypatch.setattr(run_inputs.FileSnapshot, "read", reading)
    with pytest.raises(UnsupportedInputError) as exc:
        prepare_latest_video(tmp_path)
    assert exc.value.code == "input_changed"


def test_cancellation_during_readiness_starts_no_fusion(tmp_path, clip_factory, monkeypatch):
    movie = clip_factory()
    before = file_sha256(movie)
    ctx = JobContext(protocol.new_job("analyze", str(tmp_path), str(tmp_path / "out"), latest_video=True), io.StringIO())
    monkeypatch.setattr(run_inputs, "time", Clock(ctx.request_cancel))
    with pytest.raises(Cancelled):
        run_analyze(ctx)
    assert not (tmp_path / "out").exists() and file_sha256(movie) == before


def test_undecodable_newest_does_not_fall_back(tmp_path, clip_factory, monkeypatch):
    clip_factory("old.mp4")
    newest = tmp_path / "new.mp4"
    newest.write_bytes(b"broken video")
    os.utime(newest, ns=(2 * 10**18, 2 * 10**18))
    monkeypatch.setattr(run_inputs, "time", Clock())
    with pytest.raises(UnsupportedInputError) as exc:
        prepare_latest_video(tmp_path)
    assert exc.value.code == "open_failed"


def test_worker_binds_ready_candidate_to_expected_hash(tmp_path, clip_factory, monkeypatch):
    from iris_core import orchestrator

    movie = clip_factory()
    monkeypatch.setattr(run_inputs, "time", Clock())
    captured = []

    def auto(path, output, config, **kwargs):
        captured.append((path, kwargs["expected_input_sha256"]))
        return SimpleNamespace(path=None, status={"job_status": "needs_review"}, timings={})

    monkeypatch.setattr(orchestrator, "run_auto", auto)
    output = io.StringIO()
    job = protocol.new_job("analyze", str(tmp_path), str(tmp_path / "out"), latest_video=True)
    assert run_job(job, output) == protocol.EXIT_NEEDS_REVIEW
    assert captured == [(str(movie), file_sha256(movie))]
    selection = next(json.loads(line)["input_selection"] for line in output.getvalue().splitlines() if "input_selection" in line)
    assert selection["path"] == str(movie) and selection["sha256"] == file_sha256(movie)


@pytest.mark.parametrize("params", [{"latest_video": "yes"}, {"latest_video": True, "user_constraints": {}},
                                    {"latest_video": True, "expected_input_sha256": "0" * 64}])
def test_worker_refuses_invalid_or_rerun_folder_request(tmp_path, params):
    output = io.StringIO()
    assert run_job(protocol.new_job("analyze", str(tmp_path), str(tmp_path / "out"), **params), output) == protocol.EXIT_FAILED
    assert '"code": "bad_parameter"' in output.getvalue()


def test_in_progress_recording_resets_stability_interval(tmp_path, clip_factory, monkeypatch):
    clip_factory()
    clock = Clock()
    original_read = run_inputs.FileSnapshot.read

    def reading(path):
        snapshot = original_read(path)
        return dataclasses.replace(snapshot, mtime_ns=snapshot.mtime_ns + int(clock.now * 10))

    monkeypatch.setattr(run_inputs, "time", clock)
    monkeypatch.setattr(run_inputs.FileSnapshot, "read", reading)
    with pytest.raises(UnsupportedInputError) as exc:
        prepare_latest_video(tmp_path, stable_seconds=.2, timeout_seconds=.4)
    assert exc.value.code == "video_not_ready"


def test_folder_worker_produces_independently_verified_package(tmp_path, monkeypatch):
    from iris_core.verify import verify_run
    from iris_testkit.chipclip import black, chip_frames, write_clip

    movie = write_clip(tmp_path / "new.mp4", [black()] + chip_frames(
        [(0, 0), (3, -2), (-4, 1), (2, 3), (-1, -4), (5, 2)], gains=[1., .9, 1.1, .95, 1.05, .85]))
    digest = file_sha256(movie)
    monkeypatch.setattr(run_inputs, "time", Clock())
    output = io.StringIO()
    job = protocol.new_job("analyze", str(tmp_path), str(tmp_path / "runs"), latest_video=True)
    assert run_job(job, output) == protocol.EXIT_COMPLETE
    events = [json.loads(line) for line in output.getvalue().splitlines()]
    package = Path(next(e["package"] for e in events if e["event"] == "result"))
    manifest = json.loads((package / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["input"]["filename"] == movie.name
    assert manifest["input"]["sha256"] == digest == file_sha256(movie)
    assert verify_run(package)["passed"]
