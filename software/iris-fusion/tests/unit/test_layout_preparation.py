"""Real supervised raw GDS orchestration, with no scan fixture or video input."""

from dataclasses import replace

import numpy as np
import pytest

from iris_core import layout_preparation as prep
from iris_core.gds_preflight import inspect_gds
from iris_core.hashing import file_sha256
from iris_core.layout_process import backend_command
from iris_core.layout_reference_pack import _json, open_reference

from .test_layout_offline import fixture


def raw_fixture(tmp_path):
    path = fixture(tmp_path)
    attempt = tmp_path / "attempt"
    attempt.mkdir()
    return prep.RawLayout(path, file_sha256(path), inspect_gds(path), attempt)


def settings():
    return prep.PreparationSettings("TOP", ((1, 0), (2, 0)), 2)


def test_real_scan_free_inspect_prepare_and_independent_reopen(tmp_path):
    path = fixture(tmp_path)
    before = file_sha256(path)
    stages = []
    raw = prep.inspect_raw(path, tmp_path / "library", progress=lambda *x: stages.append(x))
    assert raw.inventory == inspect_gds(path)  # Python oracle remains independent of native preflight.
    assert raw.layers == ((1, 0), (2, 0))
    reference = prep.prepare_raw(raw, settings(), progress=lambda *x: stages.append(x))
    manifest, arrays = open_reference(reference.root)
    assert manifest == reference.manifest and len(arrays) == 3
    for saved, reopened in zip(reference.masks, arrays, strict=True):
        np.testing.assert_array_equal(saved, reopened)
    assert file_sha256(path) == before
    assert manifest["identity"]["grid"]["scope"] == "selected_cell_extent"
    record = _json(raw.attempt / "preparation.json")
    assert record["status"] == "complete"
    assert record["resources"]["backend_job_membership_verified"]
    assert record["resources"]["deadline_s"] == 43200
    assert record["resources"]["backend_job_cap_bytes"] <= 2462714675
    assert any("tile" in stage.lower() for stage, *_ in stages)
    with pytest.raises(FileExistsError):
        prep.prepare_raw(raw, settings())  # Never overwrite an earlier attempt.


@pytest.mark.parametrize("bad", [prep.PreparationSettings("LEAF", ((1, 0),)),
                                prep.PreparationSettings("TOP", ()),
                                prep.PreparationSettings("TOP", ((9, 0),)),
                                prep.PreparationSettings("TOP", ((1, 0), (1, 0))),
                                prep.PreparationSettings("TOP", ((1, 0),), .0015)])
def test_invalid_settings_refused_before_worker(tmp_path, monkeypatch, bad):
    raw = raw_fixture(tmp_path)
    monkeypatch.setattr(prep, "run_backend", lambda *a, **k: pytest.fail("must not run"))
    with pytest.raises(ValueError):
        prep.prepare_raw(raw, bad)
    assert not (raw.attempt / "preparation").exists()


def test_changed_source_fails_before_rendering(tmp_path, monkeypatch):
    raw = raw_fixture(tmp_path)
    raw = replace(raw, sha256="f" * 64)
    monkeypatch.setattr(prep, "run_backend", lambda *a, **k: pytest.fail("must not run"))
    with pytest.raises(ValueError, match="changed since inspection"):
        prep.prepare_raw(raw, settings())
    assert _json(raw.attempt / "preparation.json")["status"] == "failed"
    assert not (raw.attempt / "reference").exists()


def test_cancel_stops_real_worker_and_preserves_diagnostics(tmp_path):
    raw = raw_fixture(tmp_path)
    def report(stage, *_):
        if "Native GDS" in stage:
            raise InterruptedError("cancel test")
    with pytest.raises(InterruptedError):
        prep.prepare_raw(raw, settings(), progress=report)
    assert _json(raw.attempt / "preparation.json")["status"] == "cancelled"
    supervisor = _json(raw.attempt / "preparation/supervisor-result.json")
    assert supervisor["status"] == "cancelled" and supervisor["backend_job_membership_verified"]
    assert not (raw.attempt / "reference").exists()
    assert (raw.attempt / "preparation/supervisor-memory.jsonl").is_file()


def test_final_reopen_failure_never_publishes(tmp_path, monkeypatch):
    raw = raw_fixture(tmp_path)
    def refuse(*args, **kwargs):
        raise ValueError("independent reopen failed")
    monkeypatch.setattr(prep.inspection, "load_reference", refuse)
    with pytest.raises(ValueError, match="independent reopen"):
        prep.prepare_raw(raw, settings())
    assert not (raw.attempt / "reference").exists()
    assert (raw.attempt / "preparation/reference.ready").exists()  # diagnostic candidate, not publication
    assert _json(raw.attempt / "preparation.json")["status"] == "failed"


@pytest.mark.parametrize("change_source", [False, True])
def test_cancel_or_source_change_during_final_verification_prevents_publication(tmp_path, monkeypatch, change_source):
    raw = raw_fixture(tmp_path)
    original = prep.inspection.load_reference
    def reopen(*args, **kwargs):
        reference = original(*args, **kwargs)
        if change_source:
            with raw.path.open("ab") as stream:
                stream.write(b"changed")
        return reference
    monkeypatch.setattr(prep.inspection, "load_reference", reopen)
    def report(stage, *_):
        if not change_source and stage == "Final original-file integrity check":
            raise InterruptedError("late cancel")
    with pytest.raises(ValueError if change_source else InterruptedError):
        prep.prepare_raw(raw, settings(), progress=report)
    assert not (raw.attempt / "reference").exists()
    assert _json(raw.attempt / "preparation.json")["status"] == ("failed" if change_source else "cancelled")


def test_unavailable_runtime_and_disk_refusal(tmp_path, monkeypatch):
    monkeypatch.setattr(prep.sys, "frozen", True, raising=False)
    with pytest.raises(ValueError, match="installer"):
        prep.inspect_raw(tmp_path / "absent.gds", tmp_path / "library")
    monkeypatch.setattr(prep.sys, "frozen", False)
    monkeypatch.setattr(prep.importlib.metadata, "version", lambda _: "wrong")
    with pytest.raises(ValueError, match="uv sync --locked"):
        prep.require_runtime()
    monkeypatch.setattr(prep, "require_runtime", lambda: None)
    monkeypatch.setattr(prep.shutil, "disk_usage", lambda _: type("Disk", (), {"free": 1})())
    with pytest.raises(ValueError, match="4 GiB"):
        prep.inspect_raw(fixture(tmp_path), tmp_path / "library")
    assert not list((tmp_path / "library").iterdir())


def test_frozen_runtime_uses_bundled_worker_and_rejects_stale_metadata(tmp_path, monkeypatch):
    monkeypatch.setattr(prep.sys, "frozen", True, raising=False)
    monkeypatch.setattr(prep.sys, "executable", str(tmp_path / "IRIS Fusion.exe"))
    (tmp_path / "iris-gds.exe").touch()
    prep.require_runtime()
    request = tmp_path / "요청 with spaces.json"
    assert backend_command(request) == [str(tmp_path / "iris-gds.exe"), str(request)]
    monkeypatch.setattr(prep.importlib.metadata, "version", lambda _: "wrong")
    with pytest.raises(ValueError, match="Reinstall IRIS Fusion"):
        prep.require_runtime()
    monkeypatch.setattr(prep.sys, "frozen", False)
    assert backend_command(request) == [prep.sys.executable, "-m", "iris_core.layout_backend", str(request)]
