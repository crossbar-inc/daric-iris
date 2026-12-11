"""Compact permanent output must never reduce the capabilities of a live result."""

import dataclasses
import json
import shutil
import threading
from pathlib import Path

import pytest

from iris_core import package_storage, protocol
from iris_core.enhance import ViewParams, create_view
from iris_core.hashing import file_sha256
from iris_core.package_archive import accept_live_archive, open_archive, publish_archive
from iris_core.package_storage import StorageLease, generation_workspace, recoverable, sweep_archived
from iris_core.verification_reuse import publication_receipt

from .test_gds_inspection import inspection_data  # noqa: F401
from .test_gui_gds_preload import spin
from .test_gui_run_settings import gui  # noqa: F401
from .test_package_archive import archive_source  # noqa: F401


def finish_job(lease, job, source):
    root = lease.path / "work" / source.name
    shutil.copytree(source, root)
    mode = job["params"]["output_mode"]
    archive = publish_archive(root, Path(job["output_dir"]) / f"{root.name}-{mode}.zip", mode)
    return {"event": "result", "job_id": job["job_id"], "status": "complete", "live_package": str(root),
            "verification_receipt": publication_receipt(root), "package_zip": archive["zip"], "archive": archive}


@pytest.mark.parametrize("mode", ["compact", "full"])
def test_live_result_keeps_every_tool_and_saves_new_variants(gui, archive_source, inspection_data, tmp_path, monkeypatch, mode):  # noqa: F811
    app, make, jobs, dialogs = gui
    monkeypatch.setattr(package_storage, "cache_root", lambda: tmp_path / "cache")
    win = make()
    win.input_path = str(tmp_path / "original.mp4")
    win.apply_run_preferences(dataclasses.replace(win.run_preferences, output_mode=mode,
                                                default_gds=True, gds_folder=str(inspection_data[2])))
    win.start_analyze()
    job = jobs[-1]
    lease = win._generation_leases[job["job_id"]]
    assert generation_workspace(job["params"]["working_storage"]) == lease.path / "work"
    event = finish_job(lease, job, archive_source)
    assert sweep_archived() == 0 and lease.path.exists()
    win._on_event(event)
    win._on_finished(0, "normal")
    spin(app, lambda: win._active_archive is not None)
    active = win._active_archive
    root, original = active.root, active.archive
    digest = file_sha256(original)
    assert active.live and active.mode == mode and win.model.root == root
    assert win._compact_root is None
    assert win.export_btn.isEnabled() and win.adv_btn.isEnabled() and win.source_panel.isEnabled()
    for i in range(win.tabs.count()):
        assert win.tabs.tabText(i) != "Lightweight review" and win.tabs.isTabEnabled(i)
        win.tabs.setCurrentIndex(i)
        assert win.tabs.currentIndex() == i
    assert win.model.lookup("best_region", 10, 10).valid
    assert not win.model.lookup("best_region", 1, 10).valid
    assert win.model.source_frame(0).size and win.model.slot_map("consensus").size
    assert win.proc_tab.view_box.count() > 0
    win.tabs.setCurrentWidget(win.gds_tab)
    spin(app, lambda: win.gds_tab.projection is not None)
    assert win.gds_tab.scan.review is None
    assert win.gds_tab.reference.root == inspection_data[2]
    # Saving after compact export uses the complete live source and republishes
    # the selected compact format, including the new actual variant.
    active.lease.modified()
    rec = create_view(root, "consensus", ViewParams(gamma=.81))
    win._save_updated_archive()
    spin(app, lambda: active.archive != original)
    saved = active.archive
    assert file_sha256(original) == digest and root.exists() and sweep_archived() == 0
    assert win.model.lookup("best_region", 10, 10).valid
    opened = open_archive(saved, storage_base=tmp_path / "check")
    assert opened.mode == mode and file_sha256(opened.root / rec["output"]["path"]) == rec["output"]["sha256"]
    opened.lease.release()
    win.close()
    assert not root.exists() and saved.exists() and file_sha256(original) == digest
    again = make()
    again.open_package_zip(str(saved))
    spin(app, lambda: again._active_archive is not None)
    assert again._active_archive.mode == mode and not again._active_archive.live
    assert (again._compact_root is not None) == (mode == "compact")
    assert all(again.tabs.tabText(i) != "Lightweight review" for i in range(again.tabs.count()))
    assert not dialogs


def test_live_retirement_waits_for_readers_and_restores_full_tabs(gui, archive_source, tmp_path, monkeypatch):  # noqa: F811
    app, make, jobs, _ = gui
    monkeypatch.setattr(package_storage, "cache_root", lambda: tmp_path / "cache")
    win = make()
    win.input_path = str(tmp_path / "original.mp4")
    win.start_analyze()
    job = jobs[-1]
    ev = finish_job(win._generation_leases[job["job_id"]], job, archive_source)
    win._on_event(ev)
    win._on_finished(0, "normal")
    spin(app, lambda: win._active_archive is not None)
    live = win._active_archive
    ready, release = threading.Event(), threading.Event()
    def reader(check, report):
        ready.set()
        release.wait(10)
    win._base_jobs.submit(reader, lambda *_: None)
    spin(app, ready.is_set)
    try:
        win.open_package_zip(str(live.archive))
        spin(app, lambda: win._active_archive is not live)
        win._collect_archives()
        assert live.root.exists()
    finally:
        release.set()
    spin(app, lambda: not win._base_jobs.pending and not win.gds_tab.jobs.pending and not win._gds_jobs.pending)
    win._collect_archives()
    assert not live.root.exists()
    win.load_package(str(archive_source))
    assert win._compact_root is None
    assert win.tabs.indexOf(win.consensus_panel) == 1 and win.source_panel.isEnabled()
    assert win.model.lookup("best_region", 10, 10).valid


@pytest.mark.parametrize("failure", ["export", "cancel", "shutdown"])
def test_live_failure_keeps_completed_work(gui, archive_source, tmp_path, monkeypatch, failure):  # noqa: F811
    _, make, jobs, _ = gui
    monkeypatch.setattr(package_storage, "cache_root", lambda: tmp_path / "cache")
    win = make()
    win.input_path = str(tmp_path / "original.mp4")
    win.start_analyze()
    lease = win._generation_leases[jobs[-1]["job_id"]]
    root = lease.path / "work" / "recover"
    shutil.copytree(archive_source, root)
    if failure != "shutdown":
        win._on_event({"event": "result", "status": "cancelled" if failure == "cancel" else "failed"})
        win._on_finished(3 if failure == "cancel" else 1, "normal")
    win.close()
    assert root in recoverable() and sweep_archived() == 0
    assert file_sha256(root / "manifest.json") == file_sha256(archive_source / "manifest.json")


def test_live_binding_rejects_other_jobs_and_changed_sources(archive_source, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setattr(package_storage, "cache_root", lambda: tmp_path / "cache")
    lease = StorageLease()
    job = protocol.new_job("analyze", str(tmp_path / "original.mp4"), str(tmp_path / "out"),
                           output_mode="compact", working_storage=lease.generation_descriptor())
    event = finish_job(lease, job, archive_source)
    with pytest.raises(ValueError, match="active job"):
        accept_live_archive(lease, {**event, "job_id": "another"}, job)
    root = Path(event["live_package"])
    manifest = json.loads((root / "manifest.json").read_text())
    (root / manifest["products"][0]["image"]).write_bytes(b"changed")
    with pytest.raises(ValueError):
        accept_live_archive(lease, event, job)
    assert not lease.release() and root in recoverable()


def test_generation_storage_rejects_unowned_reused_or_inactive_work(tmp_path, monkeypatch):
    monkeypatch.setattr(package_storage, "cache_root", lambda: tmp_path / "cache")
    lease = StorageLease()
    descriptor = lease.generation_descriptor()
    with pytest.raises(ValueError, match="app-owned"):
        generation_workspace({**descriptor, "path": str(tmp_path)})
    with pytest.raises(ValueError, match="descriptor"):
        generation_workspace({**descriptor, "unexpected": True})
    assert generation_workspace(descriptor) == lease.path / "work"
    lease.lock.close()  # simulate GUI death before the worker starts
    with pytest.raises(ValueError, match="active owner"):
        generation_workspace(descriptor)
    (lease.path / "work").mkdir()
    with pytest.raises(ValueError, match="fresh"):
        generation_workspace(descriptor)
    assert lease.release(discard=True)
