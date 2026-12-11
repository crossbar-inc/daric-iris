"""A live publication can reuse pixel verification, but never changed bytes or disk claims."""

import json
import shutil

import pytest

from iris_core import gds_inspection as gi
from iris_core.protocol import new_job
from iris_core.verification_reuse import from_publication_event, publication_receipt

from .test_gds_inspection import inspection_data  # noqa: F401


def event_for(run, job):
    return {"event": "artifact", "role": "run_package", "job_id": job["job_id"], "path": str(run),
            "verification_receipt": publication_receipt(run)}


def test_external_open_verifies_and_refresh_reuses_only_unchanged_bytes(inspection_data, monkeypatch):  # noqa: F811
    run = inspection_data[1]
    calls = []
    original = gi.verify_run

    def verify(*args, **kwargs):
        calls.append(args[0])
        return original(*args, **kwargs)

    monkeypatch.setattr(gi, "verify_run", verify)
    scan = gi.load_scan(run)
    refreshed = gi.load_scan(run, verification=scan.verification)
    assert refreshed == scan and calls == [run]
    gi.load_scan(run)  # a separate open still verifies, regardless of the saved passed report
    assert calls == [run, run]


@pytest.mark.parametrize("member", ["manifest.json", "provenance/registration.json", "provenance/file_hashes.json",
                                    "provenance/verification.json", "source", "extra", "missing"])
def test_live_receipt_rejects_changed_package(inspection_data, tmp_path, monkeypatch, member):  # noqa: F811
    run = tmp_path / "run"
    shutil.copytree(inspection_data[1], run)
    job = new_job("analyze", str(tmp_path / "movie.avi"), str(tmp_path))
    receipt = from_publication_event(event_for(run, job), job)
    assert receipt is not None
    monkeypatch.setattr(gi, "verify_run", lambda *a, **k: pytest.fail("must reject, not fall back to expensive verification"))
    scan = gi.load_scan(run, verification=receipt)
    path = scan.source.path if member in ("source", "missing") else run / member
    if member == "extra":
        path.write_bytes(b"new unindexed data")
    elif member == "missing":
        path.unlink()
    elif member.endswith(".json"):
        path.write_bytes(path.read_bytes() + b" ")
    else:
        path.write_bytes(path.read_bytes() + b"changed")
    with pytest.raises((ValueError, OSError), match="changed|hash|No such|cannot find"):
        gi.load_scan(run, verification=receipt)


@pytest.mark.parametrize("change", ["job", "kind", "role", "path", "root", "extra", "null_hash", "schema", "no_job"])
def test_receipt_requires_live_job_and_strict_schema(inspection_data, tmp_path, change):  # noqa: F811
    run = inspection_data[1]
    job = new_job("analyze", str(tmp_path / "movie.avi"), str(run.parent))
    event = event_for(run, job)
    if change == "job":
        event["job_id"] = "stale"
    elif change == "kind":
        job["kind"] = "verify"
    elif change == "role":
        event["role"] = "preview"
    elif change == "path":
        event["path"] = str(tmp_path)
    elif change == "root":
        job["output_dir"] = str(tmp_path)
    elif change == "extra":
        event["verification_receipt"]["skip_checks"] = True
    elif change == "null_hash":
        event["verification_receipt"]["manifest_sha256"] = None
    elif change == "schema":
        event["verification_receipt"]["schema"] = "unknown"
    else:
        job = None
    assert from_publication_event(event, job) is None


def test_partial_verification_never_issues_receipt(inspection_data, tmp_path):  # noqa: F811
    run = tmp_path / "run"
    shutil.copytree(inspection_data[1], run)
    path = run / "provenance/verification.json"
    report = json.loads(path.read_text())
    report["incomplete"] = True
    path.write_text(json.dumps(report))
    assert publication_receipt(run) is None


def test_cancel_unchanged_file_check(inspection_data):  # noqa: F811
    scan = gi.load_scan(inspection_data[1])

    def cancel():
        raise InterruptedError("cancelled")

    with pytest.raises(InterruptedError, match="cancelled"):
        gi.load_scan(scan.root, verification=scan.verification, cancel_check=cancel)
