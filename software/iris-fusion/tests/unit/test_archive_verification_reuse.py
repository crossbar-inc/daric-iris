"""IRIS-094: same-worker reuse binds every primary byte and rechecks derivatives."""
import json
import shutil

import pytest

from iris_core import verify
from iris_core.export import verify_zip
from iris_core.hashing import file_sha256
from iris_core.package_archive import publish_archive
from iris_core.verification_reuse import VerifiedPublication, publication_receipt

from .test_package_archive import archive_source  # noqa: F401


def receipt(root):
    record = publication_receipt(root)
    assert record is not None
    return VerifiedPublication(root.resolve(), record["manifest_sha256"])


@pytest.mark.parametrize("mode", ["full", "compact"])
def test_live_export_rebinds_verified_primary_without_recomputing(archive_source, tmp_path, monkeypatch, mode):  # noqa: F811
    live = receipt(archive_source)
    monkeypatch.setattr(verify, "verify_run", lambda *a, **k: pytest.fail("live primary must be reused"))
    target = tmp_path / "live.zip"
    assert publish_archive(archive_source, target, mode, verified_publication=live)["passed"]
    assert verify_zip(target)["passed"]


def test_ordinary_export_still_verifies_exhaustively(archive_source, tmp_path, monkeypatch):  # noqa: F811
    calls = []
    original = verify.verify_run
    def check(*args, **kwargs):
        calls.append(args)
        return original(*args, **kwargs)
    monkeypatch.setattr(verify, "verify_run", check)
    assert publish_archive(archive_source, tmp_path / "ordinary.zip", "full")["passed"]
    assert len(calls) == 1


@pytest.mark.parametrize("mode", ["full", "compact"])
@pytest.mark.parametrize("mutation", ["primary", "map", "manifest", "index", "source", "view", "lineage"])
def test_live_export_rejects_mutations(archive_source, tmp_path, mutation, mode):  # noqa: F811
    root = tmp_path / "run"
    shutil.copytree(archive_source, root)
    live = receipt(root)
    paths = {"primary": "images/reference_source.png", "map": "maps/reference_source_slot.npy",
             "manifest": "manifest.json", "index": "provenance/file_hashes.json", "source": "sources/original_video.mp4"}
    if mutation in paths:
        path = root / paths[mutation]
        path.write_bytes(path.read_bytes() + b" ")
    else:
        meta = next((root / "views").glob("*.json"))
        record = json.loads(meta.read_text())
        if mutation == "view":
            path = root / record["output"]["path"]
            path.write_bytes(path.read_bytes() + b"changed")
        else:
            record["parents"][0]["sha256"] = "0" * 64
            meta.write_text(json.dumps(record))
    target = tmp_path / "rejected.zip"
    with pytest.raises((ValueError, OSError)):
        publish_archive(root, target, mode, verified_publication=live)
    assert not target.exists()


def test_live_export_refuses_other_root_and_wire_receipt(archive_source, tmp_path):  # noqa: F811
    wrong = VerifiedPublication(tmp_path, file_sha256(archive_source / "manifest.json"))
    for bad in (wrong, publication_receipt(archive_source)):
        with pytest.raises(ValueError):
            publish_archive(archive_source, tmp_path / "bad.zip", "full", verified_publication=bad)
