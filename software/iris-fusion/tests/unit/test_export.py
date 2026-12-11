"""ZIP export with reopen verification and safe extraction of untrusted packages (r3 §13.2, §17.4; IRIS-017; T33)."""

import json
import shutil
import stat
import zipfile

import pytest

from iris_core.export import export_zip, safe_extract, verify_zip
from iris_core.verify import verify_run

from .test_package_verify import _build


@pytest.fixture(scope="module")
def package(tmp_path_factory):
    path, _ = _build(tmp_path_factory.mktemp("exp"), seed=3)
    return path


def test_export_reopens_and_matches_hash_index(package, tmp_path):
    report = export_zip(package, tmp_path / "pkg.zip")
    assert report["passed"], report["problems"]
    assert report["checked"] > 10
    with zipfile.ZipFile(tmp_path / "pkg.zip") as z:
        names = z.namelist()
        for name in names:
            relative = name.removeprefix("IRIS/")
            assert z.read(name) == (package / relative).read_bytes()
            if relative.endswith(".png"):
                assert z.getinfo(name).compress_type == zipfile.ZIP_STORED
    assert all(n.startswith("IRIS/") for n in names)
    assert "IRIS/manifest.json" in names
    assert not any(n.endswith(".partial") or ".iris-run-marker" in n for n in names)


def test_extracted_export_verifies_independently(package, tmp_path):
    export_zip(package, tmp_path / "pkg.zip")
    # Exercise the conventional Windows path budget in a realistic deep folder.
    target = tmp_path / ("demo-" + "x" * max(1, 160 - len(str(tmp_path))))
    dest = safe_extract(tmp_path / "pkg.zip", target)
    assert max(len(str(p)) for p in dest.rglob("*") if p.is_file()) < 240
    assert verify_run(dest / "IRIS", "canonical")["passed"]


def test_export_refuses_inside_run_folder_and_overwrite(package, tmp_path):
    with pytest.raises(ValueError, match="outside"):
        export_zip(package, package / "self.zip")
    (tmp_path / "exists.zip").write_bytes(b"keep")
    with pytest.raises(FileExistsError):
        export_zip(package, tmp_path / "exists.zip")
    assert (tmp_path / "exists.zip").read_bytes() == b"keep"


def test_export_refuses_unverified_run(package, tmp_path):
    copy = tmp_path / package.name
    shutil.copytree(package, copy)
    man = json.loads((copy / "manifest.json").read_text(encoding="utf-8"))
    man["status"]["source_verification"] = "failed"
    (copy / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    with pytest.raises(ValueError, match="verification"):
        export_zip(copy, tmp_path / "x.zip")
    assert not (tmp_path / "x.zip").exists() and not (tmp_path / "x.zip.partial").exists()


def _rewrite(src, dst, mutate):
    with zipfile.ZipFile(src) as zin, zipfile.ZipFile(dst, "w") as zout:
        for info in zin.infolist():
            data = mutate(info.filename, zin.read(info))
            if data is not None:
                zout.writestr(info.filename, data)


def test_reopen_detects_tampered_missing_and_extra_members(package, tmp_path):
    export_zip(package, tmp_path / "pkg.zip")
    root = "IRIS"

    def flip(name, data):
        return data[:-1] + bytes([data[-1] ^ 1]) if name.endswith("images/consensus_source.png") else data

    _rewrite(tmp_path / "pkg.zip", tmp_path / "tampered.zip", flip)
    assert any("hash mismatch images/consensus_source.png" in p for p in verify_zip(tmp_path / "tampered.zip", root)["problems"])

    _rewrite(tmp_path / "pkg.zip", tmp_path / "missing.zip", lambda n, d: None if n.endswith("maps/composite_source_slot.npy") else d)
    assert any("missing member maps/composite_source_slot.npy" in p for p in verify_zip(tmp_path / "missing.zip", root)["problems"])

    with zipfile.ZipFile(tmp_path / "pkg.zip") as zin, zipfile.ZipFile(tmp_path / "extra.zip", "w") as zout:
        for info in zin.infolist():
            zout.writestr(info.filename, zin.read(info))
        zout.writestr(f"{root}/images/unlisted.png", b"x")
    assert not verify_zip(tmp_path / "extra.zip", root)["passed"]


@pytest.mark.parametrize("name", ["/abs.txt", "../up.txt", "a/../../up.txt", "C:/drive.txt", "..\\up.txt"])
def test_safe_extract_rejects_unsafe_paths(tmp_path, name):
    z = tmp_path / "bad.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("ok/readme.txt", b"fine")
        zf.writestr(name, b"evil")
    with pytest.raises(ValueError):
        safe_extract(z, tmp_path / "dest")
    assert not (tmp_path / "up.txt").exists()
    assert not (tmp_path / "dest" / "ok" / "readme.txt").exists()  # validation happens before anything is written


def test_safe_extract_rejects_links_and_duplicates(tmp_path):
    z = tmp_path / "link.zip"
    info = zipfile.ZipInfo("pkg/link")
    info.external_attr = (stat.S_IFLNK | 0o777) << 16
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr(info, "../../../Windows")
    with pytest.raises(ValueError, match="link"):
        safe_extract(z, tmp_path / "d1")
    z2 = tmp_path / "dup.zip"
    with zipfile.ZipFile(z2, "w") as zf:
        zf.writestr("pkg/A.txt", b"1")
        zf.writestr("pkg/a.txt", b"2")  # distinct in the archive, the same file on Windows
    with pytest.raises(ValueError, match="duplicate"):
        safe_extract(z2, tmp_path / "d2")
    z3 = tmp_path / "dup_exact.zip"
    with zipfile.ZipFile(z3, "w") as zf:
        zf.writestr("pkg/a.txt", b"1")
        with pytest.warns(UserWarning):
            zf.writestr("pkg/a.txt", b"2")
    with pytest.raises(ValueError, match="duplicate"):
        safe_extract(z3, tmp_path / "d3")


def test_safe_extract_rejects_declared_size_lies(tmp_path, monkeypatch):
    import iris_core.export as ex

    z = tmp_path / "big.zip"
    with zipfile.ZipFile(z, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("pkg/zeros.bin", b"\0" * 5_000_000)
    monkeypatch.setattr(ex, "MAX_TOTAL_BYTES", 1_000_000)
    with pytest.raises(ValueError, match="size limit"):
        safe_extract(z, tmp_path / "d")


def test_viewer_asset_is_self_contained():
    from importlib import resources

    html = resources.files("iris_core").joinpath("assets/viewer.html").read_text(encoding="utf-8")
    assert "iris.run.v1" in html
    for needle in ("http://", "https://", "<script src", "<link ", "fetch(", "XMLHttpRequest", "import("):
        assert needle not in html, needle
