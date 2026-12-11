"""Fail closed on missing or changed redistribution source material."""

import hashlib
import importlib.util
import io
import tarfile
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("gds_distribution", Path(__file__).parents[2] / "packaging/gds_distribution.py")
distribution = importlib.util.module_from_spec(spec)
spec.loader.exec_module(distribution)


@pytest.mark.parametrize("build_script", ["setup.py", "pyproject.toml"])
def test_source_archive_has_build_sources_and_matches_lock(tmp_path, build_script):
    archive = tmp_path / "source.tar.gz"
    with tarfile.open(archive, "w:gz") as stream:
        for name in (build_script, "src/library.cpp"):
            entry = tarfile.TarInfo("package/" + name)
            entry.size = 1
            stream.addfile(entry, io.BytesIO(b"x"))
    pinned = {"size": archive.stat().st_size, "hash": "sha256:" + hashlib.sha256(archive.read_bytes()).hexdigest()}
    distribution.verify_archive(archive, pinned)
    archive.write_bytes(archive.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="uv.lock"):
        distribution.verify_archive(archive, pinned)
