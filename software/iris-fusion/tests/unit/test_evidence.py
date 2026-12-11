"""Evidence records use portable paths and state the producing commit."""

import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from iris_core.evidence import REPO_ROOT, portable_path, source_state


def test_paths_are_relative_to_the_most_specific_anchor(tmp_path):
    out = tmp_path / "run output ü"
    f = out / "probe" / "probe.json"
    assert portable_path(f, {"<outdir>": out}) == "<outdir>/probe/probe.json"
    assert portable_path(out, {"<outdir>": out}) == "<outdir>"
    assert portable_path(REPO_ROOT / "src" / "iris_core" / "evidence.py") == "<repo>/src/iris_core/evidence.py"
    assert portable_path(Path(tempfile.gettempdir()) / "x" / "y.txt") == "%TEMP%/x/y.txt"
    assert portable_path(None) is None
    assert portable_path(out / "Run_ID_T2.zip", {"<outdir>": out}) == "<outdir>/Run_ID_T2.zip"  # original case is kept


def test_paths_never_reveal_the_user_profile(tmp_path):
    home = str(Path.home())
    for p in (Path.home() / "Documents" / "clip.mp4", tmp_path / "a.png", Path(sys.executable)):
        text = portable_path(p)
        assert home.lower() not in text.lower() and not re.match(r"^[A-Za-z]:", text), text
        assert "\\" not in text


def test_outside_every_anchor_keeps_only_the_file_name(monkeypatch):
    if os.name != "nt":
        pytest.skip("drive-letter layout is Windows-specific")
    for var in ("LOCALAPPDATA", "APPDATA", "USERPROFILE", "SystemRoot", "ProgramFiles", "ProgramFiles(x86)", "ProgramData"):
        monkeypatch.delenv(var, raising=False)
    assert portable_path(r"Z:\some\private place\secret.dll") == "<external>/secret.dll"


def test_source_state_reports_commit_and_dirty_flag():
    st = source_state()
    in_repo = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True).returncode == 0
    if not in_repo:
        assert st["git_commit"] is None and st["git_dirty"] is None
        return
    assert re.fullmatch(r"[0-9a-f]{40}(?:[0-9a-f]{24})?", st["git_commit"])
    assert isinstance(st["git_dirty"], bool)


def test_cli_version_reports_source_state():
    r = subprocess.run([sys.executable, "-m", "iris_cli", "version"], capture_output=True, text=True, cwd=REPO_ROOT)
    assert r.returncode == 0, r.stderr
    info = json.loads(r.stdout)
    assert set(info["source_state"]) == {"git_commit", "git_dirty", "source"}


def test_package_manifest_records_the_producing_build(tmp_path):
    from .test_package_verify import _build

    path, report = _build(tmp_path, seed=1)
    assert report["passed"]
    man = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    assert set(man["app_build"]) == {"git_commit", "git_dirty", "source"}
