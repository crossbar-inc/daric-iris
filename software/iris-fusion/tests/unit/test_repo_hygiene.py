"""Repository hygiene guard (tools/check_repo_hygiene.py): private data, media and binaries never enter git."""

import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / "tools" / "check_repo_hygiene.py"


def _load():
    spec = importlib.util.spec_from_file_location("check_repo_hygiene", TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _in_git_repo() -> bool:
    if shutil.which("git") is None:
        return False
    r = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=ROOT, capture_output=True, text=True)
    return r.returncode == 0 and Path(r.stdout.strip()).resolve() == ROOT.parents[1]


def test_every_tracked_file_passes_the_hygiene_check():
    if not _in_git_repo():
        pytest.skip("not inside the project's git repository")
    r = subprocess.run([sys.executable, str(TOOL), "--all"], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_rules_flag_private_paths_types_images_size_links_and_copies():
    h = _load()
    entries = [
        ("100644", "a", "private_fixtures/iris_evidence/README.md"),
        ("100644", "b", "iris-implementation-agent-handoff/reference/notes.txt"),
        ("100644", "c", "docs/clip.MP4"),
        ("100644", "d", "maps/x.npy"),
        ("100644", "e", "dist/setup.exe"),
        ("100644", "f", "packaging/sign.pfx"),
        ("100644", "g", "docs/figure.png"),
        ("100644", "h", "docs/big.md"),
        ("120000", "i", "docs/link"),
        ("100644", "j", "docs/renamed_copy.md"),
        ("100644", "k", "packaging/signing_password.txt"),
        ("100644", "l", "src/ok.py"),
        ("100644", "m", "src/__init__.py"),
        ("100644", "n", "gds/daric-gds.zip"),
        ("100644", "o", "software/iris-fusion/native/target/release/build/output"),
    ]
    blobs = {"a": b"x", "b": b"y", "c": b"v", "d": b"n", "e": b"e", "f": b"k", "g": b"p", "h": b"0" * (h.MAX_BYTES + 1),
             "j": b"private bytes", "k": b"pw", "l": b"print('ok')\n", "m": b"", "n": b"unreviewed ZIP", "o": b"build output"}
    import hashlib

    forbidden = {hashlib.sha256(b"private bytes").hexdigest(): "private_fixtures/iris_evidence/x.json",
                 hashlib.sha256(b"").hexdigest(): "never compared (empty)"}
    problems = h.check(entries, blobs, forbidden)
    flagged = {p.split(":")[0] for p in problems}
    assert flagged == {e[2] for e in entries} - {"src/ok.py", "src/__init__.py"}, problems
    assert any("identical to private file" in p for p in problems)


def test_staged_mode_blocks_and_then_allows(tmp_path, monkeypatch):
    if shutil.which("git") is None:
        pytest.skip("git not available")
    h = _load()
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=repo, check=True)
    (repo / "ok.py").write_text("x = 1\n", encoding="utf-8")
    (repo / "frames.npy").write_bytes(b"\x93NUMPY")
    subprocess.run(["git", "add", "ok.py", "frames.npy"], cwd=repo, check=True)
    monkeypatch.setattr(h, "ROOT", repo)
    assert h.main(["--staged"]) == 1
    subprocess.run(["git", "rm", "-q", "--cached", "frames.npy"], cwd=repo, check=True)
    assert h.main(["--staged"]) == 0
