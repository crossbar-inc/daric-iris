"""Evidence helpers: portable (non-identifying) paths and the source state of the code that produced a record.

Evidence files, self-test results and release reports must not reveal the operator's profile or machine layout
and must identify the code that produced them:

* ``portable_path`` writes a path relative to a named anchor (``<outdir>/probe/probe.json``, ``<app>/_internal/...``,
  ``%TEMP%/...``), never as an absolute path.
* ``source_state`` returns the git commit and a dirty flag. Frozen builds report the state embedded at build time.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from importlib import resources
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def _default_bases() -> list[tuple[str, str]]:
    bases: list[tuple[str, str]] = []
    if getattr(sys, "frozen", False):
        bases.append(("<app>", str(Path(sys.executable).resolve().parent)))
    elif (REPO_ROOT / "pyproject.toml").is_file():
        bases.append(("<repo>", str(REPO_ROOT)))
    bases.append(("%TEMP%", tempfile.gettempdir()))
    for var in ("LOCALAPPDATA", "APPDATA", "USERPROFILE", "SystemRoot", "ProgramFiles", "ProgramFiles(x86)", "ProgramData"):
        if os.environ.get(var):
            bases.append((f"%{var}%", os.environ[var]))
    bases.append(("%USERPROFILE%", str(Path.home())))
    return bases


def portable_path(p: str | Path | None, bases: dict[str, str | Path] | None = None) -> str | None:
    """``p`` relative to the most specific containing anchor; explicit ``bases`` are tried first.

    A path outside every anchor is reduced to ``<external>/<file name>``. The result uses '/' separators."""
    if p is None:
        return None
    target_real = os.path.realpath(os.fspath(p))
    target = os.path.normcase(target_real)  # case-insensitive comparison; the output keeps the original case
    candidates = [(name, str(base)) for name, base in (bases or {}).items()] + _default_bases()
    best: tuple[int, str, str] | None = None
    for name, base in candidates:  # explicit bases come first, so they win ties with the same folder
        b_real = os.path.realpath(base)
        b = os.path.normcase(b_real)
        if target == b or target.startswith(b.rstrip("\\/") + os.sep):
            if best is None or len(b) > best[0]:
                best = (len(b), name, b_real)
    if best is None:
        return f"<external>/{Path(os.fspath(p)).name}"
    rel = os.path.relpath(target_real, best[2]).replace("\\", "/")
    return best[1] if rel == "." else f"{best[1]}/{rel}"


def _git(*args: str) -> str | None:
    try:
        r = subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout.strip() if r.returncode == 0 else None


def source_state() -> dict:
    """{"git_commit", "git_dirty", "source"}; unknown values are null (never guessed)."""
    if getattr(sys, "frozen", False):
        try:
            info = json.loads(resources.files("iris_core").joinpath("build_info.json").read_text(encoding="utf-8"))
            return {"git_commit": info.get("git_commit"), "git_dirty": info.get("git_dirty"), "source": "embedded at build"}
        except (OSError, ValueError):
            return {"git_commit": None, "git_dirty": None, "source": "frozen build without build_info.json"}
    commit = _git("rev-parse", "HEAD")
    status = _git("status", "--porcelain", "--untracked-files=normal")
    return {"git_commit": commit, "git_dirty": None if status is None else bool(status), "source": "git working tree"}
