# -*- mode: python ; coding: utf-8 -*-
# PyInstaller one-folder build: windowed GUI + console CLI/worker sharing one _internal runtime (r3 §18.2).
# Build with packaging/build_windows.ps1, which also runs the licence/DLL release checks.
from pathlib import Path

ROOT = Path(SPECPATH).resolve().parent
SRC = str(ROOT / "src")

# Never bundle test-only or unused heavy components. PyAV (GPL x264/x265 inside its wheel) is excluded explicitly.
COMMON_EXCLUDES = [
    "av", "pytest", "_pytest", "psutil", "tkinter", "matplotlib", "scipy", "IPython", "PyInstaller",
    "setuptools", "pip", "numpy.f2py", "numpy.distutils", "iris_testkit", "playwright", "greenlet", "pyee",
]
# Build identity (commit + dirty flag) embedded as package data; read by iris_core.evidence.source_state() in the
# frozen app and checked by release_checks.py. Unknown values stay null rather than guessed.
import datetime as _dt
import json as _json
import subprocess as _sp


def _git(*args):
    try:
        r = _sp.run(["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=30)
    except (OSError, _sp.SubprocessError):
        return None
    return r.stdout.strip() if r.returncode == 0 else None


_status = _git("status", "--porcelain", "--untracked-files=normal")
_BUILD_INFO = {"git_commit": _git("rev-parse", "HEAD"), "git_dirty": None if _status is None else bool(_status),
               "git_describe": _git("describe", "--tags", "--always", "--dirty"),
               "built_utc": _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds")}
_info_path = ROOT / "build" / "build_info.json"
_info_path.parent.mkdir(parents=True, exist_ok=True)
_info_path.write_text(_json.dumps(_BUILD_INFO, indent=1), encoding="utf-8")

# The portable viewer is copied into every run package from package data (r3 §15.4).
CORE_DATAS = [(str(ROOT / "src" / "iris_core" / "assets" / "viewer.html"), "iris_core/assets"),
              (str(_info_path), "iris_core")]
from PyInstaller.utils.hooks import collect_dynamic_libs, copy_metadata
import sys as _sys
_sys.path.insert(0, SRC)
from iris_core.layout_offline import IDENTITY_SOURCES

# Preserve the exact implementation fingerprint used by verified/resumable packs.
GDS_DATAS = [(str(ROOT / "src" / "iris_core" / name), "iris_core") for name in IDENTITY_SOURCES]
# Only the database API and GDS reader are used. Do not collect GUI/PCell tools,
# unrelated file-format plugins, command-line utilities or debugging symbols.
_KL_DLLS = {"_db", "_gsi", "_pya", "_tl", "_gds2_dbpi", "expat", "libcurl", "libpng16", "pthreadvce2", "zlib1"}
GDS_BINARIES = [(path, dest) for path, dest in collect_dynamic_libs("klayout")
                if Path(path).name.split(".")[0].lower() in _KL_DLLS]
GDS_IMPORTS = ["klayout.db", "klayout.tl", "gdstk"]
for _name in ("klayout", "gdstk", "iris-native"):
    GDS_DATAS += copy_metadata(_name)
QT_EXCLUDES = [
    "PySide6.QtNetwork", "PySide6.QtQml", "PySide6.QtQuick", "PySide6.QtQuickWidgets", "PySide6.QtWebEngineCore",
    "PySide6.QtWebEngineWidgets", "PySide6.QtMultimedia", "PySide6.QtOpenGL", "PySide6.QtOpenGLWidgets",
    "PySide6.QtSql", "PySide6.QtTest", "PySide6.QtDBus", "PySide6.QtPdf", "PySide6.QtSvg",
]

a_gui = Analysis(
    [str(ROOT / "packaging" / "entry_gui.py")],
    pathex=[SRC],
    datas=CORE_DATAS + [(str(ROOT / "src/iris_gui/assets"), "iris_gui/assets")],
    excludes=COMMON_EXCLUDES + QT_EXCLUDES + ["klayout", "gdstk"],
    noarchive=False,
)
a_cli = Analysis(
    [str(ROOT / "packaging" / "entry_cli.py")],
    pathex=[SRC],
    datas=CORE_DATAS,
    excludes=COMMON_EXCLUDES + ["PySide6", "shiboken6", "klayout", "gdstk"],
    noarchive=False,
)
pyz_gui = PYZ(a_gui.pure)
pyz_cli = PYZ(a_cli.pure)
a_gds = Analysis(
    [str(ROOT / "packaging" / "entry_gds.py")], pathex=[SRC],
    datas=CORE_DATAS + GDS_DATAS, binaries=GDS_BINARIES, hiddenimports=GDS_IMPORTS,
    excludes=COMMON_EXCLUDES + ["PySide6", "shiboken6"], noarchive=False,
)
pyz_gds = PYZ(a_gds.pure)

# PATH contamination can silently collect incompatible DLLs from another tool.
# Fail the build even if those DLLs would appear self-contained after copying.
_allowed_roots = [(ROOT / ".venv").resolve(), Path(_sys.base_prefix).resolve(),
                  Path(__import__("os").environ["WINDIR"]).resolve()]
for _analysis in (a_gui, a_cli, a_gds):
    for _dest, _source, _kind in _analysis.binaries:
        if not any(Path(_source).resolve().is_relative_to(base) for base in _allowed_roots):
            raise ValueError(f"Unexpected build dependency outside pinned runtime: {_dest}: {_source}")

# Select the windowed bootloader for a signed GUI build.
import os as _os
_WINDOWED = _os.environ.get("IRIS_GUI_WINDOWED") == "1"
exe_gui = EXE(
    pyz_gui, a_gui.scripts, [],
    exclude_binaries=True, name="IRIS Fusion", upx=False,
    console=not _WINDOWED, **({} if _WINDOWED else {"hide_console": "hide-early"}),
    version=str(ROOT / "packaging" / "version_info.txt"),
)
exe_cli = EXE(
    pyz_cli, a_cli.scripts, [],
    exclude_binaries=True, name="iris-cli", console=True, upx=False,
    version=str(ROOT / "packaging" / "version_info.txt"),
)
exe_gds = EXE(
    pyz_gds, a_gds.scripts, [], exclude_binaries=True, name="iris-gds", console=True, upx=False,
    version=str(ROOT / "packaging" / "version_info.txt"),
)
coll = COLLECT(
    exe_gui, a_gui.binaries, a_gui.datas,
    exe_cli, a_cli.binaries, a_cli.datas,
    exe_gds, a_gds.binaries, a_gds.datas,
    name="IRIS Fusion", upx=False,
)
