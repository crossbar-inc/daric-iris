"""T35a — local isolation proxy test of the INSTALLED application (r3 §18.6). NOT clean-machine evidence.

Steps: silent per-user install into a fresh folder → run the installed GUI self-test (GUI → QProcess → bundled
worker → decode → display) with a sanitised environment → audit loaded modules of GUI and worker (every non-Windows
module must come from the install folder) → poll for network sockets while it runs → verify the decoded canonical frame
equals an independent decode by the development environment → silent uninstall → verify binaries removed and that
outputs and the original movie are untouched.

Usage: uv run python packaging/t35a_local_isolation.py --setup SETUP.exe \
         --movie sample.mp4 --report scratch/isolation.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import psutil


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sanitized_env() -> dict[str, str]:
    windir = os.environ.get("WINDIR", r"C:\Windows")
    keep = {k: v for k, v in os.environ.items()
            if k.upper() in ("SYSTEMROOT", "WINDIR", "TEMP", "TMP", "USERPROFILE", "LOCALAPPDATA", "APPDATA",
                             "USERNAME", "HOMEDRIVE", "HOMEPATH", "COMPUTERNAME", "PROCESSOR_ARCHITECTURE",
                             "NUMBER_OF_PROCESSORS", "OS", "PATHEXT", "COMSPEC", "PROGRAMDATA", "SYSTEMDRIVE")}
    keep["PATH"] = os.pathsep.join([rf"{windir}\System32", windir, rf"{windir}\System32\Wbem"])
    keep["QT_QPA_PLATFORM"] = "offscreen"  # headless self-test; the only Qt variable set deliberately
    return keep


def _norm(p: str) -> str:
    return os.path.normcase(os.path.realpath(p))  # realpath expands 8.3 short names on Windows


# A foreign module is a *dependency leak* when it looks like a runtime the installer must supply itself.
_RUNTIME_MARKERS = ("python", "pyside", "shiboken", "qt6", "qt5", "ffmpeg", "avcodec", "avformat", "opencv", "cv2",
                    "numpy", "openblas", "msvcp1", "vcruntime", "libcrypto", "libssl", "libffi", "conda", ".venv",
                    "site-packages")


def classify_foreign(mods: list[str], install_dir: Path) -> tuple[list[str], list[str]]:
    """Return (dependency_leaks, environmental) for modules outside the install folder and %WINDIR%.

    Accepts absolute paths and the portable form written by the self-test (``<app>/...``, ``%SystemRoot%/...``;
    see iris_core.evidence). Environmental modules are injected by the host (e.g. endpoint-security agents) and are
    not application dependencies; they are reported but do not fail the test unless they look like a runtime."""
    root = _norm(str(install_dir)) + os.sep
    windir = _norm(os.environ.get("WINDIR", r"C:\Windows")) + os.sep
    leaks, env = [], []
    for m in mods:
        low = m.lower()
        if low.startswith(("<app>/", "%systemroot%/", "%windir%/")):
            continue
        if not low.startswith(("<", "%")):
            n = _norm(m)
            if n.startswith(root) or n.startswith(windir):
                continue
        (leaks if any(k in low for k in _RUNTIME_MARKERS) else env).append(m)
    return leaks, env


UNINSTALL_KEY = r"Software\Microsoft\Windows\CurrentVersion\Uninstall\{6F3B9C52-8E1A-4D7B-9C4E-2A51F0D7B8E3}_is1"
START_MENU_LNK = Path(os.environ.get("APPDATA", "")) / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "IRIS Fusion.lnk"


def install_traces(install_dir: Path) -> dict:
    """What an installation leaves behind: the per-user uninstall entry, the Start menu shortcut, the program files."""
    import winreg

    try:
        winreg.CloseKey(winreg.OpenKey(winreg.HKEY_CURRENT_USER, UNINSTALL_KEY))
        key = True
    except OSError:
        key = False
    return {"uninstall_registry_key": key, "start_menu_shortcut": START_MENU_LNK.exists(),
            "program_files": sorted(p.relative_to(install_dir).as_posix() for p in install_dir.rglob("*")) if install_dir.exists() else []}


def remove_test_install_artifacts(install_dir: Path) -> list[str]:
    """Harness cleanup used only when the uninstaller itself cannot run (e.g. blocked by Application Control)."""
    import winreg

    done = []
    key = UNINSTALL_KEY
    try:
        winreg.DeleteKey(winreg.HKEY_CURRENT_USER, key)
        done.append("HKCU uninstall registry key")
    except OSError:
        pass
    lnk = START_MENU_LNK
    if lnk.exists():
        lnk.unlink()
        done.append("Start menu shortcut")
    if install_dir.exists():
        shutil.rmtree(install_dir, ignore_errors=True)
        done.append("installation folder")
    return done


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--setup", required=True, type=Path)
    ap.add_argument("--movie", required=True, type=Path)
    ap.add_argument("--report", required=True, type=Path)
    ap.add_argument("--bundle", type=Path, default=None,
                    help="one-folder bundle to copy in if the unsigned setup is blocked by Application Control")
    a = ap.parse_args()
    work = Path(tempfile.mkdtemp(prefix="iris-t35a-"))
    install_dir = work / "install target ü"  # spaces + non-ASCII on purpose
    out_dir = work / "outputs 출력"
    movie_hash_before = sha256(a.movie)
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
    from iris_core.evidence import portable_path, source_state

    report: dict = {"test": "T35a local isolation proxy", "label": "development workstation, NOT clean-machine evidence",
                    "source_state": source_state(), "setup": portable_path(a.setup), "setup_sha256": sha256(a.setup),
                    "install_dir": portable_path(install_dir), "steps": {}}

    t0 = time.time()
    install: dict = {"mode": "installer"}
    try:
        inst = subprocess.run([str(a.setup), "/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART", "/CURRENTUSER",
                               f"/DIR={install_dir}", f"/LOG={work / 'install.log'}"], capture_output=True, text=True)
        install["returncode"] = inst.returncode
    except OSError as exc:  # WinError 4551: unsigned setup blocked by Application Control (Smart App Control)
        install["blocked"] = f"{type(exc).__name__}: {exc}"
        if a.bundle is None:
            raise
        # Fallback: place the exact bundle the installer contains into a fresh per-user folder. This still tests
        # bundle self-containment, module and socket audits, but NOT the installer or uninstaller.
        shutil.copytree(a.bundle, install_dir)
        install["mode"] = "bundle_copy_fallback (installer blocked)"
        install["bundle_source"] = portable_path(a.bundle)
    install.update({"seconds": round(time.time() - t0, 1),
                    "gui_exe_present": (install_dir / "IRIS Fusion.exe").is_file(),
                    "worker_exe_present": (install_dir / "iris-cli.exe").is_file()})
    report["steps"]["install"] = install
    if not install["gui_exe_present"]:
        report["passed"] = False
        a.report.parent.mkdir(parents=True, exist_ok=True)
        a.report.write_text(json.dumps(report, indent=1), encoding="utf-8")
        print(json.dumps(report["steps"], indent=1))
        return 1

    gui = subprocess.Popen([str(install_dir / "IRIS Fusion.exe"), "--selftest", str(a.movie.resolve()), str(out_dir)],
                           env=sanitized_env(), cwd=str(work))
    sockets, seen_pids = [], set()
    while gui.poll() is None:
        try:
            procs = [psutil.Process(gui.pid), *psutil.Process(gui.pid).children(recursive=True)]
        except psutil.NoSuchProcess:
            break
        for p in procs:
            seen_pids.add(p.pid)
            try:
                for c in p.net_connections(kind="inet"):
                    sockets.append({"pid": p.pid, "laddr": str(c.laddr), "raddr": str(c.raddr), "status": c.status})
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        time.sleep(0.05)
    gui_rc = gui.wait(timeout=600)
    result_path = out_dir / "selftest_result.json"
    sres = json.loads(result_path.read_text(encoding="utf-8")) if result_path.is_file() else {}
    probe_path = out_dir / "probe" / "probe.json"
    probe = json.loads(probe_path.read_text(encoding="utf-8")) if probe_path.is_file() else {}
    gui_leaks, gui_env = classify_foreign(sres.get("gui_loaded_modules", []), install_dir)
    worker_leaks, worker_env = classify_foreign(probe.get("worker_loaded_modules", []), install_dir)

    # Independent expectation: decode the same frame with the development environment's core.
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
    from iris_core.decoders import OpenCVDecoder
    from iris_core.hashing import raster_sha256

    expected = None
    with OpenCVDecoder(a.movie) as d:
        for fr in d.frames():
            if fr.ordinal == probe.get("preview_ordinal"):
                expected = raster_sha256(fr.gray)
                break
    report["steps"]["selftest"] = {
        "gui_returncode": gui_rc, "selftest_passed": sres.get("passed"), "frozen": sres.get("frozen"),
        "worker_exit": sres.get("worker"), "elapsed_s": sres.get("elapsed_s"),
        "worker_executable": probe.get("worker_executable"), "presented_frames": probe.get("presented_frames"),
        "preview_ordinal": probe.get("preview_ordinal"),
        "preview_hash_matches_independent_decode": sres.get("preview_png_raster_sha256") == expected and expected is not None,
        "gui_modules_total": len(sres.get("gui_loaded_modules", [])), "gui_dependency_leaks": gui_leaks,
        "gui_environmental_modules": gui_env,
        "worker_modules_total": len(probe.get("worker_loaded_modules", [])), "worker_dependency_leaks": worker_leaks,
        "worker_environmental_modules": worker_env,
        "qt6network_loaded": any("qt6network" in m for m in sres.get("gui_loaded_modules", [])),
        "processes_observed": len(seen_pids), "network_sockets_observed": sockets,
    }

    unins = install_dir / "unins000.exe"
    t1 = time.time()
    uninstall: dict = {}
    if install["mode"] != "installer":
        uninstall["skipped"] = "installer was blocked, so there is no uninstaller to run; harness removed the bundle copy"
    else:
        try:
            uninstall["traces_before"] = {k: (len(v) if k == "program_files" else v) for k, v in install_traces(install_dir).items()}
            un = subprocess.run([str(unins), "/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART"], capture_output=True, text=True)
            uninstall["returncode"] = un.returncode
            # The uninstaller relaunches itself from %TEMP%, removes the program, and deletes unins000.exe last, after
            # the first process has exited. Judge the result only once it has finished (or after 120 s).
            for _ in range(120):
                if not (install_dir / "IRIS Fusion.exe").exists() and not unins.exists():
                    break
                time.sleep(1)
            uninstall["traces_after"] = install_traces(install_dir)
        except OSError as exc:  # e.g. WinError 4551: unsigned uninstaller blocked by Application Control
            uninstall["blocked"] = f"{type(exc).__name__}: {exc}"
    remaining = [p.relative_to(install_dir).as_posix() for p in install_dir.rglob("*")] if install_dir.exists() else []
    uninstall.update({
        "seconds": round(time.time() - t1, 1), "remaining_in_install_dir": remaining[:50],
        "outputs_preserved": result_path.is_file() and probe_path.is_file(),
        "original_movie_unchanged": sha256(a.movie) == movie_hash_before,
    })
    if "blocked" in uninstall or "skipped" in uninstall:
        uninstall["harness_cleanup_performed"] = remove_test_install_artifacts(install_dir)
    report["steps"]["uninstall"] = uninstall
    s = report["steps"]
    after = uninstall.get("traces_after", {})
    uninstall_ok = (uninstall.get("returncode") == 0
                    and not any(r.endswith((".exe", ".dll", ".pyd")) for r in remaining)
                    and after.get("uninstall_registry_key") is False and after.get("start_menu_shortcut") is False)
    report["checks"] = {
        "installed_per_user_without_elevation": s["install"].get("returncode") == 0,
        "installed_gui_drives_bundled_worker": bool(s["selftest"]["selftest_passed"] and s["selftest"]["frozen"]),
        "decoded_samples_match_independent_decode": bool(s["selftest"]["preview_hash_matches_independent_decode"]),
        "no_runtime_dependency_from_outside_install": not gui_leaks and not worker_leaks,
        "no_network_sockets": not sockets,
        "uninstaller_ran_and_removed_binaries": uninstall_ok,
        "outputs_and_original_preserved": bool(uninstall["outputs_preserved"] and uninstall["original_movie_unchanged"]),
    }
    report["passed"] = all(report["checks"].values())
    a.report.parent.mkdir(parents=True, exist_ok=True)
    a.report.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"checks": report["checks"], "passed": report["passed"],
                      "environmental_modules": sorted(set(gui_env + worker_env)),
                      "uninstall": {k: v for k, v in uninstall.items() if k != "remaining_in_install_dir"}},
                     indent=1, ensure_ascii=True))
    shutil.rmtree(work, ignore_errors=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
