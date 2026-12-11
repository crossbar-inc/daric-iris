"""GUI entry point, single-instance mutex and the packaged self-test (r3 §18.3, §18.6 T35a)."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import sys
import tempfile
import time
from pathlib import Path

APP_MUTEX = "IRISFusion.AppMutex"  # also named in the installer's AppMutex so upgrades refuse to run mid-job
_mutex_handle = None


def _hold_app_mutex() -> None:
    global _mutex_handle
    if sys.platform == "win32":
        _mutex_handle = ctypes.windll.kernel32.CreateMutexW(None, False, APP_MUTEX)


def _portable_event(event: dict, anchors: dict) -> dict:
    from iris_core.evidence import portable_path

    return {k: (portable_path(v, anchors) if k in ("path", "package") and isinstance(v, str) else v) for k, v in event.items()}


def run_selftest(movie: str, outdir: str, timeout_s: float = 600.0) -> int:
    """Drive the real GUI → QProcess → bundled worker path once and write selftest_result.json."""
    from PySide6.QtCore import QEventLoop, QTimer
    from PySide6.QtWidgets import QApplication

    from iris_core.evidence import portable_path, source_state
    from iris_core.hashing import raster_sha256
    from iris_core.imageio import read_png
    from iris_core.runtime_audit import loaded_module_paths

    from .main_window import MainWindow

    app = QApplication.instance() or QApplication(sys.argv[:1])
    win = MainWindow()
    win.show()
    win.set_input(movie)
    win.set_output(outdir)
    events: list[dict] = []
    stderr: list[str] = []
    outcome: dict = {}
    loop = QEventLoop()
    win.client.event.connect(events.append)
    win.client.stderr_text.connect(stderr.append)
    win.client.finished.connect(lambda code, kind: (outcome.update(exit_code=code, exit_kind=kind), loop.quit()))
    t0 = time.time()
    win.start_probe(params={"audit_modules": True})
    QTimer.singleShot(int(timeout_s * 1000), loop.quit)
    loop.exec()
    app.processEvents()
    anchors = {"<outdir>": Path(outdir)}  # evidence never records the operator's absolute paths
    result = {
        "selftest": "gui_worker_probe",
        "source_state": source_state(),
        "frozen": bool(getattr(sys, "frozen", False)),
        "executable": portable_path(sys.executable, anchors),
        "elapsed_s": round(time.time() - t0, 3),
        "worker": outcome,
        "events": [_portable_event(e, anchors) for e in events],
        "worker_stderr": "".join(stderr)[-20000:],
        "gui_loaded_modules": [portable_path(m, anchors) for m in loaded_module_paths()],
    }
    ok = outcome.get("exit_code") == 0 and win.last_preview_path is not None
    if ok:
        gray = read_png(win.last_preview_path)
        result["preview_shape"] = list(gray.shape)
        result["preview_png_raster_sha256"] = raster_sha256(gray)
        pm = win.preview_canvas._base.pixmap()
        result["preview_displayed"] = pm is not None and not pm.isNull() and pm.width() == gray.shape[1]
        ok = ok and result["preview_displayed"]
    result["passed"] = bool(ok)
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "selftest_result.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    win.close()
    return 0 if ok else 1


def run_selftest_analyze(movie: str, outdir: str, timeout_s: float = 1800.0) -> int:
    """Full installed-flow self-test: GUI -> worker Auto -> verified package -> GUI loads it -> pixel lookup agrees."""
    from PySide6.QtCore import QEventLoop, QTimer
    from PySide6.QtWidgets import QApplication

    from iris_core.evidence import portable_path, source_state
    from iris_core.runtime_audit import loaded_module_paths

    from .main_window import MainWindow

    app = QApplication.instance() or QApplication(sys.argv[:1])
    win = MainWindow()
    win.show()
    win.set_input(movie)
    win.set_output(outdir)
    events: list[dict] = []
    outcome: dict = {}
    loop = QEventLoop()
    win.client.event.connect(events.append)
    win.client.finished.connect(lambda code, kind: (outcome.update(exit_code=code, exit_kind=kind), loop.quit()))
    t0 = time.time()
    win.start_analyze()
    QTimer.singleShot(int(timeout_s * 1000), loop.quit)
    loop.exec()
    app.processEvents()
    # The worker publishes the ZIP before the GUI finishes opening its live model.
    deadline = time.monotonic() + timeout_s
    while win._archive_jobs.busy and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)
    anchors = {"<outdir>": Path(outdir)}
    result_event = next((e for e in events if e.get("event") == "result"), None)
    result = {"selftest": "gui_worker_analyze", "source_state": source_state(), "frozen": bool(getattr(sys, "frozen", False)),
              "elapsed_s": round(time.time() - t0, 1), "worker": outcome,
              "result_event": None if result_event is None else _portable_event(result_event, anchors),
              "gui_loaded_modules": [portable_path(m, anchors) for m in loaded_module_paths()]}
    ok = outcome.get("exit_code") == 0 and win.model is not None
    if ok:
        m = win.model
        g = m.geometry
        lk = m.lookup("best_region", g["width"] // 2, g["height"] // 2)
        result["lookup_center_best_region"] = {k: v for k, v in lk.__dict__.items() if k != "message"}
        result["lookup_value_matches_source"] = bool(lk.valid and lk.value == lk.source_value)
        result["package"] = portable_path(m.root, anchors)
        result["status"] = m.status
        ok = result["lookup_value_matches_source"] and m.status.get("source_verification") == "passed"
        # Export through the GUI's worker path; the ZIP is re-opened and every member checked against the hash index.
        zip_path = Path(outdir).resolve() / f"{m.root.name}.zip"
        if not zip_path.exists():
            win._quiet = True
            ex_loop = QEventLoop()
            win.client.finished.connect(lambda *_: ex_loop.quit())
            win.start_export(str(zip_path))
            QTimer.singleShot(int(timeout_s * 1000), ex_loop.quit)
            ex_loop.exec()
            app.processEvents()
            rep = getattr(win, "last_export", {}) or {}
            result["export"] = {"zip": portable_path(zip_path, anchors), "passed": bool(rep.get("passed")),
                                "checked": rep.get("checked"), "problems": rep.get("problems")}
            ok = ok and result["export"]["passed"]
    result["passed"] = bool(ok)
    Path(outdir).mkdir(parents=True, exist_ok=True)
    (Path(outdir) / "selftest_analyze_result.json").write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
    win.close()
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="IRIS Fusion")
    parser.add_argument("--selftest", nargs=2, metavar=("MOVIE", "OUTDIR"), help="run the packaged GUI/worker self-test")
    parser.add_argument("--selftest-analyze", nargs=2, metavar=("MOVIE", "OUTDIR"), help="full Auto self-test through the GUI")
    parser.add_argument("--selftest-gds", nargs=2, metavar=("GDS", "OUTDIR"), help="installed raw GDS qualification")
    parser.add_argument("--selftest-gds-controls", nargs=3, metavar=("RUN", "REFERENCE", "OUTDIR"),
                        help="installed GDS positioning/display qualification with isolated settings")
    parser.add_argument("--selftest-package", nargs=3, metavar=("ZIP", "REFERENCE", "OUTDIR"),
                        help="installed ZIP review and coarse alignment qualification with isolated settings")
    parser.add_argument("--open", metavar="RUN_DIR", help="open an existing run package")
    parser.add_argument("--alignment", action="store_true", help="open the experimental P1A reference workspace")
    parser.add_argument("--alignment-session", metavar="FOLDER", help="reopen and validate a P1A alignment session")
    parser.add_argument("--gds-reference", metavar="FOLDER", help="open a verified prepared GDS pack in the inspection tab")
    parser.add_argument("--gds-session", metavar="PATH", help="load inspection JSON or import a P1A session folder")
    parser.add_argument("--inspection-image", action="append", default=[], metavar="JSON", help="add an explicit image/grid descriptor")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    _hold_app_mutex()
    if args.selftest or args.selftest_analyze:
        from PySide6.QtCore import QSettings

        # Saved automatic input preferences can otherwise override the test movie.
        fmt, scope = QSettings.Format.IniFormat, QSettings.Scope.UserScope
        original_dir = Path(QSettings(fmt, scope, "IRIS Fusion", "IRIS Fusion").fileName()).parent.parent
        with tempfile.TemporaryDirectory(prefix="iris-selftest-") as settings_dir:
            QSettings.setPath(fmt, scope, settings_dir)
            original_cache = os.environ.get("LOCALAPPDATA")
            os.environ["LOCALAPPDATA"] = settings_dir  # inherited by the worker that opens the package lease
            try:
                if args.selftest:
                    return run_selftest(*args.selftest)
                return run_selftest_analyze(*args.selftest_analyze)
            finally:
                QSettings.setPath(fmt, scope, str(original_dir))
                if original_cache is None:
                    os.environ.pop("LOCALAPPDATA", None)
                else:
                    os.environ["LOCALAPPDATA"] = original_cache
    if args.selftest_gds:
        from .gds_selftest import run
        return run(*args.selftest_gds)
    if args.selftest_gds_controls:
        from .gds_selftest import run_controls
        return run_controls(*args.selftest_gds_controls)
    if args.selftest_package:
        from .release_selftest import run
        return run(*args.selftest_package)
    from PySide6.QtWidgets import QApplication

    from .main_window import MainWindow

    app = QApplication(sys.argv[:1])
    app.setApplicationName("IRIS Fusion")
    app.setOrganizationName("IRIS Fusion")
    if args.alignment or args.alignment_session:
        from .layout_alignment import AlignmentWindow

        win = AlignmentWindow(run=args.open)
        win.show()
        if args.alignment_session:
            win.open_session(args.alignment_session)
        return app.exec()
    win = MainWindow()
    win.show()
    if args.open:
        win.load_package(args.open)
    if args.gds_reference or args.gds_session or args.inspection_image:
        win.tabs.setCurrentWidget(win.gds_tab)
        win.gds_tab.configure(args.gds_reference, args.gds_session, args.inspection_image)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
