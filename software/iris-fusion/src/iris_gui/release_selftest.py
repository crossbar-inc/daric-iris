"""Explicit frozen-app qualification; normal application startup never calls this."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path


def run(archive: str, reference: str, outdir: str) -> int:
    import numpy as np
    from PySide6.QtCore import QEventLoop, QSettings, QTimer
    from PySide6.QtWidgets import QApplication

    from iris_core import __version__, package_storage
    from iris_core.evidence import portable_path, source_state
    from iris_core.hashing import file_sha256
    from iris_core.run_inputs import RunPreferences
    from iris_core.runtime_audit import loaded_module_paths

    from .main_window import MainWindow

    out = Path(outdir).resolve()
    out.mkdir(parents=True, exist_ok=False)
    archive_path, reference_path = Path(archive).resolve(strict=True), Path(reference).resolve(strict=True)
    protected = {p: file_sha256(p) for p in [archive_path, *reference_path.rglob("*")] if p.is_file()}
    app = QApplication.instance() or QApplication(sys.argv[:1])
    settings_dir = Path(QSettings(QSettings.Format.IniFormat, QSettings.Scope.UserScope,
                                  "IRIS Fusion", "IRIS Fusion").fileName()).parent.parent
    QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, str(out / "settings"))
    original_cache = package_storage.cache_root
    package_storage.cache_root = lambda: out / "cache"
    win = None
    checks, report = {}, {"version": __version__, "source_state": source_state(),
                          "frozen": bool(getattr(sys, "frozen", False))}
    extraction = None

    def wait(condition, seconds=180):
        deadline = time.monotonic() + seconds
        while not condition():
            if time.monotonic() > deadline:
                raise RuntimeError(f"Qualification timed out: {win.archive_label.text()}; {win.gds_tab.status.text()}")
            loop = QEventLoop()
            QTimer.singleShot(10, loop.quit)
            loop.exec()
        app.processEvents()

    def idle():
        tab = win.gds_tab
        return not (tab.jobs.pending or tab._render_timer.isActive() or tab._actions)

    try:
        win = MainWindow()
        win._quiet = True
        win.resize(1400, 950)
        win.show()
        win.apply_run_preferences(RunPreferences(default_gds=True, gds_folder=str(reference_path)))
        original_tabs = [win.tabs.widget(i) for i in range(win.tabs.count())]
        win.open_package_zip(str(archive_path))
        wait(lambda: win._active_archive is not None)
        extraction = win._active_archive.lease.path
        report["mode"] = win._active_archive.mode
        checks["normal_tabs"] = original_tabs == [win.tabs.widget(i) for i in range(win.tabs.count())]
        checks["no_separate_lightweight_tab"] = all(win.tabs.tabText(i) != "Lightweight review"
                                                   for i in range(win.tabs.count()))
        labels = [win.proc_tab.view_box.itemText(i) for i in range(win.proc_tab.view_box.count())]
        report["processed_images"] = labels
        checks["three_processed_images"] = labels == ["Noise & Seam Cleanup", "Contrast & Sharpen", "Contrast & Deblur"]
        for n in range(win.proc_tab.view_box.count()):
            win.proc_tab.view_box.setCurrentIndex(n)
            checks[f"processed_image_{n}_displayed"] = win.proc_tab.image is not None
        checks["source_capabilities_match_archive"] = win.source_panel.isEnabled() == (report["mode"] == "full")
        win.tabs.setCurrentWidget(win.gds_tab)
        wait(lambda: win.gds_tab.projection is not None and idle())
        tab = win.gds_tab
        checks["prepared_gds_loaded"] = tab.reference.root == reference_path
        checks["cleanup_default"] = tab.image_box.currentText() == "Noise & Seam Cleanup"
        checks["alignment_button"] = tab.auto_align_button.text() == "Auto align (coarse)" and tab.auto_align_button.isEnabled()
        pixels, valid, initial = tab.image.pixels.copy(), tab.image.valid.copy(), tab.alignment
        started = time.monotonic()
        tab.auto_align_button.click()
        wait(lambda: idle() and not tab._align_timer.isActive(), seconds=15)
        report["auto_align_seconds"] = round(time.monotonic() - started, 3)
        report["auto_align_outcome"] = tab.status.text()
        # Unrelated synthetic layouts may correctly reject alignment; report the outcome separately.
        checks["alignment_finishes_with_controls"] = tab.auto_align_button.isEnabled() and bool(tab.status.text())
        checks["pixels_and_validity_unchanged"] = bool(np.array_equal(pixels, tab.image.pixels)
                                                       and np.array_equal(valid, tab.image.valid))
        win.grab().save(str(out / "review.png"))
        tab.reset_layout_button.click()
        wait(idle)
        checks["reset"] = tab.alignment == initial
        checks["archive_and_gds_unchanged"] = all(file_sha256(p) == digest for p, digest in protected.items())
    except Exception as exc:  # noqa: BLE001 - keep diagnostic evidence on qualification failures
        report["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if win is not None:
            win.close()
            app.processEvents()
        checks["extraction_released"] = extraction is not None and not extraction.exists()
        package_storage.cache_root = original_cache
        QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, str(settings_dir))
        report.update(checks=checks, gui_modules=[portable_path(p) for p in loaded_module_paths()],
                      passed=bool(checks) and all(checks.values()) and "error" not in report)
        (out / "package-selftest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0 if report["passed"] else 1
