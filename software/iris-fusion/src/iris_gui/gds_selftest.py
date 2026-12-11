"""Installed GUI qualification harness; never invoked in the normal user workflow."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path


def run(gds: str, outdir: str) -> int:
    from PySide6.QtCore import QEventLoop, QSettings, Qt, QTimer
    from PySide6.QtWidgets import QApplication

    from iris_core.evidence import source_state
    from iris_core.hashing import file_sha256, raster_sha256
    from iris_core.runtime_audit import loaded_module_paths

    from .gds_overlay import GdsOverlayTab
    from .gds_preparation import PreparationDialog

    out = Path(outdir).resolve()
    out.mkdir(parents=True, exist_ok=False)
    source = Path(gds).resolve(strict=True)
    before = file_sha256(source)
    app = QApplication.instance() or QApplication(sys.argv[:1])
    QSettings.setDefaultFormat(QSettings.Format.IniFormat)
    QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, str(out / "settings"))
    tab = GdsOverlayTab(state_root=out / "placement", library_root=out / "library")
    tab.resize(1200, 800)
    tab.show()
    events, checks = [], {}
    report = {"source_state": source_state(), "frozen": bool(getattr(sys, "frozen", False)),
              "label": "development host installed-app isolation; not T14s qualification"}
    started = time.monotonic()

    def drive_dialog():
        dialog = app.activeModalWidget()
        if isinstance(dialog, PreparationDialog):
            # Public self-test fixtures only; normal users choose cells and layers.
            dialog.cell.setCurrentIndex(0)
            for i in range(min(dialog.layers.count(), 8)):
                dialog.layers.item(i).setCheckState(Qt.CheckState.Checked)
            dialog.prepare_button.click()

    driver = QTimer()
    driver.setInterval(25)
    driver.timeout.connect(drive_dialog)
    driver.start()
    tab.jobs.progress.connect(lambda *x: events.append(list(x)))

    def wait_until(condition, seconds=300):
        loop = QEventLoop()
        poll, timeout = QTimer(), QTimer()
        poll.setInterval(25)
        poll.timeout.connect(lambda: loop.quit() if condition() else None)
        timeout.setSingleShot(True)
        timeout.timeout.connect(loop.quit)
        poll.start()
        timeout.start(int(seconds * 1000))
        if not condition():
            loop.exec()
        poll.stop()
        timeout.stop()
        if not condition():
            raise RuntimeError(f"Installed GDS self-test timed out: {tab.status.text()}")

    def idle():
        return not tab.jobs.pending and not tab._render_timer.isActive()

    try:
        tab.inspect_raw(source)
        wait_until(lambda: tab.reference is not None and idle())
        root = tab.reference.root
        hashes = [raster_sha256(m) for m in tab.reference.masks]
        checks["scan_free_auto_selected"] = tab.scan is None and (root / "manifest.json").is_file()
        report["reference"] = str(root)
        report["mask_hashes"] = hashes
        report["preparation"] = json.loads((root.parent / "preparation.json").read_text())
        checks["bounded_worker"] = report["preparation"]["resources"]["backend_job_membership_verified"]
        checks["complete"] = report["preparation"]["status"] == "complete"
        tab.grab().save(str(out / "scan-free-prepared.png"))
        tab.load_reference(root)
        wait_until(idle)
        checks["reopen_matches"] = hashes == [raster_sha256(m) for m in tab.reference.masks]

        cancelled = []
        def cancel_preparation(stage, *_):
            if (not cancelled and "Native GDS" in stage and tab._raw_attempt is not None
                    and (tab._raw_attempt / "preparation").is_dir()):
                cancelled.append(tab._raw_attempt)
                tab.cancel()
        tab.jobs.progress.connect(cancel_preparation)
        tab.inspect_raw(source)
        wait_until(lambda: bool(cancelled) and idle())
        cancelled_record = json.loads((cancelled[0] / "preparation.json").read_text())
        report["cancellation"] = cancelled_record
        checks["cancel_retains_previous"] = tab.reference.root == root
        checks["cancel_not_published"] = cancelled_record["status"] == "cancelled" and not (cancelled[0] / "reference").exists()
        checks["source_unchanged"] = before == file_sha256(source)
        checks["progress_visible"] = bool(events)
    except Exception as exc:  # noqa: BLE001 - qualification failure must be retained
        report["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        driver.stop()
        tab.shutdown()
        tab.close()
        report.update(checks=checks, events=events, elapsed_s=time.monotonic() - started,
                      gui_modules=loaded_module_paths(), passed=len(checks) == 8 and all(checks.values()) and "error" not in report)
        (out / "gds-selftest.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return 0 if report["passed"] else 1


def run_controls(scan: str, reference: str, outdir: str) -> int:
    """Exercise the shipped controls against supplied public qualification packages."""
    import numpy as np
    from PySide6.QtCore import QEvent, QEventLoop, QPoint, QPointF, Qt, QTimer
    from PySide6.QtGui import QMouseEvent
    from PySide6.QtWidgets import QApplication, QLabel

    from iris_core import __version__
    from iris_core.evidence import source_state
    from iris_core.hashing import file_sha256

    from .gds_overlay import GdsOverlayTab

    out = Path(outdir).resolve()
    out.mkdir(parents=True, exist_ok=False)
    protected = {p: file_sha256(p) for root in (scan, reference) for p in Path(root).rglob("*") if p.is_file()}
    app = QApplication.instance() or QApplication(sys.argv[:1])
    tab = GdsOverlayTab(state_root=out / "placement")
    tab.output_root = out / "images"
    checks = {}
    report = {"source_state": source_state(), "version": __version__, "frozen": bool(getattr(sys, "frozen", False))}
    started = time.monotonic()

    def pause(milliseconds):
        loop = QEventLoop()
        QTimer.singleShot(milliseconds, loop.quit)
        loop.exec()

    def mouse(kind, position, button, buttons):
        viewport = tab.canvases[1].viewport()
        event = QMouseEvent(kind, QPointF(position), QPointF(viewport.mapToGlobal(position)),
                            button, buttons, Qt.KeyboardModifier.NoModifier)
        QApplication.sendEvent(viewport, event)

    def wait():
        deadline = time.monotonic() + 120
        while tab.jobs.pending or tab._render_timer.isActive() or tab._actions or tab.memory.default_pending:
            app.processEvents()
            if time.monotonic() > deadline:
                raise RuntimeError(f"Controls self-test timed out: {tab.status.text()}")
            pause(10)
        app.processEvents()
        if "Not loaded" in tab.status.text():
            raise RuntimeError(tab.status.text())

    try:
        tab.resize(1500, 850)
        tab.show()
        tab.set_run(scan)
        wait()
        tab.load_reference(reference)
        wait()
        source = tab.image.pixels.copy()
        tab.x_offset.setValue(12.25)
        tab.y_offset.setValue(-8.5)
        wait()
        checks["numeric_offsets"] = (tab.x_offset.value(), tab.y_offset.value()) == (12.25, -8.5)
        tab.rotation.setValue(90.5)
        tab.size_percent.setValue(104)
        tab.flip.click()
        wait()
        checks["center_preserved"] = (tab.x_offset.value(), tab.y_offset.value()) == (12.25, -8.5)
        h, w = tab.reference.masks[0].shape
        before = tab.alignment.pose.matrix(w, h)
        layout_center = before @ [(w - 1) / 2, (h - 1) / 2, 1]
        tab.flip_vertical.click()
        wait()
        after = tab.alignment.pose.matrix(w, h)
        expected_corner = before @ [0, 0, 1]
        expected_corner[1] = 2 * layout_center[1] - expected_corner[1]
        checks["vertical_flip"] = bool(np.allclose(after @ [0, 0, 1], expected_corner)
                                        and (tab.x_offset.value(), tab.y_offset.value()) == (12.25, -8.5))
        tab.native()
        canvas = tab.canvases[1]
        center = canvas.viewport().rect().center()
        mouse(QEvent.Type.MouseButtonPress, center, Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton)
        mouse(QEvent.Type.MouseMove, center + QPoint(9, -6), Qt.MouseButton.NoButton, Qt.MouseButton.LeftButton)
        mouse(QEvent.Type.MouseButtonRelease, center + QPoint(9, -6), Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton)
        wait()
        checks["drag_updates_offsets"] = (tab.x_offset.value(), tab.y_offset.value()) == (21.25, -14.5)
        # Center again so the public layout stays visible for width comparisons.
        tab.x_offset.setValue(0)
        tab.y_offset.setValue(0)
        tab.line_width.setCurrentIndex(tab.line_width.findData(1))
        wait()
        layout, covered = tab.projection.layout.copy(), tab.projection.covered.copy()
        thin = tab.projection.rgba[:, :, 3].copy()
        for width in (3, 5):
            tab.line_width.setCurrentIndex(tab.line_width.findData(width))
            wait()
            checks[f"width_{width}_visible"] = bool(np.count_nonzero(tab.projection.rgba[:, :, 3]) > np.count_nonzero(thin))
            checks[f"width_{width}_isolated"] = bool(np.array_equal(layout, tab.projection.layout)
                                                     and np.array_equal(covered, tab.projection.covered)
                                                     and np.array_equal(source, tab.image.pixels))
        tab.outline.setChecked(False)
        wait()
        checks["filled_mode"] = bool(not tab.line_width.isEnabled()
                                     and np.array_equal(tab.projection.rgba[:, :, 3], layout))
        tab.outline.setChecked(True)
        wait()
        checks["width_retained"] = tab.line_width.isEnabled() and tab.line_width.currentData() == 5
        for width in (1024, 1500, 2552):
            tab.resize(width, 850)
            pause(100)
            fields = (tab.x_offset, tab.y_offset, tab.rotation, tab.size_percent, tab.line_width, tab.opacity)
            gaps = []
            for field in fields:
                label = next(label for label in field.parentWidget().findChildren(QLabel) if label.buddy() is field)
                gaps.append(field.x() - label.x() - label.width())
            checks[f"compact_{width}"] = tab.width() == width and all(0 <= gap <= 8 for gap in gaps)
            tab.fit()
            pause(100)
            tab.grab().save(str(out / f"controls-{width}.png"))
        tab.x_offset.setValue(-4.25)
        tab.y_offset.setValue(7.5)
        expected, display = tab.alignment, tab.display()
        tab.save_default_button.click()
        wait()
        checks["explicit_default_saved"] = ("Layout default saved" in tab.default_status.text()
                                              and tab.save_default_button.isEnabled())
        tab.x_offset.setValue(23)
        tab.flip_vertical.click()
        tab.opacity.setValue(13)
        # Close before debounced rendering/saving; trials must not replace the default.
        tab.shutdown()
        tab.close()
        tab = GdsOverlayTab(state_root=out / "placement")
        tab.show()
        tab.set_run(scan)
        wait()
        checks["default_reopen_ignores_trials"] = (bool(np.allclose(tab.alignment.pose.matrix(w, h), expected.pose.matrix(w, h)))
                                                   and tab.display() == display and tab._placement_restored)
        checks["offset_fields_reopen"] = (tab.x_offset.value(), tab.y_offset.value()) == (-4.25, 7.5)
        checks["inputs_unchanged"] = all(file_sha256(p) == digest for p, digest in protected.items())
    except Exception as exc:  # noqa: BLE001 - retain failed qualification evidence
        report["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        tab.shutdown()
        tab.close()
        report.update(checks=checks, elapsed_s=time.monotonic() - started,
                      passed=len(checks) == 17 and all(checks.values()) and "error" not in report)
        (out / "gds-controls.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0 if report["passed"] else 1
