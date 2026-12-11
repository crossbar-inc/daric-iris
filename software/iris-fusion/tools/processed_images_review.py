"""Clean-commit synthetic acceptance for named processed PNGs and their native/browser menus (IRIS-043)."""

from __future__ import annotations

import argparse
import json
import os
from importlib import resources
from pathlib import Path
from unittest.mock import patch

os.environ["QT_QPA_PLATFORM"] = "windows"

from PySide6.QtCore import QPoint, QSettings, Qt, qVersion
from PySide6.QtGui import QFont
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from iris_core.evidence import source_state
from iris_core.export import export_zip, safe_extract
from iris_core.hashing import file_sha256
from iris_core.processing import create_processed_fusion
from iris_core.verify import verify_run
from iris_gui.main_window import MainWindow
from iris_gui.theme import ensure_theme
from iris_testkit.gui_gallery import build_gallery_package
from iris_testkit.viewer_check import check_viewer_views


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    output = parser.parse_args().output.resolve()
    source = source_state()
    if source["git_dirty"] is not False or not source["git_commit"]:
        raise SystemExit("Commit the working tree before capturing evidence.")
    output.mkdir(parents=True, exist_ok=False)
    viewer = resources.files("iris_core").joinpath("assets/viewer.html").read_bytes()
    package, _ = build_gallery_package(output / "fixture", viewer_asset=viewer)
    before = {p.relative_to(package).as_posix(): file_sha256(p) for p in package.rglob("*") if p.is_file()}
    records = create_processed_fusion(package)
    named = []
    for rec, stem in zip(records, ("gentle_processed", "medium_processed"), strict=True):
        rel = f"images/{stem}.png"
        assert file_sha256(package / rel) == rec["output"]["sha256"]
        named.append({"path": rel, "sha256": file_sha256(package / rel), "view_id": rec["view_id"]})
    verification = verify_run(package)
    assert verification["passed"]
    exported = export_zip(package, output / "processed.zip")
    assert exported["passed"]
    extracted = safe_extract(output / "processed.zip", output / "recipient") / "IRIS"
    browsers = [check_viewer_views(extracted, channel) for channel in ("chrome", "msedge")]
    assert all(r["passed"] for r in browsers), browsers
    QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, str(output / "settings"))
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    window._quiet = True
    window.load_package(str(package))
    window.show()
    window.tabs.setCurrentWidget(window.proc_tab)
    theme, font = ensure_theme(), QFont(app.font())
    captures = []

    def settle():
        for _ in range(12):
            app.processEvents()
        QTest.qWait(100)

    def capture(name, widget):
        settle()
        path = output / f"{name}.png"
        assert widget.grab().save(str(path))
        settle()
        captures.append({"file": path.name, "sha256": file_sha256(path),
                         "selection": window.proc_tab.view_box.currentText(),
                         "horizontal_scroll": window.design_host.horizontalScrollBar().maximum()})

    for appearance, scale, width, height in (("light", 1., 1600, 950), ("dark", 1., 1600, 950),
                                            ("light", 1.5, 900, 600)):
        with patch.object(theme, "appearance", return_value=appearance):
            app.styleHints().setColorScheme(Qt.ColorScheme.Light if appearance == "light" else Qt.ColorScheme.Dark)
            theme.refresh()
            scaled = QFont(font)
            scaled.setPointSizeF(font.pointSizeF() * scale)
            app.setFont(scaled)
            window.resize(width, height)
            settle()
            for index in (0, 1):
                window.proc_tab.view_box.setCurrentIndex(index)
                window.design_host.ensureWidgetVisible(window.proc_tab.view_box)
                if width == 900:
                    window.design_host.verticalScrollBar().setValue(
                        window.proc_tab.mapTo(window.design_host.widget(), QPoint()).y())
                capture(f"{appearance}-{scale:g}-preset-{index}", window)
            box = window.proc_tab.view_box
            box.showPopup()
            capture(f"{appearance}-{scale:g}-menu", box.view().window())
            box.hidePopup()
            settle()
            assert app.activePopupWidget() is None
            assert window.design_host.horizontalScrollBar().maximum() == 0
    window.close()
    app.processEvents()
    assert all(file_sha256(package / rel) == digest for rel, digest in before.items())
    report = {"schema": "iris.processed_images_review.v1", "source_state": source,
              "qt": qVersion(), "platform": app.platformName(), "fixture": "synthetic only; no private imagery",
              "original_package_files_unchanged": len(before), "named_images": named,
              "folder_verification": verification["passed"], "zip_verification": exported["passed"],
              "browsers": browsers, "captures": captures, "review": "Pending visual inspection; M5 remains paused."}
    (output / "manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
