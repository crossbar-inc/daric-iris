"""Clean-commit Windows Qt synthetic review of Consensus navigation and Diagnostics defaults."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from unittest.mock import patch

os.environ["QT_QPA_PLATFORM"] = "windows"

from PySide6.QtCore import QPoint, QSettings, Qt, qVersion
from PySide6.QtGui import QFont
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from iris_core.evidence import source_state
from iris_core.hashing import file_sha256
from iris_gui.main_window import MainWindow
from iris_gui.theme import ensure_theme
from iris_testkit.gui_gallery import build_gallery_package


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    source = source_state()
    if source["git_dirty"] is not False or not source["git_commit"]:
        raise SystemExit("Commit the working tree before capturing evidence.")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, str(output / "settings"))
    package, verification = build_gallery_package(output / "fixture")
    hashes = {str(p.relative_to(package)): file_sha256(p) for p in package.rglob("*") if p.is_file()}
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    window._quiet = True
    window.load_package(str(package))
    window.show()
    theme = ensure_theme()
    font = QFont(app.font())
    captures = []

    def settle():
        for _ in range(12):
            app.processEvents()
        QTest.qWait(80)

    def capture(name, target):
        settle()
        path = output / f"{name}.png"
        shot = target.grab()
        # On Windows a hidden popup's grab can queue a native show event. Drain it before
        # dismissal, or a later event can leave the popup active and defer responsive reflow.
        settle()
        assert shot.save(str(path))
        captures.append({"file": path.name, "sha256": file_sha256(path), "size": shot.size().toTuple(),
                         "mode": window.consensus_panel.mode_box.currentText(),
                         "product": window.consensus_panel.mode_box.currentData(),
                         "diagnostic": window.diag_box.currentData(),
                         "horizontal_scroll": window.design_host.horizontalScrollBar().maximum()})

    for appearance, scale in (("light", 1.), ("dark", 1.), ("light", 1.5)):
        with patch.object(theme, "appearance", return_value=appearance):
            app.styleHints().setColorScheme(Qt.ColorScheme.Light if appearance == "light" else Qt.ColorScheme.Dark)
            theme.refresh()
            larger = QFont(font)
            larger.setPointSizeF(font.pointSizeF() * scale)
            app.setFont(larger)
            window.resize(1600, 950)
            prefix = f"{appearance}-{scale:g}"
            for i, product in enumerate(("consensus", *window.consensus_alternatives)):
                window.select_product(product)
                settle()
                window.consensus_panel.current_panel.canvas.fit()
                capture(f"{prefix}-consensus-{i}", window.consensus_panel)
                if i == 0:
                    capture(f"{prefix}-workbench", window)
            box = window.consensus_panel.mode_box
            window.design_host.ensureWidgetVisible(box)
            box.showPopup()
            capture(f"{prefix}-mode-menu", box.view().window())
            box.hidePopup()
            settle()
            assert app.activePopupWidget() is None
            tab = window.consensus_panel.current_panel
            tab.adjust_btn.setChecked(True)
            window.resize(900, 480)
            settle()
            window.design_host.verticalScrollBar().setValue(
                window.consensus_panel.mapTo(window.design_host.widget(), QPoint()).y())
            capture(f"{prefix}-compact-consensus", window)
            window.design_host.verticalScrollBar().setValue(tab.adjust.mapTo(window.design_host.widget(), QPoint()).y())
            capture(f"{prefix}-compact-adjust", window)
            assert window.width() == 900 and window.design_host.horizontalScrollBar().maximum() == 0
            assert window.design_host.placement.mode == "compact" and window.design_host.placement.adjust_below
            tab.adjust_btn.setChecked(False)
            window.resize(1600, 950)
            window.tabs.setCurrentWidget(window.diag_tab)
            assert window.diag_box.currentData() == "maps/appearance_spread.npy"
            capture(f"{prefix}-diagnostics-default", window.diag_tab)
            window.design_host.ensureWidgetVisible(window.diag_box)
            window.diag_box.showPopup()
            capture(f"{prefix}-diagnostics-menu", window.diag_box.view().window())
            window.diag_box.hidePopup()
            settle()
            assert app.activePopupWidget() is None
    window.close()
    app.processEvents()
    assert hashes == {str(p.relative_to(package)): file_sha256(p) for p in package.rglob("*") if p.is_file()}
    report = {"schema": "iris.consensus_modes_review.v1", "source_state": source,
              "qt": qVersion(), "platform": app.platformName(), "font": font.toString(),
              "fixture": "synthetic canonical package with two alternatives; no private imagery",
              "canonical_fixture_verified": verification["passed"], "package_files_unchanged": len(hashes),
              "captures": captures, "review": "Pending visual inspection; not native OS or M5 acceptance."}
    (output / "manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"captures": len(captures), "package_files_unchanged": len(hashes), "source": source}))


if __name__ == "__main__":
    main()
