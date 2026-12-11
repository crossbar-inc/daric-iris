"""Clean-commit synthetic Diagnostics visual review; no private imagery or user settings.

Captures our Qt widgets on Windows, not OS scaling/high-contrast acceptance. Optional maps are
injected in memory and explicitly labeled as presentation fixtures, never scientific evidence.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from unittest.mock import patch

os.environ["QT_QPA_PLATFORM"] = "windows"

import numpy as np
from PySide6.QtCore import QSettings, Qt, qVersion
from PySide6.QtGui import QFont, QFontMetrics
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLabel

from iris_core.evidence import source_state
from iris_core.hashing import file_sha256
from iris_gui.diagnostics import DIAGNOSTIC_MAPS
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
    if not QFontMetrics(app.font()).inFontUcs4(ord("A")):
        raise RuntimeError("The Qt platform has no usable font; captures would not be reviewable.")
    w = MainWindow()
    w._quiet = True
    w.load_package(str(package))
    w.tabs.setCurrentWidget(w.diag_tab)
    w.show()
    theme = ensure_theme()
    font = QFont(app.font())
    yy, xx = np.mgrid[:220, :360]
    fraction = ((xx // 12 + yy // 12) % 30) / 29
    arrays = {}
    for spec in DIAGNOSTIC_MAPS:
        if spec.categories:
            values = np.asarray([c.value for c in spec.categories], np.uint8)
            arrays[spec.path] = values[(xx // 72) % len(values)]
        else:
            a = (fraction * 0.2).astype(np.float32)
            if "count" in spec.path:
                a = (fraction * 8).astype(np.uint16)
            elif "selected_quality" in spec.path:
                a -= .1
            elif "spread" in spec.path:
                a *= 255
            if a.dtype.kind == "f":
                a[:, :12] = np.nan
            arrays[spec.path] = a
    captures = []

    def settle():
        for _ in range(8):
            app.processEvents()
        QTest.qWait(80)

    def capture(name, target):
        settle()
        path = output / f"{name}.png"
        shot = target.grab()
        settle()  # drain any native popup show event before the caller dismisses the menu
        assert shot.save(str(path))
        captures.append({"file": path.name, "sha256": file_sha256(path), "size": shot.size().toTuple(),
                         "map": w.diag_box.currentData(), "description": w.diag_description.text(),
                         "legend": [label.text() for label in w.diag_legend.findChildren(QLabel)
                                    if label.isVisibleTo(w.diag_legend)],
                         "horizontal_scroll": w.design_host.horizontalScrollBar().maximum()})

    with patch.object(w.model, "map", side_effect=arrays.get):
        for mode, scale in (("light", 1.), ("dark", 1.), ("light", 1.5)):
            with patch.object(theme, "appearance", return_value=mode):
                app.styleHints().setColorScheme(Qt.ColorScheme.Light if mode == "light" else Qt.ColorScheme.Dark)
                theme.refresh()
                f = QFont(font)
                f.setPointSizeF(font.pointSizeF() * scale)
                app.setFont(f)
                w.resize(1600, 950)
                settle()
                prefix = f"{mode}-{scale:g}"
                for i, spec in enumerate(DIAGNOSTIC_MAPS):
                    w.diag_box.setCurrentIndex(i)
                    w._show_diag()
                    settle()
                    w.diag_canvas.fit()
                    capture(f"{prefix}-{Path(spec.path).stem}", w.diag_tab)
                w.design_host.ensureWidgetVisible(w.diag_box)
                w.diag_box.showPopup()
                capture(f"{prefix}-menu", w.diag_box.view().window())
                w.diag_box.hidePopup()
                w.resize(900, 480)
                settle()
                w.diag_box.setCurrentIndex(w.diag_box.findData("maps/selection_margin.npy"))
                w.design_host.ensureWidgetVisible(w.diag_description)
                capture(f"{prefix}-compact-description", w)
                w.design_host.ensureWidgetVisible(w.diag_legend)
                capture(f"{prefix}-compact-legend", w)
                assert w.width() == 900 and w.design_host.horizontalScrollBar().maximum() == 0
        with patch.object(theme, "appearance", return_value="light"):
            app.styleHints().setColorScheme(Qt.ColorScheme.Light)
            theme.refresh()
            app.setFont(font)
            w.resize(1600, 950)
            w.diag_box.setCurrentIndex(w.diag_box.findData("maps/selection_margin.npy"))
            for name, arr in (("constant", np.full((220, 360), .1, np.float32)),
                              ("undefined", np.full((220, 360), np.nan, np.float32)),
                              ("missing", None)):
                arrays["maps/selection_margin.npy"] = arr
                w._show_diag()
                capture(name, w.diag_tab)
    w.close()
    app.processEvents()
    assert hashes == {str(p.relative_to(package)): file_sha256(p) for p in package.rglob("*") if p.is_file()}
    report = {"schema": "iris.diagnostics_review.v1", "source_state": source,
              "qt": qVersion(), "platform": app.platformName(), "font": app.font().toString(),
              "themes": "Qt process light/dark overrides; text scaled within this process only",
              "fixture": "synthetic in-memory diagnostic arrays",
              "canonical_fixture_verified": verification["passed"], "package_files_unchanged": len(hashes),
              "captures": captures, "review": "Pending agent visual inspection; no native OS acceptance claim."}
    (output / "manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"captures": len(captures), "package_files_unchanged": len(hashes), "source": source}))


if __name__ == "__main__":
    main()
