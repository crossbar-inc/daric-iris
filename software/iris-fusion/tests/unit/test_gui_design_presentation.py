"""Cross-surface presentation must preserve literal facts and scientific display semantics."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QApplication

from iris_gui.controls import FittedThumbnail
from iris_gui.dialogs import ReportDialog
from iris_gui.main_window import BADGE_DERIVED, MainWindow
from iris_gui.theme import ensure_theme
from iris_testkit.gui_gallery import build_gallery_package


@pytest.fixture(scope="module")
def package(tmp_path_factory):
    return build_gallery_package(tmp_path_factory.mktemp("presentation"))[0]


@pytest.fixture
def window(package):
    app = QApplication.instance() or QApplication([])
    w = MainWindow()
    w._quiet = True
    w.load_package(str(package))
    w.show()
    for _ in range(8):
        app.processEvents()
    yield w
    w.close()
    app.processEvents()


def test_theme_refresh_updates_existing_and_comparison_badges_without_reviving_stale_reports(window, monkeypatch):
    theme = ensure_theme()
    window.verify_label._iris_html = "old verification"
    window.load_package(str(window.model.root))
    tab = window.proc_tab
    window._badge(tab, "Processed <literal> & saved", BADGE_DERIVED)
    original = tab.label
    for mode in ("light", "dark", "high-contrast", "light"):
        monkeypatch.setattr(theme, "appearance", lambda m=mode: m)
        theme.refresh()
        assert window.verify_label.text() == ""
        assert tab.badge.text() == "Processed" and tab.label == original
        assert tab.badge.toolTip() == "Processed <literal> & saved"
        assert tab.badge.textFormat() == Qt.TextFormat.PlainText
        assert "Ready" in window.status_box.text()
        for axis in ("Warnings", "Source verification:", "Alignment:", "Selection:"):
            assert axis not in window.status_box.text()
        assert "inferred" in window.source_panel.info.toPlainText()
    window._badge(tab, "Processed viewing aid · 2% newly clipped", BADGE_DERIVED)
    assert tab.badge.text() == "Processed · 2% newly clipped"


def test_paths_and_injected_inspector_text_remain_literal(window, monkeypatch):
    # Inject display text here: angle brackets are not legal Windows filenames.
    window.input_edit.setText("<b>literal filename</b>&amp;.mp4")
    assert window.input_edit.textFormat() == Qt.TextFormat.PlainText
    lk = window.model.lookup("best_region", 150, 100)
    window.source_panel.show_lookup(lk, (150, 100), note="<b>literal & note</b>")
    assert "<b>literal & note</b>" in window.source_panel.info.toPlainText()


def test_long_path_does_not_stretch_picker_buttons_to_the_label_height(window):
    from PySide6.QtWidgets import QPushButton

    window.set_output("C:/Synthetic/" + "long-folder-name/" * 18)
    for _ in range(8):
        QApplication.processEvents()
    buttons = [b for b in window.findChildren(QPushButton) if b.text() in {"Movie…", "Output folder…"}]
    assert len(buttons) == 2
    for button in buttons:
        assert button.height() <= button.heightForWidth(button.width()) + 2


def test_report_keeps_all_text_and_is_keyboard_scrollable(window):
    text = "Reference finalists:\n" + "\n".join(f"frame {i}: <reason> & 12.3% of the composite" for i in range(400))
    dialog = ReportDialog("Automatic choices — details", text, window)
    dialog.resize(600, 400)
    dialog.show()
    QApplication.processEvents()
    assert dialog.report.isReadOnly() and dialog.report.toPlainText() == text
    assert dialog.report.verticalScrollBar().maximum() > 0
    assert dialog.report.horizontalScrollBar().maximum() == 0
    assert dialog.report.tabChangesFocus()
    dialog.close()


def test_rotated_thumbnail_fits_actual_container_without_stretching(window):
    thumbnail = FittedThumbnail()
    pixmap = QPixmap(180, 320)
    pixmap.fill(Qt.GlobalColor.cyan)
    thumbnail.setPixmap(pixmap)
    thumbnail.show()
    for width in (280, 100, 480):
        thumbnail.resize(width, thumbnail.height())
        QApplication.processEvents()
        shown = thumbnail.pixmap()
        assert shown.width() <= width and shown.height() <= 240
        assert abs(shown.width() / shown.height() - 180 / 320) < .01
    assert thumbnail._original.size() == pixmap.size()
    thumbnail.close()
