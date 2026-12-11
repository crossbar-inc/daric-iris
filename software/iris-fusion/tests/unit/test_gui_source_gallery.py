"""Real preview workers, transposed positions, per-source expansion and source lifecycle."""

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest

from iris_core.hashing import file_sha256
from iris_core.imageio import write_png

from .test_gui_design_dialogs import reference_font  # noqa: F401
from .test_gui_gds_preload import spin
from .test_gui_run_settings import gui  # noqa: F401


@pytest.fixture(autouse=True)
def isolated_storage(tmp_path, monkeypatch):
    from iris_core import package_storage

    monkeypatch.setattr(package_storage, "cache_root", lambda: tmp_path / "cache")


def captures(folder):
    pixels = np.tile(np.arange(600, dtype=np.uint16) % 256, (420, 1)).astype(np.uint8)
    names = ["0_CR2_dark_view.png", "1_CR2250_L2_130.png", "2_CR2250_L1_130.png",
             "3_CR2250_L1_132.png", "4_CR2450_L1_130.png", "5_CR2450_L2_130.png"]
    paths = [folder / name for name in names]
    for i, path in enumerate(paths):
        write_png(path, np.roll(pixels, i, axis=1))
    return paths


def position(gallery, ordinal):
    return gallery.grid.getItemPosition(gallery.grid.indexOf(gallery.tiles[ordinal]))[:2]


def test_gallery_layout_expand_zoom_persistence_and_cleanup(gui, tmp_path):  # noqa: F811
    app, make, _, _ = gui
    win = make()
    paths = captures(tmp_path)
    hashes = [file_sha256(p) for p in paths]
    win.set_images(paths)
    win.preview_input()
    win.resize(1500, 920)
    win.show()
    gallery = win.preview_gallery
    spin(app, lambda: not win.preview_client.running, seconds=30)
    assert set(gallery.tiles) == {1, 2, 3, 4, 5}
    assert all(tile.expand_button.isEnabled() for tile in gallery.tiles.values())
    assert "5 PNG images loaded" in win.preview_label.text() and "1 dark" in win.preview_label.text()
    assert win.preview_label.isHidden()
    assert gallery.grid.itemAtPosition(0, 0).widget() is gallery.layout_box
    tile = gallery.tiles[2]
    assert tile.status.isHidden() and not tile.expand_button.text()
    assert tile.expand_button.size().toTuple() == (28, 28)
    assert not tile.expand_button.icon().isNull()
    assert tile.item.path.name in tile.toolTip() and "600 × 420" in tile.toolTip()
    from iris_gui.theme import ensure_theme

    theme = ensure_theme()
    preference = theme.preference
    theme.set_preference("dark" if preference != "dark" else "light")
    assert "5 PNG images loaded" in win.preview_label.text() and "Decoding" not in win.preview_label.text()
    theme.set_preference(preference)
    assert not win.preview_canvas.isVisible() and gallery.isVisible()
    assert position(gallery, 2) == (1, 1) and position(gallery, 1) == (3, 1)
    assert position(gallery, 4) == (1, 2) and position(gallery, 5) == (3, 2)
    spin(app, lambda: tile.width() > 384)
    assert abs(tile.width() / tile.height() - 600 / 420) < .01
    gallery.layout_box.setCurrentIndex(0)
    app.processEvents()
    assert position(gallery, 2) == (1, 1) and position(gallery, 1) == (1, 3)
    assert position(gallery, 4) == (2, 1) and position(gallery, 5) == (2, 3)
    assert gallery.grid.itemAtPosition(2, 2).widget().text() == "No capture"
    spin(app, lambda: tile.height() > 240)
    assert make().preview_gallery.layout_box.currentData() == "rows"
    QTest.mouseClick(gallery.tiles[3].expand_button, Qt.MouseButton.LeftButton)
    dialog = gallery.expanded
    spin(app, lambda: dialog.loaded, seconds=30)
    assert dialog.canvas._base.pixmap().size().toTuple() == (600, 420)
    assert dialog.canvas._base.pixmap().toImage().pixelColor(70, 80).red() == 67
    assert dialog.status.isHidden()
    dialog.native_button.click()
    assert dialog.canvas.zoom_factor() == 1.
    from PySide6.QtCore import QPoint, QPointF
    from PySide6.QtGui import QWheelEvent

    def wheel(delta):
        event = QWheelEvent(QPointF(100, 100), QPointF(100, 100), QPoint(), QPoint(0, delta),
                            Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False)
        dialog.canvas.wheelEvent(event)

    wheel(120)
    assert dialog.canvas.zoom_factor() == 2.
    wheel(-120)
    assert dialog.canvas.zoom_factor() == 1.
    wheel(-120)
    assert dialog.canvas.zoom_factor() == .8
    dialog.fit_button.click()
    assert dialog.canvas.zoom_factor() != 1.
    folder = dialog.folder
    QTest.keyClick(dialog, Qt.Key.Key_Escape)
    app.processEvents()
    assert gallery.expanded is None and not folder.exists()
    QTest.mouseDClick(gallery.tiles[2], Qt.MouseButton.LeftButton)
    assert gallery.expanded is not None
    gallery.expanded.close()
    app.processEvents()
    gallery.tiles[2].expand_button.setFocus()
    QTest.keyClick(gallery.tiles[2].expand_button, Qt.Key.Key_Space)
    assert gallery.expanded is not None
    gallery.expanded.close()
    app.processEvents()
    assert [file_sha256(p) for p in paths] == hashes
    generic = tmp_path / "ordinary.png"
    write_png(generic, np.zeros((420, 600), np.uint8))
    win.set_images([generic])
    win.preview_input()
    spin(app, lambda: not win.preview_client.running and gallery.tiles[0].width() > 700)
    assert gallery.tiles[0].status.isHidden() and win.preview_label.isHidden()
    win.close()
    assert not any(p.exists() for p in win._preview_dirs)


def test_gallery_failure_stale_event_and_image_to_movie_switch(gui, tmp_path):  # noqa: F811
    app, make, _, _ = gui
    win = make()
    paths = captures(tmp_path)
    paths[3].write_bytes(b"broken")
    win.set_images(paths)
    win.preview_input()
    old_job = win._preview_job
    spin(app, lambda: not win.preview_client.running, seconds=30)
    assert "Cannot preview" in win.preview_gallery.tiles[3].status.text()
    assert not win.preview_gallery.tiles[3].status.isHidden()
    assert not win.preview_gallery.tiles[3].expand_button.isEnabled()
    assert win.preview_gallery.tiles[5].expand_button.isEnabled()
    win.preview_gallery.expand(win.preview_gallery.tiles[5])
    expanded_folder = win.preview_gallery.expanded.folder
    win.set_input(str(tmp_path / "movie.mp4"))
    win._on_preview_event({"job_id": old_job, "role": "preview_thumbnail", "ordinal": 5, "path": "must-not-load"})
    assert not win.preview_gallery.tiles and win.preview_gallery.isHidden()
    assert win.preview_gallery.expanded is None and not expanded_folder.exists()


def test_layout_toggle_does_not_change_processing_order_or_wait_for_preview(gui, tmp_path):  # noqa: F811
    app, make, jobs, _ = gui
    win = make()
    paths = captures(tmp_path)
    win.set_images(reversed(paths))
    expected = win.image_paths.copy()
    win.preview_input()
    win.start_analyze()
    assert win.preview_client.running
    assert jobs[-1]["params"]["image_paths"] == expected
    win.preview_gallery.layout_box.setCurrentIndex(0)
    win.preview_gallery.layout_box.setCurrentIndex(1)
    assert win.image_paths == expected
    win.tabs.setCurrentWidget(win.gds_tab)
    spin(app, lambda: not win.preview_client.running, seconds=30)
    assert win.tabs.currentWidget() is win.gds_tab


def test_expansion_reports_changed_source_and_exact_review_still_works(gui, tmp_path):  # noqa: F811
    app, make, _, _ = gui
    win = make()
    paths = captures(tmp_path)
    win.set_images(paths)
    win.preview_input()
    spin(app, lambda: not win.preview_client.running, seconds=30)
    write_png(paths[2], np.zeros((420, 600), np.uint8))
    win.preview_gallery.expand(win.preview_gallery.tiles[2])
    dialog = win.preview_gallery.expanded
    spin(app, lambda: not dialog.client.running, seconds=30)
    assert "changed" in dialog.status.text() and not dialog.loaded
    win.preview_input(frame_ordinal=0)
    spin(app, lambda: not win.preview_client.running, seconds=30)
    assert win.preview_gallery.isHidden()
    assert not win.preview_canvas._base.pixmap().isNull()
    assert "image 1: 0_CR2_dark_view.png" in win.preview_label.text()
    assert win.preview_gallery.expanded is None


def test_gallery_resizes_stably_at_scrollbar_thresholds(gui, tmp_path):  # noqa: F811
    from PySide6.QtCore import QSettings
    from PySide6.QtGui import QFont

    from iris_gui.source_gallery import SourceGallery
    from iris_gui.theme import role

    app, _, _, _ = gui
    gallery = SourceGallery(QSettings(str(tmp_path / "resize.ini"), QSettings.Format.IniFormat))
    role(gallery, "window")
    gallery.set_images([tmp_path / f"{i}_CR{cr}_L{level}.png"
                        for i, (cr, level) in enumerate(((2250, 1), (2250, 2), (2450, 1), (2450, 2)))])
    gallery.show()
    try:
        for points in (12, 18):
            font = QFont(gallery.font())
            font.setPointSize(points)
            gallery.setFont(font)
            for mode in (0, 1):
                gallery.layout_box.setCurrentIndex(mode)
                for height in range(250, 650, 2):
                    gallery.resize(800, height)
                    states = []
                    for _ in range(30):
                        app.processEvents()
                        states.append((gallery.tiles[0].size().toTuple(),
                                       gallery.scroll.horizontalScrollBar().maximum(),
                                       gallery.scroll.verticalScrollBar().maximum(),
                                       gallery._size_timer.isActive()))
                    assert len(set(states[-10:])) == 1 and not states[-1][-1], (points, mode, height, states[-10:])
    finally:
        gallery.close()
        gallery.deleteLater()
        app.processEvents()
