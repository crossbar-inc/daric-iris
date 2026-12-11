"""Tab entry fits existing image views without changing data or GDS placement."""

import numpy as np
import pytest
from PySide6.QtCore import QEvent
from PySide6.QtWidgets import QApplication

from iris_core import gds_inspection as gi
from iris_core import package_storage
from iris_core.hashing import file_sha256
from iris_core.package_archive import publish_archive
from iris_gui.gds_overlay import GdsOverlayTab

from .test_gds_inspection import inspection_data  # noqa: F401
from .test_group_views import gpkg  # noqa: F401
from .test_gui_gds_preload import spin
from .test_gui_run_settings import gui  # noqa: F401
from .test_package_archive import archive_source  # noqa: F401


def settle(app):
    for _ in range(15):
        app.processEvents()


def fitted(canvas):
    shown = canvas.mapFromScene(canvas.scene().sceneRect()).boundingRect()
    assert shown.width() <= canvas.viewport().width() + 2
    assert shown.height() <= canvas.viewport().height() + 2
    assert shown.width() > 0 and shown.height() > 0


@pytest.mark.parametrize("mode", ["full", "compact"])
def test_each_image_tab_fits_on_return_without_changing_package(gui, archive_source, tmp_path, monkeypatch, mode):  # noqa: F811
    app, make, _, _ = gui
    monkeypatch.setattr(package_storage, "cache_root", lambda: tmp_path / "cache")
    archive = tmp_path / f"{mode}.zip"
    publish_archive(archive_source, archive, mode)
    before = file_sha256(archive)
    win = make()
    win.resize(1400, 900)
    win.show()
    win.open_package_zip(str(archive))
    # Archive loading is asynchronous setup, not an image-fit performance check.
    # A full GUI suite can take longer to dispatch its completion than an isolated test.
    try:
        spin(app, lambda: win._active_archive is not None or not win._archive_jobs.busy, seconds=60)
    except AssertionError:
        pytest.fail(f"Archive loading timed out: {win.archive_label.text()} (busy={win._archive_jobs.busy})")
    assert win._active_archive is not None, win.archive_label.text()
    # Preview has a separate decoder in normal use; exercise its view with a known raster.
    win.preview_canvas.set_image(np.arange(100 * 160, dtype=np.uint8).reshape(100, 160))
    win.preview_canvas.show()
    views = [(win.preview_tab, win.preview_canvas),
             (win.consensus_panel, win.product_tabs["consensus"].canvas),
             (win.product_tabs["best_region"], win.product_tabs["best_region"].canvas),
             (win.proc_tab, win.proc_tab.canvas), (win.map_canvas, win.map_canvas),
             (win.diag_tab, win.diag_canvas)]
    for page, canvas in views:
        if canvas._base.pixmap().isNull():  # some compact diagnostics are intentionally unavailable
            continue
        win.tabs.setCurrentWidget(page)
        settle(app)
        canvas.scale(8, 8)
        canvas.centerOn(1, 1)
        win.tabs.setCurrentWidget(win.gds_tab)
        settle(app)
        win.tabs.setCurrentWidget(page)
        settle(app)
        fitted(canvas)
    assert file_sha256(archive) == before


def test_pending_fit_does_not_undo_manual_zoom_or_input_and_resizing(gui):  # noqa: F811
    app, make, _, _ = gui
    win = make()
    win.show()
    tab = win.product_tabs["best_region"]
    tab.canvas.set_image(np.zeros((300, 500), np.uint8))
    win.tabs.setCurrentWidget(tab)
    tab.canvas.native()
    tab.canvas.scale(2, 2)
    settle(app)
    assert tab.canvas.zoom_factor() == 2
    win.resize(1000, 700)
    settle(app)
    assert tab.canvas.zoom_factor() == 2
    win.tabs.setCurrentWidget(win.preview_tab)
    settle(app)
    win.tabs.setCurrentWidget(tab)
    # Mouse input arriving before the queued fit wins, including a pan at unchanged scale.
    win.eventFilter(tab.canvas.viewport(), QEvent(QEvent.Type.MouseButtonPress))
    settle(app)
    assert tab.canvas.zoom_factor() == 2


def test_empty_tabs_and_rapid_switch_only_fit_the_final_view(gui):  # noqa: F811
    app, make, _, _ = gui
    win = make()
    win.show()
    for i in range(win.tabs.count()):
        win.tabs.setCurrentIndex(i)
    settle(app)
    first, final = win.product_tabs["best_region"].canvas, win.preview_canvas
    first.set_image(np.zeros((300, 500), np.uint8))
    final.set_image(np.zeros((300, 500), np.uint8))
    final.show()
    first.scale(10, 10)
    final.scale(10, 10)
    win.tabs.setCurrentWidget(win.product_tabs["best_region"])
    win.tabs.setCurrentWidget(win.preview_tab)
    settle(app)
    assert first.zoom_factor() == 10
    fitted(final)


def test_gds_tab_entry_fits_linked_views_without_modifying_placement(gui, inspection_data, tmp_path):  # noqa: F811
    app, make, _, _ = gui
    win = make()
    win.show()
    tab = win.gds_tab
    tab.memory.root = tmp_path / "placement"
    tab.set_run(inspection_data[1])
    tab.load_run()
    spin(app, lambda: tab.image is not None)
    tab.load_reference(inspection_data[2])
    spin(app, lambda: tab.projection is not None)
    assert tab.line_width.currentData() == 3
    tab.x_offset.setValue(12)
    tab.rotation.setValue(240)
    spin(app, lambda: not tab.jobs.pending and not tab._render_timer.isActive())
    before, pixels, valid = tab.alignment, tab.image.pixels.copy(), tab.image.valid.copy()
    win.tabs.setCurrentWidget(tab)
    settle(app)
    tab.native()
    for canvas in tab.canvases:
        canvas.scale(8, 8)
    win.tabs.setCurrentWidget(win.preview_tab)
    settle(app)
    win.tabs.setCurrentWidget(tab)
    settle(app)
    for canvas in tab.canvases:
        fitted(canvas)
    assert len({canvas.zoom_factor() for canvas in tab.canvases}) == 1
    assert tab.alignment == before
    np.testing.assert_array_equal(tab.image.pixels, pixels)
    np.testing.assert_array_equal(tab.image.valid, valid)


def test_medium_is_initial_gds_default():
    app = QApplication.instance() or QApplication([])
    tab = GdsOverlayTab()
    try:
        assert gi.Display().line_width == 3
        assert tab.line_width.currentData() == 3 and tab.line_width.currentText() == "3 px"
    finally:
        tab.shutdown()
        tab.close()
        app.processEvents()


def test_consensus_mode_change_fits_without_changing_selection_or_samples(gui, gpkg):  # noqa: F811
    app, make, _, _ = gui
    win = make()
    win.show()
    win.load_package(str(gpkg))
    win.select_product("consensus")
    settle(app)
    alternative = win.consensus_alternatives[0]
    tab = win.product_tabs[alternative]
    before = win.model.image(alternative).copy()
    tab.canvas.scale(10, 10)
    win.consensus_panel.select_product(alternative)
    settle(app)
    fitted(tab.canvas)
    assert win.consensus_panel.current_panel is tab
    np.testing.assert_array_equal(win.model.image(alternative), before)
