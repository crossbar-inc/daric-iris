"""Explicit bounded retry: retained cleanup, unchanged defaults, stale result rejection."""

import threading
from dataclasses import replace

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from iris_core import gds_auto_alignment as auto
from iris_core import gds_inspection as core
from iris_core import image_bases
from iris_core.hashing import file_sha256
from iris_core.package_archive import open_archive, publish_archive
from iris_gui.gds_overlay import GdsOverlayTab

from .test_gds_inspection import inspection_data  # noqa: F401
from .test_gui_gds_overlay import wait
from .test_package_archive import archive_source  # noqa: F401


@pytest.mark.parametrize("mode", ["full", "compact"])
def test_cleanup_default_explicit_retry_reset_and_defaults(inspection_data, archive_source, tmp_path, monkeypatch, mode):  # noqa: F811
    app = QApplication.instance() or QApplication([])
    archive = tmp_path / (mode + ".zip")
    publish_archive(archive_source, archive, mode)
    opened = open_archive(archive, storage_base=tmp_path / "cache")
    tab = GdsOverlayTab(state_root=tmp_path / "settings")
    tab.show()
    calls = []
    try:
        tab.set_run(opened.root)
        wait(app, tab)
        tab.load_reference(inspection_data[2])
        wait(app, tab)
        assert tab.image.choice.label == image_bases.CLEANUP_TITLE
        assert tab.image_box.currentText() == image_bases.CLEANUP_TITLE
        assert tab._alignment_image is tab.image
        assert tab.auto_align_button.isEnabled()
        initial = tab.alignment
        before = tab.image.pixels.copy(), tab.image.valid.copy(), file_sha256(archive)
        tab.save_default_button.click()
        tab.memory.wait()
        tab.memory.poll()
        default = (tab.memory.root / "global-default.json").read_bytes()

        def successful(scan, reference, image, **kwargs):
            calls.append((threading.get_ident(), image))
            return auto.Estimate(core.Alignment(replace(initial.pose, tx=initial.pose.tx + 5), "Coarse; uncertainty unknown"),
                                 True, .9, 10, .01, "large-region match")

        monkeypatch.setattr(auto, "estimate", successful)
        # A user's display choice is preserved; matching still uses verified cleanup.
        tab.select_image(tab.scan.source)
        wait(app, tab)
        assert not calls
        tab.auto_align_button.click()
        assert not tab.auto_align_button.isEnabled() and tab.cancel_button.isEnabled()
        wait(app, tab)
        assert calls[0][0] != threading.get_ident()
        assert calls[0][1].choice.label == image_bases.CLEANUP_TITLE
        assert tab.image.choice == tab.scan.source
        assert tab.alignment.pose.tx == initial.pose.tx + 5
        assert "Coarse alignment applied" in tab.status.text()
        tab.memory.wait()
        assert (tab.memory.root / "global-default.json").read_bytes() == default
        tab.reset_layout_button.click()
        wait(app, tab)
        assert tab.alignment == initial
        np.testing.assert_array_equal(tab._alignment_image.pixels, before[0])
        np.testing.assert_array_equal(tab._alignment_image.valid, before[1])
        assert file_sha256(archive) == before[2]
    finally:
        tab.shutdown()
        tab.close()
        opened.lease.release()


@pytest.mark.parametrize("stop", ["unknown", "timeout", "cancel", "scan_change", "error"])
def test_failed_or_stale_alignment_preserves_completed_view(inspection_data, tmp_path, monkeypatch, stop):  # noqa: F811
    app = QApplication.instance() or QApplication([])
    tab = GdsOverlayTab(state_root=tmp_path / "settings")
    tab.show()
    release, started = threading.Event(), threading.Event()
    try:
        tab.set_run(inspection_data[1])
        wait(app, tab)
        tab.load_reference(inspection_data[2])
        wait(app, tab)
        previous = tab.alignment, tab.projection, tab.image

        def delayed(*args, **kwargs):
            started.set()
            if stop == "unknown":
                return auto.Estimate(core.Alignment(), False, 0, 10, .01, "ambiguous large-structure match")
            if stop == "error":
                raise ValueError("analysis failed")
            assert release.wait(3)
            # Deliberately return a late success without honoring cancellation.
            return auto.Estimate(core.Alignment(replace(previous[0].pose, tx=123)), True, .9, 10, .01, "match")

        monkeypatch.setattr(auto, "estimate", delayed)
        if stop == "timeout":
            monkeypatch.setattr(auto, "SELECTION_SECONDS", .1)
        tab.auto_align_button.click()
        assert started.wait(2)
        if stop == "cancel":
            tab.cancel()
        elif stop == "scan_change":
            tab.set_run(inspection_data[1])
        elif stop == "timeout":
            wait(app, tab, seconds=2)
            assert f"{auto.SELECTION_SECONDS:g} seconds" in tab.status.text()
        else:
            wait(app, tab)
            assert ("ambiguous" if stop == "unknown" else "analysis failed") in tab.status.text()
        release.set()
        wait(app, tab)
        if stop != "scan_change":
            assert tab.alignment == previous[0] and tab.projection is previous[1] and tab.image is previous[2]
        else:
            assert tab.alignment.pose.tx != 123
        assert not tab._align_timer.isActive()
    finally:
        release.set()
        tab.shutdown()
        tab.close()


def test_missing_cleanup_defaults_to_source_without_generating(inspection_data, tmp_path, monkeypatch):  # noqa: F811
    app = QApplication.instance() or QApplication([])
    tab = GdsOverlayTab(state_root=tmp_path / "settings")
    original = core.load_scan

    def no_saved(*args, **kwargs):
        scan = original(*args, **kwargs)
        return replace(scan, choices=(scan.source,))

    monkeypatch.setattr(core, "load_scan", no_saved)
    monkeypatch.setattr(image_bases, "prepare", lambda *a, **k: pytest.fail("missing cleanup must not be generated"))
    tab.show()
    try:
        tab.set_run(inspection_data[1])
        wait(app, tab)
        assert tab.image.choice == tab.scan.source and tab._alignment_image is tab.image
    finally:
        tab.shutdown()
        tab.close()
