"""DP-00 fixture fidelity and a persistent-host prototype; no production reflow yet."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QLabel, QScrollArea, QSplitter, QVBoxLayout, QWidget

from iris_core.verify import verify_run
from iris_gui.run_model import RunModel
from iris_testkit.gui_gallery import build_gallery_package, validate_manifest


def test_gallery_fixture_is_independently_verified(tmp_path):
    from iris_core.processing import create_processed_fusion

    path, report = build_gallery_package(tmp_path)
    assert report["passed"] and verify_run(path, "canonical")["passed"]
    model = RunModel(path)
    assert len(model.products) == 5
    pixel = model.lookup("best_region", 180, 110)
    assert pixel.valid and pixel.value == pixel.source_value
    assert not model.lookup("best_region", 0, 110).valid
    assert model.status["alignment_status"] == "partially_validated"
    assert [r["preset"] for r in create_processed_fusion(path)] == ["strong", None, None]
    assert verify_run(path, "canonical")["passed"]


def test_gallery_rejects_unknown_or_missing_metadata():
    with pytest.raises(ValueError, match="schema or keys"):
        validate_manifest({"schema": "iris.gui_gallery.v1", "unexpected": True})


def test_persistent_splitter_and_scroll_ownership_prototype():
    app = QApplication.instance() or QApplication([])
    outer = QScrollArea()
    outer.setWidgetResizable(True)
    split = QSplitter()
    outer.setWidget(split)
    form = QWidget()
    layout = QVBoxLayout(form)
    for i in range(30):
        layout.addWidget(QLabel(f"Wrapped synthetic row {i}: " + "label " * 5, wordWrap=True))
    inner = QScrollArea()
    inner.setWidgetResizable(True)
    inner.setWidget(form)
    image = QLabel("persistent image placeholder")
    image.setMinimumSize(240, 240)
    split.addWidget(inner)
    split.addWidget(image)
    split.setChildrenCollapsible(False)
    outer.resize(900, 480)
    outer.show()
    app.processEvents()
    assert inner.verticalScrollBar().maximum() > 0
    split.setOrientation(Qt.Orientation.Vertical)
    height = layout.totalHeightForWidth(outer.viewport().width() - 4)
    inner.setMinimumHeight(height + 2 * inner.frameWidth())
    split.setMinimumHeight(inner.minimumHeight() + image.minimumHeight() + split.handleWidth())
    app.processEvents()
    assert inner.widget() is form and split.widget(1) is image
    assert inner.verticalScrollBar().maximum() == 0
    assert outer.verticalScrollBar().maximum() > 0
    # If later migration needs different hosts, takeWidget must precede setWidget (Qt owns/deletes replaced children).
    taken = inner.takeWidget()
    replacement = QScrollArea()
    replacement.setWidget(taken)
    assert replacement.widget() is form
    replacement.close()
    outer.close()
