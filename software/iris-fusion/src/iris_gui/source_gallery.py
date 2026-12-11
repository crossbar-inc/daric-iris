"""CR/level source thumbnails and independent, hash-bound expanded inspection."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

from PySide6.QtCore import QEvent, QSize, Qt, QTimer
from PySide6.QtGui import QColor, QIcon, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QDialog, QGridLayout, QHBoxLayout, QLabel, QScrollArea, QSizePolicy, QToolButton, QVBoxLayout, QWidget

from iris_core import protocol
from iris_core.source_gallery import GalleryImage, image_gallery

from .canvas import InspectionCanvas
from .controls import BoundedComboBox, WrappingButton
from .theme import ensure_theme, role
from .worker_client import WorkerClient


def label(text: str) -> QLabel:
    result = QLabel(text, wordWrap=True)
    result.setTextFormat(Qt.TextFormat.PlainText)
    result.setMinimumWidth(0)
    return result


class ExpandedSource(QDialog):
    def __init__(self, item: GalleryImage, digest: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"CR {item.cr} · L{item.level}" if item.cr is not None and item.level is not None else "Source image")
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        role(self, "window")
        self.canvas = InspectionCanvas()
        self.canvas.setAccessibleName(f"Expanded source image {item.path.name}")
        self.status = label("Loading full-resolution source…")
        self.canvas.setToolTip(f"{item.path}\nMouse wheel to zoom · Drag to pan · Esc to close")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(4)
        toolbar = QHBoxLayout()
        self.fit_button = WrappingButton("Fit", clicked=self.canvas.fit)
        self.native_button = WrappingButton("100%", clicked=self.canvas.native)
        self.fit_button.setEnabled(False)
        self.native_button.setEnabled(False)
        toolbar.addWidget(self.status, 1)
        toolbar.addStretch(1)
        toolbar.addWidget(self.fit_button)
        toolbar.addWidget(self.native_button)
        toolbar.addWidget(WrappingButton("Close", clicked=self.close))
        layout.addLayout(toolbar)
        layout.addWidget(self.canvas, 1)
        self.folder = Path(tempfile.mkdtemp(prefix="iris-source-expanded-"))
        self.client = WorkerClient(self)
        self.client.event.connect(self._event)
        self.client.finished.connect(self._finished)
        self.loaded = False
        self.error = False
        self.finished.connect(self._cleanup)
        job = protocol.new_job("probe", str(item.path), str(self.folder), preview_only=True, frame_ordinal=0,
                               image_paths=[str(item.path)], preview_image_sha256=digest)
        self.job_id = job["job_id"]
        try:
            self.client.start(job, self.folder)
        except (OSError, RuntimeError) as exc:
            self.status.setText(f"Cannot open image: {exc}")
            self.error = True

    def _event(self, event: dict) -> None:
        if event.get("job_id") != self.job_id:
            return
        if event.get("role") == "preview":
            pixmap = QPixmap(event["path"])
            if pixmap.isNull():
                self.status.setText("Cannot read the expanded preview.")
                self.error = True
                return
            self.canvas.set_pixmap(pixmap)
            self.loaded = True
            self.status.hide()
            self.canvas.setToolTip(f"{self.canvas.toolTip()}\n{pixmap.width()} × {pixmap.height()} pixels")
            self.fit_button.setEnabled(True)
            self.native_button.setEnabled(True)
            QTimer.singleShot(0, self.canvas.fit)
        elif event.get("event") == "error" and not self.loaded:
            self.status.setText(event.get("message", "Cannot open image."))
            self.error = True

    def _finished(self, code: int, kind: str) -> None:
        if not self.loaded and not self.error:
            self.status.setText("The image preview could not be loaded. Close and try again.")

    def _cleanup(self, *_args) -> None:
        self.job_id = None
        self.client.stop()
        shutil.rmtree(self.folder, ignore_errors=True)


class SourceTile(QWidget):
    def __init__(self, item: GalleryImage, expand, parent=None):
        super().__init__(parent)
        self.item = item
        self.digest: str | None = None
        self.pixmap = QPixmap()
        self.setProperty("irisSurface", "panel")
        self.setAccessibleName(f"Source image {item.path.name}")
        self.setToolTip(str(item.path))
        self.status = label("Loading…")
        self.status.setParent(self)
        self.status.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.status.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        role(self.status, "secondary")
        self.expand_button = QToolButton(self)
        self.expand_button.setObjectName("sourceExpand")
        self.expand_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        self.expand_button.setIconSize(QSize(20, 20))
        self.expand_button.setFixedSize(28, 28)
        self.expand_button.setAccessibleName(f"Expand {item.path.name}")
        self.expand_button.setToolTip("Expand · Double-click image to open · Esc to close")
        self.expand_button.setEnabled(False)
        self.expand_button.clicked.connect(lambda: expand(self))
        ensure_theme().changed.connect(self._update_icon)
        self._update_icon()

    def _update_icon(self) -> None:
        icon = QPixmap(48, 48)
        icon.fill(Qt.GlobalColor.transparent)
        painter = QPainter(icon)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(QColor(ensure_theme().color("text")), 3.5, Qt.PenStyle.SolidLine,
                            Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        for x, y, dx, dy in ((7, 7, 1, 1), (41, 7, -1, 1), (7, 41, 1, -1), (41, 41, -1, -1)):
            painter.drawLine(x, y, x + 11 * dx, y)
            painter.drawLine(x, y, x, y + 11 * dy)
            painter.drawLine(x, y, x + 14 * dx, y + 14 * dy)
        painter.end()
        self.expand_button.setIcon(QIcon(icon))

    def paintEvent(self, event) -> None:  # noqa: N802
        if not self.pixmap.isNull():
            painter = QPainter(self)
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            size = self.pixmap.size().scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio)
            target = self.rect()
            target.setSize(size)
            target.moveCenter(self.rect().center())
            painter.drawPixmap(target, self.pixmap)

    def resizeEvent(self, event) -> None:  # noqa: N802
        self.expand_button.move(max(0, self.width() - self.expand_button.width() - 4), 4)
        self.status.setGeometry(self.rect().adjusted(8, 8, -8, -8))
        super().resizeEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self.expand_button.click()
            event.accept()
        else:
            super().mouseDoubleClickEvent(event)

    def show_error(self, message: str) -> None:
        self.status.setText(message)
        self.status.show()

    def load(self, event: dict) -> None:
        pixmap = QPixmap(event["path"])
        if pixmap.isNull():
            self.show_error("Cannot read the preview image.")
            return
        self.pixmap = pixmap
        self.digest = event["sha256"]
        self.status.clear()
        self.status.hide()
        details = f"{self.item.path}\n{event['width']} × {event['height']} pixels\nDouble-click to expand"
        self.setToolTip(details)
        self.setAccessibleDescription(details)
        self.expand_button.setEnabled(True)
        self.update()


class SourceGallery(QWidget):
    def __init__(self, settings, parent=None):
        super().__init__(parent)
        self.settings = settings
        self.catalog = None
        self.tiles: dict[int, SourceTile] = {}
        self._aspect = 16 / 9
        self._axis_labels: list[QLabel] = []
        self._size_timer = QTimer(self)
        self._size_timer.setSingleShot(True)
        self._size_timer.timeout.connect(self._size_tiles)
        self.expanded: ExpandedSource | None = None
        self.layout_box = BoundedComboBox()
        self.layout_box.addItem("2 × N", "rows")
        self.layout_box.addItem("N × 2", "columns")
        self.layout_box.setMinimumContentsLength(0)
        self.layout_box.setSizeAdjustPolicy(BoundedComboBox.SizeAdjustPolicy.AdjustToContents)
        self.layout_box.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.layout_box.setToolTip("2 × N: CR rows · N × 2: CR columns")
        self.layout_box.setCurrentIndex(0 if settings.value("source_gallery_layout", "columns") == "rows" else 1)
        self.layout_box.setAccessibleName("Source image layout")
        self.layout_box.currentIndexChanged.connect(self._layout_changed)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setMinimumSize(0, 0)
        self.scroll.viewport().installEventFilter(self)
        self.content = QWidget()
        self.grid = QGridLayout(self.content)
        self.grid.setSpacing(6)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.scroll.setWidget(self.content)
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(4)
        root.addWidget(self.scroll, 1)

    def clear(self) -> None:
        self._size_timer.stop()
        if self.expanded is not None:
            self.expanded.close()
            self.expanded = None
        self.catalog = None
        self.tiles = {}
        self._aspect = 16 / 9
        self._arrange()

    def set_images(self, paths) -> None:
        self.clear()
        self.catalog = image_gallery(paths)
        self.tiles = {item.ordinal: SourceTile(item, self.expand, self.content) for item in self.catalog.images}
        self._arrange()

    def _layout_changed(self) -> None:
        self.settings.setValue("source_gallery_layout", self.layout_box.currentData())
        self._arrange()

    def _arrange(self) -> None:
        old_rows, old_columns = self.grid.rowCount(), self.grid.columnCount()
        retained = {*self.tiles.values(), self.layout_box}
        self._axis_labels = []
        while self.grid.count():
            widget = self.grid.takeAt(0).widget()
            if widget not in retained:
                widget.hide()
                widget.deleteLater()
        for row in range(old_rows):
            self.grid.setRowStretch(row, 0)
        for column in range(old_columns):
            self.grid.setColumnStretch(column, 0)
        catalog = self.catalog
        if catalog is None:
            return
        self.grid.addWidget(self.layout_box, 0, 0)
        transpose = self.layout_box.currentData() == "columns"
        self.layout_box.setEnabled(bool(catalog.cr_values))
        for cr_index, cr in enumerate(catalog.cr_values):
            row, col = (0, cr_index + 1) if transpose else (cr_index + 1, 0)
            heading = label(f"CR {cr}")
            self.grid.addWidget(heading, row, col)
            self._axis_labels.append(heading)
        for slot, (level, occurrence) in enumerate(catalog.slots):
            row, col = (slot + 1, 0) if transpose else (0, slot + 1)
            heading = label(f"L{level} · {occurrence + 1}")
            self.grid.addWidget(heading, row, col)
            self._axis_labels.append(heading)
        for cr_index, cells in enumerate(catalog.cells):
            for slot, item in enumerate(cells):
                row, col = (slot + 1, cr_index + 1) if transpose else (cr_index + 1, slot + 1)
                tile = self.tiles[item.ordinal] if item else label("No capture")
                self.grid.addWidget(tile, row, col)
                self.grid.setColumnStretch(col, 1)
        end = (len(catalog.slots) if transpose else len(catalog.cr_values)) + 1
        if catalog.ungrouped:
            self.grid.addWidget(label("Other PNG images · CR/level not specified"), end, 0, 1, 3)
            columns = min(2, len(catalog.ungrouped))
            for i, item in enumerate(catalog.ungrouped):
                self.grid.addWidget(self.tiles[item.ordinal], end + 1 + i // columns, i % columns + 1)
                self.grid.setColumnStretch(i % columns + 1, 1)
            end += 1 + (len(catalog.ungrouped) + columns - 1) // columns
        if not catalog.images:
            self.grid.addWidget(label("No preview images. Dark captures are omitted."), end, 0)
        self.grid.setRowStretch(end + 1, 1)
        self._size_timer.start(0)

    def eventFilter(self, obj, event):  # noqa: N802
        if obj is self.scroll.viewport() and event.type() == QEvent.Type.Resize:
            self._size_timer.start(0)
        return super().eventFilter(obj, event)

    def changeEvent(self, event) -> None:  # noqa: N802
        super().changeEvent(event)
        if event.type() in (QEvent.Type.FontChange, QEvent.Type.StyleChange):
            self._size_timer.start(0)

    def _size_tiles(self) -> None:
        if not self.catalog or not self.tiles:
            return
        axis_width = max([self.layout_box.sizeHint().width(), *(heading.sizeHint().width() for heading in self._axis_labels)])
        header_height = max([self.layout_box.sizeHint().height(), *(heading.sizeHint().height() for heading in self._axis_labels)])
        self.grid.setColumnMinimumWidth(0, axis_width)
        self.grid.setRowMinimumHeight(0, header_height)
        groups = max(1, len(self.catalog.cr_values))
        if self.layout_box.currentData() == "columns" or not self.catalog.cr_values:
            columns = groups if self.catalog.cr_values else min(2, len(self.catalog.ungrouped))
            # Keep the width stable when the vertical scrollbar appears/disappears near a fit boundary.
            available = self.scroll.width() - 2 * self.scroll.frameWidth() - self.scroll.verticalScrollBar().sizeHint().width()
            width = max(80, (available - axis_width - self.grid.spacing() * columns) // columns)
            height = max(1, round(width / self._aspect))
        else:
            # Reserve a horizontal scrollbar: using a stable height prevents scrollbar/layout oscillation.
            bar = self.scroll.horizontalScrollBar().sizeHint().height()
            available = self.scroll.height() - bar - header_height - self.grid.spacing() * groups - 4
            height = max(96, available // groups)
            width = max(1, round(height * self._aspect))
        for tile in self.tiles.values():
            if tile.size() != QSize(width, height):
                tile.setFixedSize(width, height)

    def event_received(self, event: dict) -> None:
        tile = self.tiles.get(event.get("ordinal"))
        if tile is None:
            return
        if event.get("role") == "preview_thumbnail":
            tile.load(event)
            self._aspect = event["width"] / event["height"]
            self._size_timer.start(0)
        elif event.get("code") == "preview_image_unreadable":
            tile.show_error(f"Cannot preview: {event.get('message', 'Unreadable PNG')}")

    def finish(self) -> None:
        for tile in self.tiles.values():
            if tile.status.text() == "Loading…":
                tile.show_error("Preview did not finish. Reselect the images to retry.")

    def expand(self, tile: SourceTile) -> None:
        if tile.digest is None:
            return
        if self.expanded is not None:
            self.expanded.close()
        dialog = self.expanded = ExpandedSource(tile.item, tile.digest, self)
        dialog.finished.connect(lambda: self._expanded_closed(dialog))
        screen = self.screen().availableGeometry()
        dialog.resize(round(screen.width() * .9), round(screen.height() * .9))
        dialog.show()

    def _expanded_closed(self, dialog: ExpandedSource) -> None:
        if self.expanded is dialog:
            self.expanded = None
