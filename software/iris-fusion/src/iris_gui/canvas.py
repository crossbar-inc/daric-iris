"""Inspection canvas: synchronised pan/zoom, nearest-neighbour pixels, overlays, click-to-inspect with a marker on the
selected pixel (r3 §15.2).

Display interpolation never changes saved rasters. At >= 100% the canvas uses nearest-neighbour, so every screen
block is one recorded sample. Invalid pixels are hatched, never shown as measured black.
"""

from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QPointF, QRect, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QImage, QPainter, QPainterPath, QPen, QPixmap, QTransform
from PySide6.QtWidgets import (
    QGraphicsItem,
    QGraphicsPathItem,
    QGraphicsPixmapItem,
    QGraphicsRectItem,
    QGraphicsScene,
    QGraphicsView,
    QLayout,
)

MARK = QColor(255, 61, 242)  # the selected-pixel marker: a magenta used for nothing else, visible on grey images


class FlowLayout(QLayout):
    """Left-to-right layout that wraps onto the next line when the width runs out (Qt's flow-layout example), so a
    row of image controls never forces the window wider than the screen."""

    def __init__(self, parent=None, spacing: int = 6):
        super().__init__(parent)
        self._items = []
        self.setSpacing(spacing)
        self.setContentsMargins(0, 0, 0, 0)

    def addItem(self, item) -> None:  # noqa: N802 (Qt API)
        self._items.append(item)

    def count(self) -> int:
        return len(self._items)

    def itemAt(self, i: int):  # noqa: N802
        return self._items[i] if 0 <= i < len(self._items) else None

    def takeAt(self, i: int):  # noqa: N802
        return self._items.pop(i) if 0 <= i < len(self._items) else None

    def expandingDirections(self):  # noqa: N802
        return Qt.Orientation(0)

    def hasHeightForWidth(self) -> bool:  # noqa: N802
        return True

    def heightForWidth(self, width: int) -> int:  # noqa: N802
        return self._arrange(QRect(0, 0, width, 0), apply=False)

    def setGeometry(self, rect: QRect) -> None:  # noqa: N802
        super().setGeometry(rect)
        self._arrange(rect, apply=True)

    def sizeHint(self) -> QSize:  # noqa: N802
        return self.minimumSize()

    def minimumSize(self) -> QSize:  # noqa: N802
        size = QSize()
        for item in self._items:
            size = size.expandedTo(item.minimumSize())
        m = self.contentsMargins()
        return size + QSize(m.left() + m.right(), m.top() + m.bottom())

    def _arrange(self, rect: QRect, apply: bool) -> int:
        m = self.contentsMargins()
        area = rect.adjusted(m.left(), m.top(), -m.right(), -m.bottom())
        y = area.y()
        gap = self.spacing()
        rows, row, used, height = [], [], 0, 0
        for item in self._items:
            if item.widget() is not None and not item.widget().isVisibleTo(item.widget().parentWidget()):
                continue
            hint = item.sizeHint()
            width = min(hint.width(), max(1, area.width()))
            child_height = max(hint.height(), item.heightForWidth(width)) if item.hasHeightForWidth() else hint.height()
            if row and used + gap + width > area.width():
                rows.append((row, height))
                row, used, height = [], 0, 0
            x = area.x() + used + (gap if row else 0)
            row.append((item, x, width, child_height))
            used = x - area.x() + width
            height = max(height, child_height)
        if row:
            rows.append((row, height))
        for row, height in rows:
            if apply:
                for item, x, width, child_height in row:
                    item.setGeometry(QRect(x, y + (height - child_height) // 2, width, child_height))
            y += height + gap
        return max(0, y - (gap if rows else 0) - rect.y() + m.bottom())


def gray_qimage(a: np.ndarray) -> QImage:
    a = np.ascontiguousarray(a)
    return QImage(a.data, a.shape[1], a.shape[0], a.strides[0], QImage.Format.Format_Grayscale8).copy()


def overlay_qimage(mask: np.ndarray, rgba: tuple[int, int, int, int]) -> QImage:
    h, w = mask.shape
    buf = np.zeros((h, w, 4), np.uint8)
    buf[mask] = rgba
    return QImage(buf.data, w, h, w * 4, QImage.Format.Format_RGBA8888).copy()


def hatch_qimage(invalid: np.ndarray, *, neutral: bool = False) -> QImage:
    h, w = invalid.shape
    yy, xx = np.mgrid[0:h, 0:w]
    stripes = ((xx + yy) // 4) % 2 == 0
    buf = np.zeros((h, w, 4), np.uint8)
    buf[invalid & stripes] = (100, 100, 100, 200) if neutral else (220, 60, 60, 200)
    buf[invalid & ~stripes] = (40, 40, 40, 200)
    return QImage(buf.data, w, h, w * 4, QImage.Format.Format_RGBA8888).copy()


class InspectionCanvas(QGraphicsView):
    pixel_clicked = Signal(int, int)
    view_changed = Signal(object)  # QTransform + scroll position for synchronisation
    roi_drawn = Signal(int, int, int, int)  # x0, y0, x1, y1: half-open image pixels of a drawn rectangle

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setScene(QGraphicsScene(self))
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setBackgroundBrush(QBrush(QColor(40, 40, 40)))
        self._base = QGraphicsPixmapItem()
        self._base.setShapeMode(QGraphicsPixmapItem.ShapeMode.BoundingRectShape)
        self.scene().addItem(self._base)
        self._overlays: dict[str, QGraphicsPixmapItem] = {}
        self._syncing = False
        self._press_pos = None
        self._rot = 0  # display rotation, degrees clockwise (r3 §7.1); scene coordinates stay canonical
        self._roi_mode = False
        self._roi_start: QPointF | None = None
        self._rect_item: QGraphicsRectItem | None = None
        self._marker: tuple | None = None
        self.marked: tuple[int, int] | None = None  # the marked pixel, or None

    def set_marker(self, x: int | None, y: int | None = None, area: int = 0) -> None:
        """Mark one image pixel (owner feedback round 3, 2026-10-07): a cross that keeps its size on screen, the pixel's
        own outline (seen when zoomed in) and, with ``area`` > 0, a dashed square of that half-width around it, the part
        of the frame the pixel inspector shows. None hides the marker. The marker never takes mouse clicks."""
        if self._marker is None:
            self._marker = self._make_marker()
        halo, cross, px, square = self._marker
        if x is None or y is None:
            for item in self._marker:
                item.setVisible(False)
            self.marked = None
            return
        for item in (halo, cross):
            item.setPos(QPointF(x + 0.5, y + 0.5))
            item.setVisible(True)
        px.setRect(QRectF(x, y, 1, 1))
        px.setVisible(True)
        square.setRect(QRectF(x - area, y - area, 2 * area + 1, 2 * area + 1))
        square.setVisible(area > 0)
        self.marked = (int(x), int(y))

    def _make_marker(self) -> tuple:
        path = QPainterPath()
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):  # four arms, leaving the pixel itself uncovered
            path.moveTo(dx * 7, dy * 7)
            path.lineTo(dx * 19, dy * 19)
        items = []
        for colour, width, z in ((QColor(0, 0, 0, 190), 5, 60), (MARK, 2, 61)):  # a dark halo under the colour
            item = QGraphicsPathItem(path)
            pen = QPen(colour, width)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            item.setPen(pen)
            item.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations, True)  # same size at any zoom
            item.setZValue(z)
            items.append(item)
        px, square = QGraphicsRectItem(), QGraphicsRectItem()
        for item, width, style, z in ((px, 2, Qt.PenStyle.SolidLine, 62), (square, 1, Qt.PenStyle.DashLine, 59)):
            pen = QPen(MARK, width)
            pen.setCosmetic(True)
            pen.setStyle(style)
            item.setPen(pen)
            item.setZValue(z)
            items.append(item)
        for item in items:
            item.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
            item.setVisible(False)
            self.scene().addItem(item)
        return tuple(items)

    def set_image(self, gray: np.ndarray, invalid: np.ndarray | None = None, *, neutral_invalid: bool = False) -> None:
        if gray.ndim == 3 and gray.shape[2] == 3:
            rgb = np.ascontiguousarray(gray)
            image = QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.shape[1] * 3, QImage.Format.Format_RGB888).copy()
        else:
            image = gray_qimage(gray)
        self.set_pixmap(QPixmap.fromImage(image))
        self.set_overlay("invalid", hatch_qimage(invalid, neutral=neutral_invalid) if invalid is not None and invalid.any() else None)

    def set_pixmap(self, pixmap: QPixmap) -> None:
        """Display an existing image, including a saved RGB source-map illustration."""
        self._base.setPixmap(pixmap)
        self.scene().setSceneRect(QRectF(pixmap.rect()))
        self._update_smoothing()

    def set_overlay(self, name: str, image: QImage | None, visible: bool = True) -> None:
        item = self._overlays.get(name)
        if image is None:
            if item is not None:
                self.scene().removeItem(item)
                del self._overlays[name]
            return
        if item is None:
            item = QGraphicsPixmapItem()
            item.setZValue(1 + len(self._overlays))
            self.scene().addItem(item)
            self._overlays[name] = item
        item.setPixmap(QPixmap.fromImage(image))
        item.setVisible(visible)

    def set_overlay_visible(self, name: str, visible: bool) -> None:
        if name in self._overlays:
            self._overlays[name].setVisible(visible)

    def fit(self) -> None:
        self.fitInView(self.scene().sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)
        self._update_smoothing()
        self._emit_view()

    def set_display_rotation(self, degrees: int) -> None:
        """Turn the view only: the scene keeps the coded raster's pixel coordinates, so clicks, overlays and lookups stay
        canonical (r3 §7.1: display rotation is applied only in viewers)."""
        self._rot = int(degrees) % 360
        self.setTransform(QTransform().rotate(self._rot))
        self._update_smoothing()

    def native(self) -> None:
        self.setTransform(QTransform().rotate(self._rot))
        self._update_smoothing()
        self._emit_view()

    def zoom_factor(self) -> float:
        t = self.transform()
        return math.hypot(t.m11(), t.m12())  # rotation-independent scale

    def _update_smoothing(self) -> None:
        # >= 100%: nearest neighbour (each block is one recorded sample); < 100%: smooth reduction for overview only
        smooth = self.zoom_factor() < 1.0
        mode = Qt.TransformationMode.SmoothTransformation if smooth else Qt.TransformationMode.FastTransformation
        self._base.setTransformationMode(mode)
        for item in self._overlays.values():
            item.setTransformationMode(Qt.TransformationMode.FastTransformation)
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, smooth)

    def wheelEvent(self, event) -> None:  # noqa: N802 (Qt API)
        direction = event.angleDelta().y()
        if direction == 0:
            return
        f = 1.25 if direction > 0 else 0.8
        z = self.zoom_factor() * f
        if z >= 1.0:  # snap to integer zoom levels at and above 100% (nearest-neighbour pixel inspection)
            # Rounding 1.25 back to 1 used to trap the wheel at native size.
            z = max(1.0, math.ceil(z) if direction > 0 else math.floor(z))
            f = z / self.zoom_factor()
        if 0.02 <= z <= 64:
            self.scale(f, f)
            self._update_smoothing()
            self._emit_view()

    # -- rectangle drawing (ROI) -------------------------------------------------------------------------------------
    def start_roi_drawing(self) -> None:
        """The next drag draws a rectangle instead of panning (one rectangle per call)."""
        self._roi_mode = True
        self.setDragMode(QGraphicsView.DragMode.NoDrag)
        self.viewport().setCursor(Qt.CursorShape.CrossCursor)

    def _end_roi_drawing(self) -> None:
        self._roi_mode, self._roi_start = False, None
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.viewport().unsetCursor()

    def show_rect(self, rect: tuple[int, int, int, int] | None) -> None:
        """Outline a half-open pixel rectangle above the image; None hides it."""
        if self._rect_item is None:
            self._rect_item = QGraphicsRectItem()
            pen = QPen(QColor(255, 210, 0))
            pen.setCosmetic(True)
            pen.setWidth(2)
            self._rect_item.setPen(pen)
            self._rect_item.setZValue(50)
            self.scene().addItem(self._rect_item)
        if rect is None:
            self._rect_item.setVisible(False)
            return
        x0, y0, x1, y1 = rect
        self._rect_item.setRect(QRectF(x0, y0, x1 - x0, y1 - y0))
        self._rect_item.setVisible(True)

    def finish_roi(self, p0: QPointF, p1: QPointF) -> tuple[int, int, int, int] | None:
        """Snap a dragged rectangle outward to whole pixels inside the image and emit it."""
        r = self.scene().sceneRect()
        x0 = int(np.floor(max(0.0, min(p0.x(), p1.x()))))
        y0 = int(np.floor(max(0.0, min(p0.y(), p1.y()))))
        x1 = int(np.ceil(min(r.width(), max(p0.x(), p1.x()))))
        y1 = int(np.ceil(min(r.height(), max(p0.y(), p1.y()))))
        if x1 - x0 < 2 or y1 - y0 < 2:
            return None
        self.show_rect((x0, y0, x1, y1))
        self.roi_drawn.emit(x0, y0, x1, y1)
        return x0, y0, x1, y1

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if self._roi_mode and event.button() == Qt.MouseButton.LeftButton:
            self._roi_start = self.mapToScene(event.position().toPoint())
            return
        self._press_pos = event.position()
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self._roi_mode and self._roi_start is not None:
            p = self.mapToScene(event.position().toPoint())
            a, b = self._roi_start, p
            self.show_rect((min(a.x(), b.x()), min(a.y(), b.y()), max(a.x(), b.x()), max(a.y(), b.y())))
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if self._roi_mode and self._roi_start is not None:
            start = self._roi_start
            self._end_roi_drawing()
            self.finish_roi(start, self.mapToScene(event.position().toPoint()))
            return
        super().mouseReleaseEvent(event)
        if self._press_pos is not None and (event.position() - self._press_pos).manhattanLength() < 4:
            p = self.scene_at(event.position())
            x, y = int(np.floor(p.x())), int(np.floor(p.y()))
            rect = self.scene().sceneRect()
            if 0 <= x < rect.width() and 0 <= y < rect.height():
                self.pixel_clicked.emit(x, y)
        self._press_pos = None

    def scene_at(self, pos: QPointF) -> QPointF:
        """Scene point at the centre of the viewport pixel under the pointer. The centre (not the corner) is what the
        pixel shows, which keeps the mapping exact when the view is rotated (r3 §7.1)."""
        inv, _ = self.viewportTransform().inverted()
        return inv.map(QPointF(math.floor(pos.x()) + 0.5, math.floor(pos.y()) + 0.5))

    def scrollContentsBy(self, dx: int, dy: int) -> None:  # noqa: N802
        super().scrollContentsBy(dx, dy)
        self._emit_view()

    def _emit_view(self) -> None:
        if not self._syncing:
            self.view_changed.emit((self.transform(), self.horizontalScrollBar().value(), self.verticalScrollBar().value()))

    def apply_view(self, state) -> None:
        tr, hx, vy = state
        self._syncing = True
        try:
            self.setTransform(tr)
            self.horizontalScrollBar().setValue(hx)
            self.verticalScrollBar().setValue(vy)
            self._update_smoothing()
        finally:
            self._syncing = False
