"""Contextual choices with wrapped popup rows and a screen-bounded native menu."""

from PySide6.QtCore import QPoint, QRect, QSize, Qt
from PySide6.QtGui import QFontMetrics
from PySide6.QtWidgets import QStyledItemDelegate

from .controls import BoundedComboBox


class _WrappedItems(QStyledItemDelegate):
    def sizeHint(self, option, index) -> QSize:  # noqa: N802
        width = max(100, self.parent().viewport().width() - 24)
        bounds = QFontMetrics(option.font).boundingRect(
            QRect(0, 0, width, 10000), Qt.TextFlag.TextWordWrap, index.data())
        return QSize(width + 24, bounds.height() + 16)


class ContextComboBox(BoundedComboBox):
    """Full explanations in keyboard-selectable rows, including at enlarged text sizes."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.view().setWordWrap(True)
        self.view().setTextElideMode(Qt.TextElideMode.ElideNone)
        self.view().setItemDelegate(_WrappedItems(self.view()))

    def showPopup(self) -> None:  # noqa: N802
        available = self.screen().availableGeometry()
        view = self.view()
        width = min(max(self.width(), 640), available.width() - 24)
        view.setFixedWidth(width)
        super().showPopup()
        # Qt initially measures rows before the popup has its final width. Recompute after
        # layout to avoid a screen-sized empty menu when the collapsed field is narrow.
        view.doItemsLayout()
        height = min(sum(view.sizeHintForRow(i) for i in range(self.count())) + 12, available.height() - 24)
        popup = view.window()
        popup.setMaximumHeight(height)
        popup.setMinimumWidth(0)
        popup.setMaximumWidth(available.width() - 8)
        popup.resize(min(popup.width(), available.width() - 8), height)
        below = self.mapToGlobal(QPoint(0, self.height()))
        y = below.y() if below.y() + height <= available.bottom() else self.mapToGlobal(QPoint()).y() - height
        x = max(available.left() + 4, min(popup.x(), available.right() - popup.width() - 3))
        popup.move(x, max(available.top(), y))
