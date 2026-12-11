"""Small native controls with explicit wrapping and bounded popup geometry."""

from __future__ import annotations

import math

from PySide6.QtCore import QRect, QSize, Qt
from PySide6.QtGui import QFontMetricsF, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFormLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QStyle,
    QStyleOptionButton,
    QStyleOptionFocusRect,
    QStylePainter,
    QWidget,
)


def breakable_text(text: str) -> str:
    result, length = [], 0
    for char in text:
        result.append(char)
        length = 0 if char.isspace() or char in "\\/" else length + 1
        if char in "\\/" or (length >= 12 and length % 8 == 4):
            result.append("\u200b")
    return "".join(result)


class FlowLabel(QLabel):
    """Prefer one line in a flow row, wrapping only when its available width requires it."""

    def __init__(self, text: str = "", parent=None):
        super().__init__(text, parent)
        self.setWordWrap(True)
        self.setTextFormat(Qt.TextFormat.PlainText)

    def sizeHint(self) -> QSize:  # noqa: N802
        margins = self.contentsMargins()
        width = math.ceil(QFontMetricsF(self.font(), self).horizontalAdvance(self.text())) + 2
        width += margins.left() + margins.right() + 2 * self.margin()
        return QSize(width, max(self.fontMetrics().height(), self.heightForWidth(width)))


class WrappingCheckBox(QCheckBox):
    """Native indicator/keyboard/check state, with a full accessible caption that can wrap."""

    def __init__(self, text: str = "", parent=None):
        super().__init__(text, parent)
        self.setAccessibleName(text)
        policy = QSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)
        policy.setHeightForWidth(True)
        self.setSizePolicy(policy)

    def _inset(self) -> int:
        return (self.style().pixelMetric(QStyle.PixelMetric.PM_IndicatorWidth, None, self)
                + self.style().pixelMetric(QStyle.PixelMetric.PM_CheckBoxLabelSpacing, None, self) + 4)

    def heightForWidth(self, width: int) -> int:  # noqa: N802
        bounds = QFontMetricsF(self.font()).boundingRect(
            QRect(0, 0, max(1, width - self._inset()), 100000), Qt.TextFlag.TextWordWrap, breakable_text(self.text()))
        return max(32, math.ceil(bounds.height()) + 8)

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        return QSize(self._inset() + 64, 32)

    def sizeHint(self) -> QSize:  # noqa: N802
        width = math.ceil(QFontMetricsF(self.font(), self).horizontalAdvance(self.text())) + self._inset() + 4
        return QSize(width, self.heightForWidth(width))

    def hitButton(self, point) -> bool:  # noqa: N802
        return self.rect().contains(point)

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QStylePainter(self)
        option = QStyleOptionButton()
        self.initStyleOption(option)
        option.text = ""
        painter.drawControl(QStyle.ControlElement.CE_CheckBox, option)
        inset = self._inset()
        rect = self.rect().adjusted(inset, 0, -2, 0)
        painter.drawItemText(rect, Qt.AlignmentFlag.AlignVCenter | Qt.TextFlag.TextWordWrap,
                             self.palette(), self.isEnabled(), breakable_text(self.text()), self.foregroundRole())
        if self.hasFocus():
            focus = QStyleOptionFocusRect()
            focus.initFrom(self)
            focus.rect = self.rect().adjusted(1, 1, -1, -1)
            painter.drawPrimitive(QStyle.PrimitiveElement.PE_FrameFocusRect, focus)


class BoundedComboBox(QComboBox):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(32)
        self.setMinimumContentsLength(12)
        self.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.view().setTextElideMode(Qt.TextElideMode.ElideRight)
        self.currentIndexChanged.connect(self._describe)

    def _describe(self, index: int) -> None:
        text = self.itemText(index)
        if self.accessibleDescription() != text:
            self.setAccessibleDescription(text)
        if index >= 0 and not self.itemData(index, Qt.ItemDataRole.ToolTipRole):
            self.setItemData(index, text, Qt.ItemDataRole.ToolTipRole)

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        return QSize(80, max(32, super().minimumSizeHint().height()))

    def showPopup(self) -> None:  # noqa: N802
        for index in range(self.count()):
            if not self.itemData(index, Qt.ItemDataRole.ToolTipRole):
                self.setItemData(index, self.itemText(index), Qt.ItemDataRole.ToolTipRole)
        super().showPopup()
        popup = self.view().window()
        available = self.screen().availableGeometry()
        popup.setMaximumWidth(available.width())
        popup.resize(min(popup.width(), available.width()), min(popup.height(), available.height()))
        popup.move(max(available.left(), min(popup.x(), available.right() - popup.width() + 1)),
                   max(available.top(), min(popup.y(), available.bottom() - popup.height() + 1)))

    def paintEvent(self, event) -> None:  # noqa: N802
        # Package/view reloads deliberately block signals. Keep the accessible description current too.
        self._describe(self.currentIndex())
        super().paintEvent(event)


def choice_row(text: str, box: QComboBox) -> QWidget:
    row = QWidget()
    layout = QFormLayout(row)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setHorizontalSpacing(8)
    layout.setVerticalSpacing(4)
    layout.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
    layout.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
    label = QLabel(text)
    label.setBuddy(box)
    box.setAccessibleName(text.rstrip(":"))
    layout.addRow(label, box)
    return row


class FittedThumbnail(QLabel):
    """Scale a cached display-only thumbnail to its container, after rotation."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._original = QPixmap()
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.setMinimumWidth(0)

    def setPixmap(self, pixmap: QPixmap) -> None:  # noqa: N802
        self._original = QPixmap(pixmap)
        self._fit()

    def clear(self) -> None:
        self._original = QPixmap()
        super().clear()
        self.setFixedHeight(0)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._fit()

    def _fit(self) -> None:
        if self._original.isNull():
            return
        size = QSize(min(self._original.width(), max(1, self.contentsRect().width())), 240)
        shown = self._original.scaled(size, Qt.AspectRatioMode.KeepAspectRatio,
                                      Qt.TransformationMode.SmoothTransformation)
        super().setPixmap(shown)
        self.setFixedHeight(shown.height())


class WrappingButton(QPushButton):
    """The native button's actions and focus, with a caption that fits bounded rows."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setMinimumHeight(32)
        policy = QSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)
        policy.setHeightForWidth(True)
        self.setSizePolicy(policy)

    def heightForWidth(self, width: int) -> int:  # noqa: N802
        rect = QFontMetricsF(self.font(), self).boundingRect(
            QRect(0, 0, max(1, width - 24), 100000), Qt.TextFlag.TextWordWrap | Qt.TextFlag.TextShowMnemonic,
            self.text())
        return max(self.minimumHeight(), math.ceil(rect.height()) + 12)

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        return QSize(min(96, self.sizeHint().width()), self.minimumHeight())

    def sizeHint(self) -> QSize:  # noqa: N802
        size = super().sizeHint()
        text = QFontMetricsF(self.font(), self).size(Qt.TextFlag.TextShowMnemonic, self.text())
        width = max(size.width(), math.ceil(text.width()) + 28)
        return QSize(width, self.heightForWidth(width))

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QStylePainter(self)
        option = QStyleOptionButton()
        self.initStyleOption(option)
        # Keep native label painting: Windows chooses different foregrounds on checked/pressed
        # accent surfaces. Drawing text with the widget's ordinary ButtonText loses that contrast.
        lines, line = [], ""
        metrics = QFontMetricsF(self.font(), self)
        for word in self.text().split(" "):
            candidate = f"{line} {word}" if line else word
            if line and metrics.size(Qt.TextFlag.TextShowMnemonic, candidate).width() > max(1, self.width() - 24):
                lines.append(line)
                line = word
            else:
                line = candidate
        option.text = "\n".join([*lines, line])
        painter.drawControl(QStyle.ControlElement.CE_PushButton, option)
