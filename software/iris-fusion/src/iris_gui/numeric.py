"""Native spin editors sized for their formatted values; geometry changes never change a value."""

from __future__ import annotations

import math

from PySide6.QtCore import QEvent, QRect, QSize
from PySide6.QtGui import QFontMetricsF
from PySide6.QtWidgets import QDoubleSpinBox, QSpinBox, QStyle, QStyleOptionFrame, QStyleOptionSpinBox


class MeasuredSpin:
    minimum_digits = 0

    def formatted_samples(self) -> list[str]:
        values = (self.minimum(), self.maximum(), self.value())
        samples = [self.prefix() + self.textFromValue(v) + self.suffix() for v in values]
        fm = QFontMetricsF(self.font(), self)
        digits = [self.locale().toString(i) for i in range(10)]
        widest = max(digits, key=fm.horizontalAdvance)
        for sample in samples[:]:
            samples.append("".join(widest if ch.isdecimal() else ch for ch in sample))
        if self.minimum_digits:
            samples.append(self.prefix() + widest * self.minimum_digits + self.suffix())
        if self.specialValueText():
            samples.append(self.specialValueText())
        return samples

    def measured_width(self) -> int:
        option = QStyleOptionSpinBox()
        self.initStyleOption(option)
        option.rect = QRect(0, 0, max(256, self.width()), max(32, self.sizeHint().height()))
        edit = self.style().subControlRect(QStyle.ComplexControl.CC_SpinBox, option,
                                           QStyle.SubControl.SC_SpinBoxEditField, self)
        text_margin = self.lineEdit().textMargins()
        contents = self.lineEdit().contentsMargins()
        chrome = option.rect.width() - edit.width() + text_margin.left() + text_margin.right()
        line_option = QStyleOptionFrame()
        self.lineEdit().initStyleOption(line_option)
        line_option.rect = QRect(0, 0, 256, 32)
        inner = self.lineEdit().style().subElementRect(QStyle.SubElement.SE_LineEditContents, line_option, self.lineEdit())
        chrome += line_option.rect.width() - inner.width()
        chrome += contents.left() + contents.right() + 8  # native line-edit text inset and cursor breathing room
        return math.ceil(max(QFontMetricsF(self.font(), self).horizontalAdvance(s) for s in self.formatted_samples()) + chrome)

    def measure(self) -> None:
        if getattr(self, "_measuring", False):
            return
        self._measuring = True
        try:
            self.setMinimumWidth(self.measured_width())
            self.updateGeometry()
        finally:
            self._measuring = False

    def event(self, event):
        result = super().event(event)
        if event.type() in {QEvent.Type.FontChange, QEvent.Type.StyleChange, QEvent.Type.LocaleChange,
                            QEvent.Type.Polish, QEvent.Type.ContentsRectChange}:
            self.measure()
        return result

    def setRange(self, lo, hi) -> None:  # noqa: N802
        super().setRange(lo, hi)
        self.measure()

    def setMinimum(self, value) -> None:  # noqa: N802
        super().setMinimum(value)
        self.measure()

    def setMaximum(self, value) -> None:  # noqa: N802
        super().setMaximum(value)
        self.measure()

    def setDecimals(self, value) -> None:  # noqa: N802
        super().setDecimals(value)
        self.measure()

    def setSuffix(self, value) -> None:  # noqa: N802
        super().setSuffix(value)
        self.measure()

    def setPrefix(self, value) -> None:  # noqa: N802
        super().setPrefix(value)
        self.measure()

    def setSpecialValueText(self, value) -> None:  # noqa: N802
        super().setSpecialValueText(value)
        self.measure()

    def setGroupSeparatorShown(self, value) -> None:  # noqa: N802
        super().setGroupSeparatorShown(value)
        self.measure()

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        hint = super().minimumSizeHint()
        return QSize(max(hint.width(), self.minimumWidth()), hint.height())


class RealSpinBox(MeasuredSpin, QDoubleSpinBox):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(32)
        self.valueChanged.connect(self.measure)


class CompactRealSpinBox(RealSpinBox):
    """Fit typical/current values instead of reserving space for unused range extrema."""

    def __init__(self, sample: float, parent=None):
        self.sample = sample
        super().__init__(parent)

    def formatted_samples(self) -> list[str]:
        samples = [self.prefix() + self.textFromValue(v) + self.suffix() for v in (self.sample, self.value())]
        fm = QFontMetricsF(self.font(), self)
        widest = max((self.locale().toString(i) for i in range(10)), key=fm.horizontalAdvance)
        return samples + ["".join(widest if ch.isdecimal() else ch for ch in s) for s in samples]

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(self.minimumWidth(), super().sizeHint().height())

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        return self.sizeHint()


class IntegerSpinBox(MeasuredSpin, QSpinBox):
    minimum_digits = 5

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(32)
        self.valueChanged.connect(self.measure)
