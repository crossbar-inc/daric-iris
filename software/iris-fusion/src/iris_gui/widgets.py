"""Small building blocks of the side panels (owner feedback round 3, 2026-10-07: fewer words, clearer grouping).

A slider with an exact value box, a switchable step whose settings show only while it is ticked, section headings and
a primary button. Colours come from the palette, so the panel follows the light or dark system theme.
"""

from __future__ import annotations

from PySide6.QtCore import QEvent, QObject, QSize, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QBoxLayout,
    QFormLayout,
    QLabel,
    QLayout,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from .controls import WrappingCheckBox
from .numeric import RealSpinBox
from .theme import primary, role  # noqa: F401 (public helper used by the panels)


def muted(label: QLabel) -> QLabel:
    """Readable secondary text, never the disabled/placeholder color."""
    role(label, "secondary")
    return label


def heading(text: str, hint: str = "") -> QWidget:
    """A section title, with an optional one-line hint under it."""
    box = QWidget()
    lay = QVBoxLayout(box)
    lay.setContentsMargins(0, 12, 0, 4)
    lay.setSpacing(0)
    title = QLabel(text)
    f = title.font()
    f.setBold(True)
    f.setPointSizeF(f.pointSizeF() + 1.0)
    title.setFont(f)
    role(title, "heading")
    lay.addWidget(title)
    if hint:
        h = muted(QLabel(hint))
        h.setWordWrap(True)
        lay.addWidget(h)
    return box


class ValueSlider(QWidget):
    """A slider for quick changes and a box for an exact value, kept in step. It has the value API of a QDoubleSpinBox
    (value, setValue, setRange, minimum, maximum) and emits valueChanged once per change."""

    valueChanged = Signal(float)  # noqa: N815 (Qt naming)

    def __init__(self, lo: float, hi: float, value: float, step: float, decimals: int = 2, suffix: str = "", parent=None):
        super().__init__(parent)
        self._lo, self._step = float(lo), float(step)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setMinimumWidth(90)
        self.box = RealSpinBox()
        self.box.setDecimals(decimals)
        self.box.setSingleStep(step)
        self.box.setSuffix(suffix)
        self.box.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
        self.box.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.box.setKeyboardTracking(False)  # a typed value applies on Enter or when leaving the box
        self.box.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        lay = QBoxLayout(QBoxLayout.Direction.LeftToRight, self)
        lay.setSizeConstraint(QLayout.SizeConstraint.SetNoConstraint)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)
        lay.addWidget(self.slider, 1)
        lay.addWidget(self.box)
        self.setRange(lo, hi)
        self.box.setValue(value)
        self._to_slider()
        self.slider.valueChanged.connect(self._from_slider)
        self.box.valueChanged.connect(self._from_box)
        policy = self.sizePolicy()
        policy.setHeightForWidth(True)
        self.setSizePolicy(policy)

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        return QSize(max(90, self.box.minimumWidth()), 32)

    def heightForWidth(self, width: int) -> int:  # noqa: N802
        return (self.box.sizeHint().height() + self.slider.sizeHint().height() + 8
                if width < self.box.minimumWidth() + 98 else max(32, self.box.sizeHint().height()))

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        direction = (QBoxLayout.Direction.TopToBottom if self.width() < self.box.minimumWidth() + 98
                     else QBoxLayout.Direction.LeftToRight)
        self.layout().setDirection(direction)

    def setRange(self, lo: float, hi: float) -> None:  # noqa: N802 (Qt naming)
        self._lo = float(lo)
        self.box.setRange(lo, hi)
        self.slider.blockSignals(True)
        self.slider.setRange(0, max(1, round((hi - lo) / self._step)))
        self.slider.blockSignals(False)
        self._to_slider()

    def minimum(self) -> float:
        return self.box.minimum()

    def maximum(self) -> float:
        return self.box.maximum()

    def value(self) -> float:
        return self.box.value()

    def setValue(self, v: float) -> None:  # noqa: N802
        self.box.setValue(v)
        self._to_slider()

    def _to_slider(self) -> None:
        self.slider.blockSignals(True)
        self.slider.setValue(round((self.box.value() - self._lo) / self._step))
        self.slider.blockSignals(False)

    def _from_slider(self, tick: int) -> None:
        self.box.setValue(self._lo + tick * self._step)

    def _from_box(self, v: float) -> None:
        self._to_slider()
        self.valueChanged.emit(v)


class Option(QWidget):
    """One switchable step: a check box, and under it the step's settings, shown only while the step is ticked. A step
    that does not apply to the shown image is disabled, unticked and says why in its tooltip."""

    def __init__(self, text: str, tooltip: str = "", parent=None):
        super().__init__(parent)
        self.tooltip = tooltip
        self.check = WrappingCheckBox(text)
        self.check.setToolTip(tooltip)
        self.body = QWidget()
        self.form = QFormLayout(self.body)
        self.form.setContentsMargins(24, 0, 0, 4)
        self.form.setHorizontalSpacing(8)
        self.form.setVerticalSpacing(8)
        self.form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self.form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self.form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)
        lay.addWidget(self.check)
        self.unavailable_note = QLabel(wordWrap=True)
        self.unavailable_note.setTextFormat(Qt.TextFormat.PlainText)
        self.unavailable_note.setVisible(False)
        lay.addWidget(self.unavailable_note)
        lay.addWidget(self.body)
        self.body.setVisible(False)
        self.check.toggled.connect(self._show_body)

    def add_row(self, label: str, field: QWidget) -> None:
        text = QLabel(label, wordWrap=True)
        text.setTextFormat(Qt.TextFormat.PlainText)
        text.setBuddy(field.box if isinstance(field, ValueSlider) else field)
        if label:
            field.setAccessibleName(label)
            if isinstance(field, ValueSlider):
                field.box.setAccessibleName(label)
                field.slider.setAccessibleName(label)
        self.form.addRow(text, field)

    def _show_body(self, on: bool) -> None:
        self.body.setVisible(on and self.form.rowCount() > 0)

    def set_available(self, why_not: str | None) -> None:
        """None: the step applies; otherwise the reason it does not, shown in the tooltip."""
        if why_not:
            self.check.setChecked(False)
            self.check.setToolTip(f"{self.tooltip}\n\nNot available for this image: {why_not}.")
        else:
            self.check.setToolTip(self.tooltip)
        self.check.setEnabled(not why_not)
        self.unavailable_note.setText(f"Not available for this image: {why_not}." if why_not else "")
        self.unavailable_note.setVisible(bool(why_not))


class FormColumns(QObject):
    """Align independent option forms inside one panel; keep their existing widgets and signals."""

    def __init__(self, panel: QWidget):
        super().__init__(panel)
        self.panel = panel
        panel.setProperty("irisFormColumns", True)
        self._queued = False
        self._applying = False
        for widget in [panel, *panel.findChildren(QWidget)]:
            widget.installEventFilter(self)
        self.schedule()

    def eventFilter(self, obj, event):  # noqa: N802
        if not self._applying and event.type() in {QEvent.Type.Resize, QEvent.Type.LayoutRequest, QEvent.Type.Show,
                                                  QEvent.Type.FontChange, QEvent.Type.StyleChange, QEvent.Type.LocaleChange}:
            self.schedule()
        return False

    def schedule(self) -> None:
        if not self._queued:
            self._queued = True
            QTimer.singleShot(0, self.align)

    def align(self) -> None:
        self._queued = False
        parent = self.panel.parentWidget()
        while parent is not None:
            if parent.property("irisFormColumns"):
                return
            parent = parent.parentWidget()
        self._applying = True
        try:
            options = self.panel.findChildren(Option)
            sliders = self.panel.findChildren(ValueSlider)
            width = max((s.box.measured_width() for s in sliders), default=0)
            for slider in sliders:
                slider.box.setFixedWidth(width)
            labels = [o.form.itemAt(i, QFormLayout.ItemRole.LabelRole).widget() for o in options
                      for i in range(o.form.rowCount()) if o.form.itemAt(i, QFormLayout.ItemRole.LabelRole)]
            label_width = min(max((x.fontMetrics().horizontalAdvance(x.text()) for x in labels), default=0),
                              max(48, int(self.panel.width() * 0.32)))
            stacked = self.panel.width() < label_width + width + 24 + 98 + 8
            for opt in options:
                opt.form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows if stacked
                                         else QFormLayout.RowWrapPolicy.DontWrapRows)
            for label in labels:
                label.setMinimumWidth(0 if stacked else label_width)
                label.setMaximumWidth(16777215 if stacked else label_width)
                label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        finally:
            self._applying = False
