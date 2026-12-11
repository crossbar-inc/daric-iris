"""Small settings dialog for raw GDS; all inspection/rendering lives in core."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QVBoxLayout,
)

from iris_core.layout_preparation import PreparationSettings


class PreparationDialog(QDialog):
    def __init__(self, raw, parent=None):
        super().__init__(parent)
        self.raw = raw
        self.setWindowTitle("Prepare GDS layout")
        self.resize(560, 480)
        root = QVBoxLayout(self)
        title = QLabel(raw.path.name)
        title.setTextFormat(Qt.TextFormat.PlainText)
        root.addWidget(title)
        form = QFormLayout()
        self.cell = QComboBox()
        self.cell.addItems(raw.inventory["top_cells"])
        if self.cell.count() > 1:
            self.cell.setCurrentIndex(-1)
            self.cell.setPlaceholderText("Choose the chip cell")
        form.addRow("Chip cell", self.cell)
        self.pitch = QDoubleSpinBox()
        self.pitch.setDecimals(6)
        self.pitch.setRange(.000001, 1000000)
        self.pitch.setValue(2)
        self.pitch.setSuffix(" µm / pixel")
        form.addRow("Layout pixel size", self.pitch)
        root.addLayout(form)
        hint = QLabel("Select the layers you want to compare with IRIS (up to 8). Layer numbers come from the GDS; "
                      "the app cannot determine which layers your scan can see. Smaller pixels preserve more layout detail "
                      "but increase processing and storage. The full selected cell is prepared, up to 16 million pixels.")
        hint.setWordWrap(True)
        root.addWidget(hint)
        self.layers = QListWidget()
        for pair in raw.layers:
            item = QListWidgetItem(f"Layer {pair[0]} / datatype {pair[1]}")
            item.setData(Qt.ItemDataRole.UserRole, pair)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if len(raw.layers) == 1 else Qt.CheckState.Unchecked)
            self.layers.addItem(item)
        root.addWidget(self.layers)
        self.error = QLabel()
        self.error.setWordWrap(True)
        root.addWidget(self.error)
        destination = QLabel(f"Saved automatically in:\n{raw.attempt / 'reference'}")
        destination.setTextFormat(Qt.TextFormat.PlainText)
        destination.setWordWrap(True)
        destination.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        root.addWidget(destination)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.prepare_button = buttons.button(QDialogButtonBox.StandardButton.Ok)
        self.prepare_button.setText("Prepare layout")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)
        self.layers.itemChanged.connect(self.validate)
        self.cell.currentIndexChanged.connect(self.validate)
        self.pitch.valueChanged.connect(self.validate)
        self.validate()

    def settings(self):
        pairs = tuple(self.layers.item(i).data(Qt.ItemDataRole.UserRole) for i in range(self.layers.count())
                      if self.layers.item(i).checkState() == Qt.CheckState.Checked)
        return PreparationSettings(self.cell.currentText(), pairs, self.pitch.value())

    def validate(self, *_):
        try:
            self.settings().request(self.raw)
        except ValueError as exc:
            self.error.setText("Choose one chip cell and between 1 and 8 layers. " + str(exc))
            self.prepare_button.setEnabled(False)
        else:
            self.error.clear()
            self.prepare_button.setEnabled(True)
