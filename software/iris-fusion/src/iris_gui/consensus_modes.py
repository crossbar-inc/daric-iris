"""Consensus navigation only; stored product identities and processing stay unchanged."""

from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QVBoxLayout, QWidget

from .context_combo import ContextComboBox
from .controls import choice_row


@dataclass(frozen=True)
class ConsensusMode:
    product: str
    title: str
    menu: str
    description: str


def consensus_modes(products: dict[str, dict]) -> list[ConsensusMode]:
    modes = [ConsensusMode("consensus", "Default", "Default: all eligible frames",
                           "Combines eligible frames across all appearances, selecting an observed median at each pixel.")]
    alternatives = sorted((p for p in products.values() if "appearance_group" in p),
                          key=lambda p: (p["appearance_group"], p["name"]))
    for i, product in enumerate(alternatives, 1):
        count = len(product.get("group_slots", []))
        title = f"Alternative {i}"
        modes.append(ConsensusMode(product["name"], title, f"{title}: {count} similar-looking frames",
                                   f"Uses {count} eligible frames with similar appearance. This can highlight details "
                                   "that vary with lighting. Each pixel uses an observed median within this subset; "
                                   "areas with too few observations are hatched."))
    return modes


def product_title(products: dict[str, dict], product: str) -> str:
    for mode in consensus_modes(products):
        if mode.product == product:
            return f"Consensus — {mode.title}"
    return {"reference": "Reference", "best_region": "Best-region composite"}.get(product, product)


class ConsensusPanel(QWidget):
    """One result tab, persistent image/Adjust panels per mode, and a separate saved-view chooser."""

    mode_changed = Signal(str)

    def __init__(self, default: QWidget):
        super().__init__()
        self.mode_box = ContextComboBox()
        self.mode_box.setAccessibleName("Consensus mode")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(choice_row("Consensus mode:", self.mode_box))
        self.body = QVBoxLayout()
        self.body.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(self.body, 1)
        self.panels: dict[str, QWidget] = {}
        self.modes: list[ConsensusMode] = []
        self.mode_box.currentIndexChanged.connect(self._changed)
        self.set_modes(consensus_modes({}), {"consensus": default})

    @property
    def current_panel(self):
        return self.panels[self.mode_box.currentData()]

    def set_modes(self, modes: list[ConsensusMode], panels: dict[str, QWidget]) -> None:
        for panel in self.panels.values():
            self.body.removeWidget(panel)
            panel.hide()
        self.panels, self.modes = panels, modes
        self.mode_box.blockSignals(True)
        self.mode_box.clear()
        for mode in modes:
            self.mode_box.addItem(mode.menu, mode.product)
            self.body.addWidget(panels[mode.product], 1)
        self.mode_box.setCurrentIndex(0)
        self.mode_box.blockSignals(False)
        self._changed(0)

    def _changed(self, index: int) -> None:
        if index < 0:
            return
        mode = self.modes[index]
        for product, panel in self.panels.items():
            panel.setVisible(product == mode.product)
        text = mode.description
        self.mode_box.setAccessibleDescription(mode.menu + ". " + text)
        self.mode_box.setToolTip(mode.menu + ". " + text)
        self.updateGeometry()
        self.mode_changed.emit(mode.product)

    def select_product(self, product: str) -> None:
        index = self.mode_box.findData(product)
        if index >= 0:
            self.mode_box.setCurrentIndex(index)
