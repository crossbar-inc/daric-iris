"""Persistent workflow pages and disclosures; presentation only (IRIS-082)."""

from __future__ import annotations

from PySide6.QtCore import QSize, Qt
from PySide6.QtWidgets import QFrame, QLabel, QTabBar, QToolButton, QVBoxLayout, QWidget

from .canvas import FlowLayout
from .theme import role


def section(title: str, hint: str = "") -> tuple[QWidget, QVBoxLayout]:
    box = QFrame()
    box.setObjectName("workflowSection")
    layout = QVBoxLayout(box)
    layout.setContentsMargins(0, 4, 0, 4)
    layout.setSpacing(8)
    label = QLabel(title, wordWrap=True)
    role(label, "heading")
    layout.addWidget(label)
    if hint:
        label = QLabel(hint, wordWrap=True)
        role(label, "secondary")
        layout.addWidget(label)
    return box, layout


class Disclosure(QWidget):
    """A real checkable Qt button; hiding its body never resets any control."""

    def __init__(self, title: str, *, expanded: bool = False, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        self.toggle = QToolButton()
        self.toggle.setObjectName("irisDisclosure")
        self.toggle.setText(title)
        self.toggle.setAccessibleName(title)
        self.toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.toggle.setCheckable(True)
        self.toggle.setMinimumHeight(32)
        self.toggle.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.body = QWidget()
        self.content = QVBoxLayout(self.body)
        self.content.setContentsMargins(0, 0, 0, 4)
        self.content.setSpacing(8)
        layout.addWidget(self.toggle)
        layout.addWidget(self.body)
        self.toggle.toggled.connect(self._expanded)
        self.toggle.setChecked(expanded)
        self._expanded(expanded)

    def _expanded(self, expanded: bool) -> None:
        self.toggle.setArrowType(Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow)
        self.toggle.setAccessibleDescription("Expanded" if expanded else "Collapsed")
        self.body.setVisible(expanded)
        self.updateGeometry()


class WorkflowPanel(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 12, 16, 12)
        layout.setSpacing(12)
        self.tab_bar = QTabBar()
        self.tab_bar.setAccessibleName("Run and Results")
        self.tab_bar.setExpanding(True)
        self.tab_bar.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.tab_bar.addTab("Run && Results")
        self.form = layout


class ToolGroup(QWidget):
    """Offer the full row width to the outer flow, wrapping only when constrained."""

    def __init__(self, title: str, *widgets: QWidget):
        super().__init__()
        self.widgets = widgets
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 8, 0)
        layout.setSpacing(4)
        label = QLabel(title)
        role(label, "secondary")
        layout.addWidget(label)
        self.row = FlowLayout(spacing=4)
        for widget in widgets:
            self.row.addWidget(widget)
        layout.addLayout(self.row)
        policy = self.sizePolicy()
        policy.setHeightForWidth(True)
        self.setSizePolicy(policy)

    def sizeHint(self) -> QSize:  # noqa: N802
        shown = [w for w in self.widgets if not w.isHidden()]
        width = sum(w.sizeHint().width() for w in shown) + max(0, len(shown) - 1) * self.row.spacing() + 8
        return QSize(width, self.heightForWidth(width))

    def heightForWidth(self, width: int) -> int:  # noqa: N802
        return self.layout().totalHeightForWidth(width)


def tool_group(title: str, *widgets: QWidget) -> ToolGroup:
    return ToolGroup(title, *widgets)
