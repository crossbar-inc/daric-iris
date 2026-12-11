"""Deterministic width budgets and persistent workbench hosts; presentation only."""

from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtCore import QEvent, QPoint, QSignalBlocker, QSize, Qt, QTimer
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QFrame,
    QGraphicsView,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSplitter,
    QStackedWidget,
    QTabWidget,
)


@dataclass(frozen=True)
class Budget:
    run: int = 352
    inspector: int = 344
    canvas: int = 504
    adjust: int = 344
    gap: int = 8
    hysteresis: int = 24


@dataclass(frozen=True)
class Placement:
    mode: str
    adjust_below: bool
    scroll_forms: bool


def choose_placement(width: int, height: int, adjust_visible: bool, previous: Placement | None = None,
                     budget: Budget | None = None) -> Placement:
    budget = budget or Budget()
    wide = budget.run + budget.inspector + budget.canvas + 2 * budget.gap
    if adjust_visible:
        wide += budget.adjust + budget.gap
    wide = max(960, wide)
    # Leave useful toolbar/image space even when shorter Run captions lower its minimum.
    balanced = max(960, budget.run + budget.canvas + budget.gap)
    old_rank = {"compact": 0, "balanced": 1, "wide": 2}.get(previous.mode if previous else "wide", 2)
    if width >= wide + (budget.hysteresis if old_rank < 2 else 0):
        mode = "wide"
    elif width >= balanced + (budget.hysteresis if old_rank < 1 else 0):
        mode = "balanced"
    else:
        mode = "compact"
    workspace = width - (budget.run + budget.gap if mode != "compact" else 0)
    if mode == "wide":
        workspace -= budget.inspector + budget.gap
    beside = budget.canvas + budget.adjust + budget.gap
    extra = budget.hysteresis if previous and previous.adjust_below else 0
    short = height < (850 if mode == "balanced" else 600)
    below = adjust_visible and (mode == "compact" or workspace < beside + extra or short)
    return Placement(mode, below, mode == "compact" or below or short)


def wrapped_height(widget, width: int) -> int:
    layout = widget.layout()
    if layout is None:
        return widget.sizeHint().height()
    return max(layout.minimumSize().height(), layout.totalHeightForWidth(max(1, width)))


class ActiveTabWidget(QTabWidget):
    """Inactive expanded forms must not determine the active page's minimum size."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.currentChanged.connect(self.updateGeometry)
        for stack in self.findChildren(QStackedWidget):
            stack.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        return QSize(160, 280)

    def sizeHint(self) -> QSize:  # noqa: N802
        page = self.currentWidget()
        size = page.sizeHint() if page else QSize(480, 320)
        return size + QSize(4, self.tabBar().sizeHint().height() + 4)


class ResponsiveWorkbench(QScrollArea):
    """Stable nested splitters; no form/canvas is ever reparented during resizing.

    Compact mode expands Run and Adjust's existing form scroll hosts so this outer host
    owns form scrolling. Image pans, inspector text and bounded lists remain independent.
    """

    def __init__(self, owner):
        super().__init__(owner)
        self.owner = owner
        self.placement: Placement | None = None
        self._queued = False
        self._applying = False
        self.setObjectName("workbench")
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.workspace = QSplitter()
        self.workspace.setChildrenCollapsible(False)
        self.workspace.addWidget(owner.tabs)
        self.workspace.addWidget(owner.source_panel)
        self.workspace.setStretchFactor(0, 3)
        self.workspace.setStretchFactor(1, 1)
        self.outer = QSplitter()
        self.outer.setChildrenCollapsible(False)
        self.outer.addWidget(owner.run_panel)
        self.outer.addWidget(self.workspace)
        self.outer.setStretchFactor(1, 3)
        self.setWidget(self.outer)
        for obj in (self.viewport(), owner, owner.tabs, owner.left_panel.widget(), owner.run_footer, owner.source_panel):
            obj.installEventFilter(self)
        for page in owner.product_tabs.values():
            page.adjust_btn.toggled.connect(self.schedule)
        owner.proc_tab.adjust_btn.toggled.connect(self.schedule)
        owner.source_panel.canvas.setMinimumHeight(
            240 + owner.source_panel.canvas.horizontalScrollBar().sizeHint().height()
            + 2 * owner.source_panel.canvas.frameWidth())
        owner.tabs.currentChanged.connect(self.schedule)
        self.schedule()

    def eventFilter(self, obj, event):  # noqa: N802
        if not self._applying and event.type() in {QEvent.Type.Resize, QEvent.Type.LayoutRequest,
                                                  QEvent.Type.FontChange, QEvent.Type.StyleChange,
                                                  QEvent.Type.Show, QEvent.Type.ScreenChangeInternal}:
            self.schedule()
        return False

    def schedule(self, *_args) -> None:
        if not self._queued:
            self._queued = True
            QTimer.singleShot(0, self.reflow)

    def interaction_active(self) -> bool:
        focus = QApplication.focusWidget()
        if focus:
            editor = focus if isinstance(focus, QAbstractSpinBox) else focus.parentWidget()
            if isinstance(editor, QAbstractSpinBox) and editor.lineEdit().isModified():
                return True
        return (QApplication.activePopupWidget() is not None
                or any(w.isSliderDown() for w in self.owner.findChildren(QSlider))
                or any(w.isDown() for w in self.owner.findChildren(QPushButton)))

    def reflow(self) -> None:
        self._queued = False
        if self._applying:
            return
        host = self.owner.tabs.currentWidget()
        page = getattr(host, "current_panel", host)
        if page:
            page.installEventFilter(self)
        adjust = getattr(page, "adjust", None)
        if adjust:
            adjust.installEventFilter(self)
            adjust.side.installEventFilter(self)
        visible = adjust is not None and adjust.isVisibleTo(page)
        scale = max(1.0, self.owner.font().pointSizeF() / 11.25)
        run_width = max(round(256 * scale) + 26, self.owner.left_panel.widget().minimumSizeHint().width() + 24,
                        self.owner.run_footer.minimumSizeHint().width())
        inspector_visible = (host is self.owner.proc_tab or host is self.owner.consensus_panel
                             or host in self.owner.product_tabs.values())
        inspector_visible = inspector_visible and self.owner.model is not None
        budget = Budget(run=run_width, inspector=round(320 * scale) + 24 if inspector_visible else 0,
                        canvas=480 + 24, adjust=round(320 * scale) + 24)
        inspection = host is getattr(self.owner, "gds_tab", None)
        desired = (Placement("wide", False, self.viewport().height() < 850) if inspection else
                   choose_placement(self.viewport().width(), self.viewport().height(), visible, self.placement, budget))
        if desired != self.placement and self.interaction_active():
            self._queued = True
            QTimer.singleShot(80, self.reflow)
            return
        self._applying = True
        canvases = self.owner.findChildren(QGraphicsView)
        anchors = [(c, c.mapToScene(c.viewport().rect().center()), c.transform()) for c in canvases]
        blockers = [QSignalBlocker(c) for c in canvases]
        try:
            changed = desired != self.placement
            self.placement = desired
            compact = desired.mode == "compact"
            self.outer.setOrientation(Qt.Orientation.Vertical if compact else Qt.Orientation.Horizontal)
            self.workspace.setOrientation(Qt.Orientation.Horizontal if desired.mode == "wide" else Qt.Orientation.Vertical)
            left = self.owner.left_panel
            run = self.owner.run_panel
            # The GDS tab has its own three linked canvases and coordinate readout.
            # The primary inspector would otherwise show unrelated/stale scan alignment.
            run.setVisible(not inspection)
            left.setVisible(not inspection)
            self.owner.source_panel.setVisible(inspector_visible)
            left.setMinimumWidth(0 if compact else budget.run)
            left.setMaximumWidth(16777215 if compact else max(384, budget.run))
            run.setMinimumWidth(left.minimumWidth())
            run.setMaximumWidth(left.maximumWidth())
            self.owner.source_panel.setMinimumWidth(0 if desired.mode != "wide" else budget.inspector)
            self.owner.source_panel.crop.setMinimumHeight(wrapped_height(
                self.owner.source_panel.crop, max(160, self.owner.source_panel.width() - 24)))
            self.owner.source_panel.setMinimumHeight(
                max(480, self.owner.source_panel.minimumSizeHint().height()) if desired.mode != "wide" and inspector_visible else 0)
            if visible:
                page.set_adjust_below(desired.adjust_below, desired.scroll_forms)
                adjust.setMinimumWidth(0 if desired.adjust_below else budget.adjust)
                adjust.setMaximumWidth(16777215 if desired.adjust_below else max(440, budget.adjust))
            for c in canvases:
                c.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
            # Use each host's actual width after orientation, not the width of a hidden expanded page.
            if desired.scroll_forms:
                form_width = self.viewport().width() if compact else left.width()
                left.setMinimumHeight(wrapped_height(left.widget(), max(1, form_width - 4)) + 4)
            else:
                left.setMinimumHeight(0)
            footer_height = wrapped_height(self.owner.run_footer, max(1, left.width()))
            navigation_height = self.owner.workflow.tab_bar.sizeHint().height()
            run.setMinimumHeight(left.minimumHeight() + footer_height + navigation_height
                                 if desired.scroll_forms and not inspection else 0)
            active_height = 280
            if page:
                active_height = max(280, wrapped_height(host, max(1, self.owner.tabs.width() - 4)))
                active_height += self.owner.tabs.tabBar().sizeHint().height() + 4
            # Diagnostics keeps its reading guide and legend readable with enlarged text.
            # Let the outer host scroll instead of squeezing wrapped labels below their height.
            scroll_content = desired.scroll_forms or inspection or page is self.owner.diag_tab
            self.owner.tabs.setMinimumHeight(active_height if scroll_content else 360)
            workspace_height = (self.owner.tabs.minimumHeight() + self.owner.source_panel.minimumHeight() + 8
                                if desired.mode != "wide" else self.owner.tabs.minimumHeight())
            self.workspace.setMinimumHeight(workspace_height if scroll_content else 0)
            self.outer.setMinimumHeight((run.minimumHeight() + workspace_height + 8) if compact
                                        else max(workspace_height, run.minimumHeight(), 480) if scroll_content else 0)
            if changed:
                self.outer.setSizes([run.minimumHeight(), workspace_height] if compact else
                                    [budget.run, max(1, self.viewport().width() - budget.run - 8)])
                self.workspace.setSizes([active_height, 340] if desired.mode != "wide" else
                                        [max(1, self.workspace.width() - budget.inspector - 8), budget.inspector])
            for c, center, transform in anchors:
                if c.transform() != transform:
                    c.setTransform(transform)
                c.centerOn(center)
            self.setProperty("layoutMode", desired.mode)
        finally:
            del blockers
            self._applying = False


def size_to_screen(window) -> None:
    screen = window.screen() or QApplication.primaryScreen()
    available = screen.availableGeometry()
    frame = window.frameGeometry().size() - window.size()
    window.resize(min(1600, available.width() - max(16, frame.width())),
                  min(950, available.height() - max(48, frame.height())))
    window.move(available.topLeft() + QPoint(8, 8))
