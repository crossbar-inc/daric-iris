"""Three-panel prepared-GDS inspection UI. All data validation/projection is in core."""

from __future__ import annotations

import math
import queue
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

from PySide6.QtCore import QObject, QPointF, QSettings, QSize, QStandardPaths, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QIcon, QImage, QPainter, QPen, QPixmap, QTransform
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSlider,
    QSplitter,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from iris_core import gds_auto_alignment as auto
from iris_core import gds_inspection as core
from iris_core import image_bases
from iris_core import inspection_workspace as workspace
from iris_core import layout_preparation as preparation

from .canvas import FlowLayout, InspectionCanvas
from .controls import BoundedComboBox, FlowLabel
from .gds_preparation import PreparationDialog
from .numeric import CompactRealSpinBox
from .theme import ensure_theme, primary, role
from .workflow import section


def _control_group(text: str, field: QWidget, *companions: QWidget) -> QWidget:
    """Keep each label and its controls together when a toolbar wraps."""
    group = QWidget()
    row = QHBoxLayout(group)
    row.setContentsMargins(0, 0, 0, 0)
    row.setSpacing(6)
    label = QLabel(text)
    label.setBuddy(field)
    field.setAccessibleName(text)
    row.addWidget(label)
    row.addWidget(field)
    for widget in companions:
        row.addWidget(widget)
    group.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
    return group


LAYOUT_LOAD_SECONDS = 10.0


class InspectionJobs(QObject):
    """Single CPU worker, cooperative cancellation, newest request only, queued progress."""

    progress = Signal(str, object, object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="iris-gds-inspection")
        self.timer = QTimer(self)
        self.timer.setInterval(20)
        self.timer.timeout.connect(self.poll)
        self.events = queue.SimpleQueue()
        self.generation = 0
        self.pending = []
        self.cancel_event = threading.Event()

    @property
    def busy(self) -> bool:
        return any(gen == self.generation for gen, _, _ in self.pending)

    def submit(self, operation, done) -> None:
        self.cancel()
        generation = self.generation
        event = self.cancel_event = threading.Event()

        def check():
            if event.is_set():
                raise InterruptedError("Inspection cancelled")

        def report(stage, count=None, total=None):
            check()
            self.events.put((generation, stage, count, total))

        def run():
            check()
            result = operation(check, report)
            check()
            return result

        self.pending.append((generation, self.pool.submit(run), done))
        self.timer.start()

    def cancel(self) -> None:
        self.cancel_event.set()
        self.generation += 1
        for _, future, _ in self.pending:
            future.cancel()

    def poll(self) -> None:
        while not self.events.empty():
            gen, stage, count, total = self.events.get()
            if gen == self.generation:
                self.progress.emit(stage, count, total)
        remaining, completed = [], []
        for item in self.pending:
            (completed if item[1].done() else remaining).append(item)
        self.pending = remaining
        for gen, future, done in completed:
            if gen != self.generation:
                continue
            try:
                result, error = future.result(), None
            except Exception as exc:  # noqa: BLE001 - surfaced in the tab, never swallowed
                result, error = None, exc
            done(result, error)
        if not self.pending:
            self.timer.stop()

    def shutdown(self) -> None:
        self.cancel()
        self.timer.stop()
        self.pool.shutdown(wait=True, cancel_futures=True)


class PlacementMemory(QObject):
    """Serialize automatic/default saves off the GUI thread; drain accepted edits on close."""
    failed = Signal(str)
    saved = Signal()
    default_finished = Signal(object, str)

    def __init__(self, root, parent=None):
        super().__init__(parent)
        self.root = root
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="iris-placement-memory")
        self.pending = []
        self.latest = None
        self.last_key = None
        self.default_pending = 0
        self.timer = QTimer(self)
        self.timer.setInterval(100)
        self.timer.timeout.connect(self.poll)

    def save(self, scan, reference, alignment, display):
        key = (scan.binding, reference.binding, str(reference.root), asdict(alignment), asdict(display))
        if key == self.last_key:
            return
        self.last_key = key
        self.latest = self.pool.submit(workspace.remember, self.root, scan, reference, alignment, display)
        self.pending.append((self.latest, None))
        self.timer.start()

    def save_default(self, scan, reference, alignment, display, context):
        self.latest = self.pool.submit(workspace.remember, self.root, scan, reference,
                                       alignment, display, as_default=True)
        self.pending.append((self.latest, context))
        self.default_pending += 1
        self.timer.start()

    def poll(self):
        remaining, completed = [], []
        for item in self.pending:
            (completed if item[0].done() else remaining).append(item)
        self.pending = remaining
        for future, context in completed:
            error = ""
            try:
                future.result()
            except Exception as exc:  # noqa: BLE001 - user sees failed persistence
                error = str(exc) or type(exc).__name__
            if context is not None:
                self.default_pending -= 1
                self.default_finished.emit(context, error)
            elif error:
                self.last_key = None
                self.failed.emit(error)
            else:
                self.saved.emit()
        if not self.pending:
            self.timer.stop()

    def wait(self):
        # Called only by the IO worker, never while handling a GUI event.
        if self.latest is not None:
            try:
                self.latest.result()
            except Exception:  # noqa: BLE001 - poll surfaces this; IO failure must not block opening another layout
                pass

    def shutdown(self):
        self.pool.shutdown(wait=True)
        self.poll()
        self.timer.stop()


class LinkedCanvas(InspectionCanvas):
    cursor_moved = Signal(int, int)
    layout_dragged = Signal(float, float)

    def __init__(self, parent=None):
        super().__init__(parent)
        # Fixed-screen-size cursor items can leave stale fragments with Qt's minimal
        # transformed dirty regions. Repaint the whole viewport, including old arms.
        self.setViewportUpdateMode(self.ViewportUpdateMode.FullViewportUpdate)
        self.setMouseTracking(True)
        self.viewport().setMouseTracking(True)
        self.setMinimumSize(100, 180)
        self.adjust_layout = False
        self._layout_start = None

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if self.adjust_layout and event.button() == Qt.MouseButton.LeftButton:
            self._layout_start = self.scene_at(event.position())
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self._layout_start is not None:
            event.accept()
            return
        super().mouseMoveEvent(event)
        p = self.scene_at(event.position())
        if self.sceneRect().contains(p):
            self.cursor_moved.emit(math.floor(p.x()), math.floor(p.y()))

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if self._layout_start is not None:
            delta = self.scene_at(event.position()) - self._layout_start
            self._layout_start = None
            self.layout_dragged.emit(delta.x(), delta.y())
            event.accept()
            return
        super().mouseReleaseEvent(event)


class ExpandedCanvas(InspectionCanvas):
    """Follow the maximized viewport's final size until the user starts inspecting."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._follow_size = True
        self._fit_timer = QTimer(self)
        self._fit_timer.setSingleShot(True)
        self._fit_timer.timeout.connect(self._fit_visible)

    def _fit_visible(self) -> None:
        if self._follow_size and self.isVisible():
            super().fit()

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        if self._follow_size:
            self._fit_timer.start(0)

    def fit(self) -> None:
        self._follow_size = True
        self._fit_visible()

    def native(self) -> None:
        self._follow_size = False
        super().native()

    def wheelEvent(self, event) -> None:  # noqa: N802
        self._follow_size = False
        super().wheelEvent(event)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self._follow_size = False
        super().mousePressEvent(event)


class GdsOverlayTab(QWidget):
    """Inspect existing image bytes beside a separately aligned prepared layout."""

    open_run_requested = Signal(str)
    saved_base_ready = Signal(object, object)

    def __init__(self, parent=None, *, state_root=None, library_root=None):
        super().__init__(parent)
        role(self, "window")
        settings = QSettings(QSettings.Format.IniFormat, QSettings.Scope.UserScope, "IRIS Fusion", "IRIS Fusion")
        self.library_root = (Path(library_root) if library_root else
                             Path(QStandardPaths.writableLocation(QStandardPaths.StandardLocation.GenericDataLocation)) /
                             "IRIS Fusion" / "GDS layouts")
        self._raw_job = False
        self._raw_attempt = None
        self.memory = PlacementMemory(Path(state_root) if state_root else Path(settings.fileName()).parent / "gds-inspection", self)
        self.memory.failed.connect(self._save_failed)
        self.memory.saved.connect(lambda: self.memory_warning.hide())
        self.memory.default_finished.connect(self._default_finished)
        self._default_context = 0
        self._save_timer = QTimer(self)
        self._save_timer.setSingleShot(True)
        self._save_timer.setInterval(300)
        self._save_timer.timeout.connect(self._remember)
        self._placement_restored = False
        self._closed = False
        self.jobs = InspectionJobs(self)
        self.jobs.progress.connect(self._progress)
        self._selection_timer = QTimer(self)
        self._selection_timer.setSingleShot(True)
        self._selection_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._selection_timer.timeout.connect(self._selection_timeout)
        self._align_timer = QTimer(self)
        self._align_timer.setSingleShot(True)
        self._align_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._align_timer.timeout.connect(self._alignment_timeout)
        self._alignment_image = None
        self.output_root = Path(tempfile.gettempdir()) / "IRIS Fusion runs" / "processed-images"
        self.run_path = None
        self.verification = None
        self.scan = self.reference = self.image = self.projection = None
        self.alignment = core.Alignment()
        self._loaded_alignment = self.alignment
        self._syncing = False
        self._view_states = {}
        self._expanded_dialog = None
        self._setting = False
        self._actions = []
        self._prepared_choices = {}
        self._render_timer = QTimer(self)
        self._render_timer.setSingleShot(True)
        self._render_timer.setInterval(160)
        self._render_timer.timeout.connect(self.render)
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 11, 16, 11)
        root.setSpacing(11)
        row = FlowLayout(spacing=11)
        self.open_scan = QPushButton("Open scan result…")
        self.open_scan.clicked.connect(self._pick_run)
        self.open_scan.setToolTip("Open an existing IRIS result folder containing manifest.json; not the original movie.")
        row.addWidget(self.open_scan)
        self.image_box = BoundedComboBox()
        self.image_box.setMinimumContentsLength(18)
        self.image_box.currentIndexChanged.connect(self._image_changed)
        row.addWidget(_control_group("IRIS image", self.image_box))
        self.open_pack = QPushButton("Open prepared layout…")
        self.open_pack.clicked.connect(self._pick_reference)
        self.open_pack.setToolTip("Open an already prepared GDS folder containing manifest.json and layer masks; "
                                  "restore saved placement, then use Auto align or adjust manually.")
        row.addWidget(self.open_pack)
        self.open_raw = QPushButton("Prepare raw GDS…")
        self.open_raw.setToolTip("Prepare a raw .gds file once, without an IRIS video, and save a reusable layout.")
        self.open_raw.clicked.connect(self._pick_raw)
        row.addWidget(self.open_raw)
        self.fit_button = QPushButton("Fit field")
        self.fit_button.clicked.connect(self.fit)
        row.addWidget(self.fit_button)
        self.auto_align_button = primary(QPushButton("Auto align (coarse)"))
        self.auto_align_button.setToolTip("Coarsely align large structures using Noise & Seam Cleanup when available. "
                                         f"Up to {auto.SELECTION_SECONDS:g} seconds with the scan and GDS already loaded. "
                                         "Check the result; manual controls and saved defaults remain available.")
        self.auto_align_button.clicked.connect(self.auto_align)
        row.addWidget(self.auto_align_button)
        root.addLayout(row)
        # Immediately visible beside the opening controls, before the worker starts.
        self.busy_panel = QFrame()
        self.busy_panel.setFrameShape(QFrame.Shape.StyledPanel)
        busy_row = QHBoxLayout(self.busy_panel)
        busy_text = QVBoxLayout()
        self.busy_title = QLabel()
        self.busy_title.setTextFormat(Qt.TextFormat.PlainText)
        font = self.busy_title.font()
        font.setBold(True)
        self.busy_title.setFont(font)
        self.busy_detail = QLabel()
        self.busy_detail.setTextFormat(Qt.TextFormat.PlainText)
        self.busy_detail.setWordWrap(True)
        busy_text.addWidget(self.busy_title)
        busy_text.addWidget(self.busy_detail)
        self.elapsed_label = QLabel()
        busy_text.addWidget(self.elapsed_label)
        self._elapsed_timer = QTimer(self)
        self._elapsed_timer.setInterval(1000)
        self._elapsed_timer.timeout.connect(self._elapsed)
        self._job_started = None
        busy_row.addLayout(busy_text, 1)
        self.bar = QProgressBar()
        self.bar.setMinimumWidth(240)
        self.bar.setMinimumHeight(22)
        self.bar.setAccessibleName("GDS inspection progress")
        busy_row.addWidget(self.bar, 1)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.clicked.connect(self.cancel)
        busy_row.addWidget(self.cancel_button)
        root.addWidget(self.busy_panel)
        self.busy_panel.hide()
        self.save_default_button = QPushButton("Save layout as default")
        self.save_default_button.setToolTip("Apply these layout and display settings to all subsequently loaded videos and GDS layouts, "
                                           "including after restart. Later adjustments do not replace the saved default.")
        self.save_default_button.clicked.connect(self._save_default)
        self.default_status = QLabel()
        self.default_status.setTextFormat(Qt.TextFormat.PlainText)
        self.default_status.setWordWrap(True)
        self.default_status.hide()
        root.addWidget(self.default_status)
        self.adjust_panel = QWidget()
        adjustment = QVBoxLayout(self.adjust_panel)
        adjustment.setContentsMargins(0, 0, 0, 0)
        adjustment.setSpacing(7)
        self.adjust_panel.setToolTip("Drag the middle panel or enter offsets to move the layout.")
        controls = FlowLayout(spacing=11)
        adjustment.addLayout(controls)
        self.x_offset = CompactRealSpinBox(-999.999)
        self.y_offset = CompactRealSpinBox(-999.999)
        for name, field in (("X offset", self.x_offset), ("Y offset", self.y_offset)):
            field.setRange(-1e7, 1e7)
            field.setDecimals(3)
            field.setSingleStep(1)
            field.setSuffix(" px")
            field.setKeyboardTracking(False)
            field.setToolTip("Layout center relative to scan center, in scan pixels. "
                             "+X moves right; +Y moves down. Zero centers this axis. Saved across image choices.")
            field.valueChanged.connect(self._pose_changed)
            controls.addWidget(_control_group(name, field))
        self.rotation = CompactRealSpinBox(360)
        self.rotation.setRange(0, 360)
        self.rotation.setWrapping(True)
        self.rotation.setDecimals(4)
        self.rotation.setSingleStep(.1)
        self.rotation.setSuffix("°")
        self.rotation.setToolTip("0–360°. Increasing the angle rotates clockwise. Flips keep this value and direction.")
        self.rotation.setKeyboardTracking(False)
        self.rotation.valueChanged.connect(self._pose_changed)
        controls.addWidget(_control_group("Rotation", self.rotation))
        self.size_percent = CompactRealSpinBox(100)
        self.size_percent.setRange(.1, 100000)
        self.size_percent.setDecimals(4)
        self.size_percent.setValue(100)
        self.size_percent.setSuffix("%")
        self.size_percent.setSingleStep(1)
        self.size_percent.setKeyboardTracking(False)
        self.size_percent.valueChanged.connect(self._pose_changed)
        controls.addWidget(_control_group("Size", self.size_percent))
        self.flip = QPushButton("Flip left/right")
        self.flip.setToolTip("Swap the left and right sides of the displayed layout, keeping its center in place.")
        self.flip.clicked.connect(self._flip)
        self.flip_vertical = QPushButton("Flip top/bottom")
        self.flip_vertical.setToolTip("Swap the top and bottom of the displayed layout, keeping its center in place.")
        self.flip_vertical.clicked.connect(self._flip_vertical)
        self.reset_layout_button = QPushButton("Reset layout")
        self.reset_layout_button.setToolTip("Restore the placement loaded for this layout. The global default is kept.")
        self.reset_layout_button.clicked.connect(self._reset_layout)
        orientation = QWidget()
        orientation_row = QHBoxLayout(orientation)
        orientation_row.setContentsMargins(0, 0, 0, 0)
        orientation_row.setSpacing(8)
        for button in (self.flip, self.flip_vertical):
            orientation_row.addWidget(button)
        controls.addWidget(orientation)
        defaults = QWidget()
        defaults_row = QHBoxLayout(defaults)
        defaults_row.setContentsMargins(0, 0, 0, 0)
        defaults_row.setSpacing(7)
        defaults_row.addWidget(self.reset_layout_button)
        defaults_row.addWidget(self.save_default_button)
        controls.addWidget(defaults)
        self.placement_tools, placement = section("Layout placement")
        placement.setSpacing(7)
        placement.addWidget(self.adjust_panel)
        root.addWidget(self.placement_tools)
        row = FlowLayout(spacing=11)
        self.layer = QComboBox()
        self.layer.setMinimumWidth(185)
        self.layer.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.layer.currentIndexChanged.connect(self._display_changed)
        self.outline = QCheckBox("Outline")
        self.outline.setToolTip("Overlay outline/filled mode. The separate GDS layout panel always shows filled coverage.")
        self.outline.setChecked(True)
        self.outline.toggled.connect(self._display_changed)
        self.line_width = QComboBox()
        for name, width in zip(("Thin", "Medium", "Thick"), core.OVERLAY_LINE_WIDTHS, strict=True):
            self.line_width.addItem(f"{width} px", width)
            self.line_width.setItemData(self.line_width.count() - 1, f"{name} outline", Qt.ItemDataRole.ToolTipRole)
        self.line_width.setCurrentIndex(self.line_width.findData(core.Display().line_width))
        self.line_width.setToolTip("Overlay outline width in image pixels; scales with zoom. "
                                  "Enable Outline to change it. The filled layout stays unchanged.")
        self.line_width.currentIndexChanged.connect(self._display_changed)
        self.opacity = QSlider(Qt.Orientation.Horizontal)
        self.opacity.setRange(0, 100)
        self.opacity.setValue(50)
        self.opacity.setMinimumWidth(120)
        self.opacity.setMaximumWidth(160)
        self.opacity.valueChanged.connect(self._opacity_changed)
        self.opacity_label = QLabel("50%")
        self.opacity_label.setMinimumWidth(self.opacity_label.fontMetrics().horizontalAdvance("100%"))
        row.addWidget(_control_group("Layout layers", self.layer))
        row.addWidget(self.outline)
        row.addWidget(_control_group("Line thickness", self.line_width))
        row.addWidget(_control_group("Overlay opacity", self.opacity, self.opacity_label))
        self.color_group = QButtonGroup(self)
        self.color_buttons = {}
        swatches = QWidget()
        colors = QHBoxLayout(swatches)
        colors.setContentsMargins(0, 0, 0, 0)
        colors.setSpacing(6)
        for color, rgb in core.OVERLAY_COLORS.items():
            button = QToolButton()
            button.setObjectName("overlaySwatch")
            swatch = QPixmap(18, 18)
            swatch.fill(QColor(*rgb))
            button.setIcon(QIcon(swatch))
            button.setIconSize(QSize(18, 18))
            button.setFixedSize(30, 30)
            button.setCheckable(True)
            button.setChecked(color == "green")
            button.setAccessibleName(f"{color.title()} overlay")
            button.setToolTip(f"{color.title()} overlay")
            self.color_group.addButton(button)
            self.color_buttons[color] = button
            button.clicked.connect(self._display_changed)
            colors.addWidget(button)
        row.addWidget(swatches)
        self.appearance_tools, appearance = section("Overlay appearance")
        appearance.setSpacing(7)
        appearance.addLayout(row)
        root.addWidget(self.appearance_tools)
        self.identity = QLabel("Open a pre-processed layout or prepare raw GDS. No scan is needed to prepare a layout.")
        self.identity.setWordWrap(True)
        self.identity.setTextFormat(Qt.TextFormat.PlainText)
        root.addWidget(self.identity)
        self.memory_warning = QLabel()
        self.memory_warning.setWordWrap(True)
        self.memory_warning.setTextFormat(Qt.TextFormat.PlainText)
        self.memory_warning.hide()
        root.addWidget(self.memory_warning)
        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        self.canvases = []
        self.titles = []
        self.expand_buttons = []
        for index, title in enumerate(("Selected IRIS image — overlay OFF", "Aligned GDS layout • filled",
                                       "Selected image + GDS overlay")):
            panel = QWidget()
            layout = QVBoxLayout(panel)
            layout.setContentsMargins(0, 0, 0, 0)
            layout.setSpacing(7)
            label = QLabel(title)
            label.setTextFormat(Qt.TextFormat.PlainText)
            label.setWordWrap(True)
            label.setMinimumWidth(0)
            header = QHBoxLayout()
            header.setSpacing(7)
            header.addWidget(label, 1)
            expand = QToolButton()
            expand.setObjectName("expandView")
            expand.setText("Expand")
            expand.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
            expand.setIconSize(QSize(20, 20))
            expand.setMinimumHeight(32)
            expand.setAccessibleName(f"Expand {title}")
            expand.setToolTip(f"Open {title} in a near-full-screen view. Press Esc or Close to return.")
            expand.clicked.connect(lambda _=False, index=index: self._expand_panel(index))
            self.expand_buttons.append(expand)
            header.addWidget(expand)
            layout.addLayout(header)
            self.titles.append(label)
            canvas = LinkedCanvas()
            canvas.setMinimumHeight(244)  # Keep a useful image area; the workspace can scroll below the controls.
            canvas.view_changed.connect(lambda _, source=canvas: self._sync(source))
            canvas.cursor_moved.connect(self._cursor)
            canvas.pixel_clicked.connect(self._cursor)
            self.canvases.append(canvas)
            layout.addWidget(canvas, 1)
            self.splitter.addWidget(panel)
            self.splitter.setStretchFactor(len(self.canvases) - 1, 1)
        self.canvases[1].layout_dragged.connect(self._move_layout)
        self.splitter.setSizes([400, 400, 400])
        self.splitter.splitterMoved.connect(lambda *_: self._sync(self.canvases[0], force=True))
        root.addWidget(self.splitter, 1)
        self.cursor_label = FlowLabel("Cursor: —")
        self.cursor_label.setToolTip("All panels use the selected image's pixel grid.")
        row = FlowLayout(spacing=16)
        row.addWidget(self.cursor_label)
        self.status = FlowLabel("Ready")
        row.addWidget(self.status)
        root.addLayout(row)
        self._height_controls = (self.x_offset, self.y_offset, self.rotation, self.size_percent,
                                 self.flip, self.flip_vertical, self.reset_layout_button, self.save_default_button,
                                 self.layer, self.line_width)
        ensure_theme().changed.connect(self._size_controls)
        self._size_controls()
        self._controls()

    def _size_controls(self) -> None:
        # Use native/style size hints so larger accessibility fonts remain readable.
        height = max(32, *(control.sizeHint().height() for control in self._height_controls))
        for control in self._height_controls:
            control.setFixedHeight(height)
        # Four outward arrows read as enlargement rather than an empty window.
        # Paint using the current theme/native contrast color, including live changes.
        pixmap = QPixmap(48, 48)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(QColor(ensure_theme().color("text")), 3.5, Qt.PenStyle.SolidLine,
                            Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        for x, y, dx, dy in ((7, 7, 1, 1), (41, 7, -1, 1), (7, 41, 1, -1), (41, 41, -1, -1)):
            painter.drawLine(x, y, x + 11 * dx, y)
            painter.drawLine(x, y, x, y + 11 * dy)
            painter.drawLine(x, y, x + 14 * dx, y + 14 * dy)
        painter.end()
        for button in self.expand_buttons:
            button.setIcon(QIcon(pixmap))

    def _expand_panel(self, index: int) -> None:
        """Inspect an immutable display snapshot without changing the linked views or placement."""
        source = self.canvases[index]
        if source._base.pixmap().isNull():
            return
        if self._expanded_dialog is not None:
            self._expanded_dialog.close()
        dialog = QDialog(self)
        self._expanded_dialog = dialog
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        dialog.setWindowModality(Qt.WindowModality.WindowModal)
        dialog.setWindowTitle(self.titles[index].text())
        role(dialog, "window")
        layout = QVBoxLayout(dialog)
        toolbar = QHBoxLayout()
        title = QLabel(self.titles[index].text(), wordWrap=True)
        title.setTextFormat(Qt.TextFormat.PlainText)
        title.setToolTip(self.titles[index].toolTip())
        toolbar.addWidget(title, 1)
        canvas = ExpandedCanvas(dialog)
        canvas.setAccessibleName("Expanded inspection image")
        canvas.set_display_rotation(source._rot)
        canvas.set_pixmap(source._base.pixmap())
        for name, overlay in source._overlays.items():
            canvas.set_overlay(name, overlay.pixmap().toImage(), overlay.isVisible())
            canvas._overlays[name].setOpacity(overlay.opacity())
        toolbar.addWidget(QPushButton("Fit", clicked=canvas.fit))
        toolbar.addWidget(QPushButton("100%", clicked=canvas.native))
        toolbar.addWidget(QPushButton("Close", clicked=dialog.close))
        layout.addLayout(toolbar)
        layout.addWidget(canvas, 1)
        dialog.finished.connect(lambda _: setattr(self, "_expanded_dialog", None))
        dialog.showMaximized()
        QTimer.singleShot(0, canvas.fit)

    def _controls(self) -> None:
        busy = self.jobs.busy
        self.image_box.setEnabled(self.scan is not None and not busy)
        for widget in (self.open_pack, self.open_raw, self.open_scan):
            widget.setEnabled(not busy)
        ready = self.scan is not None and self.reference is not None and not busy
        self.auto_align_button.setEnabled(ready and self._alignment_image is not None)
        self.layer.setEnabled(self.reference is not None and not busy)
        for widget in (self.x_offset, self.y_offset, self.rotation, self.size_percent, self.reset_layout_button,
                       self.flip, self.flip_vertical, self.outline, self.opacity, *self.color_buttons.values()):
            widget.setEnabled(ready)
        self.save_default_button.setEnabled(ready and self.image is not None and not self.memory.default_pending)
        self.line_width.setEnabled(ready and self.outline.isChecked())
        self.canvases[1].adjust_layout = ready
        self.canvases[1].viewport().setCursor(Qt.CursorShape.SizeAllCursor if ready else Qt.CursorShape.ArrowCursor)
        self.cancel_button.setEnabled(busy)
        self.cancel_button.setVisible(busy)
        for button, canvas in zip(self.expand_buttons, self.canvases, strict=True):
            button.setEnabled(not canvas._base.pixmap().isNull())

    def _progress(self, stage, count=None, total=None) -> None:
        self.status.setText(stage)
        self.busy_detail.setText(stage)
        self.busy_panel.show()
        self.bar.setTextVisible(bool(total))
        # GDS preflight reports bytes and accepts files up to 4 GiB. Qt's range
        # is a signed 32-bit integer; scale only the display, never work counts.
        large = total is not None and total > 2**31 - 1
        self.bar.setFormat("%p%" if large else "%v / %m")
        self.bar.setRange(0, 1000 if large else int(total or 0))
        self.bar.setValue(int((count or 0) * 1000 // total) if large else int(count or 0))

    def _elapsed(self):
        if self._job_started is not None:
            seconds = int(time.monotonic() - self._job_started)
            self.elapsed_label.setText(f"Elapsed {seconds // 3600:02}:{seconds // 60 % 60:02}:{seconds % 60:02}")

    def _job(self, stage, operation, done, *, raw=False, selection=False, aligning=False) -> None:
        if not aligning:
            self._align_timer.stop()
        if not selection:
            self._selection_timer.stop()
        self._raw_job = raw
        self._job_started = time.monotonic()
        self._elapsed()
        self._elapsed_timer.start()
        self.busy_title.setText(stage)
        self._progress(stage)

        def finish(result, error):
            was_raw = self._raw_job
            self._raw_job = False
            self._elapsed_timer.stop()
            self.busy_panel.hide()
            if error:
                self._align_timer.stop()
                self._selection_timer.stop()
                self._actions.clear()
                self._restore_choice()
                self.status.setText(f"Not loaded: {error}. Previous completed view retained.")
                if was_raw:
                    self.status.setText(f"GDS preparation {'cancelled' if isinstance(error, InterruptedError) else 'failed'}: "
                                        f"{error}. No incomplete layout selected. Diagnostics: {self._raw_attempt or self.library_root}")
                self._controls()
                return
            done(result)
            self._controls()
            self._next_action()

        self.jobs.submit(operation, finish)
        self._controls()

    def set_run(self, path: str | Path, *, verification=None, reference=None) -> None:
        self._remember()
        self._clear_default_status()
        # Main-window actions can change the scan even while this tab's buttons
        # are disabled. Invalidate the old job's callback as well as stopping it.
        if self._raw_job:
            self.jobs.cancel()
            self._raw_job = False
        self.cancel()
        self.run_path = Path(path)
        self.verification = verification
        # A layout prepared without a scan stays loaded when its first scan opens.
        standalone = reference or (self.reference if self.scan is None else None)
        self.scan = self.image = self.projection = None
        self._alignment_image = None
        self.reference = standalone
        self._prepared_choices.clear()
        self.alignment = core.Alignment()
        self._placement_restored = False
        self._set_pose()
        self.image_box.clear()
        for canvas in self.canvases:
            canvas._base.setPixmap(QPixmap())
            canvas.set_overlay("layout", None)
            canvas.set_overlay("invalid", None)
            canvas.set_marker(None)
        self._controls()
        if self.isVisible() or reference is not None:
            self.load_run()

    def accept_preloaded(self, reference) -> None:
        """Use the background loader's immutable verified snapshot without reopening it."""
        if self.scan is None and not self.jobs.busy:
            self._reference_controls(reference)
            if self.run_path:
                self.load_run()
            return
        self._actions.append(lambda: self.load_reference(reference.root, _verified_reference=reference))
        self._next_action()

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        if self.run_path and self.scan is None and not self.jobs.busy:
            self.load_run()

    def load_run(self) -> None:
        if not self.run_path:
            return
        run_path, reference, verification = self.run_path, self.reference, self.verification

        def loaded(result):
            scan, remembered, warning, placement = result
            self.scan = scan
            self.verification = scan.verification
            if warning:
                self._save_failed(warning)
            if self.reference:
                self._reference_controls(self.reference, placement)
            elif remembered and not self._actions:
                path, binding = remembered
                self._actions.append(lambda: self.load_reference(path, expected_binding=binding))
            self.image_box.blockSignals(True)
            self.image_box.clear()
            for choice in image_bases.menu_choices(scan):
                self.image_box.addItem(choice.label, choice)
            self.image_box.blockSignals(False)
            self.select_image(image_bases.default_choice(scan))

        def operation(check, report):
            self.memory.wait()
            scan = core.load_scan(run_path, cancel_check=check, progress=report, verification=verification)
            try:
                placement = workspace.restore(self.memory.root, scan, reference, cancel_check=check) if reference else None
                return scan, workspace.remembered_reference(self.memory.root, scan), None, placement
            except (ValueError, OSError) as exc:
                return scan, None, f"Saved layout could not be restored: {exc}", None

        self._job("Opening scan result…", operation, loaded)

    def refresh_images(self) -> None:
        """Parents may finish after the source package opens; preserve reference and pose."""
        if self.jobs.busy:
            if self.refresh_images not in self._actions:
                self._actions.append(self.refresh_images)
            return
        if self.scan is None:
            return
        root, previous, verification = self.run_path, self.image, self.scan.verification
        prepared = set(self._prepared_choices.values())
        extras = [self.image_box.itemData(i) for i in range(self.image_box.count())
                  if self.image_box.itemData(i).metadata and self.image_box.itemData(i) not in prepared and
                  self.image_box.itemData(i).key not in ("gentle_processed", "medium_processed")]

        def loaded(scan):
            self.scan = scan
            choices = [self._prepared_choices.get(c.key, c) for c in image_bases.menu_choices(scan)]
            choices.extend(c for c in extras if c.key not in {q.key for q in choices})
            self.image_box.blockSignals(True)
            self.image_box.clear()
            for choice in choices:
                self.image_box.addItem(choice.label, choice)
            if previous:
                self.image_box.setCurrentIndex(self._choice_index(previous.choice))
            self.image_box.blockSignals(False)
            self.status.setText("Image choices refreshed; alignment retained.")

        self._job("Refreshing available scan images…", lambda check, report: core.load_scan(
            root, cancel_check=check, progress=report, verification=verification), loaded)

    def configure(self, reference=None, session=None, images=()) -> None:
        if reference:
            if not self.run_path and not self.scan:
                self.load_reference(reference)
            else:
                self._actions.append(lambda: self.load_reference(reference))
        for descriptor in images:
            self._actions.append(lambda p=descriptor: self.load_descriptor(p))
        if session:
            self._actions.append(lambda: self._next_action() if self._placement_restored else self.load_alignment(session))
        self._next_action()

    def _next_action(self) -> None:
        if self.scan and not self.jobs.busy and not self._render_timer.isActive() and self._actions:
            self._actions.pop(0)()

    def load_reference(self, path, *, expected_binding=None, _verified_reference=None) -> None:
        if _verified_reference is None:
            self._remember()
        # An earlier edit's debounce must not cancel this explicit reopen/restore job.
        self._render_timer.stop()
        scan, image = self.scan, self.image
        deadline = time.monotonic() + LAYOUT_LOAD_SECONDS
        self._selection_timer.start(round(LAYOUT_LOAD_SECONDS * 1000))

        def operation(check, report):
            def bounded_check():
                check()
                if time.monotonic() >= deadline:
                    raise TimeoutError("10-second layout selection limit reached; verification was not bypassed")

            self.memory.wait()
            bounded_check()
            reference = _verified_reference or core.load_reference(path, cancel_check=bounded_check, progress=report)
            if expected_binding is not None and reference.binding != expected_binding:
                raise ValueError("remembered GDS identity changed; choose the intended layout again")
            saved = workspace.restore(self.memory.root, scan, reference, cancel_check=bounded_check) if scan else None
            initial = workspace.initial_placement(scan, reference) if scan else core.Alignment()
            placement = saved or (initial, core.Display())
            projection = core.project(reference, image, *placement, cancel_check=bounded_check) if image else None
            bounded_check()
            return reference, saved, projection

        def loaded(result):
            if time.monotonic() >= deadline:
                self._selection_timeout()
                return
            self._selection_timer.stop()
            reference, saved, projection = result
            self._reference_controls(reference, saved)
            if projection is not None:
                self._show_projection(projection)
            else:
                self.render()
            if not self.scan:
                self.fit()

        self._job("Loading GDS layout…", operation, loaded, selection=True)

    def _selection_timeout(self):
        self.cancel()
        self.status.setText("Layout selection stopped after 10 seconds. Previous verified view retained; "
                            "try again when the computer or storage is less busy.")

    def _reference_controls(self, reference, saved=None):
        self._clear_default_status()
        self.reference = reference
        self._placement_restored = saved is not None
        initial = workspace.initial_placement(self.scan, reference) if self.scan else core.Alignment()
        self.alignment, display = saved or (initial, core.Display())
        self._loaded_alignment = self.alignment
        self._set_pose()
        self._setting = True
        self.layer.clear()
        self.layer.addItems(reference.layers)
        self.layer.setCurrentIndex(display.layer if display.layer >= 0 else len(reference.layers) - 1)
        self.outline.setChecked(display.outline)
        self.opacity.setValue(round(display.opacity * 100))
        self.color_buttons[display.color].setChecked(True)
        self.line_width.setCurrentIndex(self.line_width.findData(display.line_width))
        self._setting = False

    def load_descriptor(self, path) -> None:
        def operation(check, report):
            choice = core.descriptor_choice(path)
            return core.load_image(self.scan, choice, cancel_check=check)

        def loaded(image):
            self.image_box.blockSignals(True)
            index = self._choice_index(image.choice)
            if index < 0:
                self.image_box.addItem(image.choice.label, image.choice)
                index = self.image_box.count() - 1
            self.image_box.setCurrentIndex(index)
            self.image_box.blockSignals(False)
            self._show_image(image)

        self._job("Opening image…", operation, loaded)

    def select_image(self, choice) -> None:
        scan, output_root = self.scan, self.output_root

        def operation(check, report):
            if choice.key.startswith(image_bases.PREFIX):
                return image_bases.prepare(scan, choice.key.removeprefix(image_bases.PREFIX), output_root,
                                           cancel_check=check, progress=report)
            return core.load_image(scan, choice, cancel_check=check)

        def loaded(image):
            if choice == image_bases.default_choice(scan):
                self._alignment_image = image
            if choice.key.startswith(image_bases.PREFIX):
                self._prepared_choices[choice.key] = image.choice
                self.saved_base_ready.emit(scan, image)
            index = self._choice_index(choice)
            if index >= 0:
                self.image_box.blockSignals(True)
                self.image_box.setItemData(index, image.choice)
                self.image_box.setCurrentIndex(index)
                self.image_box.blockSignals(False)
            self._show_image(image)

        self._job("Preparing selected scan-only image…", operation, loaded)

    def auto_align(self) -> None:
        if not (self.scan and self.reference and self.image and self._alignment_image) or self.jobs.busy:
            return
        # Complete an already-entered manual edit before starting the timed retry.
        if self._render_timer.isActive():
            self._actions.append(self.auto_align)
            self.render()
            return
        scan, reference, matching = self.scan, self.reference, self._alignment_image
        image, display = self.image, self.display()
        deadline = time.monotonic() + auto.SELECTION_SECONDS
        self._align_timer.start(round(auto.SELECTION_SECONDS * 1000))

        def operation(check, report):
            def bounded_check():
                check()
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"{auto.SELECTION_SECONDS:g}-second auto alignment limit reached")

            estimate = auto.estimate(scan, reference, matching, deadline=deadline,
                                     cancel_check=check, progress=report)
            bounded_check()
            projection = core.project(reference, image, estimate.alignment, display,
                                      cancel_check=bounded_check) if estimate.accepted else None
            bounded_check()
            return estimate, projection

        def loaded(result):
            if time.monotonic() >= deadline:
                self._alignment_timeout()
                return
            self._align_timer.stop()
            estimate, projection = result
            if not estimate.accepted:
                self.status.setText(f"Auto align: {estimate.reason}. Current placement retained; adjust manually.")
                return
            self.alignment = estimate.alignment
            self._set_pose()
            self._show_projection(projection)
            self.status.setText("Coarse alignment applied. Check the large structures and adjust if needed.")

        self._job("Auto aligning large GDS structures…", operation, loaded, aligning=True)

    def _alignment_timeout(self):
        self.cancel()
        self.status.setText(f"Auto align stopped after {auto.SELECTION_SECONDS:g} seconds. "
                            "Current placement retained; adjust manually or retry.")

    def _show_image(self, image) -> None:
        changed = self.image is None or self.image.grid_id != image.grid_id
        marker = self.canvases[0].marked
        self.image = image
        self._syncing = True
        self.canvases[2].set_overlay("layout", None)  # never show a previous grid's layout on a new image
        for index in (0, 2):
            self.canvases[index].set_image(image.pixels, invalid=~image.valid)
        self._syncing = False
        if changed:
            for canvas in self.canvases:
                canvas.set_marker(None)
            self.cursor_label.setText("Cursor: —")
            self.canvases[1]._base.setPixmap(QPixmap())
            self.canvases[1].set_overlay("invalid", None)
        elif marker is not None:
            self._cursor(*marker)  # same location, but the selected derivative can have a different value
        self.titles[0].setText(f"{image.choice.label} • image only")
        self.titles[0].setToolTip(f"{image.artifact_class}\n{image.choice.path}\nSHA256 {image.sha256}\nGrid {image.grid_id}")
        if changed:
            self.fit()
        self.render()

    def render(self) -> None:
        self._render_timer.stop()
        if self.reference and not self.image:
            self.canvases[1].set_image(self.reference.masks[self.layer.currentIndex()])
            self.titles[1].setText("GDS layout • filled (no scan loaded)")
            self.identity.setText(f"GDS layout: {self.reference.root.name}")
            self.identity.setToolTip(str(self.reference.root))
            self.identity.show()
            self.cursor_label.setText("Layout pixels • no scan alignment applied.")
            self.status.setText("Ready. Layout selected; open a scan result whenever you want to compare.")
            return
        if not self.reference or not self.image:
            if self.image:
                self.identity.setText("Choose a GDS layout to compare with this image.")
                self.identity.show()
            self.status.setText("Image ready. Open a prepared GDS layout to compare.")
            self._next_action()
            return
        reference, image, alignment, display = self.reference, self.image, self.alignment, self.display()
        self._job("Drawing layout…", lambda check, report: core.project(
            reference, image, alignment, display, cancel_check=check), self._show_projection)

    def _show_projection(self, projection):
        self.titles[1].setText("Aligned GDS layout • filled")
        self.identity.clear()
        self.identity.hide()
        self.titles[1].setToolTip(f"{self.reference.root}\nIdentity: {self.reference.manifest['identity_sha256']}")
        self.projection = projection
        self._syncing = True
        self.canvases[1].set_image(projection.layout, invalid=~projection.covered, neutral_invalid=True)
        rgba = projection.rgba
        h, w = rgba.shape[:2]
        qimage = QImage(rgba.data, w, h, w * 4, QImage.Format.Format_RGBA8888).copy()
        self.canvases[2].set_overlay("layout", qimage)
        self._opacity_changed()
        self._syncing = False
        self._sync(self.canvases[0], force=True)
        self.status.setText(f"Ready • {self.image.pixels.shape[1]} × {self.image.pixels.shape[0]} pixels")
        self._remember()

    def display(self) -> core.Display:
        color = next(color for color, button in self.color_buttons.items() if button.isChecked())
        return core.Display(self.layer.currentIndex(), self.opacity.value() / 100, self.outline.isChecked(), color,
                            self.line_width.currentData())

    def load_alignment(self, path) -> None:
        path = Path(path)

        def operation(check, report):
            if path.is_dir():
                return core.import_p1a(path, self.scan, self.reference, cancel_check=check), self.display()
            return core.read_session(path, self.scan, self.reference, cancel_check=check)

        def loaded(result):
            self.alignment, display = result
            self._loaded_alignment = self.alignment
            self._set_pose()
            self._setting = True
            self.layer.setCurrentIndex(display.layer if display.layer >= 0 else self.layer.count() - 1)
            self.outline.setChecked(display.outline)
            self.opacity.setValue(round(display.opacity * 100))
            self.color_buttons[display.color].setChecked(True)
            self.line_width.setCurrentIndex(self.line_width.findData(display.line_width))
            self._setting = False
            self.render()

        self._job("Opening saved placement…", operation, loaded)

    def save_session(self, path) -> None:
        scan, reference, alignment, display = self.scan, self.reference, self.alignment, self.display()
        self._job("Saving separate alignment session…", lambda check, report: core.save_session(
            Path(path), scan, reference, alignment, display), lambda _: self.status.setText("Alignment session saved."))

    def _set_pose(self) -> None:
        self._setting = True
        pose = self.alignment.pose if self.reference else core.Pose()
        self.rotation.setValue(workspace.rotation_degrees(pose))
        self.size_percent.setValue(pose.scale * 100)
        x, y = workspace.offsets(self.alignment.pose, self.scan, self.reference) if self.scan and self.reference else (0, 0)
        self.x_offset.setValue(x)
        self.y_offset.setValue(y)
        self._setting = False

    def _apply_pose(self, pose):
        self.alignment = core.Alignment(pose)
        self._placement_restored = False
        self._set_pose()
        self._schedule_render()

    def _pose_changed(self, *_args) -> None:
        if self._setting or self.reference is None:
            return
        try:
            if self.sender() in (self.x_offset, self.y_offset):
                if self.scan is None:
                    return
                change = {"x": self.x_offset.value()} if self.sender() is self.x_offset else {"y": self.y_offset.value()}
                pose = workspace.set_offsets(self.alignment.pose, self.scan, self.reference, **change)
            else:
                change = ({"scale": self.size_percent.value() / 100} if self.sender() is self.size_percent
                          else {"angle": self.rotation.value()})
                pose = workspace.adjust(self.alignment.pose, self.reference.masks[0].shape, **change)
            self._apply_pose(pose)
        except ValueError as exc:
            self._set_pose()
            self.status.setText(f"Could not apply placement: {exc}")

    def _flip(self):
        self._apply_pose(workspace.adjust(self.alignment.pose, self.reference.masks[0].shape, flip=True))

    def _flip_vertical(self):
        self._apply_pose(workspace.adjust(self.alignment.pose, self.reference.masks[0].shape, flip_vertical=True))

    def _move_layout(self, dx, dy):
        if self.reference and self.image:
            self._apply_pose(workspace.move(self.alignment.pose, self.image, dx, dy))

    def _reset_layout(self):
        if self.scan and self.reference:
            self.alignment = self._loaded_alignment
            self._set_pose()
            self._schedule_render()

    def _remember(self):
        self._save_timer.stop()
        if self.scan is not None and self.reference is not None:
            self.memory.save(self.scan, self.reference, self.alignment, self.display())

    def _save_failed(self, message):
        self.memory_warning.setText("Could not remember or restore placement: " + message)
        self.memory_warning.show()

    def _clear_default_status(self):
        self._default_context += 1
        self.default_status.hide()

    def _save_default(self):
        if not self.save_default_button.isEnabled():
            return
        self._remember()
        self.memory.save_default(self.scan, self.reference, self.alignment, self.display(), self._default_context)
        self.default_status.setText("Saving layout default…")
        self.default_status.show()
        self._controls()

    def _default_finished(self, context, error):
        if context == self._default_context:
            self.default_status.setText("Could not save layout default: " + error + ". Previous default kept."
                                        if error else "Layout default saved globally. New layouts and app restarts use these settings.")
            self.default_status.show()
        self._controls()

    def _display_changed(self, *_args) -> None:
        if not self._setting:
            self._controls()
            self._schedule_render()

    def _schedule_render(self) -> None:
        if self.reference:
            self.status.setText("Placement/display changed — updating layout…")
            self._render_timer.start()
            self._save_timer.start()

    def _opacity_changed(self, *_args) -> None:
        self.opacity_label.setText(f"{self.opacity.value()}%")
        overlay = self.canvases[2]._overlays.get("layout")
        if overlay:
            overlay.setOpacity(self.opacity.value() / 100)
        if not self._setting and self.reference is not None:
            self._save_timer.start()

    def _image_changed(self, index) -> None:
        if self.scan and index >= 0:
            self.select_image(self.image_box.itemData(index))

    @staticmethod
    def _view_state(canvas):
        return (QTransform(canvas.transform()), canvas.horizontalScrollBar().value(), canvas.verticalScrollBar().value(),
                canvas.viewport().width(), canvas.viewport().height())

    def _sync(self, source, *, force=False) -> None:
        if self._syncing or (not force and self._view_states.get(source) == self._view_state(source)):
            return
        self._syncing = True
        # QRect.center() rounds down; feeding it back through centerOn causes
        # cumulative one-pixel drift as peers emit scroll/redraw notifications.
        center = source.viewportTransform().inverted()[0].map(
            QPointF(source.viewport().width() / 2, source.viewport().height() / 2))
        for canvas in self.canvases:
            if canvas is not source:
                canvas._syncing = True
                canvas.setTransform(QTransform(source.transform()))
                canvas.centerOn(center)
                canvas._update_smoothing()
                canvas._syncing = False
        # Peer scrollbars have integer positions, and panels can have odd/even
        # widths. Remember their actual applied states so deferred notifications
        # cannot feed rounding differences back into another pan.
        self._view_states = {canvas: self._view_state(canvas) for canvas in self.canvases}
        self._syncing = False

    def fit(self) -> None:
        if not self.image and not self.reference:
            return
        # One common scale fits the narrowest viewport; center is shared, not scrollbar values.
        h, w = self.image.pixels.shape if self.image else self.reference.masks[0].shape
        scale = min(min(c.viewport().width() / w, c.viewport().height() / h) for c in self.canvases) * .95
        self._syncing = True
        for canvas in self.canvases:
            canvas.setTransform(QTransform.fromScale(scale, scale))
            canvas.centerOn(QPointF(w / 2, h / 2))
            canvas._update_smoothing()
        self._syncing = False

    def native(self) -> None:
        source = self.canvases[0 if self.image else 1]
        source.native()
        self._sync(source)

    def _cursor(self, x, y) -> None:
        if not self.image or not (0 <= x < self.image.pixels.shape[1] and 0 <= y < self.image.pixels.shape[0]):
            return
        rx, ry = core.cursor_position(self.image, x, y)
        for canvas in self.canvases:
            canvas.set_marker(x, y)
        self.cursor_label.setText(f"Image pixel ({x}, {y}) = {int(self.image.pixels[y, x])} • "
                                  f"Run grid ({rx:.3f}, {ry:.3f}) • "
                                  f"{'Source-valid' if self.image.valid[y, x] else 'Outside source validity'}")

    def cancel(self) -> None:
        self._align_timer.stop()
        self._selection_timer.stop()
        if self._raw_job and self.jobs.busy:
            self.jobs.cancel_event.set()
            self.cancel_button.setEnabled(False)
            self.busy_title.setText("Cancelling GDS preparation…")
            self.status.setText("Stopping the bounded worker; retaining diagnostics. No incomplete layout will be selected.")
            return
        self.jobs.cancel()
        self._elapsed_timer.stop()
        self._render_timer.stop()
        self._actions.clear()
        self._restore_choice()
        self.busy_panel.hide()
        self.status.setText("Cancelled. No partial verification accepted; previous completed display retained.")
        self._controls()

    def _choice_index(self, choice) -> int:
        # Qt compares wrapped Python objects by identity; reopened metadata is equal
        # but not the same object. Compare the explicit choice fields instead.
        return next((i for i in range(self.image_box.count()) if self.image_box.itemData(i) == choice), -1)

    def _restore_choice(self) -> None:
        if self.image:
            self.image_box.blockSignals(True)
            self.image_box.setCurrentIndex(self._choice_index(self.image.choice))
            self.image_box.blockSignals(False)

    def _pick_reference(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Select prepared reference folder (contains manifest.json)",
                                                str(self.library_root))
        if path:
            if not (Path(path) / "manifest.json").exists() and (Path(path) / "reference/manifest.json").is_file():
                path = str(Path(path) / "reference")
            self.load_reference(path)

    def _pick_raw(self):
        box = QMessageBox(QMessageBox.Icon.Warning, "Prepare raw GDS",
                          "Preparing a raw GDS layout can take several hours.", parent=self)
        box.setInformativeText("Continue to choose a GDS file to prepare.")
        proceed = box.addButton("Continue", QMessageBox.ButtonRole.AcceptRole)
        box.addButton(QMessageBox.StandardButton.Cancel)
        box.setDefaultButton(QMessageBox.StandardButton.Cancel)
        box.exec()
        if box.clickedButton() is not proceed:
            return
        path, _ = QFileDialog.getOpenFileName(self, "Choose raw GDS file", "", "GDS layouts (*.gds *.gdsii *.gds2);;All files (*)")
        if path:
            self.inspect_raw(Path(path))

    def inspect_raw(self, path):
        self._raw_attempt = None

        def inspected(raw):
            self._raw_attempt = raw.attempt
            dialog = PreparationDialog(raw, self)
            if dialog.exec() == QDialog.DialogCode.Accepted:
                self.prepare_raw(raw, dialog.settings())
            else:
                self.status.setText("GDS preparation cancelled before rendering. Previous completed layout retained.")

        self._job("Inspecting raw GDS — no scan required…", lambda check, report: preparation.inspect_raw(
            path, self.library_root, cancel_check=check, progress=report), inspected, raw=True)

    def prepare_raw(self, raw, settings):
        self._raw_attempt = raw.attempt
        scan = self.scan

        def operation(check, report):
            reference = preparation.prepare_raw(raw, settings, cancel_check=check, progress=report)
            saved = workspace.restore(self.memory.root, scan, reference, cancel_check=check) if scan else None
            return reference, saved

        def prepared(result):
            reference, saved = result
            self._reference_controls(reference, saved)
            self.render()
            if not self.scan:
                self.fit()

        self._job("Preparing GDS layout — this can take hours…", operation, prepared, raw=True)

    def _pick_run(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Select IRIS result folder (contains manifest.json, not the movie)")
        if path:
            self.open_run_requested.emit(path)

    def shutdown(self) -> None:
        if self._closed:
            return
        if self._expanded_dialog is not None:
            self._expanded_dialog.close()
        self._remember()
        self._closed = True
        self._selection_timer.stop()
        self._align_timer.stop()
        self._render_timer.stop()
        self._elapsed_timer.stop()
        self.jobs.shutdown()
        self.memory.shutdown()
