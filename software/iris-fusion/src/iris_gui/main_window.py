"""IRIS Fusion main window: run Auto, review choices, inspect sources, verify (r3 §15; IRIS-019/020).

The GUI contains no processing algorithms: it launches the bundled worker and reads published run packages.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import time
from dataclasses import dataclass, replace
from html import escape
from pathlib import Path

import numpy as np
from PySide6.QtCore import QEvent, QRectF, QSettings, QSize, Qt, QTimer
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap, QTransform
from PySide6.QtWidgets import (
    QButtonGroup,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QRadioButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from iris_core import __version__, protocol
from iris_core.run_inputs import RunPreferences

from .branding import BrandLogo
from .canvas import FlowLayout, InspectionCanvas, gray_qimage, overlay_qimage
from .consensus_modes import ConsensusPanel, consensus_modes, product_title
from .controls import BoundedComboBox, FittedThumbnail, WrappingCheckBox, breakable_text, choice_row
from .controls import WrappingButton as QPushButton
from .diagnostics import BY_PATH, DIAGNOSTIC_MAPS, DiagnosticCanvas, DiagnosticComboBox, DiagnosticLegend, render_diagnostic
from .dialogs import ReportDialog
from .layout_policy import ActiveTabWidget, ResponsiveWorkbench, size_to_screen
from .run_model import RunModel
from .source_gallery import SourceGallery
from .theme import BADGE_DERIVED, BADGE_PROBLEM, BADGE_SOURCE, badge, ensure_theme, primary, role, semantic_html
from .viewing_aid import AdjustPanel
from .worker_client import WorkerClient
from .workflow import WorkflowPanel, section, tool_group

PRODUCT_TABS = [("consensus", "Consensus"), ("best_region", "Best-region composite")]
CLASS_BADGE = {"SOURCE_REFERENCE": "Recorded source view", "SOURCE_COMPOSITE": "Source-derived inspection composite"}
PROCESSED = "__processed__"  # the Processed fusion tab, among the image tabs keyed by product name
ADJUSTED = "__adjusted__"    # the View entry shown while the image follows the Adjust panel's settings
DIAGNOSTICS = [(spec.path, spec.menu_text) for spec in DIAGNOSTIC_MAPS]


@dataclass(frozen=True)
class TabFitRequest:
    target: QWidget | None
    transforms: tuple[QTransform, ...]
    sizes: tuple[QSize, ...] | None = None
    fitted: bool = False
    remaining: int = 8


def rgb_qimage(rgb: np.ndarray) -> QImage:
    rgb = np.ascontiguousarray(rgb)
    return QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format.Format_RGB888).copy()


def breakable_path(path: str) -> str:
    """A path that a word-wrapping label can break after each separator, and inside names longer than 12 characters
    (a long folder name without spaces would otherwise widen and clip the left panel)."""
    return breakable_text(path)


def path_caption(path: str) -> str:
    """A compact path caption; callers expose the complete path on hover and to accessibility APIs."""
    parts = Path(path).parts
    return breakable_path(("…" + os.sep if len(parts) > 2 else "") + str(Path(*parts[-2:])))


INSPECTOR_HINT = (
    "<p><b>Click a pixel</b> in the Consensus or Best-region composite tab.</p>"
    "<p>See its value and original frame here. Choose another frame to compare, "
    "or use <b>Flicker through sources</b> to cycle through them.</p>")
CONTEXT_RADIUS = 96  # the original-frame view shows up to (2 r + 1)^2 pixels around the selected pixel (r3 §15.2)
VIEW_ONLY_HINT = "Open a full result to edit images or inspect original frames."


def elapsed_text(elapsed_s: float | None) -> str:
    """'1:05 elapsed' (IRIS-035; the run reports no time left: it was too unreliable on a PC with varying load)."""
    if elapsed_s is None:
        return ""
    m, s = divmod(int(elapsed_s), 60)
    return f"{m}:{s:02d} elapsed"


def clip_text(fraction: float, warn: bool) -> str:
    """Numeric preview information without a repeated warning banner (r3 §21.4ah)."""
    return f"{fraction:.2%} newly clipped."


class SourcePanel(QWidget):
    """Original-observation context for the clicked output location, switchable across all source frames."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.model: RunModel | None = None
        self.xy: tuple[int, int] | None = None
        self.info = QTextBrowser()
        role(self.info, "inspector")
        self.info.setMinimumHeight(120)
        semantic_html(self.info, INSPECTOR_HINT)
        self.frame_box = BoundedComboBox()
        self.frame_box.currentIndexChanged.connect(self._show)
        self.frame_box.setToolTip("The original frame shown below, at the same spot")
        self.flicker = WrappingCheckBox("Flicker through sources")
        self.flicker.setToolTip("Step through every source frame at this spot, about twice a second, to compare them")
        self.flicker.toggled.connect(self._toggle_flicker)
        self.canvas = InspectionCanvas()
        self.timer = QTimer(self)
        self.timer.setInterval(600)
        self.timer.timeout.connect(self._next)
        self.caption = QLabel("The original frame around the selected pixel appears here.")
        self.caption.setWordWrap(True)
        self.caption.setTextFormat(Qt.TextFormat.PlainText)
        role(self.caption, "secondary")
        self.caption.setToolTip("The dashed square outlines this source region. The magenta cross marks the selected pixel. "
                                "Use the mouse wheel to zoom.")
        crop = self.crop = QWidget()  # the original-frame view below the numbers; the divider between them can be dragged
        cl = QVBoxLayout(crop)
        cl.setContentsMargins(0, 0, 0, 0)
        cl.addWidget(choice_row("Original frame:", self.frame_box))
        cl.addWidget(self.flicker)
        cl.addWidget(self.caption)
        cl.addWidget(self.canvas, 1)
        self.split = QSplitter(Qt.Orientation.Vertical)
        self.split.addWidget(self.info)
        self.split.addWidget(crop)
        self.split.setChildrenCollapsible(False)
        self.split.setSizes([480, 420])
        lay = QVBoxLayout(self)
        self.setProperty("irisSurface", "panel")
        lay.setContentsMargins(16, 16, 16, 12)
        title = QLabel("Pixel inspector")
        role(title, "heading")
        lay.addWidget(title)
        lay.addWidget(self.split, 1)

    def set_model(self, model: RunModel | None) -> None:
        self.flicker.setChecked(False)
        self.timer.stop()
        self.model = model
        self.xy = None
        self.canvas._base.setPixmap(QPixmap())
        self.canvas.set_marker(None)
        self.caption.setText("The original frame around the selected pixel appears here.")
        semantic_html(self.info, INSPECTOR_HINT)
        self.frame_box.blockSignals(True)
        self.frame_box.clear()
        if model:
            for s in sorted(model.frames):
                f = model.frames[s]
                t = f.get("time_ms")
                self.frame_box.addItem(model.source_label(f['decoded_ordinal']) + (f" — {t / 1000:.3f} s" if t is not None else ""), s)
        self.frame_box.blockSignals(False)

    def _title(self, product: str) -> str:
        return product_title(self.model.products if self.model else {}, product)

    def show_lookup(self, lk, xy, note: str | None = None) -> None:
        self.xy = xy
        self.info.setToolTip("")
        head = (f"<p><b>{escape(self._title(lk.product))}, pixel ({lk.x}, {lk.y})</b><br>"
                "<span style='color:@iris-secondary@'>Selected pixel · magenta cross</span></p>")
        if note:
            head = f"<p style='color:@iris-secondary@'>{escape(note)}</p>" + head
        if not lk.valid:
            semantic_html(self.info, f"{head}<p style='color:@iris-error@'>{escape(lk.message)}</p>")
        else:
            rows = [("Output (x, y)", f"({lk.x}, {lk.y})"), ("Output value", lk.value),
                    ("Source", self.model.source_label(lk.ordinal) + (f" at {lk.time_ms / 1000:.3f} s" if lk.time_ms is not None else "")
                     + f" (slot {lk.slot})"),
                    ("Source coordinate", f"({lk.source_x}, {lk.source_y})"), ("Source value", lk.source_value),
                    ("Applied integer shift", lk.applied), ("Geometry status", lk.geometry_status),
                    ("Estimator disagreement", None if lk.estimator_disagreement is None else f"{lk.estimator_disagreement:.2f} px")]
            if lk.product == "best_region":
                margin = "single eligible source" if lk.selection_margin is None else f"{lk.selection_margin:.3f}"
                rows.append(("Margin over next-best source", margin))
            if lk.sample_count is not None:  # local support (r3 §15.2), for every product
                group = "appearance_group" in (self.model.products.get(lk.product, {}) if self.model else {})
                rows.append(("Local support" + (" (in this alternative)" if group else ""), lk.sample_count))
                if lk.validated_count is not None:
                    rows.append(("Validated contributors", lk.validated_count))
            html = "<table>" + "".join(f"<tr><td><b>{escape(k)}</b></td><td>&nbsp;{escape(str(v))}</td></tr>" for k, v in rows) + "</table>"
            semantic_html(self.info, head + html)
            idx = self.frame_box.findData(lk.slot)
            if idx >= 0:
                self.frame_box.setCurrentIndex(idx)
        self._show()

    def _show(self) -> None:
        if not self.model or self.xy is None or self.frame_box.count() == 0:
            return
        slot = self.frame_box.currentData()
        g = self.model.geometry
        dx, dy = self.model.offsets[slot]
        x, y = self.xy
        sx, sy = int(g["origin_x"]) + x + dx, int(g["origin_y"]) + y + dy
        f = self.model.source_frame(slot)
        r = CONTEXT_RADIUS
        y0, y1, x0, x1 = max(0, sy - r), min(f.shape[0], sy + r + 1), max(0, sx - r), min(f.shape[1], sx + r + 1)
        crop = np.ascontiguousarray(f[y0:y1, x0:x1])
        self.canvas.set_image(crop)
        cy, cx = sy - y0, sx - x0
        inside = 0 <= cy < crop.shape[0] and 0 <= cx < crop.shape[1]
        self.canvas.set_marker(cx if inside else None, cy)
        self.caption.setText(f"{self.model.source_label(self.model.frames[slot]['decoded_ordinal'])} · "
                             f"{crop.shape[1]} × {crop.shape[0]} source pixels")
        self.canvas.native()
        self.canvas.scale(2, 2)
        self.canvas.centerOn(cx, cy)

    def _toggle_flicker(self, on: bool) -> None:
        self.timer.start() if on else self.timer.stop()

    def _next(self) -> None:
        if self.frame_box.count():
            self.frame_box.setCurrentIndex((self.frame_box.currentIndex() + 1) % self.frame_box.count())


class ProductTab(QWidget):
    """One image of the package (r3 §15.2): its label, the inspection canvas, its saved views under View and the
    Adjust panel of processing and display steps (owner decision 2026-10-08, [r3-D4])."""

    def __init__(self, name: str, parent=None):
        super().__init__(parent)
        self.name = name
        self.badge = QLabel()  # image-type banner across the tab: wraps instead of being cut on narrow windows
        self.badge.setWordWrap(True)
        self.badge.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        badge(self.badge, "Recorded source view" if name == "reference" else "Source-derived inspection composite", BADGE_SOURCE)
        self.badge.setVisible(name != "consensus")
        self.canvas = InspectionCanvas()
        self.overlay = WrappingCheckBox("Source boundaries" if name == "best_region" else "Support-count boundaries")
        self.overlay.toggled.connect(lambda v: self.canvas.set_overlay_visible("bounds", v))
        self.compare = QPushButton("Hold to show reference")
        fit = QPushButton("Fit", clicked=self.canvas.fit)
        native = QPushButton("100%", clicked=self.canvas.native)
        self.view_box = BoundedComboBox()  # the image unchanged, or one of its saved views
        self.view_box.setToolTip("Show the image unchanged or one of its saved views")
        view_row = choice_row("View:", self.view_box)
        self.adjust_btn = QPushButton("Adjust")
        self.adjust_btn.setCheckable(True)
        self.adjust_btn.setToolTip("Processing and display steps for this image; the image updates as you change them")
        self.adjust = AdjustPanel(processing=name != "best_region",
                                  processing_note="To process the composite (group average, seam harmonization, "
                                                  "deblurring), use Adjust in the Processed fusion tab.")
        self.adjust_btn.toggled.connect(self.adjust.setVisible)
        self.adjust.close_btn.clicked.connect(lambda: self.adjust_btn.setChecked(False))
        self.unprocessed = QPushButton("Hold to show unprocessed")
        self.unprocessed.setEnabled(False)
        self.records: dict[str, dict] = {}  # view id -> saved view record listed under View
        self.origin = ""      # the view id chosen under View ("" = unchanged)
        self.view = None      # processed image currently displayed (uint8), or None for the unchanged image
        self.shown = ""       # "preview", "processed preview", "saved <view id>" or ""
        self.base = None      # the last processed preview's image before the display steps (instant display changes)
        self.wanted = None    # the settings whose processed preview the tab waits for, or None
        self.label = ("", BADGE_SOURCE)  # badge text and style of the displayed image
        top = QHBoxLayout()  # the image-type label gets its own line so it is never cut
        top.addWidget(self.badge)
        view_tools = QHBoxLayout()
        view_tools.addWidget(view_row, 1)
        view_tools.addWidget(self.adjust_btn)
        bar = FlowLayout(spacing=12)
        for group in (tool_group("Zoom", fit, native), tool_group("Compare", self.compare, self.unprocessed),
                      tool_group("Overlay", self.overlay)):
            bar.addWidget(group)
        body = self.body = QHBoxLayout()
        self.canvas.setMinimumHeight(240 + self.canvas.horizontalScrollBar().sizeHint().height()
                                     + 2 * self.canvas.frameWidth())
        body.addWidget(self.canvas, 1)
        body.addWidget(self.adjust)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 12, 16, 12)
        lay.setSpacing(12)
        lay.addLayout(top)
        lay.addLayout(view_tools)
        lay.addLayout(bar)
        lay.addLayout(body, 1)
        self.overlay.setEnabled(name != "reference")

    def set_adjust_below(self, below: bool, outer_scroll: bool) -> None:
        self.body.setDirection(QHBoxLayout.Direction.TopToBottom if below else QHBoxLayout.Direction.LeftToRight)
        self.adjust.set_outer_scroll(outer_scroll, below)


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        ensure_theme()
        role(self, "window")
        self.setWindowTitle(f"IRIS Fusion {__version__}")
        self.settings = QSettings(QSettings.Format.IniFormat, QSettings.Scope.UserScope, "IRIS Fusion", "IRIS Fusion")
        ensure_theme().set_preference(self.settings.value("appearance", "system"))
        self._preferences_error = ""
        try:
            saved = self.settings.value("run_preferences", "")
            self.run_preferences = RunPreferences.from_json(saved) if saved else RunPreferences()
        except (TypeError, ValueError) as exc:
            self.run_preferences = RunPreferences()
            self._preferences_error = f"Saved run settings could not be loaded: {exc}"
        self.client = WorkerClient(self)
        self.client.event.connect(self._on_event)
        self.client.finished.connect(self._on_finished)
        self.client.stderr_text.connect(lambda t: self._log(t.rstrip(), prefix="worker: "))
        self.model: RunModel | None = None
        self._archives = []
        self._generation_leases = {}
        self._active_archive = None
        self._compact_root = None
        self._pending_archive_save = False
        self.last_preview_path: Path | None = None
        self.last_result: dict | None = None
        self._mode = "analyze"
        self._last_error: dict | None = None
        self._got_result = self._failure_shown = False
        self._pending_review: dict | None = None  # shown once the worker has exited, so a follow-up run can start
        self._analyze_t0: float | None = None  # when Analyze started: the log states when its package was shown
        self._early_package: str | None = None  # the run's package, shown before its processed fusion is built (P2.1)
        self._analysis_job: dict | None = None
        self._publication = None
        self.gds_path = ""
        self._gds_preload_job: str | None = None
        self._gds_target_run: Path | None = None
        self._preloaded_gds = None
        # Source preview of the selected movie (r3 §15.1): a light worker of its own, so it never occupies the one job
        # slot; it can finish displaying the first frame while Analyze runs.
        self.preview_client = WorkerClient(self)
        self.preview_client.event.connect(self._on_preview_event)
        self.preview_client.finished.connect(self._on_preview_finished)
        self._preview_job: str | None = None
        self._preview_again = False
        self._preview_target: int | None = None  # an exact review frame, else a bounded representative preview
        self._preview_source: tuple[str, tuple[str, ...]] | None = None
        self._preview_dirs: list[Path] = []
        self._preview_error: str | None = None
        self.preview_info: dict | None = None  # stream facts of the selected movie
        self.last_estimate: dict | None = None

        # -- run panel
        self.input_edit = QLabel("No source selected")
        self.input_edit.setTextFormat(Qt.TextFormat.PlainText)
        self.input_edit.setWordWrap(True)
        self.input_path = ""
        self.image_paths: list[str] = []
        self._images_from_folder = False
        self.output_path = self.settings.value("output_dir", str(Path(tempfile.gettempdir()) / "IRIS Fusion runs"))
        self.output_label = QLabel(path_caption(self.output_path))
        self.output_label.setTextFormat(Qt.TextFormat.PlainText)
        self.output_label.setToolTip(self.output_path)
        self.output_label.setAccessibleDescription(self.output_path)
        self.output_label.setWordWrap(True)
        self.gds_status = QLabel()
        self.gds_status.setTextFormat(Qt.TextFormat.PlainText)
        self.gds_status.setWordWrap(True)
        role(self.gds_status, "secondary")
        self.gds_status.hide()
        self.source_path = QLabel()
        self.source_path.setTextFormat(Qt.TextFormat.PlainText)
        self.source_path.setWordWrap(True)
        self.source_path.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        role(self.source_path, "secondary")
        self.std = QRadioButton("Standard")
        self.std.setToolTip("The default mode.")
        self.deep = QRadioButton("Deep")
        self.deep.setToolTip("Searches more candidate frames and reference frames. Takes longer than Standard.")
        self.std.setMinimumHeight(32)
        self.deep.setMinimumHeight(32)
        self.std.setChecked(True)
        self.std.toggled.connect(lambda _=False: self._update_estimate())
        self.estimate_label = QLabel("Select input to see estimated disk and memory use.")
        self.estimate_label.setWordWrap(True)
        role(self.estimate_label, "secondary")
        grp = QButtonGroup(self)
        grp.addButton(self.std)
        grp.addButton(self.deep)
        self.run_btn = QPushButton("Analyze && Fuse", clicked=self.start_analyze)
        primary(self.run_btn)
        self.cancel_btn = QPushButton("Cancel", clicked=self._cancel_run, enabled=False)
        self.adv_btn = QPushButton("Advanced overrides…", clicked=self._advanced)
        self.adv_btn.setToolTip("Rerun the opened package's recording with your own limits: frames to leave out, a preferred "
                                "reference, a region of interest or a time range. The result is marked user_adjusted.")
        self.advanced_panel = None
        self.stage = QLabel("Idle")  # an Auto run: "Step k of 11 · <step>"; other jobs: their current stage
        self.stage.setWordWrap(True)
        self.stage.setTextFormat(Qt.TextFormat.PlainText)
        self.bar = QProgressBar()  # an Auto run: the whole run (IRIS-035); other jobs: their current stage
        self.bar.setRange(0, 0)
        self.bar.setVisible(False)
        self.stage_detail = QLabel()  # an Auto run: the step's own progress and the elapsed time
        self.stage_detail.setWordWrap(True)
        self.stage_detail.setTextFormat(Qt.TextFormat.PlainText)
        role(self.stage_detail, "secondary")
        self.stage_detail.setVisible(False)
        self.status_box = QLabel("Open a result to view its images.")
        self.status_box.setWordWrap(True)
        self.verify_label = QLabel("", self)  # internal verification callback; no manual action in the workflow
        self.verify_label.setWordWrap(True)
        self.verify_label.setVisible(False)
        self.last_verification: dict | None = None
        self.choices = QTextBrowser(self)  # Internal automatic-choice report, outside the visible workflow.
        self.choices.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.choices.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.choices.document().documentLayout().documentSizeChanged.connect(
            lambda size: self.choices.setFixedHeight(int(size.height()) + 2 * self.choices.frameWidth() + 2))
        self.roi_preview = FittedThumbnail(self)  # ROI preview of the automatic choices
        self.recover_btn = QPushButton("Recover interrupted result…", clicked=self._recover_result)
        self.recover_btn.hide()
        self._recoverable_roots = []
        self.open_package_btn = QPushButton("Open past result…", clicked=self._pick_package_zip)
        export_btn = self.export_btn = QPushButton("Export result…", clicked=self._export)
        export_btn.setEnabled(False)
        export_btn.setToolTip("Open or create a result to export it.")
        self.archive_label = QLabel()
        self.archive_label.setTextFormat(Qt.TextFormat.PlainText)
        self.archive_label.setWordWrap(True)
        role(self.archive_label, "secondary")
        self.archive_label.hide()
        self.log = QPlainTextEdit(self, readOnly=True)
        self.log.setMaximumBlockCount(3000)
        left = self.workflow = WorkflowPanel()
        setup = left.form
        source, inputs = section("Source")
        setup.addWidget(source)
        pickers = QHBoxLayout()
        inputs.addLayout(pickers)
        pickers.addWidget(QPushButton("Movie…", clicked=self._pick_input))
        pickers.addWidget(QPushButton("PNG images…", clicked=self._pick_images))
        self.source_summary = QFrame()
        self.source_summary.setObjectName("sourceSummary")
        summary = QVBoxLayout(self.source_summary)
        summary.setContentsMargins(12, 10, 12, 10)
        summary.setSpacing(4)
        summary.addWidget(self.input_edit)
        summary.addWidget(self.source_path)
        inputs.addWidget(self.source_summary)
        destination, output = section("Save results")
        setup.addWidget(destination)
        output.addWidget(self.output_label)
        output.addWidget(QPushButton("Output folder…", clicked=self._pick_output))
        options, run_options = section("Analysis")
        setup.addWidget(options)
        modes = FlowLayout()
        modes.addWidget(self.std)
        modes.addWidget(self.deep)
        run_options.addLayout(modes)
        run_options.addWidget(self.estimate_label)
        results, result_layout = section("Results")
        result_layout.addWidget(self.open_package_btn)
        result_layout.addWidget(self.status_box)
        result_layout.addWidget(export_btn)
        result_layout.addWidget(self.archive_label)
        setup.addWidget(results)
        setup.addWidget(self.recover_btn)
        setup.addStretch(1)
        # Internal report/diagnostic state is retained without exposing extra workflow sections.
        for widget in (self.choices, self.roi_preview, self.adv_btn, self.log):
            widget.setParent(self)
            widget.hide()
        # The panel scrolls when the window is short, so no text is ever squeezed or cut (owner feedback, 2026-10-06).
        self.left_panel = QScrollArea()
        self.left_panel.setWidget(left)
        self.left_panel.setWidgetResizable(True)
        self.left_panel.setFrameShape(QFrame.Shape.NoFrame)
        self.left_panel.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.left_panel.setMinimumWidth(272)
        self.left_panel.setMaximumWidth(384)
        self.run_panel = QWidget()
        self.run_panel.setProperty("irisSurface", "panel")
        run_layout = QVBoxLayout(self.run_panel)
        run_layout.setContentsMargins(0, 0, 0, 0)
        run_layout.setSpacing(0)
        run_layout.addWidget(self.workflow.tab_bar)
        run_layout.addWidget(self.left_panel, 1)
        self.run_footer = QWidget()
        footer = QVBoxLayout(self.run_footer)
        footer.setContentsMargins(16, 12, 16, 16)
        footer.setSpacing(8)
        footer.addWidget(self.stage)
        footer.addWidget(self.bar)
        footer.addWidget(self.stage_detail)
        row = QHBoxLayout()
        row.addWidget(self.run_btn, 1)
        row.addWidget(self.cancel_btn)
        footer.addLayout(row)
        run_layout.addWidget(self.run_footer)

        # -- result tabs
        self.tabs = ActiveTabWidget()
        self.tabs.setUsesScrollButtons(True)  # tab titles scroll instead of widening the window
        self.product_tabs: dict[str, ProductTab] = {}
        self.consensus_alternatives: list[str] = []  # stored products, hosted inside the Consensus tab
        for name, title in PRODUCT_TABS:
            panel = self._make_product_tab(name)
            if name == "consensus":
                self.consensus_panel = ConsensusPanel(panel)
                self.tabs.addTab(self.consensus_panel, title)
            else:
                self.tabs.addTab(panel, title)
        from .processed_tab import ProcessedTab

        self.proc_tab = ProcessedTab()  # r3 §14.5: the processed fusion (a NUMERICAL_VIEW)
        self.proc_tab.view_box.currentIndexChanged.connect(lambda _=0: self._view_chosen(PROCESSED))
        self.proc_tab.canvas.pixel_clicked.connect(self._proc_clicked)
        self.proc_tab.canvas.view_changed.connect(lambda st: self._sync(PROCESSED, st))
        self.proc_tab.compare.pressed.connect(lambda: self._proc_hold(True))
        self.proc_tab.compare.released.connect(lambda: self._proc_hold(False))
        self.proc_tab.blend.toggled.connect(lambda v: self.proc_tab.canvas.set_overlay_visible("blend", v))
        self.proc_tab.bounds.toggled.connect(lambda v: self.proc_tab.canvas.set_overlay_visible("bounds", v))
        self.proc_tab.create_requested.connect(self._create_processed)
        self._wire_adjust(PROCESSED, self.proc_tab)
        self.proc_tab.show_empty("Open a run package to see its processed fusion.", False)
        self.tabs.addTab(self.proc_tab, "Processed fusion")
        from .gds_overlay import GdsOverlayTab, InspectionJobs

        self.gds_tab = GdsOverlayTab()
        self.gds_tab.layout().insertWidget(0, self.gds_status)
        self._archive_jobs = InspectionJobs(self)
        self._storage_jobs = InspectionJobs(self)
        self._archive_jobs.progress.connect(lambda stage, *_: self._set_archive_status(stage))
        self._archive_cleanup = QTimer(self)
        self._archive_cleanup.setInterval(1000)
        self._archive_cleanup.timeout.connect(self._collect_archives)
        self._archive_cleanup.start()
        self._storage_start = QTimer(self)
        self._storage_start.setSingleShot(True)
        self._storage_start.timeout.connect(self._maintain_package_storage)
        self._storage_start.start(100)
        self._gds_jobs = InspectionJobs(self)
        self._gds_jobs.progress.connect(lambda stage, *_: self._set_gds_status(f"GDS: {stage}"))
        self.gds_tab.output_root = Path(self.output_path) / "processed-images"
        self._base_jobs = InspectionJobs(self)
        self._base_scan = None
        self._base_jobs.progress.connect(lambda stage, *_: self.proc_tab.base_status.setText(stage))
        self.gds_tab.open_run_requested.connect(self.load_package)
        self.gds_tab.saved_base_ready.connect(self._retain_scan_base)
        self.tabs.addTab(self.gds_tab, "GDS overlay")
        self.map_canvas = InspectionCanvas()
        self.tabs.addTab(self.map_canvas, "Source map")
        diag = QWidget()
        dl = QVBoxLayout(diag)
        dl.setContentsMargins(16, 12, 16, 12)
        dl.setSpacing(12)
        self.diag_box = DiagnosticComboBox()
        self.diag_box.currentIndexChanged.connect(self._show_diag)
        self.diag_canvas = DiagnosticCanvas()
        self.diag_canvas.setMinimumHeight(240)
        self.diag_tab = diag
        dl.addWidget(self.diag_box)
        self.diag_description = QLabel()
        self.diag_description.setTextFormat(Qt.TextFormat.PlainText)
        self.diag_description.setWordWrap(True)
        self.diag_description.setMinimumWidth(0)
        role(self.diag_description, "secondary")
        dl.addWidget(self.diag_description)
        dl.addWidget(self.diag_canvas, 1)
        self.diag_legend = DiagnosticLegend()
        dl.addWidget(self.diag_legend)
        self._show_diag()
        self.tabs.addTab(diag, "Diagnostics")
        self._live: dict = {}  # display previews of each image tab (LiveRender): off the GUI thread, newest settings win
        self._proc_timer = QTimer(self)  # processing previews: a worker job after a pause in the changes
        self._proc_timer.setSingleShot(True)
        self._proc_timer.setInterval(700)
        self._proc_timer.timeout.connect(self._proc_live)
        self._proc_due: list[str] = []  # image tabs whose processing preview is due, oldest first (one job at a time)
        self._save_target: str | None = None  # the image tab whose Save view job runs
        self._lineage: dict[str, bool] = {}  # view id -> its parent files are unchanged (checked once per package)
        self._proc_previews: list[Path] = []   # app-owned temporary folders of processed previews
        self._proc_preview: dict | None = None  # the last processed preview: {"dir", "view_id", "product", "params", "tab", "run"}
        self._proc_running_preview = False      # the running job is a processed preview
        self._job_progress: dict | None = None  # the running job's last progress event (stage, done, total)
        self._job_t0: float | None = None       # when the running job started (time.monotonic)
        self._activity_timer = QTimer(self)     # refreshes the Adjust panels' activity lines while one is shown
        self._activity_timer.setInterval(200)
        self._activity_timer.timeout.connect(self._refresh_activity)
        prev = QWidget()
        pv = QVBoxLayout(prev)
        pv.setContentsMargins(6, 6, 6, 6)
        pv.setSpacing(6)
        self.preview_label = QLabel()
        self.preview_label.setWordWrap(True)
        self.preview_canvas = InspectionCanvas()
        self.preview_welcome = QWidget()
        welcome = QVBoxLayout(self.preview_welcome)
        welcome.addStretch(1)
        title = QLabel("Start an inspection")
        role(title, "heading")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        welcome.addWidget(title)
        guide = QLabel("1   Choose a movie or PNG images in Run & Results.\n\n"
                       "2   Check the destination and select Analyze & Fuse.\n\n"
                       "3   Explore your images, adjust the view, and export the result.", wordWrap=True)
        guide.setAlignment(Qt.AlignmentFlag.AlignCenter)
        role(guide, "secondary")
        welcome.addWidget(guide)
        welcome.addStretch(2)
        pv.addWidget(self.preview_label)
        pv.addWidget(self.preview_welcome, 1)
        pv.addWidget(self.preview_canvas, 1)
        self.preview_canvas.hide()
        self.preview_gallery = SourceGallery(self.settings)
        pv.addWidget(self.preview_gallery, 1)
        self.preview_gallery.hide()
        self.preview_tab = prev
        self.tabs.insertTab(0, prev, "Source preview")
        self.tabs.setCurrentWidget(prev)
        self.source_panel = SourcePanel()
        self.source_panel.setMinimumWidth(320)

        self.design_host = ResponsiveWorkbench(self)
        self._tab_fit_timer = QTimer(self)
        self._tab_fit_timer.setSingleShot(True)
        self._tab_fit_timer.timeout.connect(self._fit_selected_tab)
        self._tab_fit_request: TabFitRequest | None = None
        self._tab_fit_inputs = ()
        self.tabs.currentChanged.connect(self._queue_tab_fit)
        self.tabs.currentChanged.connect(self._refresh_inspector)
        self.consensus_panel.mode_changed.connect(self._consensus_changed)
        shell = QWidget()
        shell_layout = QVBoxLayout(shell)
        shell_layout.setContentsMargins(12, 0, 12, 12)
        shell_layout.setSpacing(12)
        shell_layout.addWidget(self.design_host, 1)
        self.setCentralWidget(shell)
        size_to_screen(self)
        helpm = self.menuBar().addMenu("&Help")
        helpm.addAction("Understanding the results…", self.show_claims)
        helpm.addAction(f"About IRIS Fusion {__version__}", lambda: QMessageBox.about(
            self, "About IRIS Fusion", f"IRIS Fusion {__version__}\nImage fusion and inspection."))
        self.settings_action = self.menuBar().addAction("&Settings", self._run_settings)
        role(helpm, "menu")
        self.branding = BrandLogo()
        self.menuBar().setCornerWidget(self.branding, Qt.Corner.TopRightCorner)
        role(self.menuBar(), "menu")
        self._refresh_input_mode()
        if self.run_preferences.default_gds:
            self.set_gds(self.run_preferences.gds_folder)
        if self._preferences_error:
            self.input_edit.setText("Check Settings")
            self.source_path.setText(self._preferences_error)
            self.source_path.show()
            self._log(self._preferences_error)

    def _refresh_input_mode(self) -> None:
        prefs = self.run_preferences
        if self.image_paths:
            folders = {}
            for path in self.image_paths:
                folder = str(Path(path).parent)
                folders[folder] = folders.get(folder, 0) + 1
            title = f"{len(self.image_paths)} PNG images"
            path_text = (next(iter(folders)) if len(folders) == 1 else
                         "\n".join(f"{count} in {folder}" for folder, count in folders.items()))
            detail = "\n".join(f"{i + 1}. {p}" for i, p in enumerate(self.image_paths))
        elif self.input_path:
            title, path_text, detail = "Movie", self.input_path, self.input_path
        elif prefs.latest_images or prefs.latest_video:
            title = "Latest PNG capture" if prefs.latest_images else "Latest video"
            path_text = prefs.images_folder if prefs.latest_images else prefs.video_folder
            detail = path_text + "\nSelected automatically when Analyze & Fuse starts."
        else:
            title, path_text, detail = "No source selected", "", ""
        self.input_edit.setText(title)
        self.input_edit.setToolTip(detail)
        self.source_path.setText(breakable_text(path_text))
        self.source_path.setToolTip(path_text)
        self.source_path.setAccessibleDescription(path_text)
        self.source_path.setVisible(bool(path_text))
        self.source_summary.setAccessibleName(title)
        self.source_summary.setAccessibleDescription(detail)
        self._update_estimate()

    def apply_run_preferences(self, preferences: RunPreferences, *, restore_gds: bool = True, appearance: str | None = None) -> bool:
        preferences = RunPreferences.from_json(preferences.to_json())
        if appearance is not None and appearance not in {"system", "light", "dark"}:
            raise ValueError("Unknown app appearance")
        previous_appearance = self.settings.value("appearance", "system")
        previous = self.settings.value("run_preferences", None)
        self.settings.setValue("run_preferences", preferences.to_json())
        if appearance is not None:
            self.settings.setValue("appearance", appearance)
        self.settings.sync()
        if self.settings.status() != QSettings.Status.NoError:
            if previous is None:
                self.settings.remove("run_preferences")
            else:
                self.settings.setValue("run_preferences", previous)
            self.settings.setValue("appearance", previous_appearance)
            QMessageBox.warning(self, "Settings", "Settings could not be saved. Check your settings folder permissions.")
            return False
        if appearance is not None:
            ensure_theme().set_preference(appearance)
        previous_preferences = self.run_preferences
        self.run_preferences = preferences
        if ((preferences.latest_video or preferences.latest_images)
                and (preferences.latest_video, preferences.video_folder, preferences.latest_images, preferences.images_folder)
                != (previous_preferences.latest_video, previous_preferences.video_folder,
                    previous_preferences.latest_images, previous_preferences.images_folder)):
            self.set_input("")
        self._preferences_error = ""
        self._refresh_input_mode()
        if restore_gds:
            self.set_gds(preferences.gds_folder if preferences.default_gds else "")
        return True

    def _run_settings(self) -> None:
        from .run_settings import RunSettingsDialog

        if self.client.running:
            QMessageBox.information(self, "Settings", "Finish or cancel the current job before changing settings.")
            return
        dialog = RunSettingsDialog(self.run_preferences, self)
        if dialog.exec():
            saved = self.apply_run_preferences(dialog.preferences, appearance=dialog.appearance.currentData())
            if saved and (dialog.preferences.latest_video or dialog.preferences.latest_images):
                self.set_input("")

    def open_layout_alignment(self) -> None:
        from .layout_alignment import AlignmentWindow

        if self._compact_root:
            return
        if self.client.running:
            QMessageBox.information(self, "Worker busy", "Finish or cancel the current job before opening alignment.")
            return
        self._layout_window = AlignmentWindow(self, str(self.model.root) if self.model else None)
        self._layout_window.setWindowModality(Qt.WindowModality.WindowModal)
        self._layout_window.show()

    # -- help (r3 §21.2) ----------------------------------------------------------------------------------------------
    def show_claims(self) -> None:
        QMessageBox.information(self, "Understanding the results", (
            "Consensus and Best-region composite use unchanged recorded pixel values. Hold to show reference compares the "
            "original reference. Click a pixel to see "
            "its original frame, position and alignment status.\n\n"
            "Consensus offers Default and any available Alternatives built from similar-looking frames. Adjust creates "
            "processed views while keeping the original images available.\n\n"
            "Alignment uses whole-pixel shifts. Source and support-count boundaries show where the contributing frames "
            "change. Use Diagnostics to explore brightness variation, source scores and alignment categories."))

    # -- helpers -------------------------------------------------------------------------------------------------
    def _make_product_tab(self, name: str) -> ProductTab:
        tab = ProductTab(name)
        tab.canvas.pixel_clicked.connect(lambda x, y, n=name: self._clicked(n, x, y))
        tab.canvas.view_changed.connect(lambda st, n=name: self._sync(n, st))
        tab.compare.pressed.connect(lambda n=name: self._hold_compare(n, True))
        tab.compare.released.connect(lambda n=name: self._hold_compare(n, False))
        tab.view_box.currentIndexChanged.connect(lambda _=0, n=name: self._view_chosen(n))
        self._wire_adjust(name, tab)
        tab.unprocessed.pressed.connect(lambda n=name: self._hold_unprocessed(n, True))
        tab.unprocessed.released.connect(lambda n=name: self._hold_unprocessed(n, False))
        self.product_tabs[name] = tab
        return tab

    def _sync_consensus_modes(self, m: RunModel) -> None:
        """Rebuild package-specific alternatives; Default is selected on every package load."""
        # Detach old panels before deleting them; the default panel and its signal connections persist.
        self.consensus_panel.blockSignals(True)
        self.consensus_panel.set_modes(consensus_modes({}), {"consensus": self.product_tabs["consensus"]})
        for name in self.consensus_alternatives:
            tab = self.product_tabs.pop(name)
            live = self._live.pop(name, None)
            if live is not None:
                live.shutdown()
            tab.deleteLater()
        modes = consensus_modes(m.products)
        self.consensus_alternatives = [mode.product for mode in modes[1:]]
        for name in self.consensus_alternatives:
            tab = self._make_product_tab(name)
            tab.adjust_btn.toggled.connect(self.design_host.schedule)
        self.consensus_panel.set_modes(modes, {mode.product: self.product_tabs[mode.product] for mode in modes})
        self.consensus_panel.blockSignals(False)
        self.design_host.schedule()

    def select_product(self, name: str) -> None:
        if name == "consensus" or name in self.consensus_alternatives:
            self.consensus_panel.select_product(name)
            self.tabs.setCurrentWidget(self.consensus_panel)
        else:
            self.tabs.setCurrentWidget(self.product_tabs[name])

    def _consensus_changed(self, product: str) -> None:
        self.design_host.schedule()
        if self.tabs.currentWidget() is self.consensus_panel:
            self._queue_tab_fit()
        if self.model and self.source_panel.xy is not None:
            self._clicked(product, *self.source_panel.xy)

    def _refresh_inspector(self, *_args) -> None:
        """Keep the selected coordinate, but describe the image currently being viewed."""
        if (not self.model or self.source_panel.model is not self.model or self.model.compact
                or self.source_panel.xy is None):
            return
        page = self.tabs.currentWidget()
        xy = self.source_panel.xy
        if page is self.proc_tab:
            self._proc_clicked(*xy)
        else:
            page = getattr(page, "current_panel", page)
            for name, tab in self.product_tabs.items():
                if page is tab:
                    self._clicked(name, *xy)
                    break

    def _selected_image_view(self):
        host = self.tabs.currentWidget()
        if host is self.gds_tab:
            return host, tuple(host.canvases)
        if host is self.preview_tab:
            return self.preview_canvas, (self.preview_canvas,)
        if host is self.diag_tab:
            return self.diag_canvas, (self.diag_canvas,)
        if host is self.map_canvas:
            return host, (host,)
        canvas = getattr(getattr(host, "current_panel", host), "canvas", None)
        return (canvas, (canvas,)) if canvas else (None, ())

    def _queue_tab_fit(self, *_args) -> None:
        target, canvases = self._selected_image_view()
        # The workbench queues its layout first. Capture the view so a subsequent
        # manual zoom is never undone when this deferred fit runs.
        self._tab_fit_request = TabFitRequest(target, tuple(QTransform(c.transform()) for c in canvases))
        self._tab_fit_inputs = tuple(obj for c in canvases for obj in
                                     (c, c.viewport(), c.horizontalScrollBar(), c.verticalScrollBar()))
        for obj in self._tab_fit_inputs:
            obj.installEventFilter(self)
        self._tab_fit_timer.start(0)

    def eventFilter(self, obj, event):  # noqa: N802
        if (self._tab_fit_timer.isActive() and obj in self._tab_fit_inputs
                and event.type() in {QEvent.Type.Wheel, QEvent.Type.MouseButtonPress, QEvent.Type.KeyPress}):
            self._tab_fit_timer.stop()
            self._tab_fit_request = None
        return super().eventFilter(obj, event)

    def _fit_selected_tab(self) -> None:
        request, self._tab_fit_request = self._tab_fit_request, None
        target, canvases = self._selected_image_view()
        if not request or target is None or request.target is not target or not target.isVisible():
            return
        if tuple(c.transform() for c in canvases) != request.transforms:
            return
        sizes = tuple(c.viewport().size() for c in canvases)
        if sizes != request.sizes and request.remaining > 0:
            # Reflow and wrapped captions can take another event-loop turn to
            # resize the viewports. Wait for stable geometry, including after fit.
            self._tab_fit_request = replace(request, sizes=sizes, fitted=False, remaining=request.remaining - 1)
            self._tab_fit_timer.start(0)
            return
        if request.fitted:
            return
        if target is self.gds_tab or not target._base.pixmap().isNull():
            target.fit()
            if request.remaining > 0:
                self._tab_fit_request = TabFitRequest(target, tuple(QTransform(c.transform()) for c in canvases),
                                                     sizes, True, request.remaining - 1)
                self._tab_fit_timer.start(0)

    def _badge_text(self, name: str) -> str:
        prod = self.model.products[name]
        if name == "consensus" or "appearance_group" in prod:
            return ""  # The Consensus chooser already identifies the unchanged product.
        return CLASS_BADGE.get(prod["output_class"], prod["output_class"])

    @staticmethod
    def _scroll(w: QWidget) -> QWidget:
        from PySide6.QtWidgets import QScrollArea

        s = QScrollArea()
        s.setWidget(w)
        s.setWidgetResizable(True)
        return s

    def _log(self, text: str, prefix: str = "") -> None:
        self.log.appendPlainText(prefix + text)

    def set_input(self, path: str) -> None:
        self._clear_selected_preview()
        self.image_paths = []
        self._images_from_folder = False
        self.input_path = path
        self._refresh_input_mode()

    def set_images(self, paths, *, from_folder=False) -> None:
        from iris_core.image_inputs import ordered_images

        ordered = [str(p) for p in ordered_images(paths)]
        self._clear_selected_preview()
        self.image_paths = ordered
        self._images_from_folder = from_folder
        self.input_path = self.image_paths[0]
        self._refresh_input_mode()

    def _clear_selected_preview(self) -> None:
        self._preview_job = None
        self._preview_again = False
        self.last_preview_path = None
        self.preview_gallery.clear()
        self.preview_gallery.hide()
        self.preview_canvas.hide()
        self.preview_label.show()

    def _pick_images(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(self, "Select PNG images from one capture", "", "PNG images (*.png)")
        if paths:
            self.set_images(paths)
            self.preview_input()

    def set_output(self, path: str) -> None:
        self.output_path = path
        self.gds_tab.output_root = Path(path) / "processed-images"
        self.output_label.setText(path_caption(path))
        self.output_label.setToolTip(path)
        self.output_label.setAccessibleDescription(path)
        self.settings.setValue("output_dir", path)
        self._update_estimate()

    def _pick_input(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Select movie", "", "Movies (*.mp4 *.mov *.m4v);;All files (*)")
        if path:
            if self.run_preferences.latest_video or self.run_preferences.latest_images:
                manual = replace(self.run_preferences, latest_video=False, latest_images=False)
                if not self.apply_run_preferences(manual, restore_gds=False):
                    return
            self.set_input(path)
            self.preview_input()

    # -- advanced overrides: constraints on a full Auto rerun (r3 §2.2, §2.4; X1, X2) ---------------------------------
    def _advanced(self) -> None:
        if self._compact_root:
            return
        if not self.model:
            QMessageBox.information(self, "Advanced overrides", "Open or create a run package first: overrides are "
                                    "constraints on a rerun of an analysed recording.")
            return
        panel = self.advanced_panel
        if panel is None:
            from .advanced import AdvancedPanel

            panel = self.advanced_panel = AdvancedPanel(self)
            panel.rerun_requested.connect(self.rerun_with_constraints)
            panel.draw_roi_requested.connect(self._draw_roi)
            self.product_tabs["consensus"].canvas.roi_drawn.connect(self._roi_drawn)
        m = self.model
        dec = m.optional_json("decisions.json") or {}
        sel = m.optional_json("provenance/selection_report.json") or {}
        ref_slot = m.registration.get("reference_slot")
        ref = m.frames[int(ref_slot)]["decoded_ordinal"] if ref_slot is not None and int(ref_slot) in m.frames else None
        any_frame = next(iter(m.frames.values()))
        panel.load(sel.get("frames", []), ref, (int(any_frame["source_raster_width"]), int(any_frame["source_raster_height"])),
                   (dec.get("roi") or {}).get("re_expressed_in_reference_raster"), dec.get("user_constraints"))
        panel.show()
        panel.raise_()

    def _draw_roi(self) -> None:
        if not self.model or self.model.compact:
            return
        self.select_product("consensus")
        self.product_tabs["consensus"].canvas.start_roi_drawing()
        self._log("drag a rectangle on the Consensus tab to set the ROI")

    def _roi_drawn(self, x0: int, y0: int, x1: int, y1: int) -> None:
        """A rectangle drawn on the Consensus tab (output pixels) becomes an ROI in the reference frame's raster."""
        if not self.model or self.model.compact or self.advanced_panel is None:
            return
        g = self.model.geometry
        slot = int(self.model.registration["reference_slot"])
        dx, dy = self.model.offsets[slot]
        ox, oy = int(g["origin_x"]) + dx, int(g["origin_y"]) + dy
        self.advanced_panel.set_roi((ox + x0, oy + y0, ox + x1, oy + y1), self.model.frames[slot]["decoded_ordinal"])
        self.advanced_panel.show()
        self.advanced_panel.raise_()

    def _rerun_movie(self) -> str:
        """The opened package's recording: the selected movie when its name and size match the record, else one the
        operator locates (the embedded copy is offered). The worker refuses a file whose hash differs."""
        inp = self.model.manifest.get("input", {})
        sel = Path(self.input_path) if self.input_path else None
        if sel is not None and sel.is_file() and sel.name == inp.get("filename") and sel.stat().st_size == inp.get("size"):
            return str(sel)
        rel = inp.get("embedded_relpath")
        start = str(self.model.root / rel) if rel and (self.model.root / rel).is_file() else str(self.model.root.parent)
        path, _ = QFileDialog.getOpenFileName(self, f"Locate the recording {inp.get('filename')} for the rerun", start,
                                              "Movies (*.mp4 *.mov *.m4v);;All files (*)")
        return path

    def rerun_with_constraints(self, uc: dict) -> None:
        """Full Auto rerun of the opened package's recording with the operator's constraints (user_adjusted)."""
        from iris_core.orchestrator import validate_user_constraints

        if not self.model or self.model.compact:
            return
        try:
            validate_user_constraints(uc or None)
        except ValueError as exc:
            QMessageBox.warning(self, "Advanced overrides", str(exc))
            return
        inp = self.model.manifest.get("input", {})
        if inp.get("kind") == "image_set":
            self._rerun_image_hash = inp["sha256"]
            self.set_images([self.model.root / f["embedded_relpath"] for f in inp["files"]])
        else:
            movie = self._rerun_movie()
            if not movie:
                return
            self.set_input(movie)
        self._log(f"rerun with constraints {json.dumps(uc) if uc else '(none: fully automatic)'}")
        self.start_analyze(uc or None, expected_input_sha256=self.model.manifest.get("input", {}).get("sha256"))

    # -- source preview and resource estimate (r3 §15.1, §17.1, §17.2) -------------------------------------------------
    def preview_input(self, frame_ordinal: int | None = None) -> None:
        """Show a PNG gallery, a representative movie sample or an exact review frame independently of fusion."""
        if not self.input_path:
            return
        self._preview_target = frame_ordinal
        if self.preview_client.running:  # a newer selection: stop the old preview, then start again
            self._preview_again = True
            self._preview_job = None  # ignore late artifacts from the previous source
            self.preview_client.cancel()
            return
        self.preview_info, self.last_estimate, self._preview_error = None, None, None
        self._preview_source = (self.input_path, tuple(self.image_paths))
        self.last_preview_path = None
        self.preview_canvas.hide()
        self.preview_welcome.hide()
        self.preview_gallery.clear()
        self.preview_gallery.hide()
        self.preview_label.show()
        semantic_html(self.estimate_label, "Estimating disk and memory use…")
        semantic_html(self.preview_label, f"Decoding a preview of {escape(Path(self.input_path).name)}…")
        d = Path(tempfile.mkdtemp(prefix="iris-preview-"))
        self._preview_dirs.append(d)
        extra = {"frame_ordinal": int(frame_ordinal)} if frame_ordinal is not None else {}
        if self.image_paths:
            extra["image_paths"] = self.image_paths
            if frame_ordinal is None:
                extra["image_gallery"] = True
                self.preview_gallery.set_images(self.image_paths)
                self.preview_gallery.show()
                self.preview_label.hide()
                catalog = self.preview_gallery.catalog
                semantic_html(self.preview_label, f"{len(catalog.images)} PNG images · {len(catalog.ignored)} dark captures omitted")
                self.preview_label.setToolTip("CR values and levels are sorted numerically; repeated captures follow filename order. "
                                              "This layout does not change the processing order.")
                if not self.client.running:
                    self.tabs.setCurrentWidget(self.preview_tab)
        job = protocol.new_job("probe", str(Path(self.input_path).resolve()), str(d), preview_only=True,
                               analysis_output=str(Path(self.output_path).resolve()), **extra)
        self._preview_job = job["job_id"]
        try:
            self.preview_client.start(job, d)
        except (OSError, RuntimeError) as exc:
            self._preview_job = None
            self.preview_gallery.finish()
            self.preview_label.show()
            semantic_html(self.preview_label, f"Source preview could not start: {escape(str(exc))}")
            semantic_html(self.estimate_label, f"Estimate unavailable: {escape(str(exc))}")

    def _on_preview_event(self, ev: dict) -> None:
        if ev.get("job_id") != self._preview_job:
            return
        kind = ev.get("event")
        if ev.get("role") == "preview_thumbnail":
            self.last_preview_path = Path(ev["path"])
            self.preview_gallery.event_received(ev)
        elif ev.get("code") == "preview_image_unreadable":
            self.preview_gallery.event_received(ev)
        elif kind == "artifact" and ev.get("role") == "preview":
            self._show_preview(Path(ev["path"]), ev.get("ordinal"), ev.get("time_ms"), ev.get("rotation"))
        elif kind == "error":
            self._preview_error = ev.get("message") or ev.get("code")
        elif kind == "result":
            if ev.get("stream"):
                self.preview_info = ev["stream"]
                self._update_estimate()
            if ev.get("gallery"):
                self.preview_gallery.finish()
                semantic_html(self.preview_label, f"{ev['displayed']} PNG images loaded · {ev['failed']} unavailable · "
                                                   f"{ev['ignored']} dark captures omitted")
            elif ev.get("status") == "needs_review":
                semantic_html(self.preview_label, f"{escape(Path(self.input_path).name)}: the requested frame could not be decoded.")

    def _on_preview_finished(self, code: int, kind: str) -> None:
        if self._preview_again:
            self._preview_again = False
            self.preview_input(self._preview_target)
            return
        if self._preview_job is None:  # intentionally stopped for a different input or application shutdown
            return
        self.preview_gallery.finish()
        if code not in (0, 2) and self._preview_error:
            if self.last_preview_path is None:
                self.preview_label.show()
                semantic_html(self.preview_label,
                              f"<span style='color:@iris-error@'>This input cannot be read: {escape(self._preview_error or "")}</span>")
            semantic_html(self.estimate_label, f"Estimate unavailable: {escape(self._preview_error)}")
        elif self.last_preview_path is None and code not in (0, 2):
            self.preview_label.show()
            semantic_html(self.preview_label, "The preview was stopped before a frame was decoded.")
            semantic_html(self.estimate_label, "Estimate unavailable: preview stopped.")
        for d in self._preview_dirs[:-1]:  # earlier previews: their images are no longer shown
            shutil.rmtree(d, ignore_errors=True)
        self._preview_dirs = self._preview_dirs[-1:]

    def _show_preview(self, png: Path, ordinal, time_ms, rotation=None) -> None:
        from iris_core.imageio import read_png

        self.preview_label.show()
        first_preview = self.last_preview_path is None
        self.last_preview_path = png
        gray = read_png(png)
        self.preview_canvas.set_display_rotation(int(round(float(rotation or 0) / 90.0)) % 4 * 90)
        self.preview_canvas.set_image(gray)
        self.preview_welcome.hide()
        self.preview_canvas.show()
        self.preview_canvas.fit()
        when = f" @ {time_ms / 1000:.3f} s" if time_ms is not None else ""
        name = Path(self.input_path).name if self.input_path else "the movie"
        if self.image_paths and ordinal is not None:
            name = f"image {ordinal + 1}: {Path(self.image_paths[ordinal]).name} ({len(self.image_paths)} PNG images)"
        which = ("the frame named by the review" if self._preview_target is not None
                 else "a useful sample from a quick opening scan (first sample retained if none is better)")
        preview_source = (escape(name) if self.image_paths else f"decoded frame {ordinal}{when} of {escape(name)}")
        semantic_html(self.preview_label,
            f"{preview_source} · {gray.shape[1]} × {gray.shape[0]} pixels")
        self.preview_label.setToolTip(f"Preview of {which}. Analyze & Fuse selects the frames used for the result.")
        if first_preview and not self.client.running:  # A better sample must not steal focus back from another tab.
            self.tabs.setCurrentWidget(self.preview_tab)

    def _update_estimate(self) -> None:
        """The core's disk and memory model for the selected movie, budget and output folder; the GUI only formats it."""
        info = getattr(self, "preview_info", None)
        if not info:
            return
        from iris_core.orchestrator import resource_estimate

        est = resource_estimate(info["width"], info["height"], info.get("reported_frames"), info["input_size"],
                                self.output_path, "deep" if self.deep.isChecked() else "standard")
        self.last_estimate = est
        semantic_html(self.estimate_label, self.estimate_text(est))
        self.estimate_label.setToolTip(self.estimate_tooltip(est))

    @staticmethod
    def estimate_text(est: dict) -> str:
        """One short line for the run panel; the reasoning goes to the tooltip (estimate_tooltip)."""
        bad = "color:@iris-error@"
        m = est["memory"]
        disk = f"{est['disk_required_bytes'] / 1e9:.1f} GB"
        free = f" ({est['disk_free_bytes'] / 1e9:.0f} GB free)" if est["disk_free_bytes"] is not None else ""
        mem, cap = f"{m['memory_minimum_bytes'] / 2**30:.1f} GiB", f"{m['memory_cap_bytes'] / 2**30:.1f} GiB"
        text = f"<b>Estimate ({est['budget'].title()}):</b> up to {disk} disk{free}, {mem} memory ({cap} available)"
        if not est["disk_ok"]:
            text += f"<br><span style='{bad}'>Not enough disk space: choose another output folder or free space.</span>"
        if not est["memory_ok"]:
            text += f"<br><span style='{bad}'>Not enough memory: close other programs and try again.</span>"
        if not est["frame_size_ok"]:
            text += (f"<br><span style='{bad}'>Frames of {est['width']}×{est['height']} are too large for this build: Analyze "
                     "will refuse this movie.</span>")
        return text

    @staticmethod
    def estimate_tooltip(est: dict) -> str:
        m, n = est["memory"], est.get("reported_frames")
        return (f"Upper-bound estimate for {est['budget'].title()}, from the same disk and memory model the run checks "
                f"after reading every frame.\nDisk: the output folder's drive, with a 1.25x safety margin.\nMemory: needed at "
                f"least {m['memory_minimum_bytes'] / 2**30:.1f} GiB; available to IRIS {m['memory_cap_bytes'] / 2**30:.1f} GiB "
                f"({est['memory_cap_rule']}).\nFrames: {n if n else 'unknown number'} reported by the file; at most "
                f"{est['detailed_candidates_max']} analysed in detail.")

    def closeEvent(self, event) -> None:  # noqa: N802 (Qt API)
        self._tab_fit_timer.stop()
        self._archive_cleanup.stop()
        self._storage_start.stop()
        self._storage_jobs.shutdown()
        self.client.stop()
        self._archive_jobs.shutdown()
        self._gds_jobs.shutdown()
        self.gds_tab.shutdown()
        self._base_jobs.shutdown()
        self._preview_again = False
        self._preview_job = None
        self.preview_client.stop()
        self.preview_gallery.clear()
        self._proc_timer.stop()
        self._activity_timer.stop()
        for live in self._live.values():  # let a running preview thread finish first
            live.shutdown()
        for archive in self._archives:
            archive.lease.release()
        self._archives.clear()
        self._release_generation_storage()
        for d in self._preview_dirs + self._proc_previews:  # app-owned temporary preview folders only
            shutil.rmtree(d, ignore_errors=True)
        super().closeEvent(event)

    def _pick_output(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Select output folder", self.output_path)
        if path:
            self.set_output(path)

    def _set_gds_status(self, text: str) -> None:
        self.gds_status.setText(text)
        self.gds_status.setVisible(bool(text))

    def set_gds(self, path: str) -> None:
        self._stop_gds_preload()
        folder = Path(path) if path else None
        if folder and not (folder / "manifest.json").exists() and (folder / "reference/manifest.json").is_file():
            folder = folder / "reference"
        self.gds_path = str(folder.resolve()) if folder else ""
        self._set_gds_status("Loads alongside fusion when you click Analyze & Fuse." if folder else "")

    def _stop_gds_preload(self) -> None:
        self._gds_jobs.cancel()
        self._gds_preload_job = self._gds_target_run = self._preloaded_gds = None

    def _cancel_run(self) -> None:
        if self._archive_jobs.busy:
            self._set_archive_status("Archive operation cancelled. Published archives and recoverable work are retained.")
        self._archive_jobs.cancel()
        self.cancel_btn.setEnabled(self.client.running)
        pending = self._gds_jobs.busy
        self._stop_gds_preload()
        if pending:
            self._set_gds_status("GDS loading cancelled.")
        self.client.cancel()

    def _begin_gds_preload(self, job: dict) -> None:
        from iris_core import gds_inspection

        self._stop_gds_preload()
        if not self.gds_path:
            return
        self._gds_preload_job = job["job_id"]
        path = self.gds_path
        self._set_gds_status("Loading GDS alongside fusion…")

        def done(reference, error):
            if error:
                self._set_gds_status(f"GDS not loaded: {error}. Video processing continues.")
                return
            self._preloaded_gds = reference
            self._set_gds_status("GDS ready — will align when the scan is ready.")
            current_root = self._compact_root or (self.model.root if self.model else None)
            if current_root and self._gds_target_run == current_root.resolve():
                self.gds_tab.accept_preloaded(reference)
                self._set_gds_status("")

        self._gds_jobs.submit(lambda check, report: gds_inspection.load_reference(
            path, cancel_check=check, progress=report), done)

    # -- jobs --------------------------------------------------------------------------------------------------------
    def _start(self, job: dict, job_dir: Path) -> None:
        if job["kind"] == "enhance" and not job.get("params", {}).get("preview_dir") and self._active_archive:
            if self._archive_jobs.pending:
                QMessageBox.information(self, "Saving package ZIP", "Wait for the current archive operation to finish "
                                        "before saving another processed variant. Preview controls remain available.")
                return
            self._active_archive.lease.modified()
        if self.client.running:  # r3 §17.3: one job at a time; the running job's controls and mode stay as they are
            QMessageBox.information(self, "IRIS Fusion", "A job is already running. Wait for it to finish or cancel it: "
                                    "one job runs at a time.")
            return
        self._mode = job["kind"]  # how this job's events are read (analyze, probe, verify, export, enhance)
        self._proc_running_preview = False  # set by _proc_start for a processed preview
        self._job_progress, self._job_t0 = None, time.monotonic()
        self._last_error, self._got_result, self._failure_shown = None, False, False
        self._early_package = None
        self._analysis_job = job if job["kind"] == "analyze" else None
        self.run_btn.setEnabled(False)
        self.cancel_btn.setEnabled(True)
        self.bar.setRange(0, 0)
        self.bar.setVisible(True)
        self.stage.setText("Starting…")
        self.stage_detail.setVisible(False)
        self._log(f"Starting {job['kind']} job {job['job_id']}")
        try:
            if job["kind"] == "analyze" and job["params"].get("output_mode"):
                from iris_core.package_storage import StorageLease
                lease = StorageLease()
                self._generation_leases[job["job_id"]] = lease
                job["params"]["working_storage"] = lease.generation_descriptor()
            self.client.start(job, job_dir)  # writes the job file into the output folder first
            if job["kind"] == "analyze":
                self._begin_gds_preload(job)
        except (OSError, RuntimeError) as exc:
            self._analysis_job = None
            # e.g. an output folder that cannot be created or written: explain it and leave the window usable
            self.run_btn.setEnabled(True)
            self.cancel_btn.setEnabled(False)
            self.bar.setVisible(False)
            self.stage.setText("Failed — nothing was published")
            why = exc.strerror if isinstance(exc, OSError) and exc.strerror else str(exc)
            self._last_error = {"code": "output_not_writable" if isinstance(exc, OSError) else "job_not_started",
                                "message": f"The output folder cannot be written: {why}. Choose a folder you can write to; "
                                           "nothing was created." if isinstance(exc, OSError) else str(exc)}
            self._log(f"error: {self._last_error['message']}")
            self._show_failure({"reason": self._last_error["code"]})

    def start_analyze(self, user_constraints: dict | None = None, expected_input_sha256: str | None = None) -> None:
        if self.client.running:
            QMessageBox.information(self, "IRIS Fusion", "Finish or cancel the current job before starting another run.")
            return
        automatic = (not self.image_paths or self._images_from_folder) and not user_constraints and expected_input_sha256 is None
        latest = self.run_preferences.latest_video and automatic
        latest_images = self.run_preferences.latest_images and automatic
        input_path = (self.run_preferences.images_folder if latest_images else
                      self.run_preferences.video_folder if latest else self.input_path)
        if not input_path:
            QMessageBox.information(self, "IRIS Fusion", "Select a movie or PNG images first.")
            return
        if (latest or latest_images) and self.preview_client.running:
            self._preview_again = False
            self._preview_job = None
            self.preview_client.stop()
        params = {"budget": "deep" if self.deep.isChecked() else "standard", "output_mode": self.run_preferences.output_mode}
        if self.image_paths and not (latest or latest_images):
            params["image_paths"] = list(self.image_paths)
        if latest or latest_images:
            params["latest_images" if latest_images else "latest_video"] = True
            self.set_input("")
            self.preview_info = self.last_estimate = None
            self.last_preview_path = None
            self.preview_canvas.hide()
            noun = "PNG capture" if latest_images else "recording"
            self.preview_welcome.hide()
            self.estimate_label.clear()
            self.preview_label.setText(f"Selecting the newest {noun} for preview…")
            self.input_edit.setText(f"Selecting newest {noun}…")
        elif (self._preview_source != (self.input_path, tuple(self.image_paths))
              or not self.preview_client.running and self.last_preview_path is None):
            self.preview_input()
        if user_constraints:
            params["user_constraints"] = user_constraints
        if expected_input_sha256:
            params["expected_input_sha256"] = expected_input_sha256
        out = Path(self.output_path)
        job = protocol.new_job("analyze", input_path, str(out), **params)
        self._analyze_t0 = time.monotonic()
        self._start(job, out / ".jobs")

    def start_probe(self, params: dict | None = None) -> None:
        """Installation check (decode one canonical frame); also used by the packaged self-test."""
        out = Path(self.output_path) / "probe"
        self._start(protocol.new_job("probe", self.input_path, str(out), **(params or {})), out)

    def _verify(self) -> None:
        """Choose the verification scope (r3 §13.3), then verify in a worker job."""
        if self._compact_root:
            self._check_compact_integrity()
            return
        if not self.model:
            QMessageBox.information(self, "IRIS Fusion", "Open or create a run package first.")
            return
        if self.model.manifest.get("input", {}).get("kind") == "image_set":
            self.start_verify("original")
            return
        box = QMessageBox(self)
        box.setWindowTitle("Verify package")
        box.setText("Choose the files to check. Both options check saved files and source pixel matches. "
                    "Alignment status is reported separately.")
        embedded = "the copy embedded in the package" if self._embedded_original() else "a movie you locate (not embedded)"
        box.setInformativeText(
            "Canonical sources: every file hash, and every valid output pixel against the saved canonical frames.\n\n"
            f"Original movie: first re-decodes the original movie ({embedded}) with the declared decoder and checks that "
            "the selected frames reproduce their canonical rasters (no decoder drift), then runs the canonical checks. "
            "Slower: the whole movie is decoded.")
        canon = box.addButton("Canonical sources", QMessageBox.ButtonRole.AcceptRole)
        orig = box.addButton("Original movie", QMessageBox.ButtonRole.AcceptRole)
        box.addButton(QMessageBox.StandardButton.Cancel)
        box.exec()
        if box.clickedButton() is canon:
            self.start_verify("canonical")
        elif box.clickedButton() is orig:
            self.start_verify("original")

    def _embedded_original(self) -> bool:
        rel = self.model.manifest.get("input", {}).get("embedded_relpath") if self.model else None
        return bool(rel) and (self.model.root / rel).is_file()

    def start_verify(self, scope: str = "canonical", movie: str | None = None) -> None:
        """Independent verification in a worker job. The original scope re-decodes the embedded original, else the movie
        the operator locates; the verifier checks that file's hash against the recorded input hash."""
        if self._compact_root:
            self._check_compact_integrity()
            return
        if not self.model:
            return
        if (scope == "original" and movie is None and not self._embedded_original()
                and self.model.manifest.get("input", {}).get("kind") != "image_set"):
            name = self.model.manifest.get("input", {}).get("filename", "the original movie")
            start = self.input_path if self.input_path and Path(self.input_path).name == name else str(self.model.root.parent)
            movie, _ = QFileDialog.getOpenFileName(self, f"Locate the original movie {name} (not embedded in this package)",
                                                   start, "Movies (*.mp4 *.mov *.m4v);;All files (*)")
            if not movie:
                return
        out = Path(self.output_path)
        params = {"run": str(self.model.root), "scope": scope, **({"movie": movie} if movie else {})}
        self._start(protocol.new_job("verify", None, str(out), **params), out / ".jobs")

    @staticmethod
    def verification_text(rep: dict) -> tuple[str, str]:
        """(one-line summary for the status panel, full text for the dialog) of a verification report."""
        scope = rep.get("verification_scope")
        checks = rep.get("checks", [])
        failed = [c for c in checks if not c.get("passed")]
        counts = rep.get("counts", {})
        orig = counts.get("original_container")
        prods = {k: v for k, v in counts.items() if "pixels_checked" in v}
        pixels = sum(v["pixels_checked"] for v in prods.values())
        mism = sum(v["source_mismatches"] + v["coordinate_failures"] for v in prods.values())
        what = ("original PNG hashes, canonical reproduction and pixel checks" if counts.get("original_images") else
                "re-decoded the original movie, then the canonical checks" if scope == "original"
                else "saved canonical frames")
        lines = [f"Scope: {scope} ({what})", f"Status: {rep.get('status')}",
                 f"Checks: {len(checks) - len(failed)} passed, {len(failed)} failed"]
        if orig:
            lines.append(f"Original movie: {orig['frames_reproduced']} of {orig['selected_frames']} selected frames reproduce "
                         f"their canonical rasters" + (" (no decoder drift)" if not orig["drifting_frames"]
                                                       else f"; {orig['drifting_frames']} drift"))
        if counts.get("original_images"):
            images = counts["original_images"]
            lines.append(f"Original PNGs: {images['files']} files checked; {images['selected_reproduced']} selected rasters reproduced.")
        lines.append(f"Pixels: {pixels:,} valid output pixels checked in {len(prods)} products, {mism} mismatches")
        if rep.get("incomplete"):
            lines.append("Incomplete: a required check could not be completed, so this is not a pass.")
        for c in failed[:6]:
            why = c.get("reason") or c.get("error") or ""
            lines.append(f"Failed: {c['check']}" + (f" — {why}" if why else ""))
        lines += ["", str(rep.get("claim", ""))]
        colour = "@iris-success@" if rep.get("passed") else "@iris-error@"
        summary = (f"<b>Verification ({scope} scope):</b> <span style='color:{colour}'>{escape(str(rep.get('status')))}</span> — "
                   f"{len(checks) - len(failed)}/{len(checks)} checks, {pixels:,} pixels"
                   + (f", {orig['frames_reproduced']}/{orig['selected_frames']} frames re-decoded" if orig else ""))
        return summary, "\n".join(lines)

    def _export(self) -> None:
        """ZIP written outside the run folder, then re-opened and checked member by member (worker job; IRIS-017)."""
        if not self.model:
            QMessageBox.information(self, "IRIS Fusion", "Open or create a run package first.")
            return
        if self.model.status.get("source_verification") != "passed":
            QMessageBox.warning(self, "Export", "This result is incomplete or contains changed files. "
                                "Run the analysis again before exporting.")
            return
        parent = self._active_archive.archive.parent if self._active_archive else Path(self.output_path)
        default = str(parent / f"{self.model.root.name}-{self.run_preferences.output_mode}.zip")
        path, _ = QFileDialog.getSaveFileName(self, "Export run package", default, "ZIP archive (*.zip)")
        if not path:
            return
        if Path(path).exists():
            QMessageBox.warning(self, "Export", "That file already exists; exports never overwrite files. Choose a new name.")
            return
        self.start_export(str(Path(path).resolve()))

    def start_export(self, zip_path: str) -> None:
        out = Path(self.output_path)
        self._start(protocol.new_job("export", None, str(out), run=str(self.model.root), zip=zip_path,
                                    output_mode=self.run_preferences.output_mode), out / ".jobs")

    def _on_event(self, ev: dict) -> None:
        kind = ev.get("event")
        if kind == "progress":
            done, total = ev.get("done"), ev.get("total")
            if self._mode == "enhance":  # also shown in the Adjust panel the job computes for (IRIS-038)
                self._job_progress = {"stage": ev.get("stage"), "done": done, "total": total}
                self._refresh_activity()
            line = f"{ev.get('stage')}" + (f" ({done}/{total})" if done is not None and total else "")
            if ev.get("step") and ev.get("overall") is not None:  # an Auto run: progress of the whole run (IRIS-035)
                self.stage.setText(f"Step {ev['step']} of {ev.get('steps')} · {ev.get('step_name', '')}")
                self.bar.setRange(0, 1000)
                self.bar.setValue(int(round(1000 * float(ev["overall"]))))
                self.stage_detail.setText(" · ".join(x for x in (line, elapsed_text(ev.get("elapsed_s"))) if x))
                self.stage_detail.setVisible(True)
                return
            self.stage.setText(line)
            self.stage_detail.setVisible(False)
            if done is not None and total:
                self.bar.setRange(0, int(total))
                self.bar.setValue(int(done))
            else:
                self.bar.setRange(0, 0)
        elif kind in ("log", "warning", "error"):
            if ev.get("code") == "recoverable_work":
                self._set_archive_status(ev.get("message", "Recoverable working results were retained."))
            self._log(f"{kind}: {ev.get('message') or ev.get('code')}")
            if ev.get("recovery_path"):
                self._set_archive_status("Archive not published. Recoverable working results: " + ev["recovery_path"])
            selection = ev.get("input_selection")
            if selection and self._analysis_job and ev.get("job_id") == self._analysis_job["job_id"]:
                images = selection.get("kind") == "image_set"
                key = "last_folder_images_sha256" if images else "last_folder_video_sha256"
                if images:
                    self.set_images(selection["image_paths"], from_folder=True)
                else:
                    self.set_input(selection["path"])
                self.preview_input()
                self.settings.setValue(key, selection["sha256"])
                self.settings.sync()
            if kind == "error":
                self._last_error = ev
                if self._analysis_job and self.input_edit.text().startswith("Selecting newest "):
                    images = self._analysis_job["params"].get("latest_images")
                    self.input_edit.setText("No ready PNG capture selected" if images else "No ready recording selected")
                    self.preview_label.setText(ev.get("message") or "The newest input could not be selected.")
        elif kind == "artifact" and ev.get("role") == "preview":
            self._show_preview(Path(ev["path"]), ev.get("ordinal"), ev.get("time_ms"), ev.get("rotation"))
            self._log(f"decoded canonical frame {ev.get('ordinal')}")
        elif kind == "artifact" and ev.get("role") == "run_package":
            self._log(f"run package: {ev['path']}")
            if self._mode == "analyze":  # P2.1: shown at once, verified; its processed fusion is built afterwards
                from iris_core.verification_reuse import from_publication_event

                receipt = from_publication_event(ev, self._analysis_job)
                self._early_package = ev["path"]
                current_preload = self._gds_preload_job is not None and self._gds_preload_job == ev.get("job_id")
                self.load_package(ev["path"], verification=receipt, preload=current_preload)
                self._log_shown_after_analyze()
                if ev.get("processed_pending") and self.model is not None:
                    self.proc_tab.show_empty(
                        "Preparing processed images… You can explore the other image tabs while this finishes.", False)
        elif kind == "result":
            self.last_result = ev
            self._got_result = True
            if (self._mode == "enhance" and ev.get("status") == "complete" and not ev.get("preview")
                    and self._active_archive is not None):
                self._active_archive.lease.modified()
                self._pending_archive_save = True
            if self._mode == "verify":
                rep = ev.get("verification", {})
                self.last_verification = rep
                summary, text = self.verification_text(rep)
                semantic_html(self.verify_label, summary)
                self.verify_label.setVisible(True)
                self._log(text.replace("\n\n", "\n").replace("\n", " | "))
                (QMessageBox.information if rep.get("passed") else QMessageBox.warning)(self, "Verification", text)
            elif self._mode == "enhance" and ev.get("views") is not None:  # processed fusion presets created
                if ev.get("status") == "complete":
                    self._log(f"processed fusion created: {', '.join(v['view_id'] for v in ev['views'])}")
                    if self.model:
                        self._load_processed()
                        self._base_scan = None
                        self.gds_tab.refresh_images()
                else:
                    QMessageBox.warning(self, "Processed fusion", self._operation_error("Could not create processed images."))
            elif self._mode == "enhance" and ev.get("preview"):
                self._proc_preview_ready(ev.get("view") or {})
            elif self._mode == "enhance" and self._proc_running_preview and ev.get("status") != "complete":
                k = (self._proc_preview or {}).get("tab")
                if k == PROCESSED or k in self.product_tabs:
                    self._adj_tab(k).adjust.set_status(
                        "Preview cancelled." if ev.get("status") == "cancelled" else
                        self._operation_error("Could not prepare the preview."), warning=True)
            elif self._mode == "enhance":
                view = ev.get("view") or {}
                k, self._save_target = self._save_target, None
                if ev.get("status") == "complete":
                    self._log(f"saved view {view.get('view_id')} ({view.get('class')}) with parent hash "
                              f"{view.get('parent', {}).get('sha256', '')[:12]}…")
                    if self.model:
                        self._view_saved(k, view)
                else:
                    QMessageBox.warning(self, "Save view", self._operation_error("Could not save this view."))
            elif self._mode == "export":
                rep = ev.get("export", {})
                self.last_export = rep
                if rep.get("passed"):
                    self._log(f"exported and re-checked {rep.get('checked')} files: {rep.get('zip')}")
                    if rep.get("mode"):
                        self._show_archive_location(rep["zip"], rep["mode"])
                    if not getattr(self, "_quiet", False):
                        QMessageBox.information(self, "Export", "Result exported.\n\n"
                                                "Use Open past result… in Run & Results to open it.")
                else:
                    QMessageBox.warning(self, "Export", f"Export failed its re-open check: {rep.get('problems')}")
            elif ev.get("package_zip"):
                if ev.get("live_package"):
                    self._accept_live_result(ev)
                else:
                    self.open_package_zip(ev["package_zip"])
            elif ev.get("package"):
                early, self._early_package = self._early_package, None
                if early != ev["package"]:
                    self.load_package(ev["package"])
                    self._log_shown_after_analyze()
                elif self.model is not None and Path(self.model.root) == Path(early):
                    self._load_processed()  # already shown: only its processed fusion is new
                    self._base_scan = None
                    self.gds_tab.refresh_images()
            elif ev.get("review_request"):
                # The worker is still exiting; a choice that starts a new run must wait until it has (one job at a time).
                self._pending_review = ev["review_request"]
            elif ev.get("status") == "failed":
                self._show_failure(ev)

    def _log_shown_after_analyze(self) -> None:
        """Log how long after pressing Analyze the run's package was shown (IRIS-037 timing, plan P0.6). The line is
        written once the event loop has drawn the images, so it measures what the operator waited for."""
        t0, self._analyze_t0 = self._analyze_t0, None
        if t0 is not None:
            QTimer.singleShot(0, lambda: self._log(f"timing: package shown {time.monotonic() - t0:.1f} s after Analyze"))

    def _operation_error(self, action: str) -> str:
        detail = (self._last_error or {}).get("message")
        return action + (f"\n\n{detail}" if detail else " Try again; if the problem persists, reopen the result.")

    def _show_failure(self, ev: dict) -> None:
        """A failed job is stated in the status panel and a dialog, not only in the log (r3 §6.3, §15.1)."""
        err = self._last_error or {}
        reason = ev.get("reason") or err.get("code") or "failed"
        message = err.get("message") or "Try again. If the problem persists, reselect the input and output folder."
        self._failure_shown = True
        shown = f" The tabs still show the previously opened package ({self.model.root.name})." if self.model else ""
        semantic_html(self.status_box,
                          f"<b>Last run:</b> <span style='color:@iris-error@'>failed</span> ({escape(str(reason))})<br>"
                          f"{escape(str(message))}<br>"
                                f"Nothing was published; the recording is unchanged.{shown}")
        if not getattr(self, "_quiet", False):
            QMessageBox.warning(self, "Run failed", f"{message}\n\nNothing was published; the recording is unchanged.")

    def _on_finished(self, code: int, kind: str) -> None:
        self._analysis_job = None
        if (self._mode == "analyze" and self._gds_target_run is None
                and not (self.last_result or {}).get("package_zip")):
            pending = self._gds_jobs.busy
            self._stop_gds_preload()
            if pending:
                self._set_gds_status("GDS loading stopped with the run.")
        self.run_btn.setEnabled(True)
        self.cancel_btn.setEnabled(self._archive_jobs.busy)
        self.bar.setVisible(False)
        self.stage_detail.setVisible(False)
        self.stage.setText({0: "Done", 1: "Failed — nothing was published", 2: "Needs review",
                            3: "Cancelled — no partial package was published", 4: "Job rejected"}.get(code, f"Ended ({code})"))
        if self._mode == "verify" and code in (0, 1) and self._got_result:
            self.stage.setText("Verification passed" if code == 0 else "Verification did not pass — see the report")
        self._log(f"worker finished: exit {code} ({kind})")
        if code not in (0, 2, 3) and not getattr(self, "_failure_shown", False) and not getattr(self, "_got_result", False):
            self._show_failure({"reason": f"worker exit {code} ({kind})"})  # crashed or failed to start: no result event
        pending, self._pending_review = self._pending_review, None
        if pending:
            self._review(pending)
        if self._proc_due:  # processing settings changed while a job ran: preview them now
            QTimer.singleShot(0, self._proc_live)
        QTimer.singleShot(0, self._refresh_activity)
        if self._pending_archive_save:
            self._pending_archive_save = False
            QTimer.singleShot(0, self._save_updated_archive)

    # -- targeted interventions (r3 §15.3; X10) --------------------------------------------------------------------------
    def _review(self, req: dict) -> None:
        if req.get("kind") == "scene_choice" and req.get("scenes"):
            a, b = req["scenes"][:2]
            unit = "images" if self.image_paths else "frames"
            shift = 1 if self.image_paths else 0
            box = QMessageBox(self)
            box.setWindowTitle("Targeted review: choose the scene")
            box.setText(f"{req.get('message')}\n\nScene A: {unit} {a[0] + shift}–{a[-1] + shift} ({len(a)} {unit})\n"
                        f"Scene B: {unit} {b[0] + shift}–{b[-1] + shift} ({len(b)} {unit})")
            ba = box.addButton("Fuse scene A", QMessageBox.ButtonRole.AcceptRole)
            bb = box.addButton("Fuse scene B", QMessageBox.ButtonRole.AcceptRole)
            box.addButton(QMessageBox.StandardButton.Cancel)
            box.exec()
            if box.clickedButton() in (ba, bb):
                keep = a if box.clickedButton() is ba else b
                other = b if keep is a else a
                self.start_analyze({"exclude": other})
        elif req.get("kind") == "insufficient_observations":
            from iris_core.review import CAPTURE_GUIDANCE

            best = req.get("best_frame")
            box = QMessageBox(self)
            box.setWindowTitle("Targeted review: too few useful observations")
            box.setText(req.get("message", "Too few useful observations."))
            label = (f"Best screened image: {best + 1} ({Path(self.image_paths[best]).name})"
                     if self.image_paths and best is not None else f"Best screened frame: {best}")
            box.setInformativeText((f"{label}.\n\n" if best is not None else "") + CAPTURE_GUIDANCE)
            show = box.addButton("Show the best frame", QMessageBox.ButtonRole.AcceptRole) if best is not None else None
            box.addButton(QMessageBox.StandardButton.Close)
            box.exec()
            if show is not None and box.clickedButton() is show:
                self.preview_input(frame_ordinal=int(best))
        else:
            QMessageBox.warning(self, "Targeted review", req.get("message", "Review required."))

    # -- results -----------------------------------------------------------------------------------------------------
    def _set_review_capabilities(self, compact: bool):
        limitation = VIEW_ONLY_HINT
        if self.advanced_panel is not None:
            self.advanced_panel.setEnabled(not compact)
            if compact:
                self.advanced_panel.hide()
        for tab in [*self.product_tabs.values(), self.proc_tab]:
            if compact:
                tab.adjust_btn.setChecked(False)
                tab.canvas._end_roi_drawing()
                tab.canvas.show_rect(None)
                tab.canvas.set_overlay("review", None, False)
            tab.adjust_btn.setEnabled(not compact and (tab is not self.proc_tab or bool(tab.records)) and not (
                tab is self.proc_tab and (tab.current() or {}).get("kind") == "saved_scan_base"))
            tab.adjust_btn.setToolTip(limitation if compact else "Adjust this image")
        self.proc_tab.create_btn.setEnabled(not compact)
        for button in (self.export_btn, self.adv_btn):
            button.setEnabled(not compact)
            button.setToolTip(limitation if compact else "")
        self.source_panel.setEnabled(not compact)
        self.source_panel.setToolTip(limitation if compact else "")
        self.status_box.setToolTip("")
        if compact:
            self._mark(None)
            self.source_panel.set_model(None)
            self.source_panel.info.setText(limitation)

    def _accept_live_result(self, event):
        from iris_core.package_archive import accept_live_archive
        from iris_core.verification_reuse import from_publication_event
        job = self._analysis_job
        lease = self._generation_leases.get(event.get("job_id"))
        if not job or not lease:
            self._set_archive_status("Live result was not accepted: no matching active job. Working results retained.")
            return
        self._set_archive_status("Checking saved ZIP; keeping the complete live result…")
        def operation(check, report):
            opened = accept_live_archive(lease, event, job, cancel_check=check)
            self._archives.append(opened)
            self._generation_leases.pop(job["job_id"], None)
            return opened
        def done(opened, error):
            self.cancel_btn.setEnabled(self.client.running)
            if error:
                self._set_archive_status(f"Live result could not be opened: {error}. Recoverable work: {lease.path}")
                return
            self.load_package(str(opened.root), verification=from_publication_event(event, job), preload=True)
            self._show_archive_location(opened.archive, opened.mode)
            self._load_archive_gds()
            self._log_shown_after_analyze()
        self._archive_jobs.submit(operation, done)

    def _pick_package_zip(self):
        if self.client.running:
            QMessageBox.information(self, "Worker busy", "Finish or cancel the current job before opening another package ZIP.")
            return
        path, _ = QFileDialog.getOpenFileName(self, "Open package ZIP", self.output_path, "IRIS packages (*.zip)")
        if path:
            self.open_package_zip(path)

    def _maintain_package_storage(self):
        from iris_core.package_storage import recoverable, sweep_archived
        def operation(check, report):
            count = sweep_archived()
            check()
            return count, recoverable()
        def done(result, error):
            if error:
                self._log(f"Managed storage could not be checked: {error}")
                return
            count, roots = result
            if count:
                self._log(f"Released {count} inactive, previously archived temporary package(s).")
            if roots:
                self._recoverable_roots = list(roots)
                self.recover_btn.show()
                text = "Recoverable working results (use Recover interrupted result):\n" + "\n".join(str(p) for p in roots)
                self._log(text)
                if not self.archive_label.text():
                    self._set_archive_status(text)
        self._storage_jobs.submit(operation, done)

    def _recover_result(self):
        from PySide6.QtWidgets import QInputDialog
        choices = [str(p) for p in self._recoverable_roots]
        if choices:
            path, accepted = QInputDialog.getItem(self, "Recover interrupted result", "App-owned working result",
                                                  choices, editable=False)
            if accepted:
                self.load_package(path)

    def open_package_zip(self, path: str):
        from iris_core.package_archive import open_archive
        self._set_archive_status("Checking package ZIP…")
        self.cancel_btn.setEnabled(True)

        def operation(check, report):
            opened = open_archive(path, cancel_check=check, progress=report)
            # Keep ownership even if the job is superseded before its UI callback.
            self._archives.append(opened)
            return opened

        def done(opened, error):
            self.cancel_btn.setEnabled(self.client.running)
            if error:
                self._set_archive_status(f"Package ZIP could not be opened: {error}. Original archive retained.")
                return
            if opened.mode == "compact":
                self._load_compact(opened.root)
            else:
                from iris_core.hashing import file_sha256
                from iris_core.verification_reuse import VerifiedPublication
                receipt = VerifiedPublication(opened.root, file_sha256(opened.root / "manifest.json"))
                self.load_package(str(opened.root), verification=receipt,
                                  preload=self._preloaded_gds is not None or self._gds_jobs.busy)
            self._active_archive = opened
            self._show_archive_location(opened.archive, opened.mode)
            self._gds_target_run = opened.root.resolve()
            self._load_archive_gds()
            self._log_shown_after_analyze()
        self._archive_jobs.submit(operation, done)

    def _load_compact(self, root):
        self.load_package(str(root), compact=True, preload=True)

    def _load_archive_gds(self):
        if not self.gds_path:
            return
        if self._preloaded_gds is not None:
            if self.gds_tab.reference is not self._preloaded_gds:
                self.gds_tab.accept_preloaded(self._preloaded_gds)
        elif not self._gds_jobs.busy:
            from iris_core.gds_inspection import load_reference
            path = self.gds_path
            def done(reference, error):
                if error:
                    self._set_gds_status(f"GDS not loaded: {error}. Archive review remains available.")
                else:
                    self._preloaded_gds = reference
                    self.gds_tab.accept_preloaded(reference)
                    self._set_gds_status("")
            self._gds_jobs.submit(lambda check, report: load_reference(path, cancel_check=check, progress=report), done)

    def _check_compact_integrity(self):
        if not self._compact_root:
            return
        from iris_core.review_package import verify_review
        root = self._compact_root
        def done(result, error):
            if self._compact_root != root:
                return
            self.verify_label.setText(f"Retained-file integrity failed: {error}" if error else
                                      "Retained-file integrity: passed. Full source verification remains unavailable.")
            self.verify_label.show()
        self._archive_jobs.submit(lambda check, report: verify_review(root, cancel_check=check), done)

    def _show_archive_location(self, path, mode):
        self._set_archive_status("")
        self.archive_label.setToolTip(str(path))
        self.archive_label.setAccessibleDescription(str(path))
        if self._active_archive and self._active_archive.live:
            self.archive_label.setToolTip(str(path) + "\nFull live review active; working data is temporary.")

    def _set_archive_status(self, text: str) -> None:
        self.archive_label.setText(text)
        self.archive_label.setVisible(bool(text))

    def _release_generation_storage(self):
        for lease in self._generation_leases.values():
            lease.release(discard=not (lease.path / "work").exists())
        self._generation_leases.clear()

    def _collect_archives(self):
        # Conservatively wait for *all* retired/current readers, including cancelled jobs.
        if (self.client.running or self.preview_client.running or any(l.busy() for l in self._live.values())
                or any(j.pending for j in (self._archive_jobs, self._gds_jobs, self._base_jobs, self.gds_tab.jobs))
                or self.gds_tab.memory.pending):
            return
        if self._analysis_job is None:
            self._release_generation_storage()
        for archive in list(self._archives):
            if archive is self._active_archive:
                continue
            archive.lease.release()  # unarchived edits remain recoverable
            self._archives.remove(archive)

    def _retain_scan_base(self, scan, image):
        from iris_core.image_bases import retain_saved_base
        if self._active_archive and self._active_archive.root == scan.root:
            self._active_archive.lease.modified()
        def done(record, error):
            if error:
                self._set_archive_status(f"Saved variant could not be added to the package: {error}. Working files retained.")
                return
            if self.model and self.model.root == scan.root:
                current = self.proc_tab.view_box.currentData()
                recipe = record["parameters"]["scan_base_recipe"]
                if current == "scan-base/" + recipe:
                    current = record["view_id"]
                self._load_processed(select=current)
                self.gds_tab.refresh_images()
            if self._active_archive and self._active_archive.root == scan.root:
                self._save_updated_archive()
        self._archive_jobs.submit(lambda check, report: retain_saved_base(scan, image), done)

    def _save_updated_archive(self):
        if self._active_archive is None:
            return
        if self.client.running:
            self._pending_archive_save = True
            return
        import uuid

        from iris_core.package_archive import publish_archive
        archive = self._active_archive
        target = archive.archive.with_name(archive.archive.stem + "-updated-" + uuid.uuid4().hex[:8] + ".zip")
        def operation(check, report):
            revision = archive.lease.revision
            result = publish_archive(archive.root, target, archive.mode, cancel_check=check, progress=report)
            archive.lease.archived(target, revision=revision)
            return result
        def done(result, error):
            if error:
                self._set_archive_status(f"Updated ZIP not published: {error}. Recoverable work: {archive.root}")
            else:
                archive.archive = target
                self._show_archive_location(target, archive.mode)
        self._archive_jobs.submit(operation, done)

    def load_package(self, path: str, *, verification=None, preload=False, compact=False) -> None:
        try:
            from .review_model import ReviewModel
            new_model = ReviewModel(path) if compact else RunModel(path)
        except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
            QMessageBox.critical(self, "IRIS Fusion", f"Cannot open package: {exc}")
            return
        self.model = new_model
        # A rerun may have read originals from an older extraction. Rebind the selection before that retired
        # lease is released, so the next Analyze action still has the identical pinned originals available.
        inp = new_model.manifest.get("input", {})
        if (self.image_paths and inp.get("kind") == "image_set"
                and any(a.root in Path(p).parents for a in self._archives for p in self.image_paths)
                and new_model.manifest["input"]["sha256"] == getattr(self, "_rerun_image_hash", None)):
            self.set_images([new_model.root / f["embedded_relpath"] for f in inp["files"]])
        self._compact_root = Path(path) if compact else None
        self._active_archive = next((a for a in self._archives if a.root == Path(path)), None)
        self.gds_tab.output_root = (self._active_archive.lease.path / "derived" if self._active_archive
                                    else Path(self.output_path) / "processed-images")
        self._set_review_capabilities(compact)
        m = self.model
        self._publication = verification
        if preload:
            self._gds_target_run = m.root.resolve()
        else:
            self._stop_gds_preload()
        outcome = {"complete": "Ready", "needs_review": "Partial result", "failed": "Could not finish"}.get(
            m.status.get("job_status"), "Result opened")
        if m.status.get("source_verification") != "passed":
            outcome = "Incomplete result"
        semantic_html(self.status_box,
            f"<b>{outcome}</b><br>{escape(breakable_path(m.root.name))}"
            + ("<br>View-only result" if compact else ""))
        dec = m.optional_json("decisions.json") or {}
        sel = m.optional_json("provenance/selection_report.json") or {}
        ref = dec.get("reference", {})
        roi = dec.get("roi", {})
        frames = sel.get("frames", [])
        times = {f.get("ordinal"): f.get("time_ms") for f in frames}
        image_set = m.manifest.get("input", {}).get("kind") == "image_set"
        unit = "images" if image_set else "frames"
        def number(o):
            return o + 1 if image_set else o
        scene = dec.get("scene") or []
        scene_txt = "not recorded"
        if scene:
            t0, t1 = times.get(scene[0]), times.get(scene[-1])
            scene_txt = (f"{unit} {number(scene[0])}–{number(scene[-1])} ({len(scene)} {unit}"
                         + (f", {t0 / 1000:.3f}–{t1 / 1000:.3f} s" if t0 is not None and t1 is not None else "") + ")")
        uc, applied = dec.get("user_constraints") or {}, dec.get("constraints_applied") or {}
        roi_how = ("operator ROI (recorded user adjustment)" if applied.get("roi")
                   else f"{roi.get('kind')} ({roi.get('confidence')})")
        ref_text = f"frame {ref.get('ordinal')}"
        if m.manifest.get("input", {}).get("kind") == "image_set" and ref.get("ordinal") is not None:
            ref_text = f"image {ref['ordinal'] + 1}: {m.manifest['input']['files'][ref['ordinal']]['filename']}"
        elif ref.get("time_ms") is not None:
            ref_text += f" @ {ref['time_ms'] / 1000:.2f} s"
        html = (f"<b>Scene:</b> {scene_txt}<br>"
                f"<b>Reference:</b> {escape(ref_text)}<br>"
                f"<b>ROI:</b> {escape(roi_how)} {roi.get('used')}<br>"
                f"<b>Sources:</b> {len(dec.get('selected_ordinals', []))} selected of {len(frames)} {unit}; "
                f"appearance groups {len({f.get('appearance_group') for f in frames if f.get('appearance_group') is not None})}")
        if uc:
            html += f"<br><b>Operator constraints (user_adjusted):</b> {escape(self.constraints_text(uc, applied))}"
        semantic_html(self.choices, html)
        if compact:
            self.roi_preview.clear()
        else:
            self._show_roi_preview(m, roi)
        semantic_html(self.verify_label, "")
        self.verify_label.setVisible(False)
        self.last_verification = None
        self._sync_consensus_modes(m)
        rot = m.display_rotation
        for c in ([t.canvas for t in self.product_tabs.values()]
                  + [self.diag_canvas, self.source_panel.canvas, self.proc_tab.canvas, self.map_canvas]):
            c.set_display_rotation(rot)
        for name, tab in self.product_tabs.items():
            if name not in m.products:
                tab.setEnabled(False)
                continue
            tab.setEnabled(True)
            self._badge(tab, self._badge_text(name), BADGE_SOURCE)
            tab.canvas.set_image(m.image(name), invalid=~m.valid_mask(name))
            b = m.boundaries(name)
            tab.overlay.setEnabled(b is not None)
            tab.canvas.set_overlay("bounds", overlay_qimage(b, (255, 200, 0, 180)) if b is not None else None, tab.overlay.isChecked())
            tab.canvas.fit()
        srm = m.root / "images/source_region_map.png"
        self.map_canvas.set_pixmap(QPixmap(str(srm)) if srm.is_file() else QPixmap())
        self.source_panel.set_model(None if compact else m)
        self._base_jobs.cancel()
        self._base_scan = None
        self.proc_tab.base_status.clear()
        self.gds_tab.set_run(m.root, verification=verification, reference=self._preloaded_gds if preload else None)
        if preload:
            if self._preloaded_gds is not None:
                self._set_gds_status("")
            elif not self.gds_tab.jobs.busy:
                self.gds_tab.load_run()
        if not compact:
            self._inspect_centre()
        self._show_diag()
        self._proc_timer.stop()  # a newly opened package starts unprocessed, with nothing pending
        self._proc_due.clear()
        self._proc_preview, self._save_target, self._lineage = None, None, {}
        for live in self._live.values():
            live.cancel()
        for name, tab in self.product_tabs.items():
            tab.view = tab.base = tab.wanted = None
            tab.shown, tab.origin = "", ""
            tab.unprocessed.setEnabled(False)
            if name in m.products:
                tab.adjust.processing.set_product(name)
                tab.adjust.clear()
                tab.adjust.set_status("Tick a step: the image updates as you change it.")
                self._refresh_views(name, select="")
        self.proc_tab.base = self.proc_tab.wanted = None
        self.proc_tab.origin = ""
        self._set_adjusted(PROCESSED, False)
        b = m.boundaries("best_region") if "best_region" in m.products else None  # the composite's seams, for every view
        self.proc_tab.canvas.set_overlay("bounds", overlay_qimage(b, (255, 200, 0, 180)) if b is not None else None,
                                         self.proc_tab.bounds.isChecked())
        self.proc_tab.bounds.setEnabled(b is not None)
        self._load_processed(fit=True)
        self._set_review_capabilities(compact)
        self._refresh_inspector()
        self._log(f"opened {m.root}")

    @staticmethod
    def constraints_text(uc: dict, applied: dict) -> str:
        parts = []
        if applied.get("excluded"):
            parts.append(f"excluded frames {applied['excluded']}")
        if "time_interval_ms" in uc:
            a, b = uc["time_interval_ms"]
            n = len(applied.get("outside_time_interval", []))
            parts.append(f"time interval {a / 1000:.3f}–{b / 1000:.3f} s ({n} frame{'' if n == 1 else 's'} outside)")
        if "reference" in applied:
            parts.append(f"preferred reference frame {applied['reference']}")
        if applied.get("roi"):
            parts.append(f"ROI {applied['roi']['rect']} in the raster of frame {applied['roi']['frame']}")
        return "; ".join(parts) or "none applied"

    def _show_roi_preview(self, m: RunModel, roi: dict) -> None:
        """ROI preview for the Automatic-choices card (r3 §15.1): the reference frame as a display thumbnail with the
        ROI (yellow) and the output field (cyan, dashed). Display only; never saved and never a product."""
        rect = roi.get("re_expressed_in_reference_raster") or roi.get("used")
        slot = m.registration.get("reference_slot")
        if rect is None or slot is None or int(slot) not in m.frames:
            self.roi_preview.clear()
            return
        frame = m.source_frame(int(slot))
        width = 320
        s = width / frame.shape[1]
        thumb = gray_qimage(frame).scaledToWidth(width, Qt.TransformationMode.SmoothTransformation)
        thumb = thumb.convertToFormat(QImage.Format.Format_RGB32)
        p = QPainter(thumb)
        x0, y0, x1, y1 = rect
        shade = QColor(255, 60, 60, 70) if roi.get("review_suggested") else QColor(0, 0, 0, 90)
        outside = [QRectF(0, 0, thumb.width(), y0 * s), QRectF(0, y1 * s, thumb.width(), thumb.height() - y1 * s),
                   QRectF(0, y0 * s, x0 * s, (y1 - y0) * s), QRectF(x1 * s, y0 * s, thumb.width() - x1 * s, (y1 - y0) * s)]
        for r in outside:  # r3 §8.2: what the crop excludes is visible (red when the ROI is uncertain)
            p.fillRect(r, shade)
        p.setPen(QPen(QColor(255, 210, 0), 2))
        p.drawRect(QRectF(x0 * s, y0 * s, (x1 - x0) * s, (y1 - y0) * s))
        g = m.geometry
        p.setPen(QPen(QColor(0, 200, 255), 1, Qt.PenStyle.DashLine))
        p.drawRect(QRectF(g["origin_x"] * s, g["origin_y"] * s, g["width"] * s, g["height"] * s))
        p.end()
        self.roi_preview.setPixmap(QPixmap.fromImage(thumb.transformed(QTransform().rotate(m.display_rotation))))
        self.roi_preview.setToolTip(f"ROI preview: reference frame {m.frames[int(slot)]['decoded_ordinal']} (display thumbnail). "
                                    f"Yellow: ROI {list(rect)}; cyan: output field {g['width']}×{g['height']} at "
                                    f"({g['origin_x']}, {g['origin_y']}); shaded: excluded by the crop"
                                    + (" (uncertain ROI: review suggested)." if roi.get("review_suggested") else "."))

    def _inspect_centre(self) -> None:
        """Start the pixel inspector on the valid pixel nearest the centre of the best-region composite, so the panel
        shows what it does before the first click (owner feedback, 2026-10-06)."""
        m = self.model
        self._mark(None)
        name = "best_region" if "best_region" in m.products else next(iter(m.products), None)
        if name is None:
            return
        sm = m.slot_map(name)
        y, x = sm.shape[0] // 2, sm.shape[1] // 2
        if sm[y, x] == 65535:
            ys, xs = np.nonzero(sm != 65535)
            if not len(ys):
                return
            i = int(np.argmin((ys - y) ** 2 + (xs - x) ** 2))
            y, x = int(ys[i]), int(xs[i])
        self.source_panel.show_lookup(m.lookup(name, x, y), (x, y),
                                      note="Showing the centre of the image. Click any pixel in an image tab to inspect it.")
        self._mark(x, y)

    def _output_canvases(self) -> list[InspectionCanvas]:
        """The canvases that show the output field, all in its coordinates (one convention, r3 §15.2)."""
        return [t.canvas for t in self.product_tabs.values()] + [self.proc_tab.canvas, self.diag_canvas]

    def _mark(self, x: int | None, y: int | None = None) -> None:
        """Mark the selected pixel on every output canvas, with the square the inspector's original-frame view shows
        (owner feedback round 3: a click must show which pixel is selected)."""
        g = self.model.geometry if self.model else None
        inside = (g is not None and x is not None and y is not None
                  and 0 <= x < int(g["width"]) and 0 <= y < int(g["height"]))
        for c in self._output_canvases():
            c.set_marker(x if inside else None, y, area=CONTEXT_RADIUS)

    def _show_diag(self) -> None:
        spec = BY_PATH[self.diag_box.currentData()]
        self.diag_description.setText(spec.guide)
        arr = self.model.map(spec.path) if self.model else None
        if arr is None:
            self.diag_canvas._base.setPixmap(QPixmap())
            self.diag_canvas.set_marker(None)
            self.diag_canvas.scene().setSceneRect(QRectF())
            self.diag_legend.show_map(spec, None)
            if not self.model:
                self.diag_legend.title.setText("Open a run package to view this map.")
            elif self.model.compact:
                self.diag_legend.title.setText("This detailed diagnostic map was omitted from the compact ZIP.")
            return
        display = render_diagnostic(spec, arr)
        rgb = display.rgb
        self.diag_legend.show_map(spec, display)
        self.diag_canvas._base.setPixmap(QPixmap.fromImage(rgb_qimage(rgb)))
        self.diag_canvas.scene().setSceneRect(0, 0, rgb.shape[1], rgb.shape[0])
        self.diag_canvas.request_fit()

    def _clicked(self, product: str, x: int, y: int, note: bool = True) -> None:
        """The inspector reports the unchanged primary sample under a click; ``note`` adds that the tab displays a
        processed view (the Processed fusion tab adds its own line)."""
        if self.model and product in self.model.products:
            self._mark(x, y)
            if self.model.compact:
                self.source_panel.info.setText(VIEW_ONLY_HINT)
                return
            self.source_panel.show_lookup(self.model.lookup(product, x, y), (x, y))
            if note and self.product_tabs[product].view is not None:
                semantic_html(self.source_panel.info, "<p>Displayed: processed viewing aid. Original source values below.</p>"
                              + self.source_panel.info._iris_html)

    # -- Adjust panels: processing and display steps in every image tab (r3 §14, §15.2; [r3-D4]) ------------------------
    def _wire_adjust(self, k: str, tab) -> None:
        tab.adjust.changed.connect(lambda k=k: self._adj_changed(k))
        tab.adjust.save_btn.clicked.connect(lambda _=False, k=k: self._adj_save(k))
        tab.adjust.reset_btn.clicked.connect(lambda _=False, k=k: self._adj_reset(k))

    def _adj_tab(self, k: str):
        return self.proc_tab if k == PROCESSED else self.product_tabs[k]

    @staticmethod
    def _adj_product(k: str) -> str:
        return "best_region" if k == PROCESSED else k

    def _live_for(self, k: str):
        from .viewing_aid import LiveRender

        if k not in self._live:
            self._live[k] = LiveRender(self)
        return self._live[k]

    @staticmethod
    def _same(a: dict | None, b: dict | None) -> bool:
        """Two views' settings are the same (canonical form, as the core records them)."""
        from .viewing_aid import canonical

        try:
            return a is not None and b is not None and canonical(a) == canonical(b)
        except Exception:  # noqa: BLE001 - an unreadable record is never the same
            return False

    @staticmethod
    def _badge(tab, text: str, style: str, tooltip: str = "") -> None:
        from .processed_tab import ProcessedTab

        if isinstance(tab, ProcessedTab) and style == BADGE_DERIVED:
            tooltip = f"{text}\n{tooltip}".strip()
            text = "Processed" + (" · " + text.split(" · ", 1)[1] if " · " in text else "")
        badge(tab.badge, text, style, tooltip)
        tab.badge.setVisible(bool(text))
        tab.label = (text, style)

    def _saved_views(self, k: str) -> list[dict]:
        """The saved views under a tab's View. The Processed fusion tab lists the presets, then the processed views of
        the composite; another image tab lists its own views (the composite tab: its viewing aids)."""
        from iris_core.image_bases import records
        from iris_core.processing import SCHEMA, list_views

        root = self.model.root
        if k == PROCESSED:
            found = (records(root)
                    + [r for r in list_views(root) if r.get("kind") == "processed"
                       and r.get("parent", {}).get("product") == "best_region"])
            return [r for r in found if not self.model.compact or r.get("output", {}).get("path") in self.model.images]
        return [r for r in list_views(root) if r.get("parent", {}).get("product") == k
                and not (k == "best_region" and r.get("schema") == SCHEMA)]

    def _refresh_views(self, k: str, select: str | None = None) -> None:
        """Fill an image tab's View list without showing anything; keeps the choice unless ``select`` is given."""
        from iris_core.processing import shown_label

        from .viewing_aid import view_name

        tab = self.product_tabs[k]
        box = tab.view_box
        keep = box.currentData() if select is None else select
        tab.records = {r["view_id"]: r for r in self._saved_views(k)}
        box.blockSignals(True)
        box.clear()
        box.addItem("Unchanged", "")
        for vid, rec in tab.records.items():
            box.addItem(view_name(rec), vid)
            box.setItemData(box.count() - 1, shown_label(rec.get("label", "")), Qt.ItemDataRole.ToolTipRole)
        if keep == ADJUSTED:
            box.addItem("Adjusted — not saved", ADJUSTED)
        box.setCurrentIndex(max(0, box.findData(keep)))
        box.blockSignals(False)

    def _set_adjusted(self, k: str, on: bool, select: str | None = None) -> None:
        """While the image follows the Adjust settings, View says "Adjusted — not saved"; otherwise it shows ``select``."""
        box = self._adj_tab(k).view_box
        box.blockSignals(True)
        i = box.findData(ADJUSTED)
        if on and i < 0:
            box.addItem("Adjusted — not saved", ADJUSTED)
        elif not on and i >= 0:
            box.removeItem(i)
        if on:
            box.setCurrentIndex(box.findData(ADJUSTED))
        elif select is not None:
            box.setCurrentIndex(max(0, box.findData(select)))
        box.blockSignals(False)

    def _stop_previews(self, k: str) -> None:
        """Nothing still on its way may replace what the tab is about to show."""
        QTimer.singleShot(0, self._refresh_activity)
        if k in self._live:
            self._live[k].cancel()
        if k in self._proc_due:
            self._proc_due.remove(k)
        if not self._proc_due:
            self._proc_timer.stop()
        self._adj_tab(k).wanted = None

    def _display(self, k: str, img: np.ndarray, label: str, status: str, shown: str, warning: bool = False,
                 tooltip: str = "", maps=None, badge_tip: str = "") -> None:
        """Show a processed result in its tab, labelled as processed (r3 §14.3, I12)."""
        tab, name = self._adj_tab(k), self._adj_product(k)
        valid = self.model.valid_mask(name)
        tab.view, tab.shown = img, shown
        tab.canvas.set_image(img, invalid=~valid)
        self._badge(tab, label, BADGE_DERIVED, badge_tip)
        if k == PROCESSED:
            tab.image = img
            tab.frames, tab.blend_map = maps or (None, None)
            tab.canvas.set_overlay("blend", overlay_qimage(tab.blend_map, (0, 200, 255, 150))
                                   if tab.blend_map is not None else None, tab.blend.isChecked())
            tab.blend.setEnabled(tab.blend_map is not None)
        else:
            tab.unprocessed.setEnabled(True)
        tab.adjust.set_status(status, warning, tooltip)
        self._refresh_inspector()

    def _show_unchanged(self, k: str) -> None:
        """The tab's image with no step: its product (in the Processed fusion tab, the composite)."""
        tab, name = self._adj_tab(k), self._adj_product(k)
        tab.wanted = None
        img = self.model.image(name)
        tab.canvas.set_image(img, invalid=~self.model.valid_mask(name))
        tab.view = None
        if k == PROCESSED:
            tab.shown = "unchanged"
            tab.image, tab.frames, tab.blend_map = img, None, None
            tab.canvas.set_overlay("blend", None, False)
            tab.blend.setEnabled(False)
            self._badge(tab, "Best-region composite (unchanged source pixels) — no step ticked", BADGE_SOURCE)
        else:
            tab.shown = ""
            tab.unprocessed.setEnabled(False)
            self._badge(tab, self._badge_text(name), BADGE_SOURCE)
        tab.adjust.set_status("Tick a step: the image updates as you change it.")
        self._refresh_inspector()

    def _show_saved(self, k: str, rec: dict) -> None:
        """Show a saved view under its label. Its parent files are checked once; only a failure is shown."""
        from iris_core.hashing import file_sha256
        from iris_core.imageio import read_png
        from iris_core.processing import SCHEMA, shown_label

        from .processed_tab import details
        from .viewing_aid import steps_text

        tab = self._adj_tab(k)
        tab.wanted = None
        root, vid = self.model.root, rec.get("view_id", "")
        label = shown_label(rec.get("label") or "Processed viewing aid")
        if k == PROCESSED and rec.get("preset") == "strong":
            label = "Noise & Seam Cleanup • scan-only processed image"
        if self.model.compact:
            pixels, maps = self.model.saved_view(rec)
            self._display(k, pixels, label, "Saved image.",
                          f"saved {vid}", maps=maps, badge_tip=VIEW_ONLY_HINT)
            return
        if vid not in self._lineage:  # the verifier checks the same (r3 §14.5)
            parents = rec.get("parents") or [rec.get("parent", {})]
            self._lineage[vid] = all((root / q.get("path", "")).is_file() and file_sha256(root / q["path"]) == q.get("sha256")
                                     for q in parents)
        out_path = root / rec.get("output", {}).get("path", "")
        if not out_path.is_file():
            tab.adjust.set_status("This saved image is missing. Reopen the result or create a new view.", warning=True)
            return
        outs = rec.get("outputs") or {}
        maps = (read_png(root / outs["frames_averaged"]["path"]) if "frames_averaged" in outs else None,
                read_png(root / outs["blend"]["path"]) > 0 if "blend" in outs else None)
        ops = steps_text(rec.get("operation_order", []))
        tip = details(rec) if rec.get("schema") == SCHEMA else f"Viewing aid: {ops}. Original pixel values remain available."
        self._display(k, read_png(out_path), label, f"Saved view: {ops}.", f"saved {vid}", maps=maps, badge_tip=tip)
        if not self._lineage[vid]:
            warn = "The source files changed. Reopen the original result to use this saved view."
            self._badge(tab, f"{label} · ⚠ {warn}", BADGE_PROBLEM, tip)
            tab.adjust.set_status(warn, warning=True)

    def _view_chosen(self, k: str) -> None:
        """A choice under View: the unchanged image or a saved view; the Adjust panel then shows its settings (in the
        Processed fusion tab, the chosen preset's: left unchanged, the image is that view)."""
        from .viewing_aid import view_name

        if not self.model or (k != PROCESSED and k not in self.product_tabs):
            return
        tab = self._adj_tab(k)
        vid = tab.view_box.currentData()
        if vid == ADJUSTED:
            return
        self._stop_previews(k)
        if k == PROCESSED:
            self._base_jobs.cancel()
            tab.base_status.clear()
            tab.adjust_btn.setEnabled(True)
        self._set_adjusted(k, False)
        tab.origin = vid or ""
        rec = tab.records.get(tab.origin)
        if self.model.compact:
            tab.adjust_btn.setChecked(False)
            tab.adjust_btn.setEnabled(False)
            tab.adjust_btn.setToolTip(VIEW_ONLY_HINT)
            if rec is None:
                self._show_unchanged(k)
            else:
                self._show_saved(k, rec)
            return
        if rec is None:
            tab.adjust.clear()
            tab.adjust.start.setText("")
            self._show_unchanged(k)
            return
        if k == PROCESSED and rec.get("kind") == "scan_base":
            self._show_scan_base(rec)
            return
        if rec.get("kind") == "saved_scan_base":
            tab.adjust_btn.setChecked(False)
            tab.adjust_btn.setEnabled(False)
            self._show_saved(k, rec)
            tab.base_status.setText("Ready · saved image")
            return
        exact = tab.adjust.set_values(rec.get("parameters") or {})
        tab.adjust.start.setText(f"Based on: {view_name(rec)}. Change a setting to preview it; Reset restores this view.")
        self._show_saved(k, rec)
        if not exact:
            tab.adjust.set_status("This view was made with settings the panel cannot show exactly (for example from the "
                                  "command line); a change starts from the closest values shown.", warning=True)

    def _adj_changed(self, k: str) -> None:
        """A step or setting changed: preview it after a short pause, with no button to press. Display steps are
        computed off the GUI thread; processing steps by the worker, one job at a time. A display change on a processed
        preview is computed from its stored image before the display steps, so it is instant ([r3-D4])."""
        from iris_core.processing import ProcessParams, display_on_base

        from .viewing_aid import processing_part, render_preview

        tab, name = self._adj_tab(k), self._adj_product(k)
        if not self.model or self.model.compact or name not in self.model.products:
            return
        QTimer.singleShot(0, self._refresh_activity)  # whatever this change starts shows in the panel's activity line
        panel = tab.adjust
        params = panel.params()
        origin = tab.records.get(tab.origin)
        if origin is not None and self._same(params, origin.get("parameters")):  # back to the chosen view's settings
            self._stop_previews(k)
            self._set_adjusted(k, False, select=tab.origin)
            self._show_saved(k, origin)
            return
        if not panel.any():  # nothing ticked: the unchanged image (in the Processed fusion tab, the composite)
            self._stop_previews(k)
            if k == PROCESSED:
                self._set_adjusted(k, True)
            else:
                self._set_adjusted(k, False, select="")
                tab.origin = ""
            self._show_unchanged(k)
            return
        self._set_adjusted(k, True)
        live = self._live_for(k)
        if panel.processing_on():
            live.cancel()
            tab.wanted = params
            if tab.base is not None and tab.base["processing"] == processing_part(params):
                if k in self._proc_due:
                    self._proc_due.remove(k)
                panel.set_status("Updating the preview…")
                live.request(display_on_base, (self.model.root, name, tab.base["array"],
                                               ProcessParams.from_json(params).view()),
                             lambda result, error, k=k, p=params: self._base_done(k, p, result, error))
            else:
                panel.set_status("Updating the preview in the background…")
                if k not in self._proc_due:
                    self._proc_due.append(k)
                self._proc_timer.start()
            return
        if k in self._proc_due:
            self._proc_due.remove(k)
        tab.wanted = None
        panel.set_status("Updating the preview…")
        live.request(render_preview, (self.model.root, name, panel.view_params()),
                     lambda result, error, k=k: self._live_done(k, result, error))

    def _live_done(self, k: str, result, error) -> None:
        from .viewing_aid import steps_text

        if not self.model or (k != PROCESSED and k not in self.product_tabs):
            return
        tab = self._adj_tab(k)
        if error is not None:
            tab.adjust.set_status(f"No preview: {error}", warning=True)
            return
        out, _valid, st, policy = result
        ops = steps_text(st["operations_applied"])
        warn = clip_text(st["clipped_fraction_added"], True) if st["clip_warning"] else ""
        sup = (f"Sharpening is reduced within {policy['suppression_distance_px']} px of "
               f"{', '.join(policy['transitions']) or 'invalid pixels'}." if "unsharp" in st["operations_applied"] else "")
        self._display(k, out, "Processed viewing aid" + (f" · {warn}" if warn else ""),
                      f"Preview, not saved: {ops} · " + clip_text(st["clipped_fraction_added"], st["clip_warning"]),
                      "preview", warning=st["clip_warning"], tooltip=f"Order: {ops}. {sup}".strip())
        self._log(f"viewing aid preview on {self._adj_product(k)}: {ops}")

    def _base_done(self, k: str, params: dict, result, error) -> None:
        """A display change on a processed preview, computed from its stored image before the display steps."""
        from iris_core.processing import ProcessParams, view_label

        from .viewing_aid import steps_text

        if not self.model or (k != PROCESSED and k not in self.product_tabs):
            return
        tab = self._adj_tab(k)
        if error is not None:
            tab.adjust.set_status(f"No preview: {error}", warning=True)
            return
        out, st = result
        stages = ProcessParams.from_json(params).stages()
        ops = steps_text(stages)
        self._display(k, out, view_label(stages), f"Preview, not saved: {ops} · mean change "
                      f"{st['mean_abs_change_dn']:.1f} DN · " + clip_text(st["clipped_fraction_added"], st["clip_warning"]),
                      "processed preview", warning=st["clip_warning"], tooltip=f"Order: {ops}.",
                      maps=tab.base["maps"] if tab.base else None)

    def _proc_live(self) -> None:
        """Processing settings changed: preview them in the worker, one job at a time; tabs changed meanwhile follow."""
        from .viewing_aid import processing_part

        while self._proc_due and self.model:
            if self.client.running:
                for k in self._proc_due:
                    self._adj_tab(k).adjust.set_status("The preview starts when the running job ends…")
                return
            k = self._proc_due.pop(0)
            tab = self._adj_tab(k) if k == PROCESSED or k in self.product_tabs else None
            if tab is None or tab.wanted is None:
                continue
            if tab.base is not None and tab.base["processing"] == processing_part(tab.wanted):
                continue  # only display settings changed meanwhile: the stored preview image serves them, no job needed
            self._proc_start(k, preview=True)
            return

    def _proc_start(self, k: str, preview: bool) -> None:
        """Processing steps run in the worker: a preview into an app-owned temporary folder (keeping the image before the
        display steps), or a save into the package (adopting the previewed files when nothing changed since)."""
        from iris_core.enhance import EnhanceError
        from iris_core.processing import ProcessParams

        tab, name = self._adj_tab(k), self._adj_product(k)
        proc = tab.adjust.params()
        try:
            ProcessParams.from_json(proc).validate(name)
        except EnhanceError as exc:
            if preview:  # live: said in the status line, not in a dialog
                tab.adjust.set_status(f"No preview: {exc}", warning=True)
            else:
                QMessageBox.warning(self, "Adjust", str(exc))
            return
        out = Path(self.output_path)
        last = self._proc_preview
        if (not preview and last and last["tab"] == k and last.get("view_id") and self._same(last["params"], proc)
                and Path(last["dir"]).is_dir()):
            job = protocol.new_job("enhance", None, str(out), run=str(self.model.root), product=name,
                                   adopt={"staged_root": last["dir"], "view_id": last["view_id"]})
        elif preview:
            for d in self._proc_previews:  # earlier processed previews are no longer shown (their images are in memory)
                shutil.rmtree(d, ignore_errors=True)
            d = Path(tempfile.mkdtemp(prefix="iris-processed-preview-"))
            self._proc_previews = [d]
            self._proc_preview = {"dir": str(d), "view_id": None, "product": name, "params": proc, "tab": k,
                                  "run": str(self.model.root)}
            job = protocol.new_job("enhance", None, str(out), run=str(self.model.root), product=name, processing=proc,
                                   preview_dir=str(d))
        else:
            job = protocol.new_job("enhance", None, str(out), run=str(self.model.root), product=name, processing=proc)
        tab.adjust.set_status("Updating the preview in the background…" if preview else
                              "Saving the processed view in the background…")
        if not preview:
            self._save_target = k
        self._start(job, out / ".jobs")
        self._proc_running_preview = preview  # how the job's result is reported (a preview never says "not saved")
        self._refresh_activity()

    def _proc_preview_ready(self, view: dict) -> None:
        from iris_core.imageio import read_png
        from iris_core.processing import ProcessParams, display_on_base, shown_label

        from .processed_tab import details
        from .viewing_aid import processing_part, steps_text

        last = self._proc_preview
        if not view or not last or not self.model or last.get("run") != str(self.model.root):
            return
        last["view_id"] = vid = view.get("view_id")
        k = last["tab"]
        if k != PROCESSED and k not in self.product_tabs:
            return
        tab, name = self._adj_tab(k), self._adj_product(k)
        d = Path(last["dir"])
        outs = view.get("outputs") or {}
        maps = (read_png(d / outs["frames_averaged"]["path"]) if "frames_averaged" in outs else None,
                read_png(d / outs["blend"]["path"]) > 0 if "blend" in outs else None)
        base = d / "views" / f"{vid}.base.npy"
        if base.is_file():  # kept in memory: later display changes need no worker job
            tab.base = {"processing": processing_part(last["params"]), "array": np.load(base, allow_pickle=False),
                        "maps": maps}
        wanted = tab.wanted
        if wanted is None or processing_part(wanted) != processing_part(last["params"]):
            return  # the settings moved on: a newer preview is due, or the tab shows something else
        if not self._same(wanted, last["params"]) and tab.base is not None:  # display changed while the worker ran
            self._live_for(k).request(display_on_base, (self.model.root, name, tab.base["array"],
                                                        ProcessParams.from_json(wanted).view()),
                                      lambda result, error, k=k, p=wanted: self._base_done(k, p, result, error))
            return
        st = view.get("statistics", {})
        dec = view.get("deconvolution") or {}
        ops = steps_text(view.get("operation_order", []))
        text = (f"Preview, not saved: {ops} · mean change {st.get('mean_abs_change_dn', 0):.1f} DN · "
                + clip_text(st.get("clipped_fraction_added", 0), bool(st.get("clip_warning"))))
        if k in self._proc_due or self._proc_timer.isActive():
            text += " Updating to your latest settings…"
        self._display(k, read_png(d / view["output"]["path"]), shown_label(view.get("label") or "Processed view"), text,
                      "processed preview", warning=bool(st.get("clip_warning")),
                      tooltip=f"Order: {ops}." + (f" Deblurring radius {dec['sigma_px']:.2f} px ({dec['sigma_source']})."
                                                  if dec else ""), maps=maps, badge_tip=details(view))

    def _adj_save(self, k: str) -> None:
        """Save what the tab shows: a processed view (adopting the previewed files when nothing changed since the
        preview), or a viewing aid."""
        tab = self._adj_tab(k)
        if not self.model or self.model.compact or not tab.adjust.any():
            return
        if self.client.running:  # one job at a time (r3 §17.3): said here, not in a dialog
            tab.adjust.set_status("Another job is running (it may be a preview); click Save view again when it has "
                                  "finished.", warning=True)
            return
        if tab.adjust.processing_on():
            self._proc_start(k, preview=False)
            return
        tab.adjust.set_status("Saving the view in the background…")
        self._save_target = k
        self._save_view(self._adj_product(k), tab.adjust.view_params())

    def _view_saved(self, k: str | None, view: dict) -> None:
        """List a saved view under View in its tab and show it there, or say which tab lists it."""
        from iris_core.processing import SCHEMA

        product = view.get("parent", {}).get("product")
        dest = PROCESSED if product == "best_region" and view.get("schema") == SCHEMA else product
        if dest == PROCESSED:
            self._load_processed(select=view.get("view_id") if k == PROCESSED else None)
        elif dest in self.product_tabs:
            self._refresh_views(dest, select=view.get("view_id") if dest == k else None)
            if dest == k:
                self._view_chosen(k)
        if k is None or (k != PROCESSED and k not in self.product_tabs):
            return
        if dest == k:
            self._adj_tab(k).adjust.set_status("Saved: listed under View.")
        else:
            title = product_title(self.model.products, dest) if dest in self.product_tabs else "Processed fusion"
            self._adj_tab(k).adjust.set_status(f"Saved: listed under View in the {title} tab.")

    def _adj_reset(self, k: str) -> None:
        """An image tab: untick every step and show the unchanged image (r3 §14.1). The Processed fusion tab: back to the
        values of the view chosen under View."""
        tab = self._adj_tab(k)
        self._stop_previews(k)
        if k == PROCESSED and tab.records:
            self._set_adjusted(k, False, select=tab.origin or next(iter(tab.records)))
            self._view_chosen(k)
            return
        tab.adjust.clear()
        self._set_adjusted(k, False, select="")
        tab.origin = ""
        if self.model and self._adj_product(k) in self.model.products:
            self._show_unchanged(k)

    def _adjust_job(self) -> tuple[str, str] | None:
        """(tab, "preview" or "save") of the running worker job when it computes for an Adjust panel, else None."""
        if not self.client.running or self._mode != "enhance":
            return None
        if self._proc_running_preview:
            k = (self._proc_preview or {}).get("tab")
            return (k, "preview") if k else None
        return (self._save_target, "save") if self._save_target else None

    def _refresh_activity(self) -> None:
        """The activity line of every Adjust panel (owner request 2026-10-08, IRIS-038): the worker job computing for
        the panel, with its step, a bar of its units and the elapsed time; a processing preview waiting for its turn;
        or a display preview being computed. Refreshed every 200 ms while one is shown; hidden when nothing runs."""
        job = self._adjust_job()
        active = False
        for k, tab in [(PROCESSED, self.proc_tab), *self.product_tabs.items()]:
            live = self._live.get(k)
            if job is not None and job[0] == k:
                p = self._job_progress or {}
                stage = str(p.get("stage") or "").removeprefix("processing: ")
                what = "Saving the view" if job[1] == "save" else "Processing in the background"
                text = f"{what}: {stage[:1].upper()}{stage[1:]}" if stage else f"{what}…"
                elapsed = elapsed_text(time.monotonic() - self._job_t0) if self._job_t0 is not None else ""
                tab.adjust.show_activity(" · ".join(x for x in (text, elapsed) if x), p.get("done"), p.get("total"))
            elif k in self._proc_due:
                tab.adjust.show_activity("Processing waits for the running job to finish…" if self.client.running
                                         else "Processing starts in a moment…")
            elif live is not None and live.busy():
                tab.adjust.show_activity("Updating the preview…")
            else:
                tab.adjust.hide_activity()
                continue
            active = True
        if active and not self._activity_timer.isActive():
            self._activity_timer.start()
        elif not active:
            self._activity_timer.stop()

    def _hold_unprocessed(self, name: str, down: bool) -> None:
        tab = self.product_tabs[name]
        if tab.view is None or not self.model:
            return
        tab.canvas._base.setPixmap(QPixmap.fromImage(gray_qimage(self.model.image(name) if down else tab.view)))
        host = self.tabs.currentWidget()
        if getattr(host, "current_panel", host) is tab and self.source_panel.xy is not None:
            self._clicked(name, *self.source_panel.xy, note=not down)

    def _save_view(self, name: str, params) -> None:
        """Save a viewing aid (display steps only) of one product through the worker."""
        out = Path(self.output_path)
        self._proc_running_preview = False  # its result is a save, whatever ran before
        self._start(protocol.new_job("enhance", None, str(out), run=str(self.model.root), product=name, gamma=params.gamma,
                                     clahe=params.clahe, unsharp=params.unsharp, advanced=params.advanced), out / ".jobs")

    # -- processed derivative tier (r3 §14.5 [r3-D2]) ---------------------------------------------------------------------
    def _load_processed(self, select: str | None = None, fit: bool = False) -> None:
        """The Processed fusion tab: the presets and the saved processed views of the composite, or an offer to create
        the presets (packages made before this feature)."""
        m, tab = self.model, self.proc_tab
        if m is None:
            return
        recs = self._saved_views(PROCESSED) if "best_region" in m.products else []
        if not recs:
            ok = m.status.get("source_verification") == "passed" and "best_region" in m.products
            tab.show_empty(
                "No processed images yet. Create them to use Noise & Seam Cleanup, Contrast & Sharpen, "
                "and Contrast & Deblur." if ok else
                "Open a complete result with a Best-region composite to create processed images.", ok)
            return
        if select is not None:
            tab.origin = select
        elif tab.view_box.currentData() == ADJUSTED:  # a list refresh keeps an adjusted image on screen
            tab.set_records(recs)
            self._set_adjusted(PROCESSED, True)
            return
        tab.set_records(recs)
        self._view_chosen(PROCESSED)
        if fit:
            tab.canvas.fit()

    def _proc_hold(self, down: bool) -> None:
        tab = self.proc_tab
        if tab.image is None or not self.model:
            return
        tab.canvas._base.setPixmap(QPixmap.fromImage(gray_qimage(self.model.image("best_region") if down else tab.image)))
        if down:
            badge(tab.badge, "Best-region composite (unchanged source pixels) — shown while held", BADGE_SOURCE)
        else:
            badge(tab.badge, tab.label[0], tab.label[1])
        if self.tabs.currentWidget() is tab and self.source_panel.xy is not None:
            if down:
                self._clicked("best_region", *self.source_panel.xy, note=False)
            else:
                self._refresh_inspector()

    def _proc_clicked(self, x: int, y: int) -> None:
        """Show the displayed value above the composite's separate unchanged source-sample table."""
        self._clicked("best_region", x, y, note=False)
        tab = self.proc_tab
        img = tab.image
        if self.model and self.model.compact:
            return
        if img is None or tab.shown == "unchanged" or not (0 <= y < img.shape[0] and 0 <= x < img.shape[1]):
            return
        lk = self.model.lookup("best_region", x, y)
        if not lk.valid:
            return
        rec = tab.current()
        if rec and rec.get("kind") in ("scan_base", "saved_scan_base"):
            semantic_html(self.source_panel.info,
                f"<p><b>Processed value: {int(img[y, x])}</b><br>{escape(rec['label'])}</p>"
                + self.source_panel.info._iris_html)
            return
        preset = rec.get("preset") if rec else None
        if preset == "strong":
            preset = "medium"
        what = (f"processed fusion ({preset})" if preset else
                "saved processed view" if rec else "adjusted preview, not saved")
        n = int(tab.frames[y, x]) if tab.frames is not None else 1
        blended = tab.blend_map is not None and bool(tab.blend_map[y, x])
        semantic_html(self.source_panel.info,
            f"<p><b>Displayed: {escape(what)}, value {int(img[y, x])}</b></p>" + self.source_panel.info._iris_html)
        self.source_panel.info.setToolTip(
            (f"Mean of {n} aligned frames with similar appearance" if n > 1 else "One contributing frame")
            + ("; blended with the neighbouring region at this seam." if blended else "."))

    def _show_scan_base(self, rec: dict) -> None:
        from iris_core import gds_inspection, image_bases

        tab = self.proc_tab
        tab.adjust_btn.setChecked(False)
        tab.adjust_btn.setEnabled(False)
        tab.base_status.setText("Preparing selected base in the background…")
        root, output = self.model.root, self.gds_tab.output_root
        existing = self._base_scan
        verification = self._publication

        def operation(check, report):
            scan = existing or gds_inspection.load_scan(root, cancel_check=check, progress=report, verification=verification)
            image = image_bases.prepare(scan, rec["recipe"], output, cancel_check=check, progress=report)
            return scan, image

        def done(result, error):
            if error:
                self._restore_base_selection()
                tab.base_status.setText(f"Image not prepared: {error}. Previous image retained.")
                return
            self._base_scan, image = result
            self._display(PROCESSED, image.pixels, rec["label"] + " • scan-only processed image",
                          image_bases.DESCRIPTIONS[rec["recipe"]], "saved " + rec["view_id"],
                          badge_tip=image_bases.DESCRIPTIONS[rec["recipe"]])
            tab.base_status.setText("Ready · saved image")
            tab.base_status.setToolTip(str(image.choice.path))
            self._retain_scan_base(self._base_scan, image)

        self._base_jobs.submit(operation, done)

    def _restore_base_selection(self) -> None:
        tab = self.proc_tab
        previous = tab.shown.removeprefix("saved ") if tab.shown.startswith("saved ") else ""
        tab.view_box.blockSignals(True)
        tab.view_box.setCurrentIndex(tab.view_box.findData(previous))
        tab.view_box.blockSignals(False)
        tab.origin = previous
        tab.adjust_btn.setEnabled(not previous.startswith("scan-base/"))

    def _create_processed(self) -> None:
        if not self.model or self.model.compact:
            return
        out = Path(self.output_path)
        self._start(protocol.new_job("enhance", None, str(out), run=str(self.model.root), presets=["standard"]),
                    out / ".jobs")

    def _sync(self, source: str, state) -> None:
        for name, tab in self.product_tabs.items():
            if name != source and tab.isEnabled():
                tab.canvas.apply_view(state)
        if source != PROCESSED and self.model and self.proc_tab.image is not None:
            self.proc_tab.canvas.apply_view(state)

    def _hold_compare(self, name: str, down: bool) -> None:
        if not self.model or "reference" not in self.model.products:
            return
        tab = self.product_tabs[name]
        img = self.model.image("reference") if down else (tab.view if tab.view is not None else self.model.image(name))
        tab.canvas._base.setPixmap(QPixmap.fromImage(gray_qimage(img)))

    def _show_details(self) -> None:
        if self._compact_root:
            ReportDialog("Image details", "View-only result.\n\n" + VIEW_ONLY_HINT, self).exec()
            return
        if not self.model:
            return
        trials = self.model.optional_json("provenance/reference_trials.json") or {}
        sel = self.model.optional_json("provenance/selection_report.json") or {}
        lines = ["Reference finalists:"]
        for f in trials.get("finalists", []):
            lines.append(f"  frame {f['reference']}: score {f['score']:.3f} {f['components']}")
        lines.append("\nFrames:")
        trans_by_ordinal = {f["decoded_ordinal"]: self.model.translations.get(s, {}) for s, f in self.model.frames.items()}
        scene = set((self.model.optional_json("decisions.json") or {}).get("scene") or [])
        for f in sel.get("frames", []):
            why = (f.get("screening") or f.get("selection_reason") or "; ".join(f.get("geometry_reasons", []))
                   or ("not part of the selected scene" if scene and f["ordinal"] not in scene else ""))
            flags = [k for k, label in (("defocus_suspected", "defocus suspected"), ("interlace_suspected", "interlacing suspected"))
                     if f.get(k)]
            t = trans_by_ordinal.get(f["ordinal"], {})
            d = t.get("estimator_disagreement_px")
            if d is not None and d > 1.0:
                flags.append(f"estimator disagreement {d:.2f} px")
            if t.get("integer_ambiguous"):
                flags.append("integer shift ambiguous")
            if t.get("fixed_pattern_suspected"):
                flags.append("fixed-pattern lock suspected")
            parts = [str(f.get("role"))]
            if f.get("geometry_status"):
                parts.append(f"geometry {f['geometry_status']}")
            if f.get("role") in ("source", "reference"):
                parts.append(f"{f.get('composite_area_fraction') or 0:.1%} of the composite")
            lines.append(f"  frame {f['ordinal']:>3}: " + ", ".join(parts) + (f" — {why}" if why else "")
                         + (f" [{'; '.join(flags)}]" if flags else ""))
        ReportDialog("Automatic choices — details", "\n".join(lines), self).exec()
