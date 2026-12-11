"""The Processed fusion tab and the processing controls of the Adjust panel (r3 §14.5 [r3-D2], [r3-D4]).

The processed fusion is a NUMERICAL_VIEW built after every run from the package's own files (``iris_core.processing``):
group averages per composite region, harmonized seams, then deblurring and sharpening. This widget only displays the
views and collects parameters; computing them is the worker's job. A badge says what the image is (its tooltip says how
it was built), and hold-to-compare shows the faithful best-region composite in its place. Clicks report the composite's
unchanged samples. Adjust (owner decision 2026-10-08) starts from the shown view's values: left unchanged, the image is
that view; any change previews a processed view of the composite.
"""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QRadioButton,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from .canvas import FlowLayout, InspectionCanvas
from .controls import BoundedComboBox, WrappingCheckBox, choice_row
from .controls import WrappingButton as QPushButton
from .theme import BADGE_DERIVED, badge, primary, role
from .widgets import FormColumns, Option, ValueSlider

ORANGE = BADGE_DERIVED
PRESET_TITLES = {"gentle": "Light — legacy", "strong": "Noise & Seam Cleanup"}


class ProcessedTab(QWidget):
    create_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        from .viewing_aid import AdjustPanel
        from .workflow import tool_group

        self.badge = QLabel()
        self.badge.setWordWrap(True)
        self.badge.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        badge(self.badge, "Processed", ORANGE)
        self.view_box = BoundedComboBox()  # the presets, then the views saved from Adjust in this tab
        self.view_box.setMinimumContentsLength(38)
        self.view_box.setToolTip("Noise & Seam Cleanup, Contrast & Sharpen and Contrast & Deblur. "
                                 "GDS overlay is a separate display control.")
        self.base_status = QLabel()
        self.base_status.setWordWrap(True)
        self.base_status.setTextFormat(Qt.TextFormat.PlainText)
        role(self.base_status, "secondary")
        self.canvas = InspectionCanvas()
        self.compare = QPushButton("Hold to compare with the composite")
        self.compare.setToolTip("While held, the faithful best-region composite (unchanged source pixels) replaces the "
                                "processed view at the same zoom")
        self.blend = WrappingCheckBox("Blended seam pixels")
        self.blend.setToolTip("Mark the pixels where the seams were feathered (values blended from neighbouring regions)")
        self.bounds = WrappingCheckBox("Source boundaries")
        self.bounds.setToolTip("The composite's seams: where the supplying frame changes")
        self.adjust_btn = QPushButton("Adjust")
        self.adjust_btn.setCheckable(True)
        self.adjust_btn.setToolTip("Show every processing and display value of the shown view and change them; the image "
                                   "updates as you do")
        self.adjust = AdjustPanel(processing=True)
        self.adjust.start.setVisible(True)
        self.adjust.reset_btn.setToolTip("Back to the values of the view chosen under View")
        self.adjust_btn.toggled.connect(self.adjust.setVisible)
        self.adjust.close_btn.clicked.connect(lambda: self.adjust_btn.setChecked(False))
        fit = QPushButton("Fit", clicked=self.canvas.fit)
        native = QPushButton("100%", clicked=self.canvas.native)
        view_row = choice_row("View:", self.view_box)
        view_tools = QHBoxLayout()
        view_tools.addWidget(view_row, 1)
        view_tools.addWidget(self.adjust_btn)
        bar = FlowLayout(spacing=12)
        for group in (tool_group("Zoom", fit, native), tool_group("Compare", self.compare),
                      tool_group("Overlays", self.blend, self.bounds)):
            bar.addWidget(group)
        shown = QWidget()
        lay = QVBoxLayout(shown)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(12)
        lay.addLayout(view_tools)
        lay.addLayout(bar)
        status_row = QHBoxLayout()
        status_row.addWidget(self.base_status, 1)
        status_row.addWidget(self.badge)
        lay.addLayout(status_row)
        body = self.body = QHBoxLayout()
        self.canvas.setMinimumHeight(240 + self.canvas.horizontalScrollBar().sizeHint().height()
                                     + 2 * self.canvas.frameWidth())
        body.addWidget(self.canvas, 1)
        body.addWidget(self.adjust)
        lay.addLayout(body, 1)
        self.empty = QLabel()
        self.empty.setWordWrap(True)
        self.empty.setTextFormat(Qt.TextFormat.PlainText)
        self.empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.create_btn = QPushButton("Create processed fusion")
        primary(self.create_btn)
        self.create_btn.clicked.connect(lambda: self.create_requested.emit())
        none = QWidget()
        nl = QVBoxLayout(none)
        nl.addStretch(1)
        nl.addWidget(self.empty)
        row = QHBoxLayout()
        row.addStretch(1)
        row.addWidget(self.create_btn)
        row.addStretch(1)
        nl.addLayout(row)
        nl.addStretch(2)
        self.stack = QStackedWidget()
        self.stack.addWidget(shown)
        self.stack.addWidget(none)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 12, 16, 12)
        layout.addWidget(self.stack)
        self.records: dict[str, dict] = {}  # view id -> record, in View order
        self.origin = ""        # the view id chosen under View (Reset returns to it)
        self.image = None       # displayed image (uint8): the chosen view, a preview, or the composite
        self.frames = None      # frames-averaged map of the displayed image
        self.blend_map = None   # feathered-pixel map of the displayed image
        self.view = None        # a preview shown instead of the chosen view, or None
        self.shown = ""         # "saved <id>", "preview", "processed preview" or "unchanged"
        self.base = None        # the last processed preview's image before the display steps (instant display changes)
        self.wanted = None      # the settings whose processed preview the tab waits for, or None
        self.label = ("", ORANGE)  # badge text and style of the displayed image (restored after hold-to-compare)

    def set_adjust_below(self, below: bool, outer_scroll: bool) -> None:
        self.body.setDirection(QHBoxLayout.Direction.TopToBottom if below else QHBoxLayout.Direction.LeftToRight)
        self.adjust.set_outer_scroll(outer_scroll, below)

    def show_empty(self, text: str, can_create: bool) -> None:
        self.records, self.origin = {}, ""
        self.image = self.frames = self.blend_map = self.view = self.base = self.wanted = None
        self.adjust_btn.setChecked(False)
        self.adjust_btn.setEnabled(False)
        self.empty.setText(text)
        self.create_btn.setVisible(can_create)
        self.stack.setCurrentIndex(1)

    def set_records(self, records: list[dict]) -> None:
        """The views listed under View, in order (presets first); keeps the current choice when it still exists."""
        from iris_core.processing import shown_label

        from .viewing_aid import view_name

        keep = self.origin
        self.records = {r["view_id"]: r for r in records}
        self.view_box.blockSignals(True)
        self.view_box.clear()
        for rec in records:
            self.view_box.addItem(view_name(rec), rec["view_id"])
            self.view_box.setItemData(self.view_box.count() - 1, shown_label(rec.get("label", "")),
                                      Qt.ItemDataRole.ToolTipRole)
        self.view_box.setCurrentIndex(max(0, self.view_box.findData(keep)))
        self.view_box.blockSignals(False)
        self.adjust_btn.setEnabled(True)
        self.stack.setCurrentIndex(0)

    def current(self) -> dict | None:
        """The record chosen under View (None while a preview is shown)."""
        return self.records.get(self.view_box.currentData() or "")

    def preset(self) -> str | None:
        rec = self.current()
        return rec.get("preset") if rec else None


def details(rec: dict) -> str:
    """How a processed view was built, in plain words: the tooltip of its badge (owner decision 2026-10-08)."""
    parts = []
    groups = rec.get("groups") or {}
    if groups:
        sizes = sorted({len(g["slots"]) for g in groups.values()})
        of = (f"{sizes[0]} frame{'s' if sizes[0] > 1 else ''} each" if len(sizes) == 1
              else f"{', '.join(map(str, sizes[:-1]))} or {sizes[-1]} frames")
        parts.append(f"each composite region replaced by the mean of its appearance group ({len(groups)} groups of {of})")
    if rec.get("nlm"):
        parts.append(f"non-local means (h {rec['nlm'].get('h')} DN) on each group")
    h = rec.get("harmonization")
    if h:
        parts.append(f"seams harmonized ({len(h['regions'])} regions, {len(h['pairs_fitted'])} seams fitted, "
                     f"{len(h['pairs_rejected'])} kept hard, feathered over {h['feather_px']} px)")
    d = rec.get("deconvolution")
    if d:
        method = "Wiener" if d["method"] == "wiener" else "Richardson–Lucy"
        parts.append(f"{method} deblurring with a {d['sigma_px']:.2f} px Gaussian ({d['sigma_source']})")
    p = rec.get("parameters") or {}
    if p.get("gamma") is not None:
        parts.append(f"gamma {p['gamma']}")
    if p.get("clahe"):
        parts.append(f"local contrast (clip {p['clahe']['clip_limit']})")
    if p.get("unsharp"):
        parts.append(f"sharpening (amount {p['unsharp']['amount']})")
    return ("Built from this package's own files: " + ("; then ".join(parts) or "no step") + ". "
            "Click a pixel to see the composite's unchanged sample.")


STAGE_PROBES = {  # one stage at a time, to ask the core whether it applies to an image (the rules stay in the core)
    "group_mean": {"group_mean": True},
    "nlm": {"nlm": {"h": 3.0, "template_px": 7, "search_px": 21}},
    "harmonize": {"harmonize": {"feather_px": 8, "fit_band_px": 16, "max_relative_offset_px": 1.0}},
    "deconvolve": {"deconvolve": {"method": "wiener", "sigma": None, "k": 0.05}},
}


def stage_unavailable(product: str, stage: str) -> str | None:
    """The core's reason why a processing stage does not apply to a product, or None when it does."""
    from iris_core.processing import ProcessError, ProcessParams

    try:
        ProcessParams.from_json(STAGE_PROBES[stage]).validate(product)
    except ProcessError as exc:
        return str(exc)
    return None


class ProcessingControls(QWidget):
    """Processed-tier steps for the Adjust panel (r3 §14.5, [r3-D4]). They run in the background worker, because
    they read every source frame of a group, unlike the instant display steps. A step's settings show while it is
    ticked; a step that does not apply to the shown image is disabled, with the core's reason in its tooltip."""

    changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        from iris_core.processing import LIMITS

        self.group_opt = Option("Group average", "Noise reduction: each pixel becomes the mean of the aligned frames of its "
                                "appearance group, never across groups.")
        self.nlm_opt = Option("Non-local means", "A standard denoiser that smooths grain while keeping edges.")
        self.nlm_h = ValueSlider(*LIMITS["nlm.h"], 3.0, 0.5, decimals=1, suffix=" DN")
        self.nlm_opt.add_row("Strength", self.nlm_h)
        self.harm_opt = Option("Harmonize seams", "Composite only: each region gets a gain and offset fitted where it meets "
                               "its neighbours, then the seams are blended over a few pixels. Seams whose geometry "
                               "disagrees stay hard.")
        self.feather = ValueSlider(*LIMITS["harmonize.feather_px"], 8, 1, decimals=0, suffix=" px")
        self.harm_opt.add_row("Blend width", self.feather)
        self.deblur_opt = Option("Deblur", "Classical deconvolution with a Gaussian blur of the estimated or a set radius.")
        self.method = BoundedComboBox()
        self.method.addItem("Wiener", "wiener")
        self.method.addItem("Richardson–Lucy", "richardson_lucy")
        self.radius_auto = QRadioButton("Estimate")
        self.radius_set = QRadioButton("Set")
        self.radius_auto.setMinimumHeight(32)
        self.radius_set.setMinimumHeight(32)
        self.radius_auto.setChecked(True)
        self.sigma = ValueSlider(*LIMITS["deconvolve.sigma"], 1.0, 0.05, suffix=" px")
        self.sigma.setEnabled(False)
        radius = QWidget()
        rl = QHBoxLayout(radius)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.addWidget(self.radius_auto)
        rl.addWidget(self.radius_set)
        rl.addStretch(1)
        self.deblur_opt.add_row("Method", self.method)
        self.deblur_opt.add_row("Radius", radius)
        self.deblur_opt.add_row("", self.sigma)
        self.radius_set.toggled.connect(self.sigma.setEnabled)
        self.group_mean, self.nlm_on = self.group_opt.check, self.nlm_opt.check
        self.harmonize, self.deblur = self.harm_opt.check, self.deblur_opt.check
        self.options = {"group_mean": self.group_opt, "nlm": self.nlm_opt, "harmonize": self.harm_opt,
                        "deconvolve": self.deblur_opt}
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        for opt in self.options.values():
            lay.addWidget(opt)
        for w in (self.group_mean, self.nlm_on, self.harmonize, self.deblur, self.radius_set):
            w.toggled.connect(lambda _=False: self.changed.emit())
        for s in (self.nlm_h, self.feather, self.sigma):
            s.valueChanged.connect(lambda _=0.0: self.changed.emit())
        self.method.currentIndexChanged.connect(lambda _=0: self.changed.emit())
        self.columns = FormColumns(self)

    def set_product(self, product: str) -> None:
        """Enable the steps that apply to this image; a step that does not is unticked and says why."""
        for stage, opt in self.options.items():
            opt.set_available(stage_unavailable(product, stage))

    def clear(self) -> None:
        """Untick every step without emitting ``changed``."""
        self.blockSignals(True)
        for w in (self.group_mean, self.nlm_on, self.harmonize, self.deblur):
            w.setChecked(False)
        self.blockSignals(False)

    def any(self) -> bool:
        return any(w.isChecked() for w in (self.group_mean, self.nlm_on, self.harmonize, self.deblur))

    def set_values(self, d: dict) -> None:
        """Show these processing settings (a view record's parameters) without emitting ``changed``."""
        self.blockSignals(True)
        self.group_mean.setChecked(bool(d.get("group_mean")))
        nlm, harm, dec = d.get("nlm"), d.get("harmonize"), d.get("deconvolve")
        self.nlm_on.setChecked(nlm is not None)
        if nlm is not None:
            self.nlm_h.setValue(float(nlm["h"]))
        self.harmonize.setChecked(harm is not None)
        if harm is not None:
            self.feather.setValue(float(harm.get("feather_px", 8)))
        self.deblur.setChecked(dec is not None)
        if dec is not None:
            self.method.setCurrentIndex(max(0, self.method.findData(dec.get("method"))))
            (self.radius_auto if dec.get("sigma") is None else self.radius_set).setChecked(True)
            if dec.get("sigma") is not None:
                self.sigma.setValue(float(dec["sigma"]))
        self.blockSignals(False)

    def params(self) -> dict:
        """The processing part of iris_core.processing.ProcessParams (as JSON)."""
        d: dict = {}
        if self.group_mean.isChecked():
            d["group_mean"] = True
        if self.nlm_on.isChecked():
            d["nlm"] = {"h": self.nlm_h.value(), "template_px": 7, "search_px": 21}
        if self.harmonize.isChecked():
            d["harmonize"] = {"feather_px": int(round(self.feather.value())), "fit_band_px": 16, "max_relative_offset_px": 1.0}
        if self.deblur.isChecked():
            sigma = None if self.radius_auto.isChecked() else self.sigma.value()
            d["deconvolve"] = ({"method": "wiener", "sigma": sigma, "k": 0.05} if self.method.currentData() == "wiener"
                               else {"method": "richardson_lucy", "sigma": sigma, "iterations": 20})
        return d
