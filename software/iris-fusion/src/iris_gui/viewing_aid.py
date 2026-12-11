"""Viewing-aid controls and the Adjust panel of every image tab (r3 §14.1–§14.5, §15.2; IRIS-022, X7, IRIS-036).

The display steps run in the fixed order gamma → optional CLAHE → thresholded unsharp mask, after any processing step
(r3 §14.5). Previews are live: every change is previewed after a short pause, computed by the core on a background
thread (``LiveRender``), so the window stays responsive and only the newest settings are shown. These widgets only
collect parameters and display results; the core holds every rule, including mask construction. "Save view" asks the
worker to write a labelled NUMERICAL_VIEW with lineage. Parents are never modified. Owner feedback round 3
(2026-10-07): sections instead of one long form, a step's settings shown only while it is ticked, explanations in
tooltips, no Preview button to miss. Owner decision 2026-10-08 ([r3-D4]): one Adjust panel in each image tab replaces
the Viewing enhancements tab and the Viewing aid dialog.
"""

from __future__ import annotations

import html
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QFrame,
    QLabel,
    QProgressBar,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from iris_core.enhance import ADVANCED, GENTLE, NORMAL, ViewParams, render_view, view_inputs

from .canvas import FlowLayout
from .controls import WrappingButton as QPushButton
from .controls import WrappingCheckBox
from .theme import role, semantic_html
from .widgets import FormColumns, Option, ValueSlider, heading, muted, primary

PREVIEW_DELAY_MS = 200  # pause after the last change before a display preview is computed
STEP_NAMES = {"group_mean": "group average", "nlm": "non-local means", "harmonize": "seam harmonization",
              "deconvolve": "deblurring", "gamma": "gamma", "clahe": "local contrast", "unsharp": "sharpening"}


def steps_text(ops) -> str:
    """The applied steps in their order, in words (a record's operation_order or a preview's operations_applied)."""
    return " → ".join(STEP_NAMES.get(o, o) for o in ops) or "no step"


def render_preview(root: Path, product: str, params: ViewParams) -> tuple[np.ndarray, np.ndarray, dict, dict]:
    """A viewing-aid preview, computed by the core: (image, validity, statistics, mask policy). Thread-safe: it only
    reads the package and computes."""
    image, valid, weights, policy = view_inputs(root, product, params)
    out, stats = render_view(image, valid, weights, params)
    return out, valid, stats, policy


class LiveRender(QObject):
    """Debounced background rendering for live previews. The newest request wins: a request waits for a short pause
    in the changes, runs on one worker thread, and its result is delivered only if no newer request was made since."""

    def __init__(self, parent=None, delay_ms: int = PREVIEW_DELAY_MS):
        super().__init__(parent)
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="iris-preview")
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(delay_ms)
        self._timer.timeout.connect(self._submit)
        self._poll = QTimer(self)
        self._poll.setInterval(25)
        self._poll.timeout.connect(self._check)
        self._gen = 0
        self._job = None
        self._running: tuple[int, object, Future] | None = None

    def request(self, fn, args: tuple, on_done) -> None:
        """Compute fn(*args) after the pause; on_done(result, error) runs in the GUI thread."""
        self._gen += 1
        self._job = (self._gen, fn, args, on_done)
        self._timer.start()

    def cancel(self) -> None:
        self._gen += 1
        self._job = None
        self._timer.stop()

    def busy(self) -> bool:
        """A request waits, runs, or has a result not yet delivered."""
        return self._timer.isActive() or self._running is not None

    def _submit(self) -> None:
        if self._job is None:
            return
        gen, fn, args, on_done = self._job
        self._job = None
        self._running = (gen, on_done, self._pool.submit(fn, *args))
        self._poll.start()

    def _check(self) -> None:
        if self._running is None or not self._running[2].done():
            return
        self._poll.stop()
        gen, on_done, fut = self._running
        self._running = None
        if gen != self._gen:  # superseded by a newer request
            return
        try:
            result, error = fut.result(), None
        except Exception as exc:  # noqa: BLE001 - reported to the user, never raised into the event loop
            result, error = None, exc
        on_done(result, error)

    def shutdown(self) -> None:
        self.cancel()
        self._poll.stop()
        self._pool.shutdown(wait=True, cancel_futures=True)


class ViewingAidControls(QWidget):
    """The instant display steps in their fixed order (gamma → local contrast → sharpen, r3 §14.3). A step's settings
    show while it is ticked; sharpening starts from the gentle preset (r3 §14.1). Every change emits ``changed``."""

    changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        g = GENTLE["unsharp"]
        self.gamma_opt = Option("Brightness curve (gamma)", "out = in^(1/gamma). Above 1 lifts dark areas; below 1 darkens "
                                "them.")
        self.gamma = ValueSlider(*NORMAL["gamma"], 1.0, 0.05)
        self.gamma_opt.add_row("Gamma", self.gamma)
        self.clahe_opt = Option("Local contrast (CLAHE)", "Contrast-limited adaptive histogram equalisation, applied tile by "
                                "tile.")
        self.clahe_clip = ValueSlider(*NORMAL["clahe_clip"], 2.0, 0.25)
        self.clahe_tile = ValueSlider(*NORMAL["clahe_tile_px"], 128, 16, decimals=0, suffix=" px")
        self.clahe_opt.add_row("Clip limit", self.clahe_clip)
        self.clahe_opt.add_row("Tile size", self.clahe_tile)
        self.sharpen_opt = Option("Sharpen", "Thresholded unsharp mask (r3 §14.1), in native pixels. It is reduced near seams, "
                                  "support-count changes and invalid pixels, so a processing transition is not sharpened "
                                  "into an edge.")
        self.amount = ValueSlider(*NORMAL["amount"], g["amount"], 0.05)
        self.sigma = ValueSlider(*NORMAL["sigma"], g["sigma"], 0.1, suffix=" px")
        self.threshold = ValueSlider(0.0, 25.0, g["threshold"] * 255.0, 0.5, decimals=1, suffix=" DN")
        self.sharpen_opt.add_row("Amount", self.amount)
        self.sharpen_opt.add_row("Radius", self.sigma)
        self.sharpen_opt.add_row("Threshold", self.threshold)
        self.gamma_on, self.clahe_on, self.sharpen = self.gamma_opt.check, self.clahe_opt.check, self.sharpen_opt.check
        self.advanced = WrappingCheckBox("Allow values outside the normal range")
        self.advanced.setToolTip("Stronger sharpening (amount up to 4, radius 0.3–8 px). A saved view records that "
                                 "advanced values were used.")
        self.advanced.toggled.connect(self._ranges)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        for w in (self.gamma_opt, self.clahe_opt, self.sharpen_opt, self.advanced):
            lay.addWidget(w)
        for box in (self.gamma_on, self.clahe_on, self.sharpen, self.advanced):
            box.toggled.connect(lambda _=False: self.changed.emit())
        for s in (self.gamma, self.clahe_clip, self.clahe_tile, self.amount, self.sigma, self.threshold):
            s.valueChanged.connect(lambda _=0.0: self.changed.emit())
        self.columns = FormColumns(self)

    def _ranges(self, advanced: bool) -> None:
        rng = ADVANCED if advanced else NORMAL
        self.amount.setRange(*rng["amount"])
        self.sigma.setRange(*rng["sigma"])

    def any(self) -> bool:
        return any(b.isChecked() for b in (self.gamma_on, self.clahe_on, self.sharpen))

    def clear(self) -> None:
        """Untick every step without emitting ``changed`` (the caller shows the unchanged image)."""
        self.blockSignals(True)
        for b in (self.gamma_on, self.clahe_on, self.sharpen):
            b.setChecked(False)
        self.blockSignals(False)

    def set_values(self, d: dict) -> None:
        """Show these display settings (a view record's parameters) without emitting ``changed``."""
        self.blockSignals(True)
        self.advanced.setChecked(bool(d.get("advanced")))
        self.gamma_on.setChecked(d.get("gamma") is not None)
        if d.get("gamma") is not None:
            self.gamma.setValue(float(d["gamma"]))
        c = d.get("clahe")
        self.clahe_on.setChecked(c is not None)
        if c is not None:
            self.clahe_clip.setValue(float(c["clip_limit"]))
            self.clahe_tile.setValue(float(c["tile_px"]))
        u = d.get("unsharp")
        self.sharpen.setChecked(u is not None)
        if u is not None:
            self.amount.setValue(float(u["amount"]))
            self.sigma.setValue(float(u["sigma"]))
            self.threshold.setValue(float(u["threshold"]) * 255.0)
        self.blockSignals(False)

    def params(self) -> ViewParams:
        return ViewParams(
            gamma=self.gamma.value() if self.gamma_on.isChecked() else None,
            clahe={"clip_limit": self.clahe_clip.value(), "tile_px": int(round(self.clahe_tile.value()))}
            if self.clahe_on.isChecked() else None,
            unsharp={"amount": self.amount.value(), "sigma": self.sigma.value(), "threshold": self.threshold.value() / 255.0}
            if self.sharpen.isChecked() else None,
            advanced=self.advanced.isChecked())


PROCESSING_KEYS = ("group_mean", "nlm", "harmonize", "deconvolve")


def canonical(params: dict) -> dict:
    """The canonical form of a view's settings (processing and display), as the core records them."""
    from iris_core.processing import ProcessParams

    return ProcessParams.from_json(params).canonical()


def processing_part(params: dict) -> dict:
    """The processing steps of a view's settings: what a stored preview image before the display steps depends on."""
    c = canonical(params)
    return {k: c[k] for k in PROCESSING_KEYS}


def view_name(rec: dict) -> str:
    """A saved view's name in a View list: what it is, not its id (the last characters tell two alike apart)."""
    from .processed_tab import PRESET_TITLES

    if rec.get("kind") in ("scan_base", "saved_scan_base"):
        from iris_core.image_bases import result_title
        return result_title(rec)
    if rec.get("kind") == "processed_fusion":
        return PRESET_TITLES.get(rec.get("preset"), f"{rec.get('preset')} processed")
    what = "Processed" if rec.get("kind") == "processed" or str(rec.get("schema", "")).endswith("v2") else "Viewing aid"
    return f"{what}: {steps_text(rec.get('operation_order', []))} · {str(rec.get('view_id', ''))[-4:]}"


class AdjustPanel(QWidget):
    """The Adjust panel of an image tab (owner decision 2026-10-08, [r3-D4]): the processing steps that apply to the
    image (r3 §14.5, computed by the worker), then the instant display steps (§14.1–§14.3), Save view, Reset and one
    status line. Every change previews itself in the tab's image. ``processing=False`` leaves the processing steps out
    (the best-region composite: it is processed in the Processed fusion tab) and shows ``processing_note`` instead.
    While something is computed for the panel, an activity line with a bar stays visible above the settings (owner
    request 2026-10-08, IRIS-038): the worker's step and count for processing, or that the preview is being updated."""

    changed = Signal()

    def __init__(self, processing: bool = True, processing_note: str = "", parent=None):
        super().__init__(parent)
        from .processed_tab import ProcessingControls

        self.has_processing = processing
        self.processing = ProcessingControls()  # r3 §14.5: processed-tier steps, computed by the worker
        self.controls = ViewingAidControls()
        self.start = muted(QLabel())  # what the settings started from (shown by the Processed fusion tab)
        self.start.setWordWrap(True)
        self.start.setTextFormat(Qt.TextFormat.PlainText)
        self.start.setVisible(False)
        self.save_btn = primary(QPushButton("Save view"))
        self.save_btn.setToolTip("Save this image and its adjustment settings as a new view.")
        self.save_btn.setEnabled(False)
        self.reset_btn = QPushButton("Reset")
        self.reset_btn.setToolTip("Untick every step and show the unchanged image")
        self.close_btn = QPushButton("Close")
        self.close_btn.setToolTip("Close Adjust and keep the current image and settings")
        self.status = QLabel()  # what is shown, busy, or a warning
        self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.TextFormat.RichText)
        self.activity = QFrame()  # what is being computed now; outside the scrolling settings, so it is always seen
        self.activity.setObjectName("activity")
        role(self.activity, "activity")
        self.activity_text = QLabel()
        self.activity_text.setWordWrap(True)
        self.activity_text.setTextFormat(Qt.TextFormat.PlainText)
        self.activity_bar = QProgressBar()
        self.activity_bar.setTextVisible(False)
        self.activity_bar.setFixedHeight(8)
        al = QVBoxLayout(self.activity)
        al.setContentsMargins(4, 4, 4, 6)
        al.setSpacing(3)
        al.addWidget(self.activity_text)
        al.addWidget(self.activity_bar)
        self.activity.setVisible(False)
        side = self.side = QWidget()
        sl = QVBoxLayout(side)
        sl.setSpacing(4)
        sl.addWidget(self.start)
        if processing:
            sl.addWidget(heading("Processing", "Runs in the background; can take several seconds."))
            sl.addWidget(self.processing)
        else:
            self.processing.setVisible(False)
            if processing_note:
                sl.addWidget(heading("Processing", processing_note))
        display = heading("Display", "Instant. Applied after processing, in this order.")
        display.setToolTip("Order: gamma → local contrast → sharpen (r3 §14.3). The result is a processed viewing aid, not "
                           "source pixels.")
        sl.addWidget(display)
        sl.addWidget(self.controls)
        sl.addStretch(1)
        scroll = self.scroll = QScrollArea()  # the panel scrolls on short windows instead of squeezing its controls
        scroll.setWidget(side)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setMinimumWidth(160)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.activity)
        lay.addWidget(scroll, 1)
        actions = FlowLayout()
        actions.addWidget(self.save_btn)
        actions.addWidget(self.reset_btn)
        actions.addWidget(self.close_btn)
        lay.addLayout(actions)
        lay.addWidget(self.status)
        self.setMaximumWidth(400)
        self.setVisible(False)  # opened with the tab's Adjust button
        self.processing.changed.connect(self._changed)
        self.controls.changed.connect(self._changed)
        self.columns = FormColumns(side)

    def set_outer_scroll(self, enabled: bool, below: bool) -> None:
        from .layout_policy import wrapped_height

        self.setMaximumWidth(16777215 if below else 440)
        self.scroll.setMinimumHeight(wrapped_height(self.side, max(160, self.width() - 4)) + 4 if enabled else 0)
        self.scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff if enabled
                                              else Qt.ScrollBarPolicy.ScrollBarAsNeeded)

    def _changed(self) -> None:
        self.save_btn.setEnabled(self.any())
        self.changed.emit()

    def any(self) -> bool:
        return (self.has_processing and self.processing.any()) or self.controls.any()

    def processing_on(self) -> bool:
        return self.has_processing and self.processing.any()

    def clear(self) -> None:
        """Untick every step without emitting ``changed``."""
        self.processing.clear()
        self.controls.clear()
        self.save_btn.setEnabled(False)

    def set_status(self, text: str, warning: bool = False, tooltip: str = "") -> None:
        text = html.escape(text)  # messages can quote file names or parameters
        semantic_html(self.status, f"<span style='color:@iris-warning@'>{text}</span>" if warning else text)
        self.status.setToolTip(tooltip)

    def show_activity(self, text: str, done: int | None = None, total: int | None = None) -> None:
        """Show what is being computed: with a count, a bar of done out of total; without, a moving busy bar."""
        self.activity_text.setText(text)
        if total:
            self.activity_bar.setRange(0, int(total))
            self.activity_bar.setValue(min(int(done or 0), int(total)))
        else:
            self.activity_bar.setRange(0, 0)
        self.activity.setVisible(True)

    def hide_activity(self) -> None:
        self.activity.setVisible(False)

    def view_params(self) -> ViewParams:
        return self.controls.params()

    def params(self) -> dict:
        """Every step's settings, as iris_core.processing.ProcessParams JSON (the processing steps, then the display)."""
        v = self.controls.params()
        return {**(self.processing.params() if self.has_processing else {}), "gamma": v.gamma, "clahe": v.clahe,
                "unsharp": v.unsharp, "advanced": v.advanced}

    def set_values(self, d: dict) -> bool:
        """Show a view's settings (its record's parameters) without emitting ``changed``. False when the panel cannot
        show them exactly (a view made with other fixed values, for example from the command line)."""
        if self.has_processing:
            self.processing.set_values(d)
        self.controls.set_values(d)
        self.save_btn.setEnabled(self.any())
        try:
            return canonical(self.params()) == canonical(d)
        except Exception:  # noqa: BLE001 - an unreadable record: shown as not representable
            return False
