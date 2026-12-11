"""Thin P1A workbench: inputs and display only; the worker owns fitting, rendering and validation."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor, QPen, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSlider,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from iris_core import protocol
from iris_core.layout_alignment import AlignmentSettings

from .canvas import InspectionCanvas
from .worker_client import WorkerClient


class ReferenceCanvas(InspectionCanvas):
    """PNG display and annotations; no image processing or fitting."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._annotations = []

    def show_png(self, path: Path) -> None:
        pix = QPixmap(str(path))
        if pix.isNull():
            raise ValueError(f"could not display {path.name}")
        self._base.setPixmap(pix)
        self.scene().setSceneRect(0, 0, pix.width(), pix.height())
        self.fitInView(self.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)
        self._update_smoothing()

    def image_overlay(self, name: str, path: Path, opacity: float = 1) -> None:
        from PySide6.QtWidgets import QGraphicsPixmapItem

        if name not in self._overlays:
            item = QGraphicsPixmapItem()
            item.setShapeMode(QGraphicsPixmapItem.ShapeMode.BoundingRectShape)
            self.scene().addItem(item)
            self._overlays[name] = item
        item = self._overlays[name]
        item.setPixmap(QPixmap(str(path)))
        item.setOpacity(opacity)
        item.setZValue(3 if name == "invalid" else 1)

    def mark_points(self, points: list[dict], solution: dict, reference: bool = False) -> None:
        for item in self._annotations:
            self.scene().removeItem(item)
        self._annotations = []
        residuals = {p["name"]: p for p in solution.get("landmarks", [])}
        for p in points:
            x, y = p["reference" if reference else "source"]
            color = QColor("#6ef0a8" if p["role"] == "fit" else "#ff82dd")
            pen = QPen(color)
            pen.setCosmetic(True)
            pen.setWidth(2)
            for dx, dy in ((8, 0), (0, 8)):
                item = self.scene().addLine(x-dx+.5, y-dy+.5, x+dx+.5, y+dy+.5, pen)
                item.setZValue(5)
                self._annotations.append(item)
            label = self.scene().addText(p["name"])
            label.setDefaultTextColor(color)
            label.setPos(x+9, y+4)
            label.setZValue(5)
            self._annotations.append(label)
            if not reference and p["name"] in residuals:
                px, py = residuals[p["name"]]["predicted"]
                item = self.scene().addLine(x+.5, y+.5, px+.5, py+.5, pen)
                item.setZValue(5)
                self._annotations.append(item)


class AlignmentWindow(QMainWindow):
    def __init__(self, parent=None, run: str | None = None):
        super().__init__(parent)
        self.setWindowTitle("IRIS — Experimental PNG alignment · P1A")
        self.resize(1450, 930)
        self.client = WorkerClient(self)
        self._job_dir = tempfile.TemporaryDirectory(prefix="iris-layout-jobs-")
        self.client.event.connect(self._event)
        self.client.finished.connect(self._finished)
        self.client.stderr_text.connect(lambda s: self.details.append(s[-2000:]))
        self.record = None
        self.session_path: Path | None = None
        self._loading = False
        self._pending_reference = None
        self._blink_on = True
        self.blink_timer = QTimer(self)
        self.blink_timer.setInterval(650)
        self.blink_timer.timeout.connect(self._blink)
        central = QWidget()
        outer = QVBoxLayout(central)
        banner = QLabel("REFERENCE OVERLAY · Experimental · No chip-consistency verdict. "
                        "Green landmarks fit the mapping; pink landmarks are held out.")
        banner.setWordWrap(True)
        banner.setStyleSheet("background:#183c50;color:#fff;padding:10px;font-weight:600")
        outer.addWidget(banner)
        self.status = QLabel("Choose a verified source run, a layer PNG and a separate output folder. Render a preview to begin.")
        self.status.setWordWrap(True)
        outer.addWidget(self.status)
        self.metrics = QLabel("Landmark errors will appear here in native source pixels; physical scale is unknown.")
        self.metrics.setWordWrap(True)
        self.metrics.setStyleSheet("background:#eef3f6;padding:6px")
        outer.addWidget(self.metrics)
        split = QSplitter()
        outer.addWidget(split, 1)
        controls = QWidget()
        form = QFormLayout(controls)
        self.run = self._path_row(form, "Source run", "directory")
        self.reference = self._path_row(form, "Layer PNG", "png")
        self.movie = self._path_row(form, "Original movie (optional)", "movie")
        self.output = self._path_row(form, "Review output folder", "directory")
        self.product = QComboBox()
        self.product.addItems(["reference", "best_region", "consensus"])
        form.addRow("Source product", self.product)
        self.label = QLineEdit("M1/M2 reference PNG — layer visibility untested")
        form.addRow("Reference label", self.label)
        self.crop = QLineEdit()
        self.crop.setPlaceholderText("x0,y0,x1,y1 (blank = whole PNG)")
        form.addRow("Content crop", self.crop)
        self.rotation = QComboBox()
        self.rotation.addItems(["0", "90", "180", "270"])
        form.addRow("Clockwise rotation", self.rotation)
        self.mirror = QCheckBox("Mirror horizontally before rotation")
        form.addRow(self.mirror)
        self.mode = QComboBox()
        self.mode.addItems(["manual", "landmarks"])
        form.addRow("Mapping", self.mode)
        self.pose = {}
        for name, value, low, high in (("scale", 1, .001, 1000), ("angle", 0, -15, 15),
                                      ("tx", 0, -16000000, 16000000), ("ty", 0, -16000000, 16000000),
                                      ("tolerance_px", 8, .01, 1000)):
            box = QDoubleSpinBox()
            box.setRange(low, high)
            box.setDecimals(4)
            box.setValue(value)
            self.pose[name] = box
            form.addRow({"scale": "Manual scale", "angle": "Manual fine angle (±15°)", "tx": "Manual X offset",
                         "ty": "Manual Y offset", "tolerance_px": "Development tolerance (px)"}[name], box)
        self.background = QComboBox()
        self.background.addItems(["white", "opaque", "alpha"])
        form.addRow("PNG background interpretation", self.background)
        self.white = QDoubleSpinBox()
        self.white.setRange(0, 255)
        self.white.setDecimals(0)
        self.white.setValue(245)
        form.addRow("White cutoff (all RGB channels)", self.white)
        hint = QLabel("Landmarks use original, unrotated PNG coordinates. Click a point in the left image, then its "
                      "match in the right image to add a fit pair. Change role to check BEFORE fitting. "
                      "Use at least 4 distributed fit pairs and 2 held-out pairs. The crop removes margins/chrome only.")
        hint.setWordWrap(True)
        form.addRow(hint)
        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(["Name", "PNG X", "PNG Y", "Source X", "Source Y", "Role", "Error (px)"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.table.setMinimumHeight(165)
        form.addRow(self.table)
        rows = QHBoxLayout()
        for text, action in (("Add row", self.add_row), ("Remove selected", self.remove_row)):
            button = QPushButton(text)
            button.clicked.connect(action)
            rows.addWidget(button)
        form.addRow(rows)
        self.render = QPushButton("Render / fit and save new session")
        self.render.clicked.connect(self.start_alignment)
        form.addRow(self.render)
        self.cancel = QPushButton("Cancel")
        self.cancel.clicked.connect(self.client.cancel)
        self.cancel.setEnabled(False)
        form.addRow(self.cancel)
        self.open_button = QPushButton("Open saved alignment…")
        self.open_button.clicked.connect(self.open_dialog)
        form.addRow(self.open_button)
        self.details = QTextEdit()
        self.details.setReadOnly(True)
        self.details.setMinimumHeight(220)
        form.addRow(self.details)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(controls)
        scroll.setMinimumWidth(350)
        self.controls = controls
        split.addWidget(scroll)
        images = QWidget()
        iv = QVBoxLayout(images)
        tools = QHBoxLayout()
        self.display_mode = QComboBox()
        self.display_mode.addItems(["Reference edges", "Reference colors", "Source only"])
        self.display_mode.currentIndexChanged.connect(self._display)
        tools.addWidget(self.display_mode)
        tools.addWidget(QLabel("Opacity"))
        self.opacity = QSlider(Qt.Orientation.Horizontal)
        self.opacity.setRange(0, 100)
        self.opacity.setValue(60)
        self.opacity.valueChanged.connect(self._display)
        tools.addWidget(self.opacity, 1)
        self.blink = QCheckBox("Blink")
        self.blink.toggled.connect(lambda checked: self.blink_timer.start() if checked else self._stop_blink())
        tools.addWidget(self.blink)
        fit = QPushButton("Fit both")
        fit.clicked.connect(self.fit_both)
        tools.addWidget(fit)
        native = QPushButton("100%")
        native.clicked.connect(self.native_scale)
        tools.addWidget(native)
        iv.addLayout(tools)
        self.left, self.right = ReferenceCanvas(), ReferenceCanvas()
        self.left.pixel_clicked.connect(self._reference_click)
        self.right.pixel_clicked.connect(self._source_click)
        panes = QSplitter()
        for title, canvas in (("Original layer PNG · reference pixels", self.left), ("Faithful source + reference overlay", self.right)):
            pane = QWidget()
            layout = QVBoxLayout(pane)
            layout.addWidget(QLabel(title))
            layout.addWidget(canvas, 1)
            panes.addWidget(pane)
        iv.addWidget(panes, 1)
        split.addWidget(images)
        split.setSizes([400, 1050])
        self.setCentralWidget(central)
        for edit in (self.run, self.reference, self.movie, self.output, self.label, self.crop):
            edit.textChanged.connect(self._invalidate)
        for box in (self.rotation, self.mode, self.background, self.product):
            box.currentIndexChanged.connect(self._invalidate)
        for spin in (*self.pose.values(), self.white):
            spin.valueChanged.connect(self._invalidate)
        self.mirror.toggled.connect(self._invalidate)
        self.table.itemChanged.connect(self._invalidate)
        if run:
            self.run.setText(run)

    def _path_row(self, form, title: str, kind: str) -> QLineEdit:
        edit = QLineEdit()
        row = QHBoxLayout()
        row.addWidget(edit, 1)
        button = QPushButton("…")
        button.setMaximumWidth(32)
        def choose():
            if kind == "directory":
                path = QFileDialog.getExistingDirectory(self, title, edit.text())
            else:
                filter_text = "PNG (*.png)" if kind == "png" else "Movie (*.mp4 *.mov *.mkv *.avi)"
                path = QFileDialog.getOpenFileName(self, title, edit.text(), filter_text)[0]
            if path:
                edit.setText(path)
        button.clicked.connect(choose)
        row.addWidget(button)
        form.addRow(title, row)
        return edit

    def _invalidate(self, *_):
        if not self._loading:
            self.status.setText("Settings changed. The displayed mapping is an older preview; render/fit to update it.")
        manual = self.mode.currentText() == "manual" and not self.client.running
        for name in ("scale", "angle", "tx", "ty"):
            self.pose[name].setEnabled(manual)

    def add_row(self, *_):
        i = self.table.rowCount()
        self.table.insertRow(i)
        for col, value in enumerate((f"L{i+1}", "0", "0", "0", "0", "fit")):
            self.table.setItem(i, col, QTableWidgetItem(value))
        error = QTableWidgetItem("—")
        error.setFlags(error.flags() & ~Qt.ItemFlag.ItemIsEditable)
        self.table.setItem(i, 6, error)

    def remove_row(self):
        if self.table.currentRow() >= 0:
            self.table.removeRow(self.table.currentRow())
            self._invalidate()

    def _reference_click(self, x: int, y: int):
        if self.client.running:
            return
        self._pending_reference = (x, y)
        self.left.set_marker(x, y)
        self.status.setText(f"PNG point ({x}, {y}) selected. Click the matching source point on the right.")

    def _source_click(self, x: int, y: int):
        if self.client.running or self._pending_reference is None:
            return
        rx, ry = self._pending_reference
        self.add_row()
        row = self.table.rowCount()-1
        for col, value in enumerate((rx, ry, x, y), 1):
            self.table.setItem(row, col, QTableWidgetItem(str(value)))
        self._pending_reference = None
        self.right.set_marker(x, y)

    def settings(self) -> dict:
        s = AlignmentSettings().to_json()
        points = []
        for row in range(self.table.rowCount()):
            cells = [self.table.item(row, col).text().strip() if self.table.item(row, col) else "" for col in range(6)]
            points.append({"name": cells[0], "reference": [float(cells[1]), float(cells[2])],
                           "source": [float(cells[3]), float(cells[4])], "role": cells[5]})
        s.update(product=self.product.currentText(), label=self.label.text(),
                 crop=[int(v.strip()) for v in self.crop.text().split(",")] if self.crop.text().strip() else None,
                 rotation=int(self.rotation.currentText()), mirror=self.mirror.isChecked(), mode=self.mode.currentText(),
                 background=self.background.currentText(), white_threshold=int(self.white.value()), landmarks=points,
                 **{name: box.value() for name, box in self.pose.items()})
        return s

    def start_alignment(self):
        try:
            if not all(edit.text().strip() for edit in (self.run, self.reference, self.output)):
                raise ValueError("Choose a source run, reference PNG and separate output folder")
            job = protocol.new_job("layout_align", None, self.output.text(), run=str(Path(self.run.text()).resolve()),
                                   reference=str(Path(self.reference.text()).resolve()), settings=self.settings(),
                                   movie=str(Path(self.movie.text()).resolve()) if self.movie.text().strip() else None)
            self._start(job)
        except (ValueError, OSError) as exc:
            QMessageBox.warning(self, "Alignment input", str(exc))

    def _start(self, job):
        self.details.clear()
        self.render.setEnabled(False)
        self.open_button.setEnabled(False)
        self.cancel.setEnabled(True)
        for widget in self._input_widgets():
            widget.setEnabled(False)
        self.client.start(job, Path(self._job_dir.name))

    def _input_widgets(self):
        return (self.run, self.reference, self.movie, self.output, self.label, self.crop, self.rotation, self.mode,
                self.background, self.product, self.mirror, self.white, self.table, *self.pose.values(),
                *(button for button in self.controls.findChildren(QPushButton) if button is not self.cancel))

    def open_dialog(self):
        path = QFileDialog.getExistingDirectory(self, "Open alignment session")
        if path:
            self.open_session(path)

    def open_session(self, path: str):
        # Job metadata lives beside the session, never inside a source run or its hash index.
        root = Path(path).resolve()
        job = protocol.new_job("layout_open", None, str(root.parent), session=str(root))
        self._start(job)

    def _event(self, event: dict):
        kind = event.get("event")
        if kind == "progress":
            self.status.setText(event.get("stage", "Working"))
        elif kind == "error":
            self.status.setText("Alignment refused: " + event.get("message", ""))
            self.details.append(event.get("message", ""))
        elif kind == "result" and event.get("alignment"):
            self.show_result(event["alignment"]["path"], event["alignment"]["record"])
        elif kind == "result" and event.get("status") == "cancelled":
            self.status.setText("Cancelled. No complete new alignment session was published.")

    def show_result(self, path: str, record: dict):
        self.record, self.session_path = record, Path(path)
        self._loading = True
        try:
            loc, s = record["locators"], record["settings"]
            self.run.setText(loc["run"])
            self.reference.setText(loc["reference"])
            self.movie.setText(loc["movie"] or "")
            self.output.setText(str(self.session_path.parent))
            self.product.setCurrentText(s["product"])
            self.label.setText(s["label"])
            self.crop.setText(",".join(map(str, s["crop"])) if s["crop"] else "")
            self.rotation.setCurrentText(str(s["rotation"]))
            self.mirror.setChecked(s["mirror"])
            self.mode.setCurrentText(s["mode"])
            self.background.setCurrentText(s["background"])
            self.white.setValue(s["white_threshold"])
            for name, box in self.pose.items():
                box.setValue(s[name])
            self.table.setRowCount(0)
            for point in s["landmarks"]:
                self.add_row()
                row = self.table.rowCount()-1
                for col, value in enumerate((point["name"], *point["reference"], *point["source"], point["role"])):
                    self.table.setItem(row, col, QTableWidgetItem(str(value)))
            self.left.show_png(self.session_path / "reference.png")
            self.left.show_rect(tuple(s["crop"]) if s["crop"] else None)
            self.right.show_png(self.session_path / "source.png")
            self.right.image_overlay("reference", self.session_path / "edges.png")
            self.right.image_overlay("invalid", self.session_path / "invalid.png")
            solution = record["solution"]
            errors = {p["name"]: p["error_px"] for p in solution["landmarks"]}
            for row, point in enumerate(s["landmarks"]):
                self.table.item(row, 6).setText(f"{errors[point['name']]:.3f}")
            summaries = []
            for role, title in (("fit", "Fit"), ("check", "Held-out")):
                metric = solution["metrics"][role]
                summaries.append(f"{title}: {metric['count']} points, RMS {metric['rms_px']:.2f} px, max {metric['max_px']:.2f} px"
                                 if metric["count"] else f"{title}: no points")
            self.metrics.setText(" · ".join(summaries) + f" · Development tolerance: {s['tolerance_px']:g} px\n"
                                 + "; ".join(solution["reasons"]))
            self.left.mark_points(s["landmarks"], solution, reference=True)
            self.right.mark_points(s["landmarks"], solution)
            self.status.setText(solution["status"].replace("_", " ").upper() + " · source verification "
                                + record["source_verification"]["status"] + " · physical consistency not tested")
            self.details.setPlainText(json.dumps({"reasons": solution["reasons"], "residuals_in_source_pixels": solution["metrics"],
                                                 "landmarks": solution["landmarks"], "orientation_candidates": solution["candidates"],
                                                 "candidate_basis": solution["candidate_basis"],
                                                 "resources": record["resources"], "session": str(self.session_path)}, indent=2))
            self._display()
        finally:
            self._loading = False

    def _display(self, *_):
        if self.session_path is None:
            return
        item = self.right._overlays.get("reference")
        if item is None:
            return
        filename = "edges.png" if self.display_mode.currentIndex() == 0 else "overlay.png"
        item.setPixmap(QPixmap(str(self.session_path / filename)))
        item.setOpacity(self.opacity.value()/100)
        item.setVisible(self.display_mode.currentIndex() != 2 and self._blink_on)

    def _blink(self):
        self._blink_on = not self._blink_on
        self._display()

    def _stop_blink(self):
        self.blink_timer.stop()
        self._blink_on = True
        self._display()

    def fit_both(self):
        for canvas in (self.left, self.right):
            canvas.fitInView(canvas.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)
            canvas._update_smoothing()

    def native_scale(self):
        for canvas in (self.left, self.right):
            canvas.resetTransform()
            canvas._update_smoothing()

    def _finished(self, code: int, kind: str):
        for widget in self._input_widgets():
            widget.setEnabled(True)
        self.render.setEnabled(True)
        self.open_button.setEnabled(True)
        self.cancel.setEnabled(False)
        for name in ("scale", "angle", "tx", "ty"):
            self.pose[name].setEnabled(self.mode.currentText() == "manual")
        if code != 0:
            self.details.append(f"Worker exit {code} ({kind}); no accepted new result.")

    def closeEvent(self, event):  # noqa: N802
        self.client.stop()
        self.blink_timer.stop()
        self._job_dir.cleanup()
        super().closeEvent(event)
