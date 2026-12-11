"""Run preferences dialog. Selection/readiness and decoding remain in the core/worker."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from iris_core.run_inputs import RunPreferences

from .controls import BoundedComboBox, WrappingButton, WrappingCheckBox
from .theme import ensure_theme, role
from .workflow import section

OUTPUT_FORMAT_LABELS = {"full": "Full package (ZIP)", "compact": "Minimum (ZIP)"}


class RunSettingsDialog(QDialog):
    def __init__(self, preferences: RunPreferences, parent=None):
        super().__init__(parent)
        role(self, "window")
        self.setWindowTitle("Settings")
        self.preferences = preferences
        self.latest = WrappingCheckBox("Use the latest video in this folder")
        self.latest.setChecked(preferences.latest_video)
        self.video = QLineEdit(preferences.video_folder)
        self.video.setAccessibleName("Input video folder")
        self.latest_images = WrappingCheckBox("Use PNG images from the latest capture subfolder")
        self.latest_images.setChecked(preferences.latest_images)
        self.images = QLineEdit(preferences.images_folder)
        self.images.setAccessibleName("PNG capture parent folder")
        self.gds_enabled = WrappingCheckBox("Load this processed GDS layout automatically")
        self.gds_enabled.setChecked(preferences.default_gds)
        self.gds = QLineEdit(preferences.gds_folder)
        self.gds.setAccessibleName("Default processed GDS folder")
        self.error = QLabel()
        self.error.setTextFormat(Qt.TextFormat.PlainText)
        self.error.setWordWrap(True)
        role(self.error, "problem")
        self.error.hide()
        outer = QVBoxLayout(self)
        outer.setContentsMargins(20, 20, 20, 20)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)
        scroll.setWidget(content)
        outer.addWidget(scroll, 1)
        appearance_section, appearance_layout = section("Appearance")
        self.appearance = BoundedComboBox()
        self.appearance.setAccessibleName("App appearance")
        for label, mode in (("Follow system", "system"), ("Bright", "light"), ("Dark", "dark")):
            self.appearance.addItem(label, mode)
        self.appearance.setCurrentIndex(self.appearance.findData(ensure_theme().preference))
        appearance_layout.addWidget(self.appearance)
        layout.addWidget(appearance_section)
        self.output_mode = BoundedComboBox()
        for mode, label in OUTPUT_FORMAT_LABELS.items():
            self.output_mode.addItem(label, mode)
        self.output_mode.setCurrentIndex(self.output_mode.findData(preferences.output_mode))
        self.output_mode.setAccessibleName("Output Format")
        def source_changed(other, checked):
            if checked:
                other.setChecked(False)
        self.latest.toggled.connect(lambda checked: source_changed(self.latest_images, checked))
        self.latest_images.toggled.connect(lambda checked: source_changed(self.latest, checked))
        output_section, output_layout = section("Output Format")
        layout.addWidget(output_section)
        output_layout.addWidget(self.output_mode)
        output_hint = QLabel("Minimum saves the result images, saved views and original inputs. "
                             "Full package also keeps source frames and maps for later inspection. "
                             "Both support all tools while the current result is open.")
        output_hint.setWordWrap(True)
        role(output_hint, "secondary")
        output_layout.addWidget(output_hint)
        input_section, input_layout = section("Automatic input", "Choose one source, or leave both off to select files in Run & Results.")
        layout.addWidget(input_section)
        gds_section, gds_layout = section("Default GDS layout")
        layout.addWidget(gds_section)
        self.hints: list[QLabel] = [output_hint]
        for group, toggle, field, title, hint in (
            (input_layout, self.latest, self.video, "Select video folder",
             "Each run uses the most recently modified MP4, MOV or M4V directly in this folder."),
            (input_layout, self.latest_images, self.images, "Select PNG capture parent folder",
             "Each run uses PNGs inside the subfolder with the highest four-digit prefix "
             "(0002_ before 0001_). Other files and folder names are ignored."),
            (gds_layout, self.gds_enabled, self.gds, "Select processed GDS folder",
             "Choose a prepared reference folder or its parent. Turn this option off to stop loading it automatically."),
        ):
            group.addWidget(toggle)
            row = QHBoxLayout()
            row.addWidget(field, 1)
            browse = WrappingButton("Browse…")
            browse.clicked.connect(lambda _=False, f=field, t=title: self._browse(f, t))
            field.setEnabled(toggle.isChecked())
            browse.setEnabled(toggle.isChecked())
            toggle.toggled.connect(field.setEnabled)
            toggle.toggled.connect(browse.setEnabled)
            row.addWidget(browse)
            group.addLayout(row)
            label = QLabel(hint)
            label.setWordWrap(True)
            role(label, "secondary")
            self.hints.append(label)
            group.addWidget(label)
        layout.addStretch(1)
        outer.addWidget(self.error)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        outer.addWidget(buttons)
        available = self.screen().availableGeometry()
        self.resize(min(600, available.width() - 32), min(736, available.height() - 64))

    def _browse(self, field: QLineEdit, title: str) -> None:
        path = QFileDialog.getExistingDirectory(self, title, field.text())
        if path:
            field.setText(path)

    def _accept(self) -> None:
        try:
            prefs = RunPreferences(self.latest.isChecked(), self.video.text().strip(),
                                   self.gds_enabled.isChecked(), self.gds.text().strip(), self.output_mode.currentData(),
                                   self.latest_images.isChecked(), self.images.text().strip())
            prefs = RunPreferences.from_json(prefs.to_json())
            for enabled, folder, name in ((prefs.latest_video, prefs.video_folder, "Video"),
                                          (prefs.latest_images, prefs.images_folder, "PNG capture parent"),
                                          (prefs.default_gds, prefs.gds_folder, "Processed GDS")):
                if enabled and not Path(folder).is_dir():
                    raise ValueError(f"{name} folder is unavailable. Choose an existing folder.")
            if prefs.default_gds:
                p = Path(prefs.gds_folder)
                if not (p / "manifest.json").is_file() and not (p / "reference/manifest.json").is_file():
                    raise ValueError("Choose a prepared GDS reference folder or its immediate parent.")
            self.preferences = prefs
        except (OSError, ValueError) as exc:
            self.error.setText(str(exc))
            self.error.show()
            return
        self.accept()
