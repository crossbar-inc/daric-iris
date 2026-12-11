"""Owner-supplied branding, displayed without modifying the source asset."""

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QLabel

ASSETS = Path(__file__).parent / "assets"


class BrandLogo(QLabel):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("crossbarLogo")
        self.setAccessibleName("Crossbar Inc.")
        self.setToolTip("Crossbar Inc.")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setContentsMargins(12, 4, 12, 4)
        # Keep the original raster for high-DPI displays; Qt handles device scaling.
        pixmap = QPixmap(str(ASSETS / "crossbar.png"))
        pixmap.setDevicePixelRatio(1.75 / .85)
        self.setPixmap(pixmap)
        self.setStyleSheet("QLabel#crossbarLogo {background:#ffffff;border-radius:8px;}")
