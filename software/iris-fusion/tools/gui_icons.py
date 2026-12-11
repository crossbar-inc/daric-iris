"""Generate tiny deterministic PNG interface glyphs; no SVG plugin is bundled."""

from pathlib import Path

from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPolygonF


def generate() -> None:
    root = Path(__file__).resolve().parents[1] / "src/iris_gui/assets"
    root.mkdir(exist_ok=True)
    for name, color in (("dark", "#52606d"), ("light", "#b4bec9")):
        for direction in ("up", "down"):
            image = QImage(48, 32, QImage.Format.Format_ARGB32)
            image.fill(Qt.GlobalColor.transparent)
            painter = QPainter(image)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setPen(QPen(QColor(color), 5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap,
                               Qt.PenJoinStyle.RoundJoin))
            points = [(8, 10), (24, 24), (40, 10)]
            if direction == "up":
                points = [(x, 32 - y) for x, y in points]
            painter.drawPolyline(QPolygonF([QPointF(x, y) for x, y in points]))
            painter.end()
            assert image.save(str(root / f"chevron-{direction}-{name}.png"))
    for name, color in (("dark", "#132337"), ("light", "#ffffff")):
        image = QImage(64, 64, QImage.Format.Format_ARGB32)
        image.fill(Qt.GlobalColor.transparent)
        painter = QPainter(image)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(QColor(color), 6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap,
                           Qt.PenJoinStyle.RoundJoin))
        painter.drawPolyline(QPolygonF([QPointF(15, 32), QPointF(27, 44), QPointF(49, 20)]))
        painter.end()
        assert image.save(str(root / f"check-{name}.png"))


if __name__ == "__main__":
    generate()
