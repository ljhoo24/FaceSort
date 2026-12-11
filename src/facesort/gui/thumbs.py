"""Face-crop thumbnails: JPEG bytes -> QPixmap."""
from __future__ import annotations

from collections.abc import Sequence

from PySide6.QtCore import QRect, Qt
from PySide6.QtGui import QColor, QPainter, QPixmap

GAP = 2


def pixmap_from_jpeg(data: bytes) -> QPixmap:
    """Decode JPEG bytes; returns a null pixmap if the data is not a valid image."""
    pm = QPixmap()
    pm.loadFromData(data)
    return pm


def _square(pm: QPixmap, size: int) -> QPixmap:
    """Scale to cover size x size, then center-crop."""
    scaled = pm.scaled(size, size, Qt.AspectRatioMode.KeepAspectRatioByExpanding, Qt.TransformationMode.SmoothTransformation)
    x, y = (scaled.width() - size) // 2, (scaled.height() - size) // 2
    return scaled.copy(x, y, size, size)


def strip_pixmap(crops: Sequence[bytes], size: int = 56, max_n: int = 3) -> QPixmap:
    """Up to max_n crops side by side; a gray placeholder square if none decode."""
    pms = [p for p in (pixmap_from_jpeg(c) for c in crops) if not p.isNull()][:max_n]
    n = max(1, len(pms))
    out = QPixmap(n * size + (n - 1) * GAP, size)
    out.fill(Qt.GlobalColor.transparent)
    painter = QPainter(out)
    try:
        if not pms:
            painter.fillRect(QRect(0, 0, size, size), QColor(128, 128, 128, 90))
        for i, pm in enumerate(pms):
            painter.drawPixmap(i * (size + GAP), 0, _square(pm, size))
    finally:
        painter.end()
    return out
