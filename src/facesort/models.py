from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class VideoItem:
    video: Path
    sheet: Path | None


@dataclass(eq=False)
class FaceRecord:
    source: str            # "frame:<sec>" or "sheet:<x>,<y>"
    embedding: np.ndarray  # (512,) float32, L2-normalized
    det_score: float
    size: float            # min(bbox w, h) in px
    yaw: float             # degrees
    blur: float            # Laplacian variance of aligned 112px crop
    crop_jpg: bytes = b""
    center: tuple[float, float] | None = None  # in the analyzed image; not cached
