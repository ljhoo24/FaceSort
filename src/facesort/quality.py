from __future__ import annotations

import cv2
import numpy as np

from facesort.config import Config
from facesort.models import FaceRecord


def laplacian_var(img: np.ndarray) -> float:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def passes(face: FaceRecord, cfg: Config) -> bool:
    min_px = cfg.min_sheet_face_px if face.source.startswith("sheet") else cfg.min_face_px
    return (
        face.det_score >= cfg.min_det_score
        and face.size >= min_px
        and abs(face.yaw) <= cfg.max_abs_yaw
        and face.blur >= cfg.min_blur
    )
