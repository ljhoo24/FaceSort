from __future__ import annotations

import cv2
import numpy as np

from facesort.models import FaceRecord

TINY_JPG = cv2.imencode(".jpg", np.full((8, 8, 3), 128, np.uint8))[1].tobytes()


def _norm(x):
    x = np.asarray(x, dtype=np.float64)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def identities(k, dim=512, seed=0):
    """k random unit vectors (≈orthogonal in 512-d)."""
    return _norm(np.random.default_rng(seed).normal(size=(k, dim)))


def samples(base, n, sigma=0.035, seed=1):
    """n noisy samples of one identity; pairwise cos ≈ 0.6 at sigma=0.035."""
    rng = np.random.default_rng(seed)
    return _norm(base + sigma * rng.normal(size=(n, base.shape[0]))).astype(np.float32)


def face(emb, source="frame:0", det=0.9, size=100.0, yaw=0.0, blur=100.0):
    return FaceRecord(
        source=source, embedding=np.asarray(emb, np.float32), det_score=det,
        size=size, yaw=yaw, blur=blur, crop_jpg=TINY_JPG,
    )
