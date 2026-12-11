from __future__ import annotations

import cv2
import numpy as np

# ArcFace canonical 5-point template for a 112x112 crop
# (left eye, right eye, nose, left mouth, right mouth)
ARCFACE_DST = np.array(
    [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
     [41.5493, 92.3655], [70.7299, 92.2041]],
    dtype=np.float64,
)


def similarity_transform(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Least-squares similarity (Umeyama) mapping src->dst, as a 2x3 matrix."""
    src = np.asarray(src, np.float64)
    dst = np.asarray(dst, np.float64)
    mu_s, mu_d = src.mean(0), dst.mean(0)
    sc, dc = src - mu_s, dst - mu_d
    cov = dc.T @ sc / len(src)
    U, S, Vt = np.linalg.svd(cov)
    d = np.ones(2)
    if np.linalg.det(cov) < 0:
        d[-1] = -1
    R = U @ np.diag(d) @ Vt
    scale = (S * d).sum() / ((sc ** 2).sum() / len(src))
    M = np.zeros((2, 3))
    M[:, :2] = scale * R
    M[:, 2] = mu_d - scale * R @ mu_s
    return M


def norm_crop(img: np.ndarray, kps: np.ndarray, size: int = 112) -> np.ndarray:
    M = similarity_transform(kps, ARCFACE_DST * (size / 112.0))
    return cv2.warpAffine(img, M, (size, size), borderValue=0.0)


def estimate_yaw(kps: np.ndarray) -> float:
    """Rough head yaw (degrees) from 5 landmarks: where the nose sits between
    the eyes. 0 = frontal; |yaw| grows toward 90 for profiles."""
    le, re, nose = kps[0], kps[1], kps[2]
    span = float(re[0] - le[0])
    if abs(span) < 1e-6:
        return 90.0
    ratio = float(nose[0] - le[0]) / span
    return float(np.degrees(np.arctan2(ratio - 0.5, 0.4)))
