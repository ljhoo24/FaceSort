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


import av  # noqa: E402


def make_video(path, colors, frames_per_color=90, fps=30, size=(64, 48)):
    """Encode solid-color frames (BGR gray value per segment) with mpeg4."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w") as c:
        s = c.add_stream("mpeg4", rate=fps)
        s.width, s.height = size
        s.pix_fmt = "yuv420p"
        for color in colors:
            img = np.full((size[1], size[0], 3), color, np.uint8)
            for _ in range(frames_per_color):
                for p in s.encode(av.VideoFrame.from_ndarray(img, format="bgr24")):
                    c.mux(p)
        for p in s.encode():
            c.mux(p)


def write_image(path, img):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(path.suffix, img)[1].tofile(str(path))
