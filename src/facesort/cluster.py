from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.cluster import AgglomerativeClustering


def normalize(x) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def cluster_within(emb: np.ndarray, sim_threshold: float) -> np.ndarray:
    """Average-linkage cosine clustering of one video's faces."""
    n = len(emb)
    if n == 0:
        return np.empty(0, dtype=int)
    if n == 1:
        return np.zeros(1, dtype=int)
    model = AgglomerativeClustering(
        n_clusters=None, metric="cosine", linkage="average",
        distance_threshold=1.0 - sim_threshold,
    )
    return model.fit_predict(emb).astype(int)


@dataclass(eq=False)
class Track:
    """One person inside one video."""
    video_idx: int
    face_idx: list[int]
    vec_sum: np.ndarray

    @property
    def count(self) -> int:
        return len(self.face_idx)

    @property
    def centroid(self) -> np.ndarray:
        return normalize(self.vec_sum)


def build_tracks(video_idx: int, emb: np.ndarray, labels: np.ndarray, min_faces: int) -> list[Track]:
    emb = np.asarray(emb, dtype=np.float64)
    all_tracks = []
    for lab in np.unique(labels):
        idx = np.flatnonzero(labels == lab)
        all_tracks.append(Track(video_idx, idx.tolist(), emb[idx].sum(axis=0)))
    all_tracks.sort(key=lambda t: t.count, reverse=True)
    kept = [t for t in all_tracks if t.count >= min_faces]
    if not kept and all_tracks:
        kept = all_tracks[:1]
    return kept
