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
        # nextafter makes the cut inclusive: sim == threshold still merges
        distance_threshold=float(np.nextafter(1.0 - sim_threshold, np.inf)),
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


def merge_across(tracks: list[Track], sim_threshold: float) -> np.ndarray:
    """Centroid-linkage agglomerative merge of tracks with a cannot-link
    constraint: clusters sharing any video are never merged.
    Returns a cluster label per track (0..k-1)."""
    n = len(tracks)
    if n == 0:
        return np.empty(0, dtype=int)
    sums = np.stack([t.vec_sum for t in tracks]).astype(np.float64)
    cents = normalize(sums)
    vids = np.array([t.video_idx for t in tracks])
    S = cents @ cents.T
    S[vids[:, None] == vids[None, :]] = -np.inf  # includes diagonal
    members = [[i] for i in range(n)]
    videos = [{int(v)} for v in vids]
    alive = np.ones(n, dtype=bool)
    while True:
        i, j = divmod(int(np.argmax(S)), n)
        best = S[i, j]
        if not np.isfinite(best) or best < sim_threshold:  # -inf = blocked pair
            break
        sums[i] += sums[j]
        cents[i] = normalize(sums[i])
        members[i] += members[j]
        videos[i] |= videos[j]
        alive[j] = False
        S[j, :] = -np.inf
        S[:, j] = -np.inf
        row = cents @ cents[i]
        blocked = np.array([not alive[k] or bool(videos[i] & videos[k]) for k in range(n)])
        row[blocked] = -np.inf  # also blocks i itself
        S[i, :] = row
        S[:, i] = row
    labels = np.empty(n, dtype=int)
    for lab, i in enumerate(np.flatnonzero(alive)):
        labels[members[i]] = lab
    return labels


def nearest_other_sim(cents: np.ndarray) -> np.ndarray:
    """For each centroid, max cosine similarity to any other centroid (-1 if none)."""
    k = len(cents)
    if k < 2:
        return np.full(k, -1.0)
    S = cents @ cents.T
    np.fill_diagonal(S, -1.0)
    return S.max(axis=1)
