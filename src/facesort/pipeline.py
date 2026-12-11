from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

import numpy as np

from facesort.cache import FaceCache, file_key
from facesort.cluster import Track, build_tracks, cluster_within, merge_across, nearest_other_sim, normalize
from facesort.config import Config
from facesort.faces import Analyzer
from facesort.frames import sample_frames, sheet_tiles
from facesort.gallery import Gallery
from facesort.models import FaceRecord, VideoItem
from facesort.quality import passes

NOFACE = "_noface"
UNSURE = "_unsure"
CROPS_PER_VIDEO = 3


@dataclass
class VideoAssignment:
    item: VideoItem
    person: str                       # folder name, UNSURE or NOFACE
    others: list[str] = field(default_factory=list)
    crops: list[bytes] = field(default_factory=list)
    vec_sum: np.ndarray | None = None  # primary track's embedding sum; None for NOFACE


@dataclass
class PersonInfo:
    name: str
    vec_sum: np.ndarray
    is_new: bool


@dataclass
class PlanResult:
    assignments: list[VideoAssignment]
    people: dict[str, PersonInfo]


def extract_one(item: VideoItem, cfg: Config, analyzer: Analyzer) -> list[FaceRecord]:
    faces: list[FaceRecord] = []
    for src, img in sample_frames(item.video, cfg.frames_per_video, cfg.frame_margin):
        faces += analyzer.analyze(img, src)
    if cfg.use_sheet and item.sheet is not None:
        for src, img in sheet_tiles(item.sheet, cfg.sheet_tile):
            faces += analyzer.analyze(img, src)
    return faces


def _sheet_sig(item: VideoItem, cfg: Config) -> str:
    if not cfg.use_sheet or item.sheet is None:
        return "nosheet"
    try:
        return file_key(item.sheet)  # name, size, mtime + content probe hash
    except OSError:
        return "nosheet"


def extract_all(
    items: list[VideoItem],
    cfg: Config,
    analyzer: Analyzer,
    cache: FaceCache,
    progress: Callable[[int, int, VideoItem], None] | None = None,
) -> list[list[FaceRecord]]:
    out = []
    for i, item in enumerate(items):
        key = f"{cfg.extract_key()}|{_sheet_sig(item, cfg)}"
        faces = cache.get(item.video, key)
        if faces is None:
            faces = extract_one(item, cfg, analyzer)
            cache.put(item.video, key, faces)
        out.append([f for f in faces if passes(f, cfg)])
        if progress:
            progress(i + 1, len(items), item)
    return out


def build_plan(
    items: list[VideoItem],
    faces: list[list[FaceRecord]],
    cfg: Config,
    gallery: Gallery,
    taken: Iterable[str] = (),
) -> PlanResult:
    tracks: list[Track] = []
    for vi, fs in enumerate(faces):
        if not fs:
            continue
        emb = np.stack([f.embedding for f in fs])
        tracks += build_tracks(vi, emb, cluster_within(emb, cfg.within_sim), cfg.min_track_faces)

    labels = merge_across(tracks, cfg.merge_sim)
    k = int(labels.max()) + 1 if len(labels) else 0
    dim = tracks[0].vec_sum.shape[0] if tracks else 512
    sums = np.zeros((k, dim))
    n_tracks = np.zeros(k, dtype=int)
    for t, c in zip(tracks, labels):
        sums[c] += t.vec_sum
        n_tracks[c] += 1

    names, matched = gallery.assign_names(sums, n_tracks.tolist(), cfg.gallery_sim, taken)
    cents = normalize(sums)
    near = nearest_other_sim(cents)
    if k and gallery.names:
        near = np.maximum(near, (cents @ normalize(gallery.sums).T).max(axis=1))
    unsure = [n_tracks[c] == 1 and not matched[c] and near[c] >= cfg.unsure_sim for c in range(k)]

    by_video: dict[int, list[tuple[Track, int]]] = {}
    for t, c in zip(tracks, labels):
        by_video.setdefault(t.video_idx, []).append((t, int(c)))

    people: dict[str, PersonInfo] = {}
    assignments = []
    for vi, item in enumerate(items):
        entries = sorted(by_video.get(vi, []), key=lambda e: e[0].count, reverse=True)
        if not entries:
            assignments.append(VideoAssignment(item, NOFACE))
            continue
        primary, c = entries[0]
        best = sorted(primary.face_idx, key=lambda j: -faces[vi][j].det_score)[:CROPS_PER_VIDEO]
        crops = [faces[vi][j].crop_jpg for j in best]
        # secondary people; "?" marks ones whose identity is uncertain
        others = sorted({names[oc] + ("?" if unsure[oc] else "") for _, oc in entries[1:]} - {names[c]})
        # vec_sum is kept for UNSURE too: if the user reassigns it in plan.json,
        # apply can still teach the gallery (apply skips entries left as UNSURE)
        vec = primary.vec_sum.copy()
        if unsure[c]:
            person = UNSURE
        else:
            person = names[c]
            people.setdefault(person, PersonInfo(person, sums[c].copy(), not matched[c]))
        assignments.append(VideoAssignment(item, person, others, crops, vec))
    return PlanResult(assignments, people)
