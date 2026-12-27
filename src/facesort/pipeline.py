from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from facesort.cache import FaceCache, file_key
from facesort.cluster import Track, build_tracks, cluster_within, merge_across, nearest_other_sim, normalize
from facesort.config import Config
from facesort.faces import Analyzer
from facesort.frames import UnreadableVideo, check_readable, sample_frames, sheet_tiles
from facesort.gallery import PERSON_RE, Gallery
from facesort.models import FaceRecord, VideoItem
from facesort.quality import passes

NOFACE = "_noface"
UNSURE = "_unsure"
SPECIAL = (UNSURE, NOFACE)
LOW_CONFIDENCE = 0.60  # folders below this are highlighted for review
CROPS_PER_VIDEO = 3
CROPS_PER_FOLDER = 6

FOLDER = "folder"
VIDEO = "video"


@dataclass
class VideoAssignment:
    item: VideoItem
    person: str                       # folder name, UNSURE or NOFACE
    others: list[str] = field(default_factory=list)
    crops: list[bytes] = field(default_factory=list)
    vec_sum: np.ndarray | None = None  # primary track's embedding sum; None for NOFACE
    weight: int = 0                    # primary track's face count (folder vote weight)


@dataclass
class Unit:
    """What gets moved: a folder directly under the input root (whole), or a single video."""
    kind: str                     # FOLDER or VIDEO
    path: Path                    # the folder, or the video
    sheet: Path | None            # VIDEO only
    person: str                   # target (editable in plan.json)
    auto_person: str              # what the analysis decided
    confidence: float | None      # FOLDER: winner's share of the weighted votes
    votes: dict[str, int]         # FOLDER: person -> summed weight
    others: list[str]             # FOLDER: minority vote names; VIDEO: co-stars
    crops: list[bytes]
    videos: list[VideoAssignment]


@dataclass
class PersonInfo:
    name: str
    vec_sum: np.ndarray
    is_new: bool


@dataclass
class PlanResult:
    assignments: list[VideoAssignment]
    people: dict[str, PersonInfo]
    units: list[Unit] = field(default_factory=list)


def _add_tile_face(faces: list[FaceRecord], tile: str, face: FaceRecord, cfg: Config) -> None:
    """Add a face found in the sheet tile "sheet:<x>,<y>" unless an overlapping tile already
    gave the same one; the better detection of the two is kept, first of all one that passes
    the quality filter."""
    def rank(f: FaceRecord):
        return passes(f, cfg), f.size, f.det_score

    if face.center is not None:
        x, y = (int(v) for v in tile.partition(":")[2].split(","))
        face.center = (face.center[0] + x, face.center[1] + y)
        for i, other in enumerate(faces):
            if other.center is None or other.source == face.source:  # one tile: different faces
                continue
            distance = np.hypot(face.center[0] - other.center[0], face.center[1] - other.center[1])
            if distance < 0.5 * max(face.size, other.size):
                if rank(face) > rank(other):
                    faces[i] = face  # e.g. the tile border cut the other one
                return
    faces.append(face)


def extract_one(item: VideoItem, cfg: Config, analyzer: Analyzer) -> list[FaceRecord]:
    """Raises UnreadableVideo if the video can't be opened and its sheet shows no face either."""
    faces: list[FaceRecord] = []
    n_frames = 0
    for src, img in sample_frames(item.video, cfg.frames_per_video, cfg.frame_margin):
        n_frames += 1
        faces += analyzer.analyze(img, src)
    if cfg.use_sheet and item.sheet is not None:
        sheet_faces: list[FaceRecord] = []
        for src, img in sheet_tiles(item.sheet, cfg.sheet_tile):
            for face in analyzer.analyze(img, src):
                _add_tile_face(sheet_faces, src, face, cfg)
        faces += sheet_faces
    if not n_frames and not faces:
        check_readable(item.video)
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
    on_unreadable: Callable[[VideoItem, OSError], None] | None = None,
) -> list[list[FaceRecord] | None]:
    """Faces per item. With `on_unreadable`, a video that can't be opened (locked, deleted,
    offline, damaged) is reported there and gets None instead of ending the whole run."""
    out: list[list[FaceRecord] | None] = []
    for i, item in enumerate(items):
        key = f"{cfg.extract_key()}|{_sheet_sig(item, cfg)}"
        unreadable = None
        faces = None
        try:
            faces = cache.get(item.video, key)
        except OSError as e:
            unreadable = e
        cached = faces is not None
        if not cached and unreadable is None:
            try:
                faces = extract_one(item, cfg, analyzer)
            except UnreadableVideo as e:  # other OSErrors (model download) do end the run
                unreadable = e
        if faces is not None and unreadable is None and not cached:
            try:
                cache.put(item.video, key, faces)
            except OSError as e:
                unreadable = e
        if unreadable is None:
            out.append([f for f in faces if passes(f, cfg)])
        elif on_unreadable is None:
            raise unreadable
        else:
            on_unreadable(item, unreadable)
            out.append(None)
        if progress:
            progress(i + 1, len(items), item)
    return out


def build_plan(
    items: list[VideoItem],
    faces: list[list[FaceRecord]],
    cfg: Config,
    gallery: Gallery,
    taken: Iterable[str] = (),
    input_root: Path | None = None,
) -> PlanResult:
    """Per-video decisions, grouped into units (folders under `input_root` when
    cfg.folder_units, otherwise one unit per video)."""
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
        assignments.append(VideoAssignment(item, person, others, crops, vec, primary.count))

    units = group_units(assignments, input_root, cfg.folder_units)
    new_names = {names[c] for c in range(k) if not matched[c]}
    people = _compact_new_names(units, people, new_names)
    return PlanResult(assignments, people, units)


def _unit_folder(video: Path, input_root: Path | None) -> Path | None:
    """`input_root/X` if the video lies somewhere under it, None for root-level videos."""
    if input_root is None:
        return None
    try:
        rel = video.relative_to(input_root)
    except ValueError:
        return None
    return input_root / rel.parts[0] if len(rel.parts) > 1 else None


def _video_unit(a: VideoAssignment) -> Unit:
    return Unit(VIDEO, a.item.video, a.item.sheet, a.person, a.person, None, {}, list(a.others),
                list(a.crops), [a])


def _folder_unit(folder: Path, vids: list[VideoAssignment]) -> Unit:
    votes: dict[str, int] = {}
    n_videos: Counter[str] = Counter()
    for a in vids:
        if a.person in SPECIAL or a.weight <= 0:
            continue  # no faces counted -> no vote; all-zero folders use the fallback below
        votes[a.person] = votes.get(a.person, 0) + a.weight
        n_videos[a.person] += 1
    rank = sorted(votes, key=lambda p: (-votes[p], -n_videos[p], p))  # ties: more videos, then name
    if rank:
        winner = rank[0]
        confidence = votes[winner] / sum(votes.values())
    else:
        winner = UNSURE if any(a.person == UNSURE for a in vids) else NOFACE
        confidence = None
    crops = [c for a in vids if a.person == winner for c in a.crops][:CROPS_PER_FOLDER]
    return Unit(FOLDER, folder, None, winner, winner, confidence, {p: votes[p] for p in rank}, rank[1:],
                crops, list(vids))


def group_units(
    assignments: list[VideoAssignment], input_root: Path | None, folder_units: bool
) -> list[Unit]:
    """Videos under `input_root/X/...` form one folder unit per X (weighted vote of their
    primary people); root-level videos, or all of them when not folder_units, stay single."""
    keyed: dict[Path, list[VideoAssignment]] = {}
    order: list[Path | VideoAssignment] = []
    for a in assignments:
        folder = _unit_folder(a.item.video, input_root) if folder_units else None
        if folder is None:
            order.append(a)
        else:
            if folder not in keyed:
                keyed[folder] = []
                order.append(folder)
            keyed[folder].append(a)
    return [_folder_unit(k, keyed[k]) if isinstance(k, Path) else _video_unit(k) for k in order]


def _person_num(name: str) -> int:
    return int(PERSON_RE.match(name).group(1))  # type: ignore[union-attr]


def _compact_new_names(
    units: list[Unit], people: dict[str, PersonInfo], new_names: set[str]
) -> dict[str, PersonInfo]:
    """New Person_NNNN names (`new_names`: all generated this run) that win no unit - lost
    folder votes, co-stars, unsure clusters - leave gaps in the numbering: renumber the
    winners (most units first) from the first new number, then the rest after them, so
    every reference stays distinct. Gallery names are untouched. Renames the units and
    their videos in place; returns the renamed people."""
    new = sorted((n for n in new_names if PERSON_RE.match(n)), key=_person_num)
    used = Counter(u.person for u in units)
    if all(n in used for n in new):
        return people
    order = sorted((n for n in new if n in used), key=lambda n: (-used[n], _person_num(n)))
    order += [n for n in new if n not in used]
    start = _person_num(new[0])
    mapping = {old: f"Person_{start + i:04d}" for i, old in enumerate(order)}

    def m(name: str) -> str:
        if name.endswith("?"):
            return mapping.get(name[:-1], name[:-1]) + "?"
        return mapping.get(name, name)

    for u in units:
        for a in u.videos:
            a.person = m(a.person)
            a.others = sorted(m(o) for o in a.others)
        u.person, u.auto_person = m(u.person), m(u.auto_person)
        u.votes = {m(k): v for k, v in u.votes.items()}
        u.others = list(u.videos[0].others) if u.kind == VIDEO else [m(o) for o in u.others]
    return {m(k): PersonInfo(m(k), p.vec_sum, p.is_new) for k, p in people.items()}
