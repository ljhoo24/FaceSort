from pathlib import Path

import numpy as np

from facesort.cache import FaceCache
from facesort.cluster import normalize
from facesort.config import Config
from facesort.gallery import Gallery
from facesort.models import VideoItem
from facesort.pipeline import FOLDER, NOFACE, UNSURE, VIDEO, VideoAssignment, build_plan, extract_all, group_units
from helpers import face, identities, make_video, samples, write_image

CFG = Config()


def items(n):
    return [VideoItem(Path(f"v{i}.mp4"), None) for i in range(n)]


def faces_of(*groups):
    return [face(e) for g in groups for e in g]


def test_same_person_across_videos_shares_folder():
    a, b = identities(2)
    faces = [faces_of(samples(a, 8, seed=1)), faces_of(samples(a, 8, seed=2)), faces_of(samples(b, 8, seed=3))]
    r = build_plan(items(3), faces, CFG, Gallery())
    p = [x.person for x in r.assignments]
    assert p[0] == p[1] != p[2]
    assert set(r.people) == {p[0], p[2]}
    assert all(info.is_new for info in r.people.values())
    assert r.assignments[0].crops
    assert all(x.vec_sum is not None and x.vec_sum.shape == (512,) for x in r.assignments)
    assert [x.weight for x in r.assignments] == [8, 8, 8]       # primary track face count
    assert [u.kind for u in r.units] == [VIDEO] * 3             # no input_root -> per video


def test_multi_person_video_goes_to_primary():
    a, b = identities(2)
    faces = [faces_of(samples(a, 10, seed=1), samples(b, 4, seed=2)), faces_of(samples(b, 10, seed=3))]
    r = build_plan(items(2), faces, CFG, Gallery())
    v0, v1 = r.assignments
    assert v1.person == "Person_0001"      # B appears in 2 videos -> numbered first
    assert v0.person == "Person_0002"      # A is primary in v0
    assert v0.others == ["Person_0001"]


def test_noface():
    r = build_plan(items(1), [[]], CFG, Gallery())
    assert r.assignments[0].person == NOFACE and r.people == {}


def test_gallery_name_reused():
    a = identities(1)[0]
    r = build_plan(items(1), [faces_of(samples(a, 8))], CFG, Gallery(["홍길동"], a[None] * 5))
    assert r.assignments[0].person == "홍길동"
    assert r.people["홍길동"].is_new is False


def test_gray_zone_goes_to_unsure():
    a = identities(1)[0]
    r0 = np.random.default_rng(9).normal(size=512)
    o = normalize(r0 - (r0 @ a) * a)
    x = normalize(0.45 * a + np.sqrt(1 - 0.45 ** 2) * o)   # cos(a, x) = 0.45
    faces = [faces_of(samples(a, 10, sigma=0.01, seed=1)), faces_of(samples(x, 10, sigma=0.01, seed=2))]
    r = build_plan(items(2), faces, CFG, Gallery())
    assert [x.person for x in r.assignments] == [UNSURE, UNSURE]
    assert r.people == {}
    assert all(x.vec_sum is not None for x in r.assignments)  # kept for manual reassignment


class CountingAnalyzer:
    def __init__(self):
        self.calls = 0
        self.emb = identities(1)[0]

    def analyze(self, img, source):
        self.calls += 1
        return [face(self.emb, source=source), face(self.emb, source=source, det=0.1)]


def test_extract_all_filters_and_caches(tmp_path):
    v = tmp_path / "a.mp4"
    make_video(v, [60])
    write_image(tmp_path / "a.jpg", np.full((48, 64, 3), 60, np.uint8))
    item = VideoItem(v, tmp_path / "a.jpg")
    cfg = Config(frames_per_video=5)
    cache = FaceCache(tmp_path / "c.sqlite")
    an = CountingAnalyzer()
    out = extract_all([item], cfg, an, cache)
    assert an.calls >= 2                                   # frames + sheet
    assert len(out[0]) == an.calls                         # det=0.1 faces filtered
    assert any(f.source.startswith("sheet") for f in out[0])
    an2 = CountingAnalyzer()
    out2 = extract_all([item], cfg, an2, cache)
    assert an2.calls == 0 and len(out2[0]) == len(out[0])


def test_sheet_change_invalidates_cache(tmp_path):
    v = tmp_path / "a.mp4"
    make_video(v, [60])
    sheet = tmp_path / "a.jpg"
    write_image(sheet, np.full((48, 64, 3), 60, np.uint8))
    item = VideoItem(v, sheet)
    cfg = Config(frames_per_video=5)
    cache = FaceCache(tmp_path / "c.sqlite")
    extract_all([item], cfg, CountingAnalyzer(), cache)
    write_image(sheet, np.full((96, 128, 3), 200, np.uint8))
    an2 = CountingAnalyzer()
    extract_all([item], cfg, an2, cache)
    assert an2.calls > 0


# --- units ----------------------------------------------------------------

ROOT = Path("R")


def va(rel, person, weight=5, crops=1, sheet=None):
    return VideoAssignment(VideoItem(ROOT / rel, sheet), person, [], [bytes([len(rel), k]) for k in range(crops)],
                           None, weight)


def test_folder_vote_is_weighted_by_face_count():
    vids = [va("X/a.mp4", "P1", 5), va("X/b.mp4", "P2", 20), va("X/sub/c.mp4", "P1", 5)]
    [u] = group_units(vids, ROOT, True)
    assert (u.kind, u.path, u.sheet) == (FOLDER, ROOT / "X", None)
    assert u.person == u.auto_person == "P2"                    # 20 > 5 + 5 despite fewer videos
    assert u.votes == {"P2": 20, "P1": 10}
    assert u.confidence == 20 / 30
    assert u.others == ["P1"]
    assert u.crops == vids[1].crops                             # only from agreeing videos
    assert u.videos == vids


def test_folder_vote_ties_prefer_more_videos_then_name():
    [u] = group_units([va("X/a.mp4", "P1", 10), va("X/b.mp4", "P2", 5), va("X/c.mp4", "P2", 5)], ROOT, True)
    assert u.person == "P2" and u.confidence == 0.5
    [u] = group_units([va("X/a.mp4", "Bob", 10), va("X/b.mp4", "Alice", 10)], ROOT, True)
    assert u.person == "Alice" and u.others == ["Bob"]


def test_folder_vote_ignores_special_videos():
    [u] = group_units([va("X/a.mp4", "P1", 3), va("X/b.mp4", UNSURE, 50), va("X/c.mp4", NOFACE, 0, 0)], ROOT, True)
    assert u.person == "P1" and u.votes == {"P1": 3} and u.confidence == 1.0


def test_folder_without_votes():
    [u] = group_units([va("X/a.mp4", NOFACE, 0, 0), va("X/b.mp4", NOFACE, 0, 0)], ROOT, True)
    assert (u.person, u.confidence, u.votes, u.others, u.crops) == (NOFACE, None, {}, [], [])
    vids = [va("X/a.mp4", NOFACE, 0, 0), va("X/b.mp4", UNSURE, 7, 2)]
    [u] = group_units(vids, ROOT, True)
    assert u.person == UNSURE and u.confidence is None and u.crops == vids[1].crops


def test_folder_vote_counts_only_real_weights():
    [u] = group_units([va("X/a.mp4", "P1", 0), va("X/b.mp4", "P1", 0), va("X/c.mp4", "P2", 3)], ROOT, True)
    assert u.person == "P2" and u.votes == {"P2": 3} and u.confidence == 1.0
    [u] = group_units([va("X/a.mp4", "P1", 0), va("X/b.mp4", UNSURE, 0)], ROOT, True)
    assert (u.person, u.confidence, u.votes) == (UNSURE, None, {})
    [u] = group_units([va("X/a.mp4", "P1", 0)], ROOT, True)
    assert (u.person, u.confidence, u.votes, u.others) == (NOFACE, None, {}, [])


def test_folder_crops_capped():
    [u] = group_units([va(f"X/{i}.mp4", "P1", 5, 3) for i in range(4)], ROOT, True)
    assert len(u.crops) == 6


def test_root_videos_and_per_video_mode():
    vids = [va("X/a.mp4", "P1"), va("r.mp4", "P2", sheet=ROOT / "r_s.jpg"), va("Y/b.mp4", "P1")]
    vids[1].others = ["P3?"]
    units = group_units(vids, ROOT, True)
    assert [(u.kind, u.path) for u in units] == [(FOLDER, ROOT / "X"), (VIDEO, ROOT / "r.mp4"), (FOLDER, ROOT / "Y")]
    r = units[1]
    assert (r.sheet, r.person, r.auto_person, r.confidence, r.votes, r.others) == (
        ROOT / "r_s.jpg", "P2", "P2", None, {}, ["P3?"])
    assert r.videos == [vids[1]]
    for units in (group_units(vids, ROOT, False), group_units(vids, None, True)):
        assert [(u.kind, u.path) for u in units] == [(VIDEO, v.item.video) for v in vids]


def test_unused_new_names_are_compacted():
    a, b, c = identities(3, seed=5)
    faces = [faces_of(samples(a, 8, seed=s)) for s in (1, 2, 3)]       # A: 3 tracks -> Person_0001
    faces += [faces_of(samples(b, 3, seed=s)) for s in (4, 5)]         # B: 2 tracks -> Person_0002
    faces += [faces_of(samples(c, 8, seed=6))]                         # C: 1 track  -> Person_0003
    its = [VideoItem(ROOT / "X" / f"v{i}.mp4", None) for i in range(5)] + [VideoItem(ROOT / "c.mp4", None)]
    r = build_plan(its, faces, CFG, Gallery(), input_root=ROOT)
    folder, root_video = r.units
    # B only lost the folder vote: C takes the free number 2, B moves behind it
    assert folder.person == "Person_0001" and folder.votes == {"Person_0001": 24, "Person_0003": 6}
    assert folder.others == ["Person_0003"] and folder.confidence == 0.8
    assert [v.person for v in folder.videos] == ["Person_0001"] * 3 + ["Person_0003"] * 2
    assert root_video.person == root_video.auto_person == "Person_0002"
    assert r.assignments[5].person == "Person_0002"
    assert set(r.people) == {"Person_0001", "Person_0002", "Person_0003"}
    assert all(name == info.name for name, info in r.people.items())
    assert normalize(r.people["Person_0002"].vec_sum) @ c > 0.9


def test_gallery_names_survive_compaction():
    a, b, c = identities(3, seed=7)
    faces = [faces_of(samples(a, 8, seed=1)), faces_of(samples(b, 3, seed=2)), faces_of(samples(c, 8, seed=3))]
    its = [VideoItem(ROOT / "X" / "a.mp4", None), VideoItem(ROOT / "X" / "b.mp4", None), VideoItem(ROOT / "c.mp4", None)]
    r = build_plan(its, faces, CFG, Gallery(["홍길동"], a[None] * 5), input_root=ROOT)
    assert [u.person for u in r.units] == ["홍길동", "Person_0001"]
    assert r.units[0].others == ["Person_0002"]
    assert r.people["홍길동"].is_new is False
