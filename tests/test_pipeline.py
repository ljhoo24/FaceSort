from pathlib import Path

import numpy as np

from facesort.cache import FaceCache
from facesort.cluster import normalize
from facesort.config import Config
from facesort.gallery import Gallery
from facesort.models import VideoItem
from facesort.pipeline import NOFACE, UNSURE, build_plan, extract_all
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
