import os

import numpy as np

from facesort.cache import FaceCache
from helpers import face, identities, samples


def test_roundtrip(tmp_path):
    v = tmp_path / "a.mp4"; v.write_bytes(b"data")
    embs = samples(identities(1)[0], 2)
    c = FaceCache(tmp_path / "s" / "c.sqlite")
    c.put(v, "k1", [face(embs[0], source="frame:1.00"), face(embs[1], det=0.8)])
    got = c.get(v, "k1")
    assert [f.source for f in got] == ["frame:1.00", "frame:0"]
    assert np.allclose(got[0].embedding, embs[0])
    assert got[1].det_score == 0.8 and got[0].crop_jpg
    c.close()


def test_miss_on_other_extract_key(tmp_path):
    v = tmp_path / "a.mp4"; v.write_bytes(b"data")
    c = FaceCache(tmp_path / "c.sqlite")
    c.put(v, "k1", [])
    assert c.get(v, "k1") == []
    assert c.get(v, "k2") is None


def test_miss_when_file_changes_hit_after_move(tmp_path):
    v = tmp_path / "a.mp4"; v.write_bytes(b"data")
    c = FaceCache(tmp_path / "c.sqlite")
    c.put(v, "k", [])
    moved = tmp_path / "sub" / "a.mp4"; moved.parent.mkdir(); os.replace(v, moved)
    assert c.get(moved, "k") == []
    moved.write_bytes(b"other content")
    assert c.get(moved, "k") is None


def test_same_name_size_mtime_different_content_not_shared(tmp_path):
    a = tmp_path / "x" / "a.mp4"; b = tmp_path / "y" / "a.mp4"
    a.parent.mkdir(); b.parent.mkdir()
    a.write_bytes(b"AAAA"); b.write_bytes(b"BBBB")
    st = a.stat(); os.utime(b, ns=(st.st_atime_ns, st.st_mtime_ns))
    c = FaceCache(tmp_path / "c.sqlite")
    c.put(a, "k", [])
    assert c.get(b, "k") is None
