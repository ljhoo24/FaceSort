import numpy as np

from facesort.frames import sample_frames, sheet_tiles
from helpers import make_video, write_image


def test_sample_frames_basic(tmp_path):
    v = tmp_path / "a.mp4"
    make_video(v, [60])
    frames = list(sample_frames(v, n=10, margin=0.05))
    assert 1 <= len(frames) <= 10
    src, img = frames[0]
    assert src.startswith("frame:")
    assert img.shape == (48, 64, 3)
    assert abs(float(img.mean()) - 60) < 10


def test_sample_frames_korean_path(tmp_path):
    v = tmp_path / "한글 폴더" / "영상.mp4"
    make_video(v, [100])
    assert list(sample_frames(v, n=5, margin=0.05))


def test_sample_frames_unique(tmp_path):
    v = tmp_path / "a.mp4"
    make_video(v, [60])
    srcs = [s for s, _ in sample_frames(v, n=40, margin=0.05)]
    assert len(srcs) == len(set(srcs))


def test_sample_frames_bad_file(tmp_path):
    v = tmp_path / "bad.mp4"
    v.write_bytes(b"not a video")
    assert list(sample_frames(v, n=5, margin=0.05)) == []


def test_sheet_small_single_tile(tmp_path):
    p = tmp_path / "s.jpg"
    write_image(p, np.zeros((300, 400, 3), np.uint8))
    tiles = list(sheet_tiles(p, 1024))
    assert [s for s, _ in tiles] == ["sheet:0,0"]
    assert tiles[0][1].shape == (300, 400, 3)


def test_sheet_large_tiles_cover_edges(tmp_path):
    p = tmp_path / "시트.png"
    write_image(p, np.zeros((1500, 2000, 3), np.uint8))
    tiles = list(sheet_tiles(p, 1024))
    assert [s for s, _ in tiles] == [
        "sheet:0,0", "sheet:768,0", "sheet:976,0",
        "sheet:0,476", "sheet:768,476", "sheet:976,476",
    ]
    assert all(t.shape == (1024, 1024, 3) for _, t in tiles)


def test_sheet_unreadable(tmp_path):
    p = tmp_path / "x.jpg"
    p.write_bytes(b"junk")
    assert list(sheet_tiles(p, 1024)) == []


def test_read_image_missing_returns_none(tmp_path):
    from facesort.frames import read_image
    assert read_image(tmp_path / "nope.jpg") is None
