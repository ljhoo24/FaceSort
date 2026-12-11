from facesort.scan import scan


def touch(p):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"x")


def pairs(items):
    return [(i.video.name, i.sheet.name if i.sheet else None) for i in items]


def test_pairs_video_with_same_stem_sheet(tmp_path):
    touch(tmp_path / "a.mp4"); touch(tmp_path / "a.jpg"); touch(tmp_path / "b.mkv")
    assert pairs(scan(tmp_path)) == [("a.mp4", "a.jpg"), ("b.mkv", None)]


def test_pairs_full_name_sheet_case_insensitive(tmp_path):
    touch(tmp_path / "Clip.MP4"); touch(tmp_path / "clip.mp4.JPG")
    assert pairs(scan(tmp_path)) == [("Clip.MP4", "clip.mp4.JPG")]


def test_recurses_and_excludes_output(tmp_path):
    touch(tmp_path / "sub" / "c.mp4")
    touch(tmp_path / "out" / "Person_0001" / "d.mp4")
    assert pairs(scan(tmp_path, exclude=tmp_path / "out")) == [("c.mp4", None)]


def test_sheet_in_other_dir_not_paired(tmp_path):
    touch(tmp_path / "x" / "e.mp4"); touch(tmp_path / "y" / "e.jpg")
    assert scan(tmp_path)[0].sheet is None


def test_korean_names(tmp_path):
    touch(tmp_path / "영상 1.mp4"); touch(tmp_path / "영상 1.png")
    assert pairs(scan(tmp_path)) == [("영상 1.mp4", "영상 1.png")]


def test_shared_stem_sheet_not_given_to_two_videos(tmp_path):
    touch(tmp_path / "clip.mp4"); touch(tmp_path / "clip.mkv"); touch(tmp_path / "clip.jpg")
    assert pairs(scan(tmp_path)) == [("clip.mkv", None), ("clip.mp4", None)]


def test_full_name_sheet_wins_over_shared_stem(tmp_path):
    touch(tmp_path / "clip.mp4"); touch(tmp_path / "clip.mkv")
    touch(tmp_path / "clip.jpg"); touch(tmp_path / "clip.mp4.jpg")
    assert pairs(scan(tmp_path)) == [("clip.mkv", None), ("clip.mp4", "clip.mp4.jpg")]
