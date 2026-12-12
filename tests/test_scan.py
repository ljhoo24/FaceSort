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


def test_suffix_style_sheets(tmp_path):
    touch(tmp_path / "a.mp4"); touch(tmp_path / "a_thumbs.jpg")
    touch(tmp_path / "b.mp4"); touch(tmp_path / "b-sheet.png")
    touch(tmp_path / "c.mp4"); touch(tmp_path / "c s.jpg")
    assert pairs(scan(tmp_path)) == [
        ("a.mp4", "a_thumbs.jpg"), ("b.mp4", "b-sheet.png"), ("c.mp4", "c s.jpg"),
    ]


def test_suffix_is_case_insensitive(tmp_path):
    touch(tmp_path / "Clip.mp4"); touch(tmp_path / "CLIP_Thumbs.JPG")
    assert pairs(scan(tmp_path)) == [("Clip.mp4", "CLIP_Thumbs.JPG")]


def test_suffix_attaches_to_longest_stem(tmp_path):
    touch(tmp_path / "clip.mp4"); touch(tmp_path / "clip_1.mp4"); touch(tmp_path / "clip_1_s.jpg")
    assert pairs(scan(tmp_path)) == [("clip.mp4", None), ("clip_1.mp4", "clip_1_s.jpg")]


def test_sheet_priority_full_name_then_stem_then_suffix(tmp_path):
    touch(tmp_path / "clip.mp4"); touch(tmp_path / "clip.mp4.jpg")
    touch(tmp_path / "clip.jpg"); touch(tmp_path / "clip_s.jpg")
    assert pairs(scan(tmp_path)) == [("clip.mp4", "clip.mp4.jpg")]
    (tmp_path / "clip.mp4.jpg").unlink()
    assert pairs(scan(tmp_path)) == [("clip.mp4", "clip.jpg")]
    (tmp_path / "clip.jpg").unlink()
    assert pairs(scan(tmp_path)) == [("clip.mp4", "clip_s.jpg")]


def test_unrelated_prefix_without_separator_not_paired(tmp_path):
    touch(tmp_path / "clip.mp4"); touch(tmp_path / "clipboard.jpg")
    assert pairs(scan(tmp_path)) == [("clip.mp4", None)]


def test_suffix_not_paired_when_stem_shared_or_too_long(tmp_path):
    touch(tmp_path / "clip.mp4"); touch(tmp_path / "clip.mkv"); touch(tmp_path / "clip_s.jpg")
    touch(tmp_path / "d.mp4"); touch(tmp_path / ("d_" + "x" * 25 + ".jpg"))
    assert pairs(scan(tmp_path)) == [
        ("clip.mkv", None), ("clip.mp4", None), ("d.mp4", None),
    ]


def test_suffix_sheet_with_case_expanding_char(tmp_path):
    touch(tmp_path / "İ.mp4"); touch(tmp_path / "İ_s.jpg")
    assert pairs(scan(tmp_path)) == [("İ.mp4", "İ_s.jpg")]
