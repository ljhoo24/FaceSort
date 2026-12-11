import json
import os
from pathlib import Path

import pytest

from facesort.mover import MoveGroup, apply_moves, groups_from_plan, latest_log, retarget_logs, undo


def touch(p, data=b"x"):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)


def test_groups_from_plan(tmp_path):
    plan = {"output_root": str(tmp_path / "out"), "videos": [
        {"video": "C:/in/a.mp4", "sheet": "C:/in/a.jpg", "person": "P1", "others": []},
        {"video": "C:/in/b.mp4", "sheet": None, "person": "_noface", "others": []},
    ]}
    gs = groups_from_plan(plan)
    assert gs[0] == MoveGroup((Path("C:/in/a.mp4"), Path("C:/in/a.jpg")), tmp_path / "out" / "P1")
    assert gs[1].files == (Path("C:/in/b.mp4"),)


def test_apply_moves_video_and_sheet(tmp_path):
    touch(tmp_path / "in" / "a.mp4"); touch(tmp_path / "in" / "a.jpg")
    dst = tmp_path / "out" / "P1"
    log = tmp_path / "out" / ".facesort" / "moves-1.jsonl"
    moved, errors, done = apply_moves([MoveGroup((tmp_path / "in" / "a.mp4", tmp_path / "in" / "a.jpg"), dst)], log)
    assert (moved, errors, done) == (2, [], [0])
    assert sorted(p.name for p in dst.iterdir()) == ["a.jpg", "a.mp4"]
    assert len(log.read_text(encoding="utf-8").splitlines()) == 2


def test_collision_renames_pair_consistently(tmp_path):
    touch(tmp_path / "out" / "P1" / "a.mp4", b"old")
    touch(tmp_path / "in" / "a.mp4"); touch(tmp_path / "in" / "a.mp4.jpg")
    g = MoveGroup((tmp_path / "in" / "a.mp4", tmp_path / "in" / "a.mp4.jpg"), tmp_path / "out" / "P1")
    apply_moves([g], tmp_path / "log.jsonl")
    names = sorted(p.name for p in (tmp_path / "out" / "P1").iterdir())
    assert names == ["a (1).mp4", "a (1).mp4.jpg", "a.mp4"]


def test_missing_source_reported(tmp_path):
    touch(tmp_path / "ok.mp4")
    groups = [MoveGroup((tmp_path / "nope.mp4",), tmp_path / "P"), MoveGroup((tmp_path / "ok.mp4",), tmp_path / "P")]
    moved, errors, done = apply_moves(groups, tmp_path / "l.jsonl")
    assert moved == 1 and done == [1] and len(errors) == 1 and "nope.mp4" in errors[0]


def test_nothing_moved_leaves_no_log(tmp_path):
    log = tmp_path / "moves-1.jsonl"
    assert apply_moves([MoveGroup((tmp_path / "nope.mp4",), tmp_path / "P")], log)[2] == []
    assert not log.exists()


def test_retarget_logs_follows_renamed_folder(tmp_path):
    src = tmp_path / "in" / "a.mp4"
    touch(src)
    state, out = tmp_path / "out" / ".facesort", tmp_path / "out"
    log = state / "moves-1.jsonl"
    apply_moves([MoveGroup((src,), out / "P1")], log)
    (out / "P1").rename(out / "Alice")
    old = out / ("p1" if os.name == "nt" else "P1")          # Windows paths match case-insensitively
    assert retarget_logs(state, old, "Alice") == 1
    assert undo(log) == (1, [])
    assert src.exists()


def test_undo_restores_and_cleans(tmp_path):
    src = tmp_path / "in" / "영상.mp4"
    touch(src)
    state = tmp_path / "out" / ".facesort"
    log = state / "moves-20261211-120000.jsonl"
    apply_moves([MoveGroup((src,), tmp_path / "out" / "P1")], log)
    assert latest_log(state) == log
    restored, errors = undo(log)
    assert (restored, errors) == (1, [])
    assert src.exists()
    assert not (tmp_path / "out" / "P1").exists()
    assert latest_log(state) is None


def test_partial_undo_keeps_unresolved_in_log(tmp_path):
    a, b = tmp_path / "in" / "a.mp4", tmp_path / "in" / "b.mp4"
    touch(a)
    touch(b)
    state = tmp_path / "out" / ".facesort"
    log = state / "moves-20261211-120000.jsonl"
    apply_moves([MoveGroup((a,), tmp_path / "out" / "P1"), MoveGroup((b,), tmp_path / "out" / "P1")], log)
    touch(a, b"occupied")
    restored, errors = undo(log)
    assert restored == 1 and len(errors) == 1
    assert latest_log(state) == log
    lines = [ln for ln in log.read_text(encoding="utf-8").split("\n") if ln.strip()]
    assert len(lines) == 1 and json.loads(lines[0])["src"] == str(a)


@pytest.mark.parametrize("bad", [
    "../x", "..", ".", "", "C:\\x", "/x", "\\x", "a/b", "a\\b",
    "a<b", "a>b", "a:b", 'a"b', "a|b", "a?b", "a*b", ".facesort", ".hidden",
])
def test_groups_from_plan_rejects_unsafe_person(tmp_path, bad):
    plan = {"output_root": str(tmp_path / "out"), "videos": [
        {"video": "C:/in/a.mp4", "sheet": None, "person": "P1", "others": []},
        {"video": "C:/in/b.mp4", "sheet": None, "person": bad, "others": []},
    ]}
    with pytest.raises(ValueError):
        groups_from_plan(plan)


@pytest.mark.parametrize("ok", ["홍길동", "_unsure"])
def test_groups_from_plan_accepts_safe_person(tmp_path, ok):
    plan = {"output_root": str(tmp_path / "out"), "videos": [
        {"video": "C:/in/a.mp4", "sheet": None, "person": ok, "others": []}]}
    assert groups_from_plan(plan)[0].dst_dir == tmp_path / "out" / ok


def test_undo_handles_unicode_line_separator_in_path(tmp_path):
    src = tmp_path / "in" / "a\u2028b.mp4"
    dst = tmp_path / "out" / "P1" / "a\u2028b.mp4"
    touch(dst)
    log = tmp_path / "moves-1.jsonl"
    log.write_text(json.dumps({"src": str(src), "dst": str(dst)}, ensure_ascii=False) + "\n", encoding="utf-8")
    restored, errors = undo(log)
    assert (restored, errors) == (1, [])
    assert src.exists()
