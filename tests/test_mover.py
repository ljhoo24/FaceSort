from pathlib import Path

from facesort.mover import MoveGroup, apply_moves, groups_from_plan, latest_log, undo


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
    moved, errors = apply_moves([MoveGroup((tmp_path / "in" / "a.mp4", tmp_path / "in" / "a.jpg"), dst)], log)
    assert (moved, errors) == (2, [])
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
    moved, errors = apply_moves([MoveGroup((tmp_path / "nope.mp4",), tmp_path / "P")], tmp_path / "l.jsonl")
    assert moved == 0 and errors and "nope.mp4" in errors[0]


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
