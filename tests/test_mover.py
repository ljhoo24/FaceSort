import json
import os
from pathlib import Path

import pytest

from facesort import mover
from facesort.mover import MoveGroup, apply_moves, groups_from_plan, latest_log, retarget_logs, undo


def touch(p, data=b"x"):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)


def unit(path, person, kind="video", sheet=None):
    return {"kind": kind, "path": path, "sheet": sheet, "person": person, "others": []}


def test_groups_from_plan(tmp_path):
    plan = {"output_root": str(tmp_path / "out"), "units": [
        unit("C:/in/a.mp4", "P1", sheet="C:/in/a.jpg"),
        unit("C:/in/b.mp4", "_noface"),
        unit("C:/in/F", "P2", kind="folder"),
    ]}
    gs = groups_from_plan(plan)
    assert gs[0] == MoveGroup((Path("C:/in/a.mp4"), Path("C:/in/a.jpg")), tmp_path / "out" / "P1")
    assert gs[1].files == (Path("C:/in/b.mp4"),) and not gs[1].folder
    assert gs[2] == MoveGroup((Path("C:/in/F"),), tmp_path / "out" / "P2", folder=True)


def test_groups_from_plan_rejects_unknown_kind(tmp_path):
    with pytest.raises(ValueError):
        groups_from_plan({"output_root": str(tmp_path), "units": [unit("C:/in/a.mp4", "P1", kind="disk")]})


def test_folder_moves_whole_with_collision_and_undo(tmp_path):
    src = tmp_path / "in" / "A.b"                       # a dot in a folder name is not an extension
    touch(src / "x.mp4"); touch(src / "x.jpg"); touch(src / "sub" / "y.mp4")
    touch(tmp_path / "out" / "P1" / "A.b" / "old.mp4")
    state = tmp_path / "out" / ".facesort"
    log = state / "moves-1.jsonl"
    moved, errors, done = apply_moves([MoveGroup((src,), tmp_path / "out" / "P1", folder=True)], log)
    assert (moved, errors, done) == (1, [], [0])
    dst = tmp_path / "out" / "P1" / "A.b (1)"
    assert not src.exists()
    assert sorted(p.relative_to(dst).as_posix() for p in dst.rglob("*")) == [
        "sub", "sub/y.mp4", "x.jpg", "x.mp4"]
    assert undo(log) == (1, [])
    assert (src / "x.mp4").exists() and (src / "sub" / "y.mp4").exists() and not dst.exists()
    assert latest_log(state) is None


def test_folder_undo_after_rename(tmp_path):
    src = tmp_path / "in" / "A"
    touch(src / "x.mp4")
    state, out = tmp_path / "out" / ".facesort", tmp_path / "out"
    log = state / "moves-1.jsonl"
    apply_moves([MoveGroup((src,), out / "P1", folder=True)], log)
    (out / "P1").rename(out / "Alice")
    assert retarget_logs(state, out / "P1", "Alice") == 1
    assert undo(log) == (1, [])
    assert (src / "x.mp4").exists() and not (out / "Alice").exists()


def _folder_tree(src):
    touch(src / "x.mp4", b"1"); touch(src / "x.jpg", b"2"); touch(src / "sub" / "y.mp4", b"3")


def _tree(root):
    return sorted((p.relative_to(root).as_posix(), p.read_bytes() if p.is_file() else None) for p in root.rglob("*"))


def _log_entries(log):
    return [json.loads(ln) for ln in log.read_text(encoding="utf-8").split("\n") if ln.strip()]


def test_folder_cross_volume_copies_then_removes(tmp_path, monkeypatch):
    monkeypatch.setattr(mover, "_same_volume", lambda src, dst_dir: False)
    src, out = tmp_path / "in" / "A", tmp_path / "out"
    _folder_tree(src)
    expected = _tree(src)
    log = out / ".facesort" / "moves-1.jsonl"
    assert apply_moves([MoveGroup((src,), out / "P1", folder=True)], log) == (1, [], [0])
    dst = out / "P1" / "A"
    assert not src.exists() and _tree(dst) == expected
    assert _log_entries(log) == [{"src": str(src), "dst": str(dst)}]
    assert undo(log) == (1, [])
    assert _tree(src) == expected and not (out / "P1").exists()


def test_folder_cross_volume_leftover_source_is_reported(tmp_path, monkeypatch):
    monkeypatch.setattr(mover, "_same_volume", lambda src, dst_dir: False)
    src, out = tmp_path / "in" / "A", tmp_path / "out"
    _folder_tree(src)
    expected = _tree(src)

    def unlink_fails(path):
        if Path(path).name == "x.jpg":
            raise PermissionError(13, "locked", str(path))
        os.unlink(path)

    monkeypatch.setattr(mover, "_unlink", unlink_fails)
    log = out / ".facesort" / "moves-1.jsonl"
    moved, errors, done = apply_moves([MoveGroup((src,), out / "P1", folder=True)], log)
    dst = out / "P1" / "A"
    assert (moved, done) == (1, [0])
    assert len(errors) == 1 and "could not fully remove source" in errors[0] and str(dst) in errors[0]
    assert _tree(dst) == expected                                   # data is complete at dst
    assert _log_entries(log) == [{"src": str(src), "dst": str(dst)}]
    assert (src / "x.jpg").exists()                                 # leftover stays for the user
    monkeypatch.undo()
    restored, errors = undo(log)                                    # never merges into a leftover
    assert restored == 0 and errors == [f"occupied: {src}"]
    assert _tree(dst) == expected and _log_entries(log) == [{"src": str(src), "dst": str(dst)}]


def test_folder_cross_volume_copy_failure_leaves_source(tmp_path, monkeypatch):
    monkeypatch.setattr(mover, "_same_volume", lambda src, dst_dir: False)
    src, out = tmp_path / "in" / "A", tmp_path / "out"
    _folder_tree(src)
    expected = _tree(src)

    def copytree_fails(s, d, *a, **kw):
        touch(Path(d) / "x.mp4")
        raise OSError(28, "disk full")

    monkeypatch.setattr(mover.shutil, "copytree", copytree_fails)
    log = out / ".facesort" / "moves-1.jsonl"
    moved, errors, done = apply_moves([MoveGroup((src,), out / "P1", folder=True)], log)
    assert (moved, done) == (0, []) and len(errors) == 1 and errors[0].startswith(f"failed: {src}")
    assert _tree(src) == expected and not (out / "P1" / "A").exists() and not log.exists()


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
    plan = {"output_root": str(tmp_path / "out"), "units": [
        unit("C:/in/a.mp4", "P1"), unit("C:/in/B", bad, kind="folder"),
    ]}
    with pytest.raises(ValueError):
        groups_from_plan(plan)


@pytest.mark.parametrize("ok", ["홍길동", "_unsure"])
def test_groups_from_plan_accepts_safe_person(tmp_path, ok):
    plan = {"output_root": str(tmp_path / "out"), "units": [unit("C:/in/a.mp4", ok)]}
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


def test_progress_reports_each_entry_then_done(tmp_path):
    touch(tmp_path / "in" / "a.mp4"); touch(tmp_path / "in" / "a.jpg"); touch(tmp_path / "in" / "B" / "x.mp4")
    out, log = tmp_path / "out", tmp_path / "out" / ".facesort" / "moves-1.jsonl"
    groups = [
        MoveGroup((tmp_path / "in" / "a.mp4", tmp_path / "in" / "a.jpg"), out / "P1"),
        MoveGroup((tmp_path / "in" / "B",), out / "P2", folder=True),
    ]
    seen = []
    apply_moves(groups, log, progress=lambda i, n, t: seen.append((i, n, t)))
    assert seen == [(0, 2, "a.mp4"), (1, 2, "B"), (2, 2, "")]
    seen.clear()
    assert undo(log, progress=lambda i, n, t: seen.append((i, n, t))) == (3, [])
    assert seen == [(0, 3, "B"), (1, 3, "a.mp4"), (2, 3, "a.jpg"), (3, 3, "")]


def test_cross_volume_copy_reports_size(tmp_path, monkeypatch):
    monkeypatch.setattr(mover, "_same_volume", lambda src, dst_dir: False)
    src, out = tmp_path / "in" / "A", tmp_path / "out"
    touch(src / "x.mp4", b"1" * 2048)
    seen = []
    log = out / ".facesort" / "moves-1.jsonl"
    apply_moves([MoveGroup((src,), out / "P1", folder=True)], log, progress=lambda i, n, t: seen.append(t))
    assert "A  2.0 KB / 2.0 KB" in seen and seen[-1] == ""
    assert (out / "P1" / "A" / "x.mp4").read_bytes() == b"1" * 2048 and not src.exists()


def test_move_file_cross_drive_copies_then_removes(tmp_path, monkeypatch):
    src, dst = tmp_path / "a.mp4", tmp_path / "b.mp4"
    touch(src, b"abc")
    rename = os.rename

    def rename_xdev(s, d):
        if Path(s) == src:
            raise OSError(18, "cross-device link")
        rename(s, d)                                                # the copy next to `dst` gets its name

    monkeypatch.setattr(mover.os, "rename", rename_xdev)
    texts = []
    mover._move_file(src, dst, texts.append)
    assert dst.read_bytes() == b"abc" and not src.exists() and texts[-1] == "a.mp4  3 B / 3 B"


@pytest.mark.skipif(not hasattr(os, "symlink"), reason="no symlinks")
def test_move_file_cross_drive_keeps_symlink(tmp_path, monkeypatch):
    target = tmp_path / "real.mp4"
    touch(target, b"abc")
    src, dst = tmp_path / "link.mp4", tmp_path / "moved.mp4"
    try:
        os.symlink(target, src)
    except OSError:
        pytest.skip("symlink creation not permitted")

    def rename_xdev(s, d):
        raise OSError(18, "cross-device link")

    monkeypatch.setattr(mover.os, "rename", rename_xdev)
    mover._move_file(src, dst, lambda text: None)
    assert dst.is_symlink() and not os.path.lexists(src) and target.read_bytes() == b"abc"
