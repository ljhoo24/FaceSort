"""Interrupted, failing and concurrent operations: files, gallery and plan must stay consistent."""
import json
import os
from pathlib import Path

import numpy as np
import pytest

from facesort import mover, service
from facesort.config import Config
from facesort.fsutil import Busy, atomic_write_text, lock_file
from facesort.gallery import Gallery
from facesort.mover import LEFTOVER, MoveGroup, apply_moves, latest_log, undo
from facesort.pipeline import _add_tile_face
from facesort.review import ReviewModel
from facesort.scan import scan
from helpers import face, identities, make_video
from test_service import make_input, person_dir_of, persons, run

XDEV = OSError(18, "cross-device link")


def touch(p, data=b"x"):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)


def state_of(out):
    return out / service.STATE


def gallery_of(out):
    return Gallery.load(state_of(out) / "gallery.npz")


def assert_same_gallery(a, b):
    assert sorted(a.names) == sorted(b.names)
    for name, s in zip(a.names, a.sums):
        assert np.allclose(s, b.sums[b.names.index(name)])


def moved_names(folder):
    return sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file())


def fail_save(self, path):
    raise OSError(28, "disk full")


# --- interrupted apply -------------------------------------------------------

@pytest.fixture
def expected_gallery(tmp_path):
    """The gallery after an undisturbed apply of the same videos."""
    inp, out = make_input(tmp_path / "reference")
    run(inp, out)
    assert service.apply_plan(out).ok
    return gallery_of(out)


def test_retry_learns_what_an_interrupted_apply_moved(tmp_path, monkeypatch, expected_gallery):
    inp, out = make_input(tmp_path)
    run(inp, out)
    before = persons(out)
    with monkeypatch.context() as m:
        m.setattr(Gallery, "save", fail_save)
        with pytest.raises(OSError):
            service.apply_plan(out)
    assert persons(out) == before and gallery_of(out).names == []     # moved, but still in the plan

    r = service.apply_plan(out)
    assert r.ok and r.moved == 0
    assert service.load_plan(out) is None
    assert_same_gallery(gallery_of(out), expected_gallery)

    assert service.undo_last(out) == (5, [])                          # belongs to the first apply
    assert gallery_of(out).names == [] and persons(out) == before
    assert service.undo_last(out) is None


def test_retry_does_not_learn_twice(tmp_path, monkeypatch, expected_gallery):
    inp, out = make_input(tmp_path)
    run(inp, out)
    rename = Path.rename

    def plan_is_locked(self, target):
        if self.name == "plan.json":
            raise PermissionError(13, "locked", str(self))
        return rename(self, target)

    with monkeypatch.context() as m:
        m.setattr(Path, "rename", plan_is_locked)
        with pytest.raises(OSError):
            service.apply_plan(out)
    assert_same_gallery(gallery_of(out), expected_gallery)
    assert service.apply_plan(out).ok
    assert_same_gallery(gallery_of(out), expected_gallery)


def test_crash_between_sheet_and_video_keeps_their_names_paired(tmp_path, monkeypatch):
    inp, out = make_input(tmp_path)
    run(inp, out)
    person = persons(out)["a1.mp4"]
    move_file = mover._move_file

    def crash(src, dst, report=None):
        if src.name == "a1.mp4":
            raise KeyboardInterrupt
        return move_file(src, dst, report)

    with monkeypatch.context() as m:
        m.setattr(mover, "_move_file", crash)
        with pytest.raises(KeyboardInterrupt):
            service.apply_plan(out)
    assert (out / person / "a1.jpg").exists() and (inp / "a1.mp4").exists()

    assert service.apply_plan(out).ok
    assert moved_names(out / person) == ["a1.jpg", "a1.mp4", "sub/a2.mp4"]
    assert service.undo_last(out) == (5, [])
    assert (inp / "a1.mp4").exists() and (inp / "a1.jpg").exists()


def test_new_analysis_learns_what_an_interrupted_apply_moved(tmp_path, monkeypatch, expected_gallery):
    inp, out = make_input(tmp_path)
    run(inp, out)
    person = persons(out)["a1.mp4"]
    with monkeypatch.context() as m:
        m.setattr(Gallery, "save", fail_save)
        with pytest.raises(OSError):
            service.apply_plan(out)
    make_video(inp / "a3.mp4", [60])
    run(inp, out)                                                     # instead of applying again
    assert_same_gallery(gallery_of(out), expected_gallery)
    assert persons(out) == {"a3.mp4": person}


def test_a_log_of_another_plan_does_not_complete_a_unit(tmp_path):
    inp, out = make_input(tmp_path)
    run(inp, out)
    assert service.apply_plan(out).ok
    make_video(inp / "b1.mp4", [180])                                 # same path again, new analysis
    run(inp, out)
    (inp / "b1.mp4").unlink()
    r = service.apply_plan(out)
    assert r.failed == 1 and any("missing" in e and "b1.mp4" in e for e in r.errors)


def test_apply_refuses_the_data_of_another_analysis(tmp_path):
    inp, out = make_input(tmp_path)
    run(inp, out)
    old = (state_of(out) / "pending.npz").read_bytes()
    run(inp, out)
    (state_of(out) / "pending.npz").write_bytes(old)
    with pytest.raises(ValueError):
        service.apply_plan(out)
    (state_of(out) / "pending.npz").unlink()
    with pytest.raises(ValueError):
        service.apply_plan(out)
    assert (inp / "a1.mp4").exists()


# --- moving across drives ----------------------------------------------------

def across_drives(monkeypatch, src, after_copy=lambda: None):
    """Renaming `src` fails as it does between drives; `after_copy` runs once the copy is in place."""
    rename_new = mover._rename_new

    def rename(s, d):
        if Path(s) == src:
            raise XDEV
        rename_new(s, d)
        after_copy()

    monkeypatch.setattr(mover, "_same_volume", lambda a, b: False)
    monkeypatch.setattr(mover, "_rename_new", rename)


def test_folder_across_drives_keeps_files_added_meanwhile(tmp_path, monkeypatch):
    src, out = tmp_path / "in" / "F", tmp_path / "out"
    touch(src / "x.mp4", b"1")
    touch(src / "sub" / "y.mp4", b"2")
    across_drives(monkeypatch, src, lambda: touch(src / "sub" / "new.txt", b"new"))
    _, errors, done = apply_moves([MoveGroup((src,), out / "P1", folder=True)], tmp_path / "moves-1.jsonl")
    assert done == [0] and len(errors) == 1 and errors[0].startswith(LEFTOVER)
    assert moved_names(out / "P1" / "F") == ["sub/y.mp4", "x.mp4"]
    assert moved_names(src) == ["sub/new.txt"]


def test_file_across_drives_keeps_the_copy_if_the_source_disappears(tmp_path, monkeypatch):
    src, dst = tmp_path / "a.mp4", tmp_path / "b.mp4"
    touch(src, b"abc")
    across_drives(monkeypatch, src, src.unlink)
    assert mover._move_file(src, dst).startswith(LEFTOVER)
    assert dst.read_bytes() == b"abc"


def test_file_across_drives_with_locked_source_leaves_no_second_copy(tmp_path, monkeypatch):
    src, dst = tmp_path / "a.mp4", tmp_path / "b.mp4"
    touch(src, b"abc")
    across_drives(monkeypatch, src)

    def unlink(path):
        if Path(path) == src:
            raise PermissionError(13, "locked", str(path))
        os.unlink(path)

    monkeypatch.setattr(mover, "_unlink", unlink)
    with pytest.raises(PermissionError):
        mover._move_file(src, dst)
    assert src.read_bytes() == b"abc" and [p.name for p in tmp_path.iterdir()] == ["a.mp4"]


def test_failed_video_takes_its_sheet_back(tmp_path, monkeypatch):
    video, sheet = tmp_path / "in" / "a.mp4", tmp_path / "in" / "a.jpg"
    touch(video)
    touch(sheet)
    move_file = mover._move_file

    def locked(src, dst, report=None):
        if src == video:
            raise PermissionError(13, "locked", str(src))
        return move_file(src, dst, report)

    monkeypatch.setattr(mover, "_move_file", locked)
    log = tmp_path / "moves-1.jsonl"
    moved, errors, done = apply_moves([MoveGroup((video, sheet), tmp_path / "out" / "P1")], log)
    assert (moved, done) == (0, []) and len(errors) == 1
    assert video.exists() and sheet.exists() and not log.exists()


# --- replaced after the analysis ---------------------------------------------

@pytest.mark.parametrize("name", ["b1.mp4", "sub/a2.mp4"])
def test_replaced_video_is_not_moved(tmp_path, name):
    inp, out = make_input(tmp_path)
    run(inp, out)
    make_video(inp / name, [180, 60, 180])
    r = service.apply_plan(out)
    assert r.failed == 1 and len(r.errors) == 1 and "replaced" in r.errors[0]
    assert (inp / name).exists()
    assert list(persons(out)) == [Path(name).name]


def test_rounded_file_time_is_not_a_replacement(tmp_path):
    inp, out = make_input(tmp_path)
    run(inp, out)
    st = (inp / "b1.mp4").stat()
    os.utime(inp / "b1.mp4", ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))
    assert service.apply_plan(out).ok


# --- undo --------------------------------------------------------------------

def test_undo_brings_the_reviewed_plan_back(tmp_path):
    inp, out = make_input(tmp_path)
    run(inp, out)
    model = ReviewModel(service.load_plan(out))
    model.rename(persons(out)["a1.mp4"], "Alice")
    service.save_plan(out, model.to_plan())
    reviewed = persons(out)
    assert service.apply_plan(out).ok
    learned = gallery_of(out)

    assert service.undo_last(out) == (5, [])
    assert persons(out) == reviewed and gallery_of(out).names == []
    assert service.apply_plan(out).ok
    assert (out / "Alice" / "a1.mp4").exists()
    assert_same_gallery(gallery_of(out), learned)


def test_undo_after_rename_brings_the_plan_back_with_the_new_name(tmp_path):
    inp, out = make_input(tmp_path)
    run(inp, out)
    person = persons(out)["a1.mp4"]
    assert service.apply_plan(out).ok
    service.rename_person(out, person, "Alice")
    assert service.undo_last(out) == (5, [])
    assert persons(out)["a1.mp4"] == persons(out)["a2.mp4"] == "Alice"
    assert person not in ReviewModel(service.load_plan(out)).names()


def test_undo_of_a_partial_apply_joins_the_rest_of_the_plan(tmp_path):
    inp, out = make_input(tmp_path)
    run(inp, out)
    before = persons(out)
    (inp / "b1.mp4").rename(tmp_path / "b1.mp4")
    assert service.apply_plan(out).failed == 1
    (tmp_path / "b1.mp4").rename(inp / "b1.mp4")
    assert service.undo_last(out) == (4, [])
    assert persons(out) == before
    assert service.apply_plan(out).ok


def test_undo_leaves_a_newer_analysis_alone(tmp_path):
    inp, out = make_input(tmp_path)
    run(inp, out)
    assert service.apply_plan(out).ok
    make_video(inp / "c1.mp4", [180])
    run(inp, out)
    assert service.undo_last(out) == (5, [])
    assert list(persons(out)) == ["c1.mp4"]


def test_undo_retries_a_failed_unlearn(tmp_path, monkeypatch):
    inp, out = make_input(tmp_path)
    run(inp, out)
    assert service.apply_plan(out).ok
    with monkeypatch.context() as m:
        m.setattr(Gallery, "save", fail_save)
        restored, errors = service.undo_last(out)
    assert restored == 5 and len(errors) == 1 and not errors[0].startswith(LEFTOVER)
    assert gallery_of(out).names != []
    assert service.undo_last(out) == (0, [])
    assert gallery_of(out).names == [] and service.undo_last(out) is None


def test_undo_skips_an_empty_log_left_by_a_crash(tmp_path):
    inp, out = make_input(tmp_path)
    run(inp, out)
    assert service.apply_plan(out).ok
    (state_of(out) / "moves-99991231-000000-000000.jsonl").touch()
    assert service.undo_last(out) == (5, [])


def test_undo_ignores_only_a_line_that_was_cut_off(tmp_path):
    src, dst = tmp_path / "in" / "a.mp4", tmp_path / "out" / "P1" / "a.mp4"
    good = json.dumps({"src": str(src), "dst": str(dst)}) + "\n"
    log = tmp_path / "moves-1.jsonl"

    touch(dst)
    log.write_text(good + '{"src": "C:/in/b.mp4", "ds', encoding="utf-8")
    assert undo(log) == (1, []) and latest_log(tmp_path) is None

    src.unlink()
    touch(dst)
    log.write_text(good + "damaged\n", encoding="utf-8")
    restored, errors = undo(log)
    assert restored == 1 and len(errors) == 1 and "unreadable" in errors[0]
    assert undo(log)[1] and latest_log(tmp_path) == log               # not dropped silently later on


def test_skip_undo_goes_on_with_the_older_apply(tmp_path):
    inp, out = make_input(tmp_path)
    run(inp, out)
    assert service.apply_plan(out).ok
    make_video(inp / "c1.mp4", [180])
    run(inp, out)
    assert service.apply_plan(out).ok
    (person_dir_of(out, "c1.mp4") / "c1.mp4").unlink()
    restored, errors = service.undo_last(out)
    assert restored == 0 and len(errors) == 1 and "missing" in errors[0]
    assert service.skip_undo(out)
    assert service.undo_last(out) == (5, [])


# --- several windows ---------------------------------------------------------

def test_only_one_operation_at_a_time(tmp_path):
    inp, out = make_input(tmp_path)
    run(inp, out)
    with lock_file(state_of(out) / "lock"):
        with pytest.raises(Busy):
            service.apply_plan(out)
        with pytest.raises(Busy):
            run(inp, out)
    assert (inp / "a1.mp4").exists()
    assert service.apply_plan(out).ok


def test_stale_plan_is_neither_saved_nor_applied(tmp_path):
    inp, out = make_input(tmp_path)
    run(inp, out)
    token, plan = service.plan_token(out), service.load_plan(out)
    newer = {**plan, "units": plan["units"][:1]}
    assert service.save_plan(out, newer, expected=token) != token
    with pytest.raises(service.PlanChanged):
        service.save_plan(out, plan, expected=token)
    with pytest.raises(service.PlanChanged):
        service.apply_plan(out, expected=token)
    assert service.load_plan(out) == newer and (inp / "a1.mp4").exists()


# --- renaming a person -------------------------------------------------------

def test_failed_rename_changes_nothing(tmp_path, monkeypatch):
    inp, out = make_input(tmp_path)
    run(inp, out)
    person = persons(out)["a1.mp4"]
    assert service.apply_plan(out).ok
    log = latest_log(state_of(out))
    before = log.read_bytes()
    with monkeypatch.context() as m:
        m.setattr(Gallery, "save", fail_save)
        with pytest.raises(OSError):
            service.rename_person(out, person, "Alice")
    assert (out / person / "a1.mp4").exists() and not (out / "Alice").exists()
    assert log.read_bytes() == before and "Alice" not in gallery_of(out).names
    assert service.undo_last(out) == (5, [])


def test_rename_rejects_the_name_of_somebody_in_the_current_plan(tmp_path):
    inp, out = tmp_path / "in", tmp_path / "out"
    make_video(inp / "a1.mp4", [60])
    run(inp, out)
    known = persons(out)["a1.mp4"]
    assert service.apply_plan(out).ok
    make_video(inp / "b1.mp4", [180])
    run(inp, out)
    new = persons(out)["b1.mp4"]
    assert new != known
    with pytest.raises(ValueError):
        service.rename_person(out, known, new)
    assert (out / known).is_dir()


def test_rename_rejects_a_regular_file(tmp_path):
    out = tmp_path / "out"
    touch(out / "notes.txt")
    with pytest.raises(ValueError):
        service.rename_person(out, "notes.txt", "Alice")
    assert (out / "notes.txt").exists()


def test_name_of_a_minority_person_is_taken(tmp_path):
    folder = tmp_path / "in" / "F"
    model = ReviewModel({
        "version": 2, "input_root": str(tmp_path / "in"), "output_root": str(tmp_path / "out"),
        "units": [{"kind": "folder", "path": str(folder), "sheet": None, "person": "Person_0001",
                   "auto_person": "Person_0001", "confidence": 0.8, "votes": {"Person_0001": 8, "Person_0002": 2},
                   "others": ["Person_0002"], "crops": [],
                   "videos": [{"path": str(folder / "a.mp4"), "person": "Person_0001"},
                              {"path": str(folder / "b.mp4"), "person": "Person_0002"}]}],
    })
    with pytest.raises(ValueError):
        model.rename("Person_0001", "person_0002")
    model.move([0], "person_0002")
    assert model.entries[0].person == "Person_0002"                   # that very person, not a new one
    model.rename("Person_0002", "Bob")
    unit = model.to_plan()["units"][0]
    assert service._learned_videos(unit, model.renamed) == [str(folder / "b.mp4")]


# --- analysis ----------------------------------------------------------------

def test_undecodable_video_is_left_out(tmp_path):
    inp, out = make_input(tmp_path)
    touch(inp / "bad.mp4", b"this is not a video" * 100)
    s = run(inp, out)
    assert s.n_unreadable == 1 and s.n_videos == 4
    assert "bad.mp4" not in persons(out)


def test_scan_skips_only_its_own_folders(tmp_path):
    for name in (".facesort", ".facesort-tmp-0123456789ab", ".facesort-archive", "F"):
        touch(tmp_path / name / "v.mp4")
    assert sorted(i.video.parent.name for i in scan(tmp_path)) == [".facesort-archive", "F"]


def test_same_face_in_overlapping_tiles_counts_once():
    cfg, emb = Config(), identities(1)[0]

    def at(tile, x, y, **kw):
        f = face(emb, source=tile, **kw)
        f.center = (x, y)                                             # relative to the tile
        return f

    faces = []
    _add_tile_face(faces, "sheet:0,0", at("sheet:0,0", 900, 100, size=120, det=0.55), cfg)
    _add_tile_face(faces, "sheet:0,0", at("sheet:0,0", 950, 100, size=44, det=0.95), cfg)
    assert len(faces) == 2                                            # one tile: two different faces

    faces = []
    _add_tile_face(faces, "sheet:0,0", at("sheet:0,0", 1000, 100, size=100, det=0.5), cfg)
    good = at("sheet:768,0", 230, 100, size=90, det=0.9)
    _add_tile_face(faces, "sheet:768,0", good, cfg)
    assert len(faces) == 1 and faces[0] is good                       # the one that passes the quality filter


# --- small helpers -----------------------------------------------------------

def test_atomic_write_leaves_other_files_alone(tmp_path):
    touch(tmp_path / "report.html.tmp", b"mine")
    atomic_write_text(tmp_path / "report.html", "new")
    assert (tmp_path / "report.html.tmp").read_bytes() == b"mine"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["report.html", "report.html.tmp"]


def test_numbering_follows_the_stem_when_lower_changes_its_length():
    video, sheet = "\u0130.mp4", "i\u0307.mp4.jpg"
    assert mover._numbered_names((Path(video), Path(sheet)), 1) == ["\u0130 (1).mp4", "i\u0307 (1).mp4.jpg"]
