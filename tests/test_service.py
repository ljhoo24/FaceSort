import base64
import threading
from pathlib import Path

import numpy as np
import pytest

from facesort import service
from facesort.config import Config
from helpers import face, identities, make_video, samples, write_image

BASES = identities(2, seed=42)


class ColorAnalyzer:
    """Gray level < 20 -> no face; < 120 -> person A; else person B."""

    def __init__(self):
        self.n = 0

    def analyze(self, img, source):
        m = float(img.mean())
        if m < 20:
            return []
        self.n += 1
        return [face(samples(BASES[0 if m < 120 else 1], 1, seed=self.n)[0], source=source)]


def make_input(tmp_path):
    inp, out = tmp_path / "in", tmp_path / "out"
    make_video(inp / "a1.mp4", [60]); write_image(inp / "a1.jpg", np.full((48, 64, 3), 60, np.uint8))
    make_video(inp / "sub" / "a2.mp4", [60])
    make_video(inp / "b1.mp4", [180])
    make_video(inp / "n1.mp4", [0])
    return inp, out


def run(inp, out, **kw):
    return service.run_analysis(inp, out, Config(), analyzer_factory=ColorAnalyzer, **kw)


def persons(out):
    """video file name -> person of the unit it belongs to"""
    plan = service.load_plan(out)
    return {Path(v["path"]).name: u["person"] for u in plan["units"] for v in u["videos"]}


def test_run_analysis_summary_and_crops(tmp_path):
    inp, out = make_input(tmp_path)
    logs = []
    s = run(inp, out, log=logs.append)
    assert (s.n_videos, s.n_units, s.n_folders, s.n_people, s.n_unsure, s.n_noface) == (4, 4, 1, 2, 0, 1)
    assert s.plan_path == service.plan_path(out) and s.plan_path.exists()
    assert s.report_path.exists()
    assert any("4 videos in 4 units (1 folders) -> 2 people" in m for m in logs)
    units = service.load_plan(out)["units"]
    assert sorted(u["kind"] for u in units) == ["folder", "video", "video", "video"]
    for u in units:
        if u["person"] == "_noface":
            assert u["crops"] == []
        else:
            assert u["crops"] and base64.b64decode(u["crops"][0])[:2] == b"\xff\xd8"


def test_progress_called_once_per_video(tmp_path):
    inp, out = make_input(tmp_path)
    calls = []
    run(inp, out, progress=lambda i, n, name: calls.append((i, n, name)))
    assert [c[:2] for c in calls] == [(i, 4) for i in range(1, 5)]
    assert all(isinstance(c[2], str) and c[2].endswith(".mp4") for c in calls)


def test_cancel_raises(tmp_path):
    inp, out = make_input(tmp_path)
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(service.Cancelled):
        run(inp, out, cancel=cancel)
    assert service.load_plan(out) is None


def test_no_videos(tmp_path):
    (tmp_path / "in").mkdir()
    with pytest.raises(service.NoVideos):
        run(tmp_path / "in", tmp_path / "out")


def test_apply_ok(tmp_path):
    inp, out = make_input(tmp_path)
    run(inp, out)
    person = persons(out)
    r = service.apply_plan(out)
    assert r.ok and r.moved == 5 and r.failed == 0
    assert (out / person["a1.mp4"] / "a1.jpg").exists()
    assert (out / person["a2.mp4"] / "sub" / "a2.mp4").exists()   # folder moved whole
    assert service.load_plan(out) is None
    assert service.undo_last(out) == (5, [])
    assert service.undo_last(out) is None


def test_apply_without_plan(tmp_path):
    (tmp_path / "out").mkdir()
    with pytest.raises(FileNotFoundError):
        service.apply_plan(tmp_path / "out")


def test_apply_partial_failure(tmp_path):
    inp, out = make_input(tmp_path)
    run(inp, out)
    (inp / "b1.mp4").rename(tmp_path / "b1.mp4")
    r = service.apply_plan(out)
    assert not r.ok and r.failed == 1 and any("b1.mp4" in e for e in r.errors)
    assert list(persons(out)) == ["b1.mp4"]


def test_apply_rejects_unsafe_plan_name(tmp_path):
    inp, out = make_input(tmp_path)
    run(inp, out)
    plan = service.load_plan(out)
    plan["units"][0]["person"] = "../x"
    service.save_plan(out, plan)
    with pytest.raises(ValueError):
        service.apply_plan(out)


@pytest.mark.parametrize("old,new", [("P1", "../x"), (".facesort", "x"), ("P1", "P2")])
def test_rename_person_invalid(tmp_path, old, new):
    out = tmp_path / "out"
    (out / "P1").mkdir(parents=True)
    (out / "P2").mkdir()
    (out / ".facesort").mkdir()
    with pytest.raises(ValueError):
        service.rename_person(out, old, new)
    assert (out / "P1").exists()


def test_rename_person(tmp_path):
    out = tmp_path / "out"
    (out / "P1").mkdir(parents=True)
    service.rename_person(out, "P1", "Alice")
    assert (out / "Alice").is_dir() and not (out / "P1").exists()


def test_known_people(tmp_path):
    inp, out = make_input(tmp_path)
    assert service.known_people(out) == set()
    run(inp, out)
    person = persons(out)
    service.apply_plan(out)
    (out / "Manual").mkdir()
    expected = {person["a1.mp4"], person["b1.mp4"], "Manual"}
    assert service.known_people(out) == expected
    service.rename_person(out, "Manual", "Bob")
    assert service.known_people(out) == expected - {"Manual"} | {"Bob"}


def test_check_roots_rejects_same_or_enclosing_output(tmp_path):
    import pytest
    from facesort import service
    (tmp_path / "in").mkdir()
    with pytest.raises(service.InvalidRoots):
        service.check_roots(tmp_path / "in", tmp_path / "in")
    with pytest.raises(service.InvalidRoots):
        service.check_roots(tmp_path / "in", tmp_path)
    service.check_roots(tmp_path / "in", tmp_path / "in" / "out")  # output inside input is fine
    service.check_roots(tmp_path / "in", tmp_path / "out")


def test_check_roots_folder_mode_rejects_output_inside_a_unit(tmp_path):
    inp = tmp_path / "in"
    with pytest.raises(service.InvalidRoots):
        service.check_roots(inp, inp / "A" / "out")                       # folder A would move away
    service.check_roots(inp, inp / "A" / "out", folder_units=False)
    service.check_roots(inp, inp / "out", folder_units=True)             # excluded from the scan as a whole


def person_dir_of(out, name):
    return next(p for p in out.iterdir() if (p / name).exists())


def test_per_video_mode(tmp_path):
    inp, out = make_input(tmp_path)
    s = service.run_analysis(inp, out, Config(folder_units=False), analyzer_factory=ColorAnalyzer)
    assert (s.n_units, s.n_folders) == (4, 0)
    assert all(u["kind"] == "video" for u in service.load_plan(out)["units"])
    assert service.apply_plan(out).ok
    assert (person_dir_of(out, "a1.mp4") / "a2.mp4").exists()


def test_apply_teaches_gallery_only_agreeing_videos(tmp_path):
    from facesort.gallery import Gallery
    inp, out = tmp_path / "in", tmp_path / "out"
    make_video(inp / "F" / "f1.mp4", [60])
    make_video(inp / "F" / "f2.mp4", [60])
    make_video(inp / "F" / "g.mp4", [180])                              # someone else
    run(inp, out)
    plan = service.load_plan(out)
    [u] = plan["units"]
    assert u["kind"] == "folder" and u["person"] == u["auto_person"] and len(u["votes"]) == 2
    assert u["others"] == [next(v["person"] for v in u["videos"] if v["path"].endswith("g.mp4"))]
    u["person"] = "Alice"
    service.save_plan(out, plan)
    pending = Gallery.load(out / service.STATE / "pending.npz")
    expected = sum(s for n, s in zip(pending.names, pending.sums) if not n.endswith("g.mp4"))
    assert service.apply_plan(out).ok
    assert (out / "Alice" / "F" / "g.mp4").exists()
    g = Gallery.load(out / service.STATE / "gallery.npz")
    assert g.names == ["Alice"]
    assert np.allclose(g.sums[0], expected)


def test_rename_person_matches_gallery_case_insensitively(tmp_path):
    import numpy as np
    from facesort import service
    from facesort.gallery import Gallery
    out = tmp_path / "out"
    (out / "Alice").mkdir(parents=True)
    Gallery(["Alice"], np.ones((1, 512))).save(out / service.STATE / "gallery.npz")
    service.rename_person(out, "alice", "Bob")
    assert (out / "Bob").is_dir()
    assert Gallery.load(out / service.STATE / "gallery.npz").names == ["Bob"]
    service.rename_person(out, "Bob", "BOB")  # case-only rename is allowed
    assert Gallery.load(out / service.STATE / "gallery.npz").names == ["BOB"]
