import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

import facesort.cli as cli
import facesort.service as service
from facesort.cluster import normalize
from facesort.gallery import Gallery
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


def setup(tmp_path, monkeypatch):
    inp, out = tmp_path / "in", tmp_path / "out"
    make_video(inp / "a1.mp4", [60]); write_image(inp / "a1.jpg", np.full((48, 64, 3), 60, np.uint8))
    make_video(inp / "sub" / "a2.mp4", [60])
    make_video(inp / "b1.mp4", [180])
    make_video(inp / "n1.mp4", [0])
    monkeypatch.setattr(cli, "make_analyzer", lambda cfg, cpu: ColorAnalyzer())
    return inp, out


def test_run_apply_undo(tmp_path, monkeypatch):
    inp, out = setup(tmp_path, monkeypatch)
    runner = CliRunner()

    r = runner.invoke(cli.app, ["run", str(inp), str(out)])
    assert r.exit_code == 0, r.output
    plan = json.loads((out / ".facesort" / "plan.json").read_text(encoding="utf-8"))
    person = {Path(v["path"]).name: u["person"] for u in plan["units"] for v in u["videos"]}
    assert person["a1.mp4"] == person["a2.mp4"] != person["b1.mp4"]
    assert person["n1.mp4"] == "_noface"
    assert (out / "facesort_report.html").exists()
    assert (inp / "a1.mp4").exists()  # dry-run: nothing moved

    r = runner.invoke(cli.app, ["apply", str(out)])
    assert r.exit_code == 0, r.output
    pa = out / person["a1.mp4"]
    assert sorted(p.name for p in pa.iterdir()) == ["a1.jpg", "a1.mp4", "sub"]   # folder moved whole
    assert (pa / "sub" / "a2.mp4").exists()
    assert (out / "_noface" / "n1.mp4").exists()
    assert (out / ".facesort" / "gallery.npz").exists()
    assert not (out / ".facesort" / "plan.json").exists()

    r = runner.invoke(cli.app, ["undo", str(out)])
    assert r.exit_code == 0, r.output
    assert (inp / "a1.mp4").exists() and (inp / "a1.jpg").exists() and (inp / "sub" / "a2.mp4").exists()


def test_rerun_keeps_names_and_rename(tmp_path, monkeypatch):
    inp, out = setup(tmp_path, monkeypatch)
    runner = CliRunner()
    runner.invoke(cli.app, ["run", str(inp), str(out), "--apply"])
    a_dir = next(p for p in out.iterdir() if (p / "a1.mp4").exists())

    r = runner.invoke(cli.app, ["rename", str(out), a_dir.name, "홍길동"])
    assert r.exit_code == 0, r.output
    assert (out / "홍길동" / "a1.mp4").exists()

    make_video(inp / "a3.mp4", [60])
    r = runner.invoke(cli.app, ["run", str(inp), str(out), "--apply"])
    assert r.exit_code == 0, r.output
    assert (out / "홍길동" / "a3.mp4").exists()


def persons_by_name(out):
    """video file name -> person of the unit it belongs to"""
    plan = json.loads((out / ".facesort" / "plan.json").read_text(encoding="utf-8"))
    return {Path(v["path"]).name: u["person"] for u in plan["units"] for v in u["videos"]}


def test_stamp_unique_and_sortable_on_coarse_clock(monkeypatch):
    fixed = datetime(2026, 12, 11, 12, 0, 0)

    class Frozen(datetime):
        @classmethod
        def now(cls, tz=None):
            return fixed

    monkeypatch.setattr(service, "datetime", Frozen)
    monkeypatch.setattr(service, "_last_stamp", datetime.min)
    stamps = [service._stamp() for _ in range(3)]
    assert len(set(stamps)) == 3 and stamps == sorted(stamps)


def test_edited_plan_name_goes_to_gallery(tmp_path, monkeypatch):
    inp, out = setup(tmp_path, monkeypatch)
    runner = CliRunner()
    assert runner.invoke(cli.app, ["run", str(inp), str(out)]).exit_code == 0
    person = persons_by_name(out)
    plan_path = out / ".facesort" / "plan.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    for u in plan["units"]:
        if u["person"] == person["a1.mp4"]:
            u["person"] = "Alice"
    plan_path.write_text(json.dumps(plan, ensure_ascii=False), encoding="utf-8")

    r = runner.invoke(cli.app, ["apply", str(out)])
    assert r.exit_code == 0, r.output
    assert (out / "Alice" / "a1.mp4").exists() and (out / "Alice" / "sub" / "a2.mp4").exists()
    g = Gallery.load(out / ".facesort" / "gallery.npz")
    assert sorted(g.names) == sorted(["Alice", person["b1.mp4"]])
    alice = normalize(g.sums[g.names.index("Alice")])
    assert alice @ BASES[0] > 0.8 > alice @ BASES[1]


def test_partial_failure_keeps_failed_entries(tmp_path, monkeypatch):
    inp, out = setup(tmp_path, monkeypatch)
    runner = CliRunner()
    assert runner.invoke(cli.app, ["run", str(inp), str(out)]).exit_code == 0
    person = persons_by_name(out)
    state = out / ".facesort"
    aside = tmp_path / "b1.mp4"
    (inp / "b1.mp4").rename(aside)

    r = runner.invoke(cli.app, ["apply", str(out)])
    assert r.exit_code == 1 and "b1.mp4" in r.output
    assert list(persons_by_name(out)) == ["b1.mp4"]
    assert (out / person["a1.mp4"] / "a1.mp4").exists() and (out / "_noface" / "n1.mp4").exists()
    assert (state / "pending.npz").exists()
    assert Gallery.load(state / "gallery.npz").names == [person["a1.mp4"]]

    aside.rename(inp / "b1.mp4")
    r = runner.invoke(cli.app, ["apply", str(out)])
    assert r.exit_code == 0, r.output
    assert (out / person["b1.mp4"] / "b1.mp4").exists()
    assert not (state / "plan.json").exists() and not (state / "pending.npz").exists()
    g = Gallery.load(state / "gallery.npz")
    assert sorted(g.names) == sorted([person["a1.mp4"], person["b1.mp4"]])
    assert len(list(state.glob("moves-*.jsonl"))) == 2       # back-to-back applies don't share a log
    assert len(list(state.glob("plan-applied-*.json"))) == 1


def test_rename_then_undo_restores(tmp_path, monkeypatch):
    inp, out = setup(tmp_path, monkeypatch)
    runner = CliRunner()
    assert runner.invoke(cli.app, ["run", str(inp), str(out), "--apply"]).exit_code == 0
    a_dir = next(p for p in out.iterdir() if (p / "a1.mp4").exists())

    assert runner.invoke(cli.app, ["rename", str(out), a_dir.name, "Alice"]).exit_code == 0
    r = runner.invoke(cli.app, ["undo", str(out)])
    assert r.exit_code == 0, r.output
    assert (inp / "a1.mp4").exists() and (inp / "a1.jpg").exists() and (inp / "sub" / "a2.mp4").exists()
    assert not (out / "Alice").exists()


@pytest.mark.parametrize("old,new", [("P1", "../x"), (".facesort", "x")])
def test_rename_rejects_unsafe_names(tmp_path, old, new):
    out = tmp_path / "out"
    (out / "P1").mkdir(parents=True)
    (out / ".facesort").mkdir()
    r = CliRunner().invoke(cli.app, ["rename", str(out), old, new])
    assert r.exit_code == 1 and "invalid" in r.output
    assert (out / old).exists() and not (tmp_path / "x").exists() and not (out / "x").exists()


def test_per_video_flag(tmp_path, monkeypatch):
    inp, out = setup(tmp_path, monkeypatch)
    r = CliRunner().invoke(cli.app, ["run", str(inp), str(out), "--per-video", "--apply"])
    assert r.exit_code == 0, r.output
    assert "4 videos in 4 units (0 folders)" in r.output
    a_dir = next(p for p in out.iterdir() if (p / "a1.mp4").exists())
    assert (a_dir / "a2.mp4").exists() and not (a_dir / "sub").exists()


def test_run_reports_units(tmp_path, monkeypatch):
    inp, out = setup(tmp_path, monkeypatch)
    r = CliRunner().invoke(cli.app, ["run", str(inp), str(out)])
    assert r.exit_code == 0, r.output
    assert "4 videos in 4 units (1 folders) -> 2 people" in r.output


def test_apply_rejects_old_plan(tmp_path):
    state = tmp_path / "out" / ".facesort"
    state.mkdir(parents=True)
    (state / "plan.json").write_text(json.dumps({"version": 1, "videos": []}), encoding="utf-8")
    r = CliRunner().invoke(cli.app, ["apply", str(tmp_path / "out")])
    assert r.exit_code == 1 and "old plan format" in r.output
