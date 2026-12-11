import json

import numpy as np
from typer.testing import CliRunner

import facesort.cli as cli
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
    person = {v["video"].replace("\\", "/").rsplit("/", 1)[1]: v["person"] for v in plan["videos"]}
    assert person["a1.mp4"] == person["a2.mp4"] != person["b1.mp4"]
    assert person["n1.mp4"] == "_noface"
    assert (out / "facesort_report.html").exists()
    assert (inp / "a1.mp4").exists()  # dry-run: nothing moved

    r = runner.invoke(cli.app, ["apply", str(out)])
    assert r.exit_code == 0, r.output
    pa = out / person["a1.mp4"]
    assert sorted(p.name for p in pa.iterdir()) == ["a1.jpg", "a1.mp4", "a2.mp4"]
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
