import base64
import json
from html import escape
from pathlib import Path

import numpy as np
import pytest

from facesort.models import VideoItem
from facesort.pipeline import NOFACE, UNSURE, PersonInfo, PlanResult, VideoAssignment, group_units
from facesort.planio import read_plan, write_plan
from facesort.report import render_report
from helpers import TINY_JPG

ROOT = Path("C:/in")


def result():
    a = [
        VideoAssignment(VideoItem(ROOT / "a<1>.mp4", ROOT / "a<1>_s.jpg"), "Person_0001", ["Person_0002?"], [TINY_JPG]),
        VideoAssignment(VideoItem(ROOT / "b.mp4", None), UNSURE, [], [TINY_JPG]),
        VideoAssignment(VideoItem(ROOT / "c.mp4", None), NOFACE),
        VideoAssignment(VideoItem(ROOT / "F" / "x.mp4", None), "Person_0001", [], [TINY_JPG], None, 30),
        VideoAssignment(VideoItem(ROOT / "F" / "s" / "y.mp4", None), "Person_0002", [], [TINY_JPG], None, 10),
    ]
    people = {"Person_0001": PersonInfo("Person_0001", np.ones(512), True)}
    return PlanResult(a, people, group_units(a, ROOT, True))


def test_plan_roundtrip(tmp_path):
    p = tmp_path / ".facesort" / "plan.json"
    write_plan(p, result(), tmp_path / "in", tmp_path / "out")
    d = read_plan(p)
    assert d["version"] == 2
    assert d["output_root"] == str((tmp_path / "out").resolve())
    assert "videos" not in d
    b64 = base64.b64encode(TINY_JPG).decode()
    assert d["units"][0] == {
        "kind": "video", "path": str(ROOT / "a<1>.mp4"), "sheet": str(ROOT / "a<1>_s.jpg"),
        "person": "Person_0001", "auto_person": "Person_0001", "confidence": None, "votes": {},
        "others": ["Person_0002?"], "crops": [b64],
        "videos": [{"path": str(ROOT / "a<1>.mp4"), "person": "Person_0001"}],
    }
    assert d["units"][2]["sheet"] is None and d["units"][2]["crops"] == []
    assert d["units"][3] == {
        "kind": "folder", "path": str(ROOT / "F"), "sheet": None,
        "person": "Person_0001", "auto_person": "Person_0001", "confidence": 0.75,
        "votes": {"Person_0001": 30, "Person_0002": 10}, "others": ["Person_0002"], "crops": [b64],
        "videos": [{"path": str(ROOT / "F" / "x.mp4"), "person": "Person_0001"},
                   {"path": str(ROOT / "F" / "s" / "y.mp4"), "person": "Person_0002"}],
    }


def test_read_plan_rejects_old_format(tmp_path):
    p = tmp_path / "plan.json"
    p.write_text(json.dumps({"version": 1, "videos": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="old plan format"):
        read_plan(p)


def test_report_contents(tmp_path):
    r = result()
    path = render_report(r.units, r.people, tmp_path / "report.html")
    html = path.read_text(encoding="utf-8")
    assert "Person_0001" in html and UNSURE in html and NOFACE in html
    assert "a&lt;1&gt;.mp4" in html and "a<1>.mp4" not in html
    assert "data:image/jpeg;base64," in html
    assert html.index("Person_0001") < html.index(UNSURE) < html.index(NOFACE)
    assert "<b" in html and "F/</b>" in html and "folder · 2 videos · 75%" in html
    assert "Person_0001 30 · Person_0002 10" in html
    assert "1 folders · 3 videos" in html          # Person_0001: a<1>.mp4 + folder F (x, y)


def test_read_plan_accepts_bom(tmp_path):
    p = tmp_path / "plan.json"
    p.write_bytes(b"\xef\xbb\xbf" + json.dumps({"version": 2, "units": []}).encode("utf-8"))
    assert read_plan(p) == {"version": 2, "units": []}


def test_report_shows_full_path(tmp_path):
    a = [
        VideoAssignment(VideoItem(Path("C:/A/clip.mp4"), None), "P", [], []),
        VideoAssignment(VideoItem(Path("C:/B/clip.mp4"), None), "P", [], []),
    ]
    html = render_report(group_units(a, None, True), {}, tmp_path / "r.html").read_text(encoding="utf-8")
    assert escape(str(Path("C:/A/clip.mp4"))) in html and escape(str(Path("C:/B/clip.mp4"))) in html
