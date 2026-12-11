import base64
import json
from html import escape
from pathlib import Path

import numpy as np

from facesort.models import VideoItem
from facesort.pipeline import NOFACE, UNSURE, PersonInfo, PlanResult, VideoAssignment
from facesort.planio import read_plan, write_plan
from facesort.report import render_report
from helpers import TINY_JPG


def result():
    a = [
        VideoAssignment(VideoItem(Path("C:/in/a<1>.mp4"), Path("C:/in/a<1>.jpg")), "Person_0001", ["Person_0002"], [TINY_JPG]),
        VideoAssignment(VideoItem(Path("C:/in/b.mp4"), None), UNSURE, [], [TINY_JPG]),
        VideoAssignment(VideoItem(Path("C:/in/c.mp4"), None), NOFACE),
    ]
    return PlanResult(a, {"Person_0001": PersonInfo("Person_0001", np.ones(512), True)})


def test_plan_roundtrip(tmp_path):
    p = tmp_path / ".facesort" / "plan.json"
    write_plan(p, result(), tmp_path / "in", tmp_path / "out")
    d = read_plan(p)
    assert d["version"] == 1
    assert d["output_root"] == str((tmp_path / "out").resolve())
    assert d["videos"][0] == {"video": str(Path("C:/in/a<1>.mp4")), "sheet": str(Path("C:/in/a<1>.jpg")),
                              "person": "Person_0001", "others": ["Person_0002"],
                              "crops": [base64.b64encode(TINY_JPG).decode()]}
    assert d["videos"][2]["sheet"] is None and d["videos"][2]["crops"] == []


def test_report_contents(tmp_path):
    r = result()
    path = render_report(r.assignments, r.people, tmp_path / "report.html")
    html = path.read_text(encoding="utf-8")
    assert "Person_0001" in html and UNSURE in html and NOFACE in html
    assert "a&lt;1&gt;.mp4" in html and "a<1>.mp4" not in html
    assert "data:image/jpeg;base64," in html
    assert html.index("Person_0001") < html.index(UNSURE) < html.index(NOFACE)


def test_read_plan_accepts_bom(tmp_path):
    p = tmp_path / "plan.json"
    p.write_bytes(b"\xef\xbb\xbf" + json.dumps({"version": 1}).encode("utf-8"))
    assert read_plan(p) == {"version": 1}


def test_report_shows_full_path(tmp_path):
    a = [
        VideoAssignment(VideoItem(Path("C:/A/clip.mp4"), None), "P", [], []),
        VideoAssignment(VideoItem(Path("C:/B/clip.mp4"), None), "P", [], []),
    ]
    html = render_report(a, {}, tmp_path / "r.html").read_text(encoding="utf-8")
    assert escape(str(Path("C:/A/clip.mp4"))) in html and escape(str(Path("C:/B/clip.mp4"))) in html
