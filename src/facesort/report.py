from __future__ import annotations

import base64
from html import escape
from pathlib import Path

from facesort.fsutil import atomic_write_text
from facesort.pipeline import FOLDER, LOW_CONFIDENCE, NOFACE, UNSURE, PersonInfo, Unit

MAX_CROPS = 12

_HEAD = """<!doctype html><html lang="ko"><head><meta charset="utf-8">
<title>FaceSort report</title><style>
body{font-family:system-ui,sans-serif;margin:16px;background:#fafafa;color:#222}
section{background:#fff;border:1px solid #ddd;border-radius:8px;padding:12px;margin:12px 0}
h2{margin:0 0 8px;font-size:18px} small{color:#666;font-weight:normal}
.faces img{width:72px;height:72px;border-radius:4px;margin:2px}
ul{margin:8px 0 0;padding-left:20px;font-size:14px} .o{color:#888}
li.low{background:#ffedc2} li.low .w{color:#a05a00;font-weight:600}
</style></head><body><h1>FaceSort report</h1>
<p>Edit <code>.facesort/plan.json</code> ("person" field) to fix mistakes, then run <code>facesort apply</code>.</p>
"""


def _row(u: Unit) -> str:
    if u.kind == FOLDER:
        conf = "" if u.confidence is None else f" · {round(u.confidence * 100)}%"
        votes = " · ".join(f"{escape(p)} {n}" for p, n in u.votes.items())
        low = u.confidence is not None and u.confidence < LOW_CONFIDENCE
        return (
            ('<li class="low">' if low else "<li>")
            + f'<b title="{escape(str(u.path))}">{escape(u.path.name)}/</b>'
            f' <span class="o">folder · {len(u.videos)} videos{conf}'
            + (f" · votes: {votes}" if votes else "")
            + "</span>"
            + (' <span class="w">⚠ low confidence</span>' if low else "")
            + "</li>"
        )
    return (
        f"<li>{escape(str(u.path))}"
        + (f' <span class="o">+ {escape(", ".join(u.others))}</span>' if u.others else "")
        + "</li>"
    )


def render_report(units: list[Unit], people: dict[str, PersonInfo], path: Path) -> Path:
    groups: dict[str, list[Unit]] = {}
    for u in units:
        groups.setdefault(u.person, []).append(u)
    special = (UNSURE, NOFACE)
    order = sorted(k for k in groups if k not in special) + [k for k in special if k in groups]
    parts = [_HEAD]
    for name in order:
        items = groups[name]
        tag = ""
        if name in people:
            tag = " · new" if people[name].is_new else " · known"
        n_folders = sum(u.kind == FOLDER for u in items)
        n_videos = sum(len(u.videos) for u in items)
        count = f"{n_folders} folders · {n_videos} videos" if n_folders else f"{n_videos} videos"
        crops = [c for u in items for c in u.crops][:MAX_CROPS]
        imgs = "".join(
            f'<img src="data:image/jpeg;base64,{base64.b64encode(c).decode()}">' for c in crops
        )
        rows = "".join(_row(u) for u in items)
        parts.append(
            f"<section><h2>{escape(name)} <small>{count}{tag}</small></h2>"
            f'<div class="faces">{imgs}</div><ul>{rows}</ul></section>'
        )
    parts.append("</body></html>")
    atomic_write_text(path, "".join(parts))
    return path
