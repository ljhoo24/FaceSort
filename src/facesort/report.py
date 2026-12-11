from __future__ import annotations

import base64
from html import escape
from pathlib import Path

from facesort.pipeline import NOFACE, UNSURE, PersonInfo, VideoAssignment

MAX_CROPS = 12

_HEAD = """<!doctype html><html lang="ko"><head><meta charset="utf-8">
<title>FaceSort report</title><style>
body{font-family:system-ui,sans-serif;margin:16px;background:#fafafa;color:#222}
section{background:#fff;border:1px solid #ddd;border-radius:8px;padding:12px;margin:12px 0}
h2{margin:0 0 8px;font-size:18px} small{color:#666;font-weight:normal}
.faces img{width:72px;height:72px;border-radius:4px;margin:2px}
ul{margin:8px 0 0;padding-left:20px;font-size:14px} .o{color:#888}
</style></head><body><h1>FaceSort report</h1>
<p>Edit <code>.facesort/plan.json</code> ("person" field) to fix mistakes, then run <code>facesort apply</code>.</p>
"""


def render_report(assignments: list[VideoAssignment], people: dict[str, PersonInfo], path: Path) -> Path:
    groups: dict[str, list[VideoAssignment]] = {}
    for a in assignments:
        groups.setdefault(a.person, []).append(a)
    special = (UNSURE, NOFACE)
    order = sorted(k for k in groups if k not in special) + [k for k in special if k in groups]
    parts = [_HEAD]
    for name in order:
        items = groups[name]
        tag = ""
        if name in people:
            tag = " · new" if people[name].is_new else " · known"
        crops = [c for a in items for c in a.crops][:MAX_CROPS]
        imgs = "".join(
            f'<img src="data:image/jpeg;base64,{base64.b64encode(c).decode()}">' for c in crops
        )
        rows = "".join(
            f"<li>{escape(a.item.video.name)}"
            + (f' <span class="o">+ {escape(", ".join(a.others))}</span>' if a.others else "")
            + "</li>"
            for a in items
        )
        parts.append(
            f"<section><h2>{escape(name)} <small>{len(items)} videos{tag}</small></h2>"
            f'<div class="faces">{imgs}</div><ul>{rows}</ul></section>'
        )
    parts.append("</body></html>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(parts), encoding="utf-8")
    return path
