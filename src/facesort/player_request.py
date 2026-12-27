"""One-off list analysis. No library scan, gallery updates, file moves or stored face crops."""
from __future__ import annotations

import json
import uuid
from pathlib import Path

from facesort.cache import FaceCache
from facesort.config import Config, VIDEO_EXTS
from facesort.gallery import Gallery
from facesort.models import VideoItem
from facesort.pipeline import build_plan, extract_all
from facesort.planio import PLAN_VERSION


def analyze_list(request: Path, result: Path, make_analyzer, progress) -> None:
    if result.exists():
        raise ValueError("Choose a new JSON result path")
    data = json.loads(request.read_text(encoding="utf-8-sig"))
    if (not isinstance(data, dict) or data.get("version") != 1
            or not isinstance(data.get("paths"), list)):
        raise ValueError("Expected a version 1 video request")
    files = {}
    items = []
    seen: set[Path] = set()
    for raw in data["paths"]:
        if not isinstance(raw, str) or not Path(raw).is_absolute():
            raise ValueError("Expected absolute video paths")
        path = Path(raw)
        if path in seen or path.suffix.lower() not in VIDEO_EXTS:
            continue
        try:
            if not path.is_file() or path.is_symlink():
                continue
            st = path.stat()
        except OSError:
            continue
        files[str(path)] = (st.st_size, st.st_mtime_ns)
        seen.add(path)
        items.append(VideoItem(path, None))
    if not items:
        raise ValueError("No supported, accessible videos in the request")

    cfg = Config(folder_units=False, use_sheet=False)
    cache = FaceCache(Path(":memory:"))
    try:
        faces = extract_all(items, cfg, make_analyzer(cfg), cache,
                            progress=progress, on_unreadable=lambda item, error: None)
    finally:
        cache.close()
    videos = [v for v, f in zip(items, faces) if f is not None]
    if not videos:
        raise ValueError("No readable videos")
    plan = build_plan(videos, [f for f in faces if f is not None], cfg, Gallery())
    # A v2-compatible subset with no output_root, pending vectors or move plan.
    out = {
        "version": PLAN_VERSION,
        "id": uuid.uuid4().hex,
        "files": {str(v.video): files[str(v.video)] for v in videos},
        "units": [{"kind": u.kind, "path": str(u.path), "person": u.person,
                   "others": u.others} for u in plan.units],
    }
    with result.open("x", encoding="utf-8") as file:
        json.dump(out, file, ensure_ascii=False)
