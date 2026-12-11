from __future__ import annotations

from pathlib import Path

from facesort.config import IMAGE_EXTS, VIDEO_EXTS
from facesort.models import VideoItem


def scan(
    root: Path,
    exclude: Path | None = None,
    video_exts=VIDEO_EXTS,
    image_exts=IMAGE_EXTS,
) -> list[VideoItem]:
    root = root.resolve()
    excl = exclude.resolve() if exclude is not None else None
    files = [
        p for p in root.rglob("*")
        if p.is_file() and not (excl is not None and p.is_relative_to(excl))
    ]
    images: dict[tuple[Path, str], Path] = {}
    for p in files:
        if p.suffix.lower() in image_exts:
            images.setdefault((p.parent, p.stem.lower()), p)
    items = []
    for p in files:
        if p.suffix.lower() not in video_exts:
            continue
        sheet = images.get((p.parent, p.stem.lower())) or images.get((p.parent, p.name.lower()))
        items.append(VideoItem(video=p, sheet=sheet))
    items.sort(key=lambda i: str(i.video).lower())
    return items
