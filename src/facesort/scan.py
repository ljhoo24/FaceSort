from __future__ import annotations

from collections import Counter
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
    videos = [p for p in files if p.suffix.lower() in video_exts]
    stem_count = Counter((p.parent, p.stem.lower()) for p in videos)
    items = []
    for p in videos:
        # "clip.mp4.jpg" belongs to exactly one video; "clip.jpg" only when the
        # stem is unambiguous (not shared by clip.mp4 and clip.mkv), so each
        # sheet has a single owner and is never moved twice.
        sheet = images.get((p.parent, p.name.lower()))
        if sheet is None and stem_count[(p.parent, p.stem.lower())] == 1:
            sheet = images.get((p.parent, p.stem.lower()))
        items.append(VideoItem(video=p, sheet=sheet))
    items.sort(key=lambda i: str(i.video).lower())
    return items
