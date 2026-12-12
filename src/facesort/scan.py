from __future__ import annotations

from collections import Counter
from pathlib import Path

from facesort.config import IMAGE_EXTS, VIDEO_EXTS
from facesort.models import VideoItem

_SEPARATORS = "_-. "
_MAX_SUFFIX = 24


def _is_suffix_of(image_stem: str, video_stem: str) -> bool:
    """image_stem == video_stem + separator + 1..24 chars (both already lowered)."""
    n = len(video_stem)
    return (
        image_stem.startswith(video_stem)
        and len(image_stem) > n + 1
        and image_stem[n] in _SEPARATORS
        and len(image_stem) - n - 1 <= _MAX_SUFFIX
    )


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
    for p in sorted(files, key=lambda f: str(f).lower()):
        if p.suffix.lower() in image_exts:
            images.setdefault((p.parent, p.stem.lower()), p)
    videos = [p for p in files if p.suffix.lower() in video_exts]
    stem_count = Counter((p.parent, p.stem.lower()) for p in videos)
    sheets: dict[Path, Path] = {}
    used: set[Path] = set()

    def claim(video: Path, image: Path | None) -> None:
        if image is not None and video not in sheets and image not in used:
            sheets[video] = image
            used.add(image)

    # Each sheet has a single owner and each video at most one sheet, applied in
    # priority order: "clip.mp4.jpg", then "clip.jpg" (only when the stem is not
    # shared by clip.mp4 and clip.mkv), then suffix style "clip_thumbs.jpg".
    for p in videos:
        claim(p, images.get((p.parent, p.name.lower())))
    unique = [p for p in videos if stem_count[(p.parent, p.stem.lower())] == 1]
    for p in unique:
        claim(p, images.get((p.parent, p.stem.lower())))
    by_dir: dict[Path, list[Path]] = {}
    for p in unique:
        by_dir.setdefault(p.parent, []).append(p)
    for (parent, stem), image in sorted(images.items(), key=lambda kv: str(kv[1]).lower()):
        if image in used:
            continue
        # compare lowered strings only: lower() can change length (e.g. "İ")
        cands = [
            v for v in by_dir.get(parent, ())
            if _is_suffix_of(stem, v.stem.lower())
        ]
        if cands:
            claim(max(cands, key=lambda v: len(v.stem.lower())), image)
    items = [VideoItem(video=p, sheet=sheets.get(p)) for p in videos]
    items.sort(key=lambda i: str(i.video).lower())
    return items
