from __future__ import annotations

import os
import stat
from collections import Counter
from collections.abc import Callable, Iterator
from pathlib import Path

from facesort.config import IMAGE_EXTS, VIDEO_EXTS
from facesort.fsutil import is_dir_link
from facesort.models import VideoItem
from facesort.mover import TMP_PREFIX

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


def _is_plain_file(path: Path) -> bool:
    """False for links too: a relative one breaks when it is moved. What can't be examined
    counts as a file, so that the analysis reports it."""
    try:
        return stat.S_ISREG(os.lstat(path).st_mode)
    except OSError:
        return True


def _walk_files(root: Path, excl: Path | None, on_error: Callable[[OSError], None] | None) -> Iterator[Path]:
    """Files under `root`, without entering `excl`, links to other folders (their videos live
    elsewhere) or FaceSort's own folders (state, unfinished copies)."""
    excl_key = None if excl is None else os.path.normcase(str(excl))

    def enter(path: str, name: str) -> bool:
        own = name == ".facesort" or name.startswith(TMP_PREFIX)
        return not (own or os.path.normcase(path) == excl_key or is_dir_link(path))

    for folder, dirs, names in os.walk(root, onerror=on_error):
        dirs[:] = [d for d in dirs if enter(os.path.join(folder, d), d)]
        yield from (Path(folder, n) for n in names)


def scan(
    root: Path,
    exclude: Path | None = None,
    video_exts=VIDEO_EXTS,
    image_exts=IMAGE_EXTS,
    on_error: Callable[[OSError], None] | None = None,
) -> list[VideoItem]:
    """Videos under `root` with their sheets. Links are ignored. `on_error` is told about
    folders that can't be listed; they are skipped."""
    root = root.resolve()
    excl = exclude.resolve() if exclude is not None else None
    files = [p for p in _walk_files(root, excl, on_error)
             if p.suffix.lower() in video_exts | image_exts and _is_plain_file(p)]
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

    # Full names remain unambiguous when several videos have the same stem.
    for p in videos:
        claim(p, images.get((p.parent, p.name.lower())))
    for p in videos:
        claim(p, images.get((p.parent, p.name.lower() + "_index")))
    unique = [p for p in videos if stem_count[(p.parent, p.stem.lower())] == 1]
    for p in unique:
        claim(p, images.get((p.parent, p.stem.lower())))
    for p in unique:
        claim(p, images.get((p.parent, p.stem.lower() + "_index")))
    # Don't let fuzzy suffix matching give a missing clip.mkv's index to
    # clip.mp4 or give a shared clip_1_index.jpg to the shorter clip.mp4.
    used.update(image for (_, stem), image in images.items() if stem.endswith("_index"))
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
