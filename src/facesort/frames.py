from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import av
import cv2
import numpy as np


def _duration(container, stream) -> float:
    if stream.duration and stream.time_base:
        return float(stream.duration * stream.time_base)
    if container.duration:
        return container.duration / av.time_base
    return 0.0


def sample_frames(video: Path, n: int, margin: float) -> Iterator[tuple[str, np.ndarray]]:
    """Seek to n evenly spaced points and yield the keyframe found at each
    (duplicates by pts skipped). Yields nothing for unreadable files."""
    try:
        container = av.open(str(video))
    except (av.error.FFmpegError, OSError):
        return
    with container:
        if not container.streams.video:
            return
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        duration = _duration(container, stream)
        if duration <= 0 or n <= 0:
            return
        start = stream.start_time or 0  # e.g. MPEG-TS starts at a non-zero pts
        seen: set[int] = set()
        for t in np.linspace(duration * margin, duration * (1 - margin), n):
            try:
                container.seek(start + int(t / stream.time_base), stream=stream)
                frame = next(container.decode(stream), None)
                if frame is None or frame.pts in seen:
                    continue
                seen.add(frame.pts)
                img = frame.to_ndarray(format="bgr24")
            except (av.error.FFmpegError, OSError, ValueError):
                continue
            ts = frame.time if frame.time is not None else float(t)
            yield f"frame:{ts:.2f}", img


def read_image(path: Path) -> np.ndarray | None:
    """Unicode-safe image read (cv2.imread fails on non-ASCII Windows paths).
    Returns None for missing, unreadable or undecodable files."""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def _starts(length: int, tile: int, step: int) -> list[int]:
    if length <= tile:
        return [0]
    starts = list(range(0, length - tile + 1, step))
    if starts[-1] != length - tile:
        starts.append(length - tile)
    return starts


def sheet_tiles(path: Path, tile: int) -> Iterator[tuple[str, np.ndarray]]:
    """Split an index sheet into overlapping tiles so small thumbnails keep
    enough pixels for the detector."""
    img = read_image(path)
    if img is None:
        return
    h, w = img.shape[:2]
    step = max(1, tile * 3 // 4)
    for y in _starts(h, tile, step):
        for x in _starts(w, tile, step):
            yield f"sheet:{x},{y}", img[y:y + tile, x:x + tile]
