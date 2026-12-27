from __future__ import annotations

import hashlib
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


def _upright(frame) -> np.ndarray:
    """BGR image with the container's rotation applied (phones store portrait video sideways)."""
    img = frame.to_ndarray(format="bgr24")
    quarter_turns = round((getattr(frame, "rotation", 0) or 0) / 90) % 4  # counterclockwise
    return np.ascontiguousarray(np.rot90(img, quarter_turns)) if quarter_turns else img


class UnreadableVideo(OSError):
    """The decoder can't open the file (damaged, or not a video at all)."""


def check_readable(video: Path) -> None:
    """Raises UnreadableVideo if the file can't be opened as a video."""
    try:
        with av.open(str(video)):
            pass
    except (av.error.FFmpegError, OSError) as e:
        raise UnreadableVideo(f"can't be opened as a video: {e}") from e


def _sample_keyframes(video: Path, n: int, margin: float) -> Iterator[tuple[str, np.ndarray]]:
    """n evenly spaced keyframes by reading the file from start to end, twice: once to count
    the keyframes, once to decode the chosen ones."""
    total = 0
    try:
        with av.open(str(video)) as container:
            for packet in container.demux(container.streams.video[0]):
                total += bool(packet.is_keyframe and packet.size)
    except (av.error.FFmpegError, OSError, ValueError):
        pass  # damaged towards the end: use what was readable
    if total == 0:
        return
    last = total - 1
    wanted = {round(float(i)) for i in np.linspace(last * margin, last * (1 - margin), n)}
    try:
        with av.open(str(video)) as container:
            stream = container.streams.video[0]
            stream.codec_context.skip_frame = "NONKEY"
            for i, frame in enumerate(container.decode(stream)):
                if i in wanted:
                    ts = f"{frame.time:.2f}" if frame.time is not None else f"#{i}"
                    yield f"frame:{ts}", _upright(frame)
    except (av.error.FFmpegError, OSError, ValueError):
        return


def sample_frames(video: Path, n: int, margin: float) -> Iterator[tuple[str, np.ndarray]]:
    """Seek to n evenly spaced points and yield the keyframe found at each (duplicates
    skipped), turned upright. Yields nothing for unreadable files."""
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
        if n <= 0:
            return
        if duration <= 0:  # e.g. a WebM recorded live: nothing to seek by
            yield from _sample_keyframes(video, n, margin)
            return
        start = stream.start_time or 0  # e.g. MPEG-TS starts at a non-zero pts
        seen: set[int | bytes] = set()
        for t in np.linspace(duration * margin, duration * (1 - margin), n):
            try:
                container.seek(start + int(t / stream.time_base), stream=stream)
                frame = next(container.decode(stream), None)
                if frame is None or (frame.pts is not None and frame.pts in seen):
                    continue
                img = _upright(frame)
                # without a timestamp only the picture tells whether it is the same frame
                key = frame.pts if frame.pts is not None else hashlib.blake2b(img.tobytes()).digest()
                if key in seen:
                    continue
                seen.add(key)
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
