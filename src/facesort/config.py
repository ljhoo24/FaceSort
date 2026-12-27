from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

VIDEO_EXTS = frozenset(
    {".mp4", ".mkv", ".avi", ".mov", ".wmv", ".m4v", ".webm", ".ts", ".flv", ".mpg", ".mpeg"}
)
IMAGE_EXTS = frozenset({".jpg", ".jpeg", ".png", ".webp", ".bmp"})

# bump when the extraction itself changes, so results cached by older versions are not reused
_EXTRACT_VERSION = 2
_EXTRACT_FIELDS = ("frames_per_video", "frame_margin", "use_sheet", "sheet_tile", "model", "det_size")


@dataclass(frozen=True)
class Config:
    # extraction (changing these invalidates the cache)
    frames_per_video: int = 40
    frame_margin: float = 0.05
    use_sheet: bool = True
    sheet_tile: int = 1024
    model: str = "buffalo_l"
    det_size: int = 640
    # quality filter
    min_det_score: float = 0.70
    min_face_px: int = 64
    min_sheet_face_px: int = 40
    max_abs_yaw: float = 60.0  # heuristic 5-point yaw; 3/4 views still embed well
    min_blur: float = 30.0
    # clustering
    within_sim: float = 0.35
    min_track_faces: int = 3
    merge_sim: float = 0.50
    unsure_sim: float = 0.40
    gallery_sim: float = 0.50
    # grouping: each folder directly under the input root is one unit, moved whole
    folder_units: bool = True

    def extract_key(self) -> str:
        fields = {k: getattr(self, k) for k in _EXTRACT_FIELDS}
        payload = json.dumps({**fields, "version": _EXTRACT_VERSION}, sort_keys=True)
        return hashlib.sha1(payload.encode()).hexdigest()[:12]
