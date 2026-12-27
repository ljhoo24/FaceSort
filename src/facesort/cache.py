from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path

import numpy as np

from facesort.models import FaceRecord

_SCHEMA = """
CREATE TABLE IF NOT EXISTS videos(key TEXT PRIMARY KEY, extract_key TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS faces(
  key TEXT NOT NULL, source TEXT, det_score REAL, size REAL, yaw REAL, blur REAL,
  embedding BLOB, crop BLOB);
CREATE INDEX IF NOT EXISTS faces_key ON faces(key);
"""


_PROBE = 64 * 1024


def file_key(path: Path) -> str:
    """Survives moves (name+size+mtime), changes when content is replaced.
    A hash of the first/last 64KB separates different files that happen to
    share name, size and mtime."""
    st = path.stat()
    h = hashlib.blake2b(digest_size=8)
    with open(path, "rb") as f:
        h.update(f.read(_PROBE))
        if st.st_size > 2 * _PROBE:
            f.seek(-_PROBE, 2)
        h.update(f.read(_PROBE))  # up to 128KB this is simply the rest of the file
    return f"{path.name.lower()}|{st.st_size}|{st.st_mtime_ns}|{h.hexdigest()}"


class FaceCache:
    def __init__(self, db_path: Path):
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(db_path))
        self.conn.executescript(_SCHEMA)

    def get(self, video: Path, extract_key: str) -> list[FaceRecord] | None:
        key = file_key(video)
        row = self.conn.execute("SELECT extract_key FROM videos WHERE key=?", (key,)).fetchone()
        if row is None or row[0] != extract_key:
            return None
        rows = self.conn.execute(
            "SELECT source, det_score, size, yaw, blur, embedding, crop FROM faces WHERE key=? ORDER BY rowid",
            (key,),
        ).fetchall()
        return [
            FaceRecord(
                source=r[0], det_score=r[1], size=r[2], yaw=r[3], blur=r[4],
                embedding=np.frombuffer(r[5], dtype=np.float32).copy(), crop_jpg=r[6] or b"",
            )
            for r in rows
        ]

    def put(self, video: Path, extract_key: str, faces: list[FaceRecord]) -> None:
        key = file_key(video)
        with self.conn:
            self.conn.execute("DELETE FROM faces WHERE key=?", (key,))
            self.conn.execute(
                "INSERT OR REPLACE INTO videos(key, extract_key) VALUES(?, ?)", (key, extract_key)
            )
            self.conn.executemany(
                "INSERT INTO faces VALUES(?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (key, f.source, f.det_score, f.size, f.yaw, f.blur,
                     np.asarray(f.embedding, np.float32).tobytes(), f.crop_jpg)
                    for f in faces
                ],
            )

    def close(self) -> None:
        self.conn.close()
