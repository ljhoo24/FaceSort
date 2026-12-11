from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from pathlib import Path

import numpy as np

from facesort.cluster import normalize

# case-insensitive: Windows folder names are, so person_0001 must block Person_0001
PERSON_RE = re.compile(r"^Person_(\d+)$", re.IGNORECASE)


class Gallery:
    """Known people: folder name -> sum of face embeddings."""

    def __init__(self, names: Iterable[str] | None = None, sums=None, dim: int = 512):
        self.names = list(names or [])
        self.sums = np.zeros((0, dim)) if sums is None else np.asarray(sums, dtype=np.float64)

    @classmethod
    def load(cls, path: Path) -> "Gallery":
        if not path.exists():
            return cls()
        with np.load(path) as d:
            return cls([str(n) for n in d["names"]], d["sums"])

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, names=np.array(self.names, dtype=str), sums=self.sums)

    def assign_names(
        self, sums: np.ndarray, sizes: list[int], threshold: float, taken: Iterable[str] = ()
    ) -> tuple[list[str], list[bool]]:
        k = len(sums)
        names: list[str | None] = [None] * k
        matched = [False] * k
        if k and self.names:
            S = normalize(sums) @ normalize(self.sums).T
            used: set[int] = set()
            for flat in np.argsort(-S, axis=None):
                i, j = divmod(int(flat), S.shape[1])
                if S[i, j] < threshold:
                    break
                if names[i] is not None or j in used:
                    continue
                names[i], matched[i] = self.names[j], True
                used.add(j)
        nums = [int(m.group(1)) for n in [*self.names, *taken] if (m := PERSON_RE.match(n))]
        nxt = max(nums, default=0) + 1
        for i in sorted(range(k), key=lambda i: -sizes[i]):
            if names[i] is None:
                names[i] = f"Person_{nxt:04d}"
                nxt += 1
        return names, matched  # type: ignore[return-value]

    def merged(self, updates: Mapping[str, np.ndarray]) -> "Gallery":
        names = list(self.names)
        sums = [row.copy() for row in self.sums]
        for name, s in updates.items():
            if name in names:
                sums[names.index(name)] += s
            else:
                names.append(name)
                sums.append(np.asarray(s, dtype=np.float64).copy())
        return Gallery(names, np.stack(sums) if sums else None)

    def rename(self, old: str, new: str) -> None:
        if new in self.names:
            raise ValueError(f"name already exists: {new}")
        self.names[self.names.index(old)] = new
