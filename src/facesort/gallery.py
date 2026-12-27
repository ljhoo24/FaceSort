from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from pathlib import Path

import numpy as np

from facesort.cluster import normalize
from facesort.fsutil import atomic_write

# case-insensitive: Windows folder names are, so person_0001 must block Person_0001
PERSON_RE = re.compile(r"^Person_(\d+)$", re.IGNORECASE)


class Gallery:
    """Known people: folder name -> sum of face embeddings.

    `learned` says which contributions the sums contain (contribution key -> person). It is
    saved together with the sums, so adding or removing one twice has no effect, whatever
    interrupted the first attempt."""

    def __init__(self, names: Iterable[str] | None = None, sums=None, dim: int = 512,
                 learned: Mapping[str, str] | None = None):
        self.names = list(names or [])
        self.sums = np.zeros((0, dim)) if sums is None else np.asarray(sums, dtype=np.float64)
        self.learned = dict(learned or {})

    @classmethod
    def load(cls, path: Path) -> "Gallery":
        """Raises ValueError (or what np.load raises) if the file is damaged."""
        if not path.exists():
            return cls()
        with np.load(path) as d:
            names, sums = [str(n) for n in d["names"]], d["sums"]
            learned = dict(zip(map(str, d["learned"]), map(str, d["learned_by"]))) if "learned" in d else {}
        if sums.ndim != 2 or len(sums) != len(names) or not np.isfinite(sums).all():
            raise ValueError(f"unexpected contents: {len(names)} names, sums {sums.shape}")
        return cls(names, sums, learned=learned)

    def save(self, path: Path) -> None:
        atomic_write(path, lambda f: np.savez(
            f, names=np.array(self.names, dtype=str), sums=self.sums,
            learned=np.array(list(self.learned), dtype=str),
            learned_by=np.array(list(self.learned.values()), dtype=str)))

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
        """A copy with `updates` added. Names that differ only in case are one person (they
        share a folder on Windows); the first spelling is kept."""
        names: dict[str, str] = {}
        sums: dict[str, np.ndarray] = {}
        for name, s in [*zip(self.names, self.sums), *updates.items()]:
            k = name.casefold()
            names.setdefault(k, name)
            sums[k] = sums.get(k, 0) + np.asarray(s, dtype=np.float64)
        return Gallery(names.values(), np.stack(list(sums.values())) if sums else None, learned=self.learned)

    def with_learned(self, rows: Iterable[tuple[str, str, np.ndarray]]) -> "Gallery":
        """A copy with the contributions (key, person, sum) added that it doesn't contain yet."""
        updates: dict[str, np.ndarray] = {}
        new: dict[str, str] = {}
        for key, person, s in rows:
            if key not in self.learned and key not in new:
                new[key] = person
                updates[person] = updates.get(person, 0) + s
        g = self.merged(updates)
        g.learned.update(new)
        return g

    def without_learned(self, rows: Iterable[tuple[str, np.ndarray]]) -> "Gallery":
        """A copy with the contributions (key, sum) taken out again, as far as it contains
        them; people nothing is left of are dropped."""
        g = self.merged({})
        index = {n.casefold(): i for i, n in enumerate(g.names)}
        touched = set()
        for key, s in rows:
            i = index.get(g.learned.pop(key, "").casefold())
            if i is not None:
                g.sums[i] -= s
                touched.add(i)
        # embeddings are unit vectors: anything this small is rounding error
        keep = [i for i in range(len(g.names)) if i not in touched or np.linalg.norm(g.sums[i]) > 1e-6]
        return Gallery([g.names[i] for i in keep], g.sums[keep], learned=g.learned)

    def rename(self, old: str, new: str) -> None:
        if new in self.names:
            raise ValueError(f"name already exists: {new}")
        self.names[self.names.index(old)] = new
        self.learned = {k: new if who.casefold() == old.casefold() else who for k, who in self.learned.items()}
