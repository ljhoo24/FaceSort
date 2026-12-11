"""Qt-independent editing model over a plan.json dict (in-app review)."""
from __future__ import annotations

import base64
import copy
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from facesort.gallery import PERSON_RE
from facesort.mover import validate_person_name
from facesort.pipeline import NOFACE, UNSURE

SPECIAL = (UNSURE, NOFACE)


@dataclass
class Entry:
    video: Path
    sheet: Path | None
    person: str
    others: list[str] = field(default_factory=list)
    crops: list[bytes] = field(default_factory=list)


@dataclass(frozen=True)
class PersonRow:
    name: str
    count: int
    special: bool
    known: bool


def _natural_key(name: str):
    return [int(t) if t.isdigit() else t.casefold() for t in re.split(r"(\d+)", name)]


class ReviewModel:
    def __init__(self, plan: dict, known: Iterable[str] = frozenset()):
        self._plan = copy.deepcopy(plan)
        self.known: set[str] = set(known)
        self.output_root = Path(plan["output_root"])
        self.dirty = False
        self.entries: list[Entry] = [
            Entry(
                video=Path(v["video"]),
                sheet=Path(v["sheet"]) if v.get("sheet") else None,
                person=v["person"],
                others=list(v.get("others") or []),
                crops=[base64.b64decode(c) for c in v.get("crops") or []],
            )
            for v in plan["videos"]
        ]

    # --- queries -----------------------------------------------------
    def persons(self) -> list[PersonRow]:
        counts: dict[str, int] = {}
        for e in self.entries:
            counts[e.person] = counts.get(e.person, 0) + 1
        known_cf = {k.casefold() for k in self.known}
        regular = sorted((n for n in counts if n not in SPECIAL), key=_natural_key)
        rows = [PersonRow(n, counts[n], False, n.casefold() in known_cf) for n in regular]
        rows += [PersonRow(n, counts[n], True, False) for n in SPECIAL if n in counts]
        return rows

    def videos_of(self, name: str) -> list[int]:
        return [i for i, e in enumerate(self.entries) if e.person == name]

    def counts(self) -> dict[str, int]:
        rows = self.persons()
        return {
            "people": sum(1 for r in rows if not r.special),
            "unsure": sum(r.count for r in rows if r.name == UNSURE),
            "noface": sum(r.count for r in rows if r.name == NOFACE),
            "videos": len(self.entries),
        }

    def next_person_name(self) -> str:
        top = 0
        for n in {e.person for e in self.entries} | self.known:
            m = PERSON_RE.match(n)
            if m:
                top = max(top, int(m.group(1)))
        return f"Person_{top + 1:04d}"

    # --- edits -------------------------------------------------------
    def _check_name(self, name: str) -> None:
        if name in SPECIAL:
            return
        err = validate_person_name(name, self.output_root)
        if err:
            raise ValueError(f"invalid person name {name!r}: {err}")

    def _canonical(self, name: str) -> str:
        """Reuse the existing spelling of a case-insensitively matching name."""
        if name in SPECIAL:
            return name
        cf = name.casefold()
        for n in [e.person for e in self.entries] + sorted(self.known):
            if n not in SPECIAL and n.casefold() == cf:
                return n
        return name

    def move(self, idxs: Iterable[int], person: str) -> None:
        self._check_name(person)
        person = self._canonical(person)
        idxs = list(idxs)
        for i in idxs:
            if not 0 <= i < len(self.entries):
                raise IndexError(i)
        for i in idxs:
            if self.entries[i].person != person:
                self.entries[i].person = person
                self.dirty = True

    def merge(self, src: str, dst: str) -> None:
        if src == dst:
            raise ValueError("cannot merge a person into itself")
        if src in SPECIAL:
            raise ValueError(f"cannot merge special group {src!r}")
        self._check_name(dst)
        dst = self._canonical(dst)
        if src == dst:
            raise ValueError("cannot merge a person into itself")
        self.move(self.videos_of(src), dst)
        mapping = {src: dst, src + "?": dst + "?"}
        for e in self.entries:
            others = {mapping.get(o, o) for o in e.others}
            others -= {e.person, e.person + "?"}
            if dst in SPECIAL:
                others -= {dst, dst + "?"}
            e.others = sorted(others)
        self.dirty = True

    def rename(self, old: str, new: str) -> None:
        if old in SPECIAL or new in SPECIAL:
            raise ValueError("special groups cannot be renamed")
        self._check_name(new)
        names = {e.person for e in self.entries}
        if old not in names:
            raise ValueError(f"no such person: {old!r}")
        if new == old:
            return
        if any(n.casefold() == new.casefold() for n in names if n != old):
            raise ValueError(f"person already exists: {new!r}")
        for e in self.entries:
            if e.person == old:
                e.person = new
            e.others = [new + o[len(old):] if o in (old, old + "?") else o for o in e.others]
        if any(k.casefold() == old.casefold() for k in self.known):
            self.known = {k for k in self.known if k.casefold() != old.casefold()} | {new}
        self.dirty = True

    # --- output ------------------------------------------------------
    def to_plan(self) -> dict:
        plan = copy.deepcopy(self._plan)
        plan["videos"] = [
            {
                "video": str(e.video),
                "sheet": str(e.sheet) if e.sheet else None,
                "person": e.person,
                "others": list(e.others),
                "crops": [base64.b64encode(c).decode() for c in e.crops],
            }
            for e in self.entries
        ]
        return plan
