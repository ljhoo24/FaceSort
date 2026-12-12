"""Qt-independent editing model over a plan.json (v2) dict (in-app review).

Each entry is one unit: a folder directly under the input root (moved whole) or a single
video. Edits only change a unit's target `person` (and the names shown in `others`); what the
analysis decided (`auto_person`, `votes`, per-video detections) is kept as recorded.
"""
from __future__ import annotations

import base64
import copy
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from facesort.gallery import PERSON_RE
from facesort.mover import validate_person_name
from facesort.pipeline import FOLDER, NOFACE, UNSURE

SPECIAL = (UNSURE, NOFACE)


@dataclass
class Entry:
    kind: str                     # FOLDER or VIDEO
    path: Path                    # the folder, or the video
    sheet: Path | None            # video units only
    person: str                   # editable target
    auto_person: str = ""         # what the analysis decided (never edited)
    confidence: float | None = None   # folders: winner's share of the weighted votes
    votes: dict[str, int] = field(default_factory=dict)
    others: list[str] = field(default_factory=list)
    crops: list[bytes] = field(default_factory=list)
    videos: list[tuple[Path, str]] = field(default_factory=list)  # (video, detected person)

    @property
    def is_folder(self) -> bool:
        return self.kind == FOLDER

    @property
    def n_videos(self) -> int:
        return len(self.videos) if self.is_folder else 1


@dataclass(frozen=True)
class PersonRow:
    name: str
    count: int    # units
    videos: int   # videos in those units
    special: bool
    known: bool


def _natural_key(name: str):
    return [int(t) if t.isdigit() else t.casefold() for t in re.split(r"(\d+)", name)]


def _entry(u: dict) -> Entry:
    return Entry(
        kind=u["kind"],
        path=Path(u["path"]),
        sheet=Path(u["sheet"]) if u.get("sheet") else None,
        person=u["person"],
        auto_person=u.get("auto_person") or u["person"],
        confidence=u.get("confidence"),
        votes=dict(u.get("votes") or {}),
        others=list(u.get("others") or []),
        crops=[base64.b64decode(c) for c in u.get("crops") or []],
        videos=[(Path(v["path"]), v["person"]) for v in u.get("videos") or []],
    )


class ReviewModel:
    def __init__(self, plan: dict, known: Iterable[str] = frozenset()):
        self._plan = copy.deepcopy(plan)
        self.known: set[str] = set(known)
        self.output_root = Path(plan["output_root"])
        self.dirty = False
        self.entries: list[Entry] = [_entry(u) for u in plan["units"]]

    # --- queries -----------------------------------------------------
    def persons(self) -> list[PersonRow]:
        units: dict[str, int] = {}
        videos: dict[str, int] = {}
        for e in self.entries:
            units[e.person] = units.get(e.person, 0) + 1
            videos[e.person] = videos.get(e.person, 0) + e.n_videos
        known_cf = {k.casefold() for k in self.known}
        regular = sorted((n for n in units if n not in SPECIAL), key=_natural_key)
        rows = [PersonRow(n, units[n], videos[n], False, n.casefold() in known_cf) for n in regular]
        rows += [PersonRow(n, units[n], videos[n], True, False) for n in SPECIAL if n in units]
        return rows

    def units_of(self, name: str) -> list[int]:
        return [i for i, e in enumerate(self.entries) if e.person == name]

    def counts(self) -> dict[str, int]:
        """people; unsure/noface/units/folders count units; videos = total videos in all units."""
        return {
            "people": len({e.person for e in self.entries} - set(SPECIAL)),
            "unsure": sum(e.person == UNSURE for e in self.entries),
            "noface": sum(e.person == NOFACE for e in self.entries),
            "units": len(self.entries),
            "folders": sum(e.is_folder for e in self.entries),
            "videos": sum(e.n_videos for e in self.entries),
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
        self.move(self.units_of(src), dst)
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
        plan["units"] = [
            {
                "kind": e.kind,
                "path": str(e.path),
                "sheet": str(e.sheet) if e.sheet else None,
                "person": e.person,
                "auto_person": e.auto_person,
                "confidence": e.confidence,
                "votes": dict(e.votes),
                "others": list(e.others),
                "crops": [base64.b64encode(c).decode() for c in e.crops],
                "videos": [{"path": str(p), "person": who} for p, who in e.videos],
            }
            for e in self.entries
        ]
        return plan
