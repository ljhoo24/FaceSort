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
from typing import Iterable, Mapping

from facesort.gallery import PERSON_RE
from facesort.mover import validate_person_name
from facesort.pipeline import FOLDER, LOW_CONFIDENCE, NOFACE, UNSURE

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

    @property
    def low_confidence(self) -> bool:
        return self.is_folder and self.confidence is not None and self.confidence < LOW_CONFIDENCE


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
        self.input_root = Path(plan["input_root"]) if plan.get("input_root") else None
        # detected name -> name the user gave that person (detections themselves stay as recorded)
        self.renamed: dict[str, str] = dict(plan.get("renamed") or {})
        self.token: str | None = None  # which plan.json this was read from (see service.plan_token)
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

    def units_to_check(self) -> list[int]:
        """Units the analysis wasn't certain about: unsure ones, and folders with a low
        confidence unless they were given to somebody else since."""
        def as_decided(e: Entry) -> bool:
            return e.person.casefold() == self.renamed.get(e.auto_person, e.auto_person).casefold()

        return [i for i, e in enumerate(self.entries)
                if e.person == UNSURE or (e.low_confidence and as_decided(e))]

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

    def names(self) -> set[str]:
        """Everybody the plan mentions, by their current name: also those who are only a
        co-star or were only detected in single videos of a folder."""
        out = {e.person for e in self.entries}
        for e in self.entries:
            out.update(o.rstrip("?") for o in e.others)
            out.update(self.renamed.get(who, who) for _, who in e.videos)
        return out - set(SPECIAL)

    def is_taken(self, name: str, by_other_than: str) -> bool:
        """Whether `name` is somebody else in the plan (names are case-insensitive)."""
        return any(n.casefold() == name.casefold() != by_other_than.casefold() for n in self.names())

    def next_person_name(self) -> str:
        top = 0
        names = {e.person for e in self.entries} | self.known
        for e in self.entries:  # also numbers only seen as co-stars, votes or detections
            names.update(e.others, e.votes, (who for _, who in e.videos))
        for n in names:
            m = PERSON_RE.match(n.rstrip("?"))
            if m:
                top = max(top, int(m.group(1)))
        return f"Person_{top + 1:04d}"

    # --- edits -------------------------------------------------------
    def state(self) -> tuple:
        """Everything edits can change, for `restore`; equal if nothing changed in between."""
        # edits replace `others`, they never change the list itself
        return [(e, e.person, e.others) for e in self.entries], dict(self.renamed), set(self.known)

    def restore(self, state: tuple) -> None:
        units, renamed, known = state
        self.entries = [e for e, _, _ in units]
        for e, person, others in units:
            e.person, e.others = person, others
        self.renamed, self.known = dict(renamed), set(known)
        self.dirty = True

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
        for n in [e.person for e in self.entries] + sorted(self.known) + sorted(self.names()):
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

    def remove(self, idxs: Iterable[int]) -> None:
        """Take units out of the plan: their files stay where they are."""
        drop = set(idxs)
        if not drop:
            return
        for i in drop:
            if not 0 <= i < len(self.entries):
                raise IndexError(i)
        self.entries = [e for i, e in enumerate(self.entries) if i not in drop]
        self.dirty = True

    def _record_rename(self, old: str, new: str) -> None:
        if new in SPECIAL:
            return
        for who in {w for e in self.entries for _, w in e.videos} - set(SPECIAL):
            if self.renamed.get(who, who).casefold() == old.casefold():
                self.renamed[who] = new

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
        self._record_rename(src, dst)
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
        old_cf = old.casefold()
        if all(n.casefold() != old_cf for n in self.names()):
            raise ValueError(f"no such person: {old!r}")
        if new == old:
            return
        if self.is_taken(new, by_other_than=old):
            raise ValueError(f"person already exists: {new!r}")
        if any(k.casefold() == new.casefold() != old.casefold() for k in self.known):
            raise ValueError(f"person already exists in the output folder: {new!r}")
        self.apply_names({old: new})
        if any(k.casefold() == old.casefold() for k in self.known):
            self.known = {k for k in self.known if k.casefold() != old.casefold()} | {new}
        self.dirty = True

    def apply_names(self, names: Mapping[str, str]) -> None:
        """Replace names (old -> new) everywhere, all at once and without checks."""
        new = {old.casefold(): name for old, name in names.items()}
        for who in {w for e in self.entries for _, w in e.videos} - set(SPECIAL):
            if (cf := self.renamed.get(who, who).casefold()) in new:
                self.renamed[who] = new[cf]
        for e in self.entries:
            e.person = new.get(e.person.casefold(), e.person)
            e.others = [new.get(o.rstrip("?").casefold(), o.rstrip("?")) + "?" * o.endswith("?") for o in e.others]
        self.dirty = True

    # --- output ------------------------------------------------------
    def to_plan(self) -> dict:
        plan = copy.deepcopy(self._plan)
        if self.renamed:
            plan["renamed"] = dict(self.renamed)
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
