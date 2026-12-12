"""UI-independent operations shared by the CLI and the GUI.

Nothing here prints: progress and messages go through callbacks, failures
through exceptions or return values.
"""
from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

from facesort.cache import FaceCache
from facesort.config import Config
from facesort.faces import Analyzer
from facesort.gallery import Gallery
from facesort.mover import (
    UNDONE_SUFFIX, apply_moves, groups_from_plan, latest_log, retarget_logs, undo, validate_person_name,
)
from facesort.pipeline import FOLDER, NOFACE, UNSURE, build_plan, extract_all
from facesort.planio import read_plan, write_plan, write_plan_data
from facesort.report import render_report
from facesort.scan import scan

STATE = ".facesort"

Log = Callable[[str], None]


def _nolog(msg: str) -> None:
    pass


class Cancelled(Exception):
    """The analysis was cancelled through its cancel event."""


class NoVideos(Exception):
    """The input folder contains no videos."""


@dataclass
class RunSummary:
    n_videos: int
    n_units: int    # what gets moved: folders + root-level videos
    n_folders: int
    n_people: int
    n_unsure: int   # units
    n_noface: int   # units
    plan_path: Path
    report_path: Path


@dataclass
class ApplyResult:
    moved: int
    errors: list[str]
    failed: int  # units left in plan.json for retry

    @property
    def ok(self) -> bool:
        return not self.errors and not self.failed


def plan_path(output_root: Path) -> Path:
    return output_root / STATE / "plan.json"


def load_plan(output_root: Path) -> dict | None:
    p = plan_path(output_root)
    return read_plan(p) if p.exists() else None


def save_plan(output_root: Path, data: dict) -> None:
    write_plan_data(plan_path(output_root), data)


def known_people(output_root: Path) -> set[str]:
    """Gallery names plus existing person folders (excluding '.'/'_' prefixed ones)."""
    names = set(Gallery.load(output_root / STATE / "gallery.npz").names)
    if output_root.is_dir():
        names |= {p.name for p in output_root.iterdir() if p.is_dir() and p.name[:1] not in (".", "_")}
    return names


def make_analyzer(cfg: Config, cpu: bool, log: Log = _nolog):
    from facesort.faces import OnnxFaceAnalyzer

    analyzer = OnnxFaceAnalyzer(cfg.det_size, ["CPUExecutionProvider"] if cpu else None, log=log)
    log(f"inference providers: {analyzer.providers}")
    return analyzer


class _LazyAnalyzer:
    """Loads the model only if some video misses the cache."""

    def __init__(self, factory: Callable[[], Analyzer]):
        self._factory, self._a = factory, None

    def analyze(self, img, source):
        if self._a is None:
            self._a = self._factory()
        return self._a.analyze(img, source)


class InvalidRoots(ValueError): ...


def check_roots(input_root: Path, output_root: Path, folder_units: bool = True) -> None:
    """The output may live inside the input (it is excluded from the scan), but the
    input must not be the output or inside it: the scan would exclude every video.
    With folder units the output may be a folder directly under the input (excluded
    as a whole), but not deeper: it would sit inside a folder that gets moved."""
    inp, out = input_root.resolve(), output_root.resolve()
    if inp == out or inp.is_relative_to(out):
        raise InvalidRoots("output folder must differ from the input folder and must not contain it")
    if folder_units and out.is_relative_to(inp) and len(out.relative_to(inp).parts) > 1:
        raise InvalidRoots("출력 폴더가 입력 폴더의 하위 폴더 안에 있으면 폴더째 이동할 수 없습니다")


def run_analysis(
    input_root: Path,
    output_root: Path,
    cfg: Config,
    *,
    cpu: bool = False,
    log: Log = _nolog,
    progress: Callable[[int, int, str], None] | None = None,
    cancel: threading.Event | None = None,
    analyzer_factory: Callable[[], Analyzer] | None = None,
) -> RunSummary:
    """Scan, extract faces and write plan.json, pending.npz and the HTML report (nothing is moved).
    Raises InvalidRoots if the roots overlap in a way check_roots rejects."""
    check_roots(input_root, output_root, cfg.folder_units)
    output_root.mkdir(parents=True, exist_ok=True)
    state = output_root / STATE
    items = scan(input_root, exclude=output_root)
    if not items:
        raise NoVideos(f"no videos found in {input_root}")

    def on_video(i: int, n: int, item) -> None:
        if progress:
            progress(i, n, item.video.name)
        if cancel is not None and cancel.is_set():
            raise Cancelled()

    cache = FaceCache(state / "cache.sqlite")
    analyzer = _LazyAnalyzer(analyzer_factory or (lambda: make_analyzer(cfg, cpu, log)))
    try:
        faces = extract_all(items, cfg, analyzer, cache, progress=on_video)
    finally:
        cache.close()

    gallery = Gallery.load(state / "gallery.npz")
    taken = {p.name for p in output_root.iterdir() if p.is_dir()}
    result = build_plan(items, faces, cfg, gallery, taken, input_root=input_root.resolve())
    ppath = plan_path(output_root)
    write_plan(ppath, result, input_root, output_root)
    # per-video contributions, regrouped by the (possibly edited) plan at apply time
    contrib = [a for a in result.assignments if a.vec_sum is not None]
    Gallery(
        [str(a.item.video) for a in contrib], [a.vec_sum for a in contrib] if contrib else None
    ).save(state / "pending.npz")
    report = render_report(result.units, result.people, output_root / "facesort_report.html")

    units = result.units
    summary = RunSummary(
        n_videos=len(items),
        n_units=len(units),
        n_folders=sum(u.kind == FOLDER for u in units),
        n_people=len({u.person for u in units} - {UNSURE, NOFACE}),
        n_unsure=sum(u.person == UNSURE for u in units),
        n_noface=sum(u.person == NOFACE for u in units),
        plan_path=ppath,
        report_path=report,
    )
    log(f"{summary.n_videos} videos in {summary.n_units} units ({summary.n_folders} folders) -> "
        f"{summary.n_people} people, {summary.n_unsure} unsure, {summary.n_noface} no face")
    return summary


_last_stamp = datetime.min


def _stamp() -> str:
    """Sortable id, unique within the process even if the clock is coarse (Windows ~15 ms)."""
    global _last_stamp
    now = datetime.now()
    _last_stamp = now if now > _last_stamp else _last_stamp + timedelta(microseconds=1)
    return _last_stamp.strftime("%Y%m%d-%H%M%S-%f")


def _fresh_stamp(state: Path) -> str:
    """A stamp whose moves log and archived plan don't exist yet (guards against other processes)."""
    while True:
        stamp = _stamp()
        names = (f"moves-{stamp}.jsonl", f"moves-{stamp}{UNDONE_SUFFIX}", f"plan-applied-{stamp}.json")
        if not any((state / n).exists() for n in names):
            return stamp


def apply_plan(
    output_root: Path, log: Log = _nolog, progress: Callable[[int, int, str], None] | None = None,
) -> ApplyResult:
    """Move files per plan.json and teach the gallery.

    Raises FileNotFoundError if there is no plan, ValueError on an old-format plan or
    unsafe person names. Units that could not be moved stay in plan.json so apply can
    be retried.
    """
    state = output_root / STATE
    ppath = plan_path(output_root)
    if not ppath.exists():
        raise FileNotFoundError("no plan.json - run first")
    plan = read_plan(ppath)
    groups = groups_from_plan(plan)  # ValueError on unsafe names
    stamp = _fresh_stamp(state)
    moved, errors, done = apply_moves(groups, state / f"moves-{stamp}.jsonl", progress)
    done = set(done)
    log(f"moved {moved} items (a folder counts once)")
    for e in errors:
        log(f"  ! {e}")

    pending_path = state / "pending.npz"
    pending = Gallery.load(pending_path)
    contrib = dict(zip(pending.names, pending.sums))
    updates = {}
    units = plan["units"]
    for i in sorted(done):
        u = units[i]
        person = u["person"]
        if person in (UNSURE, NOFACE):
            continue
        for path in _learned_videos(u):
            s = contrib.get(path)
            if s is not None:
                updates[person] = updates.get(person, 0) + s

    # save the gallery before finalizing the plan: if this fails, plan.json still
    # lists the moved entries and the user sees the error instead of losing updates
    if updates:
        gpath = state / "gallery.npz"
        Gallery.load(gpath).merged(updates).save(gpath)
    failed = [u for i, u in enumerate(units) if i not in done]
    if failed:  # keep only what's left so a retry doesn't redo (or double-count) the rest
        write_plan_data(ppath, {**plan, "units": failed})
        log(f"{len(failed)} unit(s) not moved; kept in {ppath}. Fix and run apply again.")
    else:
        ppath.rename(state / f"plan-applied-{stamp}.json")
        pending_path.unlink(missing_ok=True)
    return ApplyResult(moved, errors, len(failed))


def _learned_videos(unit: dict) -> list[str]:
    """Videos whose faces teach the gallery the unit's final person: a video unit's own
    video; for a folder, only the videos that agreed with the folder's vote (a minority
    video is likely someone else, whatever the folder is finally called)."""
    if unit["kind"] != FOLDER:
        return [unit["path"]]
    auto = unit.get("auto_person")
    return [v["path"] for v in unit.get("videos") or [] if v.get("person") == auto]


def undo_last(
    output_root: Path, progress: Callable[[int, int, str], None] | None = None,
) -> tuple[int, list[str]] | None:
    """Undo the latest moves log. Returns (restored, errors), or None if there is nothing to undo."""
    log = latest_log(output_root / STATE)
    if log is None:
        return None
    return undo(log, progress)


def rename_person(output_root: Path, old: str, new: str) -> None:
    """Rename a person folder and its gallery entry. Raises ValueError with a user-facing message."""
    for label, name in (("OLD", old), ("NEW", new)):
        err = validate_person_name(name, output_root)
        if err:
            raise ValueError(f"invalid {label} name {name!r}: {err}")
    src, dst = output_root / old, output_root / new
    # Windows folder names are case-insensitive: match gallery names the same way,
    # and allow a case-only rename of an existing folder (dst "exists" as src).
    case_only = old.lower() == new.lower()
    if dst.exists() and not (case_only and src.exists()):
        raise ValueError(f"already exists: {dst}")
    state = output_root / STATE
    gpath = state / "gallery.npz"
    g = Gallery.load(gpath)
    by_lower = {n.lower(): n for n in g.names}
    g_old, g_new = by_lower.get(old.lower()), by_lower.get(new.lower())
    if g_old is not None and g_new is not None and not case_only:
        raise ValueError(f"already in gallery: {new}")
    if src.exists():
        src.rename(dst)
    if g_old is not None and g_old != new:
        g.rename(g_old, new)
        g.save(gpath)
    retarget_logs(state, src, new)
