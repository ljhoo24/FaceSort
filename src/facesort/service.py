"""UI-independent operations shared by the CLI and the GUI.

Nothing here prints: progress and messages go through callbacks, failures
through exceptions or return values.
"""
from __future__ import annotations

import functools
import inspect
import os
import threading
import uuid
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from facesort.cache import FaceCache
from facesort.config import Config
from facesort.faces import Analyzer
from facesort.fsutil import Busy, atomic_write, is_dir_link, lock_file, same_path
from facesort.gallery import Gallery
from facesort.mover import (
    LEFTOVER, UNDONE_SUFFIX, MoveGroup, apply_moves, groups_from_plan, has_entries, latest_log, logged_sources,
    path_key, pending_sources, placed_by, resume, retargeted_logs, retire_log, undo, validate_person_name,
)
from facesort.pipeline import FOLDER, NOFACE, SPECIAL, UNSURE, PersonInfo, build_plan, extract_all
from facesort.planio import read_plan, write_plan, write_plan_data
from facesort.report import render_report
from facesort.review import ReviewModel
from facesort.scan import scan

STATE = ".facesort"
REPORT_NAME = "facesort_report.html"

Log = Callable[[str], None]


def _nolog(msg: str) -> None:
    pass


class Cancelled(Exception):
    """The analysis was cancelled through its cancel event."""


class NoVideos(Exception):
    """The input folder contains no videos."""


class PlanChanged(ValueError):
    """plan.json is not the one the caller has read: another window or command changed it."""


def _exclusive(fn):
    """Let only one process at a time run `fn` for the same `output_root`; raises Busy otherwise.
    Without a state folder there is nothing to protect. Such functions must not call each other."""
    signature = inspect.signature(fn)

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        state = signature.bind(*args, **kwargs).arguments["output_root"] / STATE
        if not state.is_dir():
            return fn(*args, **kwargs)
        with lock_file(state / "lock"):
            return fn(*args, **kwargs)

    return wrapper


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
    n_unreadable: int = 0  # videos that could not be opened: left out of the plan


@dataclass
class ApplyResult:
    moved: int
    errors: list[str]
    failed: int  # units left in plan.json for retry
    stopped: bool = False  # ended early on request: some of those were not tried

    @property
    def ok(self) -> bool:
        return not self.errors and not self.failed


def plan_path(output_root: Path) -> Path:
    return output_root / STATE / "plan.json"


def load_plan(output_root: Path) -> dict | None:
    p = plan_path(output_root)
    return read_plan(p) if p.exists() else None


def plan_token(output_root: Path) -> str:
    """Changes whenever plan.json is written; "" if there is none."""
    try:
        st = plan_path(output_root).stat()
    except FileNotFoundError:
        return ""
    return f"{st.st_ino}-{st.st_mtime_ns}-{st.st_size}"


def _check_token(output_root: Path, expected: str | None) -> None:
    if expected is not None and plan_token(output_root) != expected:
        raise PlanChanged("the analysis result was changed by another FaceSort window or command")


@_exclusive
def save_plan(output_root: Path, data: dict, expected: str | None = None) -> str:
    """Write plan.json and return its new token. Raises PlanChanged if it is not the one with
    the token `expected` any more."""
    _check_token(output_root, expected)
    write_plan_data(plan_path(output_root), data)
    return plan_token(output_root)


def known_people(output_root: Path) -> set[str]:
    """Gallery names plus existing person folders (excluding '.'/'_' prefixed ones)."""
    names = set(Gallery.load(output_root / STATE / "gallery.npz").names)
    if output_root.is_dir():
        names |= {p.name for p in output_root.iterdir() if p.is_dir() and p.name[:1] not in (".", "_")}
    return names


def make_analyzer(
    cfg: Config, cpu: bool, log: Log = _nolog, cancel: threading.Event | None = None,
    on_download: Callable[[int, int], None] | None = None,
):
    """Loads the face models, downloading them first if needed (`cancel` aborts the download,
    `on_download` gets the bytes so far and in total)."""
    from facesort.faces import OnnxFaceAnalyzer

    analyzer = OnnxFaceAnalyzer(cfg.det_size, ["CPUExecutionProvider"] if cpu else None, log=log,
                                check=lambda: _check_cancel(cancel), on_download=on_download)
    log(f"inference providers: {analyzer.providers}")
    return analyzer


def _check_cancel(cancel: threading.Event | None) -> None:
    if cancel is not None and cancel.is_set():
        raise Cancelled()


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
    Raises InvalidRoots if the roots overlap in a way check_roots rejects, Busy if another
    window or command is working on `output_root`."""
    check_roots(input_root, output_root, cfg.folder_units)
    state = output_root / STATE
    state.mkdir(parents=True, exist_ok=True)
    with lock_file(state / "lock"):
        return _analyze(input_root, output_root, cfg, cpu, log, progress, cancel, analyzer_factory)


def _analyze(input_root, output_root, cfg, cpu, log, progress, cancel, analyzer_factory) -> RunSummary:
    state = output_root / STATE
    _settle_previous(output_root, log)
    # without sheets, images next to the videos are none of our business: don't move them either
    items = scan(input_root, exclude=output_root, on_error=lambda e: log(f"  ! skipped, can't be listed: {e}"),
                 **({} if cfg.use_sheet else {"image_exts": frozenset()}))
    if not items:
        raise NoVideos(f"no videos found in {input_root}")
    # taken before the videos are read: one replaced later on doesn't match any more
    files = {str(i.video): sig for i in items if (sig := _signature(i.video)) is not None}

    def on_video(i: int, n: int, item) -> None:
        if progress:
            progress(i, n, item.video.name)
        _check_cancel(cancel)

    unreadable = 0

    def on_unreadable(item, e: OSError) -> None:
        nonlocal unreadable
        unreadable += 1
        log(f"  ! skipped, can't be read: {item.video}: {e}")

    cache = FaceCache(state / "cache.sqlite")
    analyzer = _LazyAnalyzer(analyzer_factory or (lambda: make_analyzer(cfg, cpu, log, cancel)))
    try:
        found = extract_all(items, cfg, analyzer, cache, progress=on_video, on_unreadable=on_unreadable)
    finally:
        cache.close()
    items = [item for item, f in zip(items, found) if f is not None]
    files = {p: files[p] for p in (str(i.video) for i in items) if p in files}
    faces = [f for f in found if f is not None]
    if not items:
        raise OSError(f"none of the {unreadable} videos could be read")

    gallery = Gallery.load(state / "gallery.npz")
    taken = {p.name for p in output_root.iterdir() if p.is_dir()}
    result = build_plan(items, faces, cfg, gallery, taken, input_root=input_root.resolve())
    _check_cancel(cancel)  # last chance: from here on the previous plan is replaced
    ppath = plan_path(output_root)
    # per-video contributions, regrouped by the (possibly edited) plan at apply time; the id
    # they share with the plan keeps apply from mixing two analyses, whatever interrupts us here
    plan_id = uuid.uuid4().hex
    contrib = [(str(a.item.video), a.vec_sum) for a in result.assignments if a.vec_sum is not None]
    pending_path = state / "pending.npz"
    previous = pending_path.read_bytes() if pending_path.exists() else None
    _save_pending(pending_path, plan_id, contrib)
    try:
        write_plan(ppath, result, input_root, output_root, plan_id, files)
    except BaseException:
        if previous is not None:  # the previous plan stays usable
            _quietly(lambda: atomic_write(pending_path, lambda f: f.write(previous)))
        raise
    report = render_report(result.units, result.people, output_root / REPORT_NAME)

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
        n_unreadable=unreadable,
    )
    log(f"{summary.n_videos} videos in {summary.n_units} units ({summary.n_folders} folders) -> "
        f"{summary.n_people} people, {summary.n_unsure} unsure, {summary.n_noface} no face"
        + (f", {unreadable} unreadable (left out)" if unreadable else ""))
    return summary


def refresh_report(output_root: Path) -> Path | None:
    """Write the report again from plan.json, which may have been edited since the analysis,
    together with the units of the same plan that were moved already. None if there is no plan.
    Raises OSError, or ValueError if the plan is damaged or in the old format."""
    plan = load_plan(output_root)
    if plan is None:
        return None
    units = {path_key(u["path"]): u for u in plan["units"]}
    for path in sorted((output_root / STATE).glob("reviewed-*.json")) if plan.get("id") else ():
        try:
            earlier = read_plan(path)
        except (OSError, ValueError):
            continue
        if earlier.get("id") == plan["id"]:
            for u in earlier["units"]:
                units.setdefault(path_key(u["path"]), u)
    entries = ReviewModel({**plan, "units": sorted(units.values(), key=lambda u: u["path"].lower())}).entries
    known = {n.casefold() for n in known_people(output_root)}
    people = {n: PersonInfo(n, np.zeros(0), n.casefold() not in known)
              for n in {e.person for e in entries} - {UNSURE, NOFACE}}
    return render_report(entries, people, output_root / REPORT_NAME)


def _signature(video: Path) -> tuple[int, int] | None:
    try:
        st = video.stat()
    except OSError:
        return None
    return st.st_size, st.st_mtime_ns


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
        names = (f"moves-{stamp}.jsonl", f"moves-{stamp}{UNDONE_SUFFIX}", f"plan-applied-{stamp}.json",
                 f"learned-{stamp}.npz")
        if not any((state / n).exists() for n in names):
            return stamp


_DAMAGED = (ValueError, KeyError, EOFError, zipfile.BadZipFile)  # what reading a broken .npz raises


def _quietly(action: Callable[[], object]) -> None:
    """For tidying up that may fail without consequences."""
    try:
        action()
    except OSError:
        pass


def _load_gallery(path: Path, what: str) -> Gallery:
    try:
        return Gallery.load(path)
    except OSError as e:
        raise ValueError(f"{what} can't be read ({path}): {e}") from e
    except _DAMAGED as e:
        raise ValueError(f"{what} is damaged ({path}): {e}") from e


def _save_pending(path: Path, plan_id: str, rows: list[tuple[str, np.ndarray]]) -> None:
    sums = np.stack([s for _, s in rows]) if rows else np.zeros((0, 512))
    atomic_write(path, lambda f: np.savez(
        f, names=np.array([p for p, _ in rows], dtype=str), sums=sums, plan=np.array(plan_id)))


def _load_pending(path: Path, plan: dict) -> Gallery | None:
    """What the analysis behind `plan` found per video. None if a plan of an older version has none.
    Raises ValueError if the file is missing, damaged or belongs to another analysis."""
    what, plan_id = "analysis data (pending.npz)", plan.get("id") or ""
    if not path.exists():
        if plan_id:
            raise ValueError(f"{what} is missing, run analysis again")
        return None
    pending = _load_gallery(path, what)
    with np.load(path) as d:
        found = str(d["plan"]) if "plan" in d else ""
    if found != plan_id:
        raise ValueError(f"{what} belongs to another analysis than the plan, run analysis again")
    return pending


def _settle(
    state: Path, units: list[dict], groups: list[MoveGroup], plan_id: str, gallery: Gallery, log: Log,
) -> tuple[dict[int, tuple[Path, Path]], set[int], list[str], Gallery]:
    """Finish what an interrupted apply of this plan left: `resume`, and teach the gallery the
    units that were moved but not learned."""
    resumed, blocked, messages = resume(groups, state, plan_id)
    for m in messages:
        log(f"  ! {m}")
    gallery = _learn(gallery, state / "gallery.npz", state,
                     [(units[i]["path"], dst, _stamp_of(moves)) for i, (dst, moves) in resumed.items()])
    return resumed, blocked, messages, gallery


def _settle_previous(output_root: Path, log: Log) -> None:
    """Before an analysis replaces the plan: if its apply was interrupted, this is the last
    chance to learn the faces of what it moved."""
    try:
        plan = load_plan(output_root)
        if plan is None or not same_path(Path(plan["output_root"]), output_root):
            return
        groups = groups_from_plan(plan)
    except (ValueError, KeyError, TypeError):  # old format or damaged: can't be continued anyway
        return
    state = output_root / STATE
    _settle(state, plan["units"], groups, plan.get("id") or "",
            _load_gallery(state / "gallery.npz", "the gallery"), log)


@_exclusive
def apply_plan(
    output_root: Path, log: Log = _nolog, progress: Callable[[int, int, str], None] | None = None,
    expected: str | None = None, cancel: threading.Event | None = None,
) -> ApplyResult:
    """Move files per plan.json and teach the gallery.

    Raises FileNotFoundError if there is no plan, ValueError (before anything is moved) on an
    old-format plan, a plan made for another output folder, unsafe person names or damaged
    state files, PlanChanged if plan.json is not the one with the token `expected`, Busy if
    another window or command is working on `output_root`. Units that could not be moved stay in
    plan.json so apply can be retried; one that was interrupted continues where it stopped.
    Setting `cancel` ends it after the entry being moved, the rest also stays in plan.json.
    """
    _check_token(output_root, expected)
    state = output_root / STATE
    ppath = plan_path(output_root)
    if not ppath.exists():
        raise FileNotFoundError("no plan.json - run first")
    plan = read_plan(ppath)
    if not same_path(Path(plan["output_root"]), output_root):
        raise ValueError(f"the plan was made for another output folder ({plan['output_root']}), run analysis again")
    groups = groups_from_plan(plan)  # ValueError on unsafe names
    units, plan_id = plan["units"], plan.get("id") or ""
    pending_path, gpath = state / "pending.npz", state / "gallery.npz"
    pending = _load_pending(pending_path, plan)
    gallery = _load_gallery(gpath, "the gallery")
    contrib = {} if pending is None else dict(zip(pending.names, pending.sums))
    if contrib and gallery.names and pending.sums.shape[1] != gallery.sums.shape[1]:
        raise ValueError(f"the gallery ({gpath}) doesn't fit the analysis data, run analysis again")

    try:
        refresh_report(output_root)  # the plan is archived below: last chance to show the edits
    except (OSError, ValueError, KeyError, TypeError) as e:
        log(f"  ! the report could not be updated: {e}")

    # what an interrupted apply of this plan already moved only needs finishing up
    resumed, blocked, errors, gallery = _settle(state, units, groups, plan_id, gallery, log)
    todo = [i for i in range(len(units)) if i not in resumed and i not in blocked]

    # what each unit would teach is written down first: a move that is in the log can always
    # be learned (by a retry) and unlearned (by undo)
    renamed = plan.get("renamed") or {}
    rows = []
    for u in (units[i] for i in todo):
        sums = [contrib[p] for p in _learned_videos(u, renamed) if p in contrib]
        if sums and u["person"].casefold() not in SPECIAL:
            rows.append((u["path"], np.sum(sums, axis=0)))
    stamp = _fresh_stamp(state)
    moves = state / f"moves-{stamp}.jsonl"
    if rows:
        _save_learned(_learned_path(state, stamp), rows)
    moved, problems, finished = apply_moves([groups[i] for i in todo], moves, progress, plan_id,
                                           stop=None if cancel is None else cancel.is_set)
    if not moves.exists():
        _quietly(lambda: _learned_path(state, stamp).unlink(missing_ok=True))

    # save the gallery before finalizing the plan: if this fails, plan.json still lists the
    # moved entries and the next apply finishes them (see `resumed` above)
    placed = placed_by(moves)
    finished = [todo[j] for j in finished]
    _learn(gallery, gpath, state,
           [(units[i]["path"], placed[path_key(units[i]["path"])], stamp) for i in finished
            if path_key(units[i]["path"]) in placed])
    done = {*resumed, *finished}
    failed = [u for i, u in enumerate(units) if i not in done]
    if plan_id:  # for undo: what plan-applied-<stamp>.json won't show
        parts: dict[str, list[dict]] = {stamp: [units[i] for i in finished] if failed else []}
        for i, (_, earlier) in resumed.items():
            parts.setdefault(_stamp_of(earlier), []).append(units[i])
        for s, part in parts.items():
            if part:
                _quietly(lambda: write_plan_data(_reviewed_path(state, s), {**plan, "units": part}))
    if failed:  # keep only what's left so a retry doesn't redo the rest
        write_plan_data(ppath, {**plan, "units": failed})
    else:
        ppath.rename(state / f"plan-applied-{stamp}.json")
        # kept for undo, which brings the plan back; without an id nothing would find it again
        _quietly(lambda: os.replace(pending_path, _archived_pending(state, plan_id)) if plan_id
                 else pending_path.unlink(missing_ok=True))

    # report last: a failing log callback must not leave the state half-written
    log(f"moved {moved} items (a folder counts once)")
    for e in problems:
        log(f"  ! {e}")
    if done and pending is None:
        log("  ! analysis data (pending.npz) is missing: no faces were learned from these moves")
    if failed:
        log(f"{len(failed)} unit(s) not moved; kept in {ppath}. Fix and run apply again.")
    return ApplyResult(moved, errors + problems, len(failed),
                       stopped=bool(failed) and cancel is not None and cancel.is_set())


def _learned_videos(unit: dict, renamed: dict[str, str]) -> list[str]:
    """Videos whose faces teach the gallery the unit's final person: a video unit's own
    video. For a folder, the videos detected as that person (`renamed`: detected name -> name
    given in the review); if there are none the folder was assigned to someone new, so the
    videos that agreed with its vote. The others are likely someone else."""
    if unit["kind"] != FOLDER:
        return [unit["path"]]
    videos = unit.get("videos") or []
    person, auto = unit["person"].casefold(), unit.get("auto_person")

    def current(name: str) -> str:
        return renamed.get(name, name).casefold()

    own = [v["path"] for v in videos if v.get("person") not in SPECIAL and current(v["person"]) == person]
    return own or [v["path"] for v in videos if v.get("person") == auto]


# --- what each apply taught the gallery, so undo can take it back -------
# learned-<stamp>.npz lists what the units of that apply teach (unit path, embedding sum), and is
# never changed. The gallery records which of these rows its sums contain, as "<stamp>/<row>".
def _learned_path(state: Path, stamp: str) -> Path:
    return state / f"learned-{stamp}.npz"


def _stamp_of(moves_log: Path) -> str:
    return moves_log.name[len("moves-"):-len(".jsonl")]


def _save_learned(path: Path, rows: list[tuple[str, np.ndarray]]) -> None:
    atomic_write(path, lambda f: np.savez(
        f, paths=np.array([p for p, _ in rows], dtype=str), sums=np.stack([s for _, s in rows])))


def _load_learned(state: Path, stamp: str) -> dict[str, tuple[str, np.ndarray]]:
    """path_key of a unit -> (contribution key, sum); empty if that apply taught nothing."""
    path = _learned_path(state, stamp)
    if not path.exists():
        return {}
    with np.load(path) as d:
        paths, sums = d["paths"], d["sums"]
    if sums.ndim != 2 or len(sums) != len(paths):
        raise ValueError(f"unexpected contents: {path}")
    return {path_key(str(p)): (f"{stamp}/{i}", s) for i, (p, s) in enumerate(zip(paths, sums))}


def _learn(gallery: Gallery, gpath: Path, state: Path, moved: list[tuple[str, Path, str]]) -> Gallery:
    """Teach the gallery the moved units (unit path, destination, stamp of the apply that moved
    it), and save it. The person is the folder the unit is in."""
    learned: dict[str, dict[str, tuple[str, np.ndarray]]] = {}
    rows = []
    for path, dst, stamp in moved:
        if stamp not in learned:
            try:
                learned[stamp] = _load_learned(state, stamp)
            except _DAMAGED:
                learned[stamp] = {}  # nothing to learn from; must not block the moves for ever
        if (hit := learned[stamp].get(path_key(path))) and hit[0] not in gallery.learned:
            rows.append((hit[0], dst.parent.name, hit[1]))
    if not rows:
        return gallery
    gallery = gallery.with_learned(rows)
    gallery.save(gpath)
    return gallery


def _unlearn(state: Path, moves_log: Path) -> bool:
    """Take what an apply taught out of the gallery, except for units that are not back yet.
    Returns whether there was anything to take out."""
    gpath = state / "gallery.npz"
    gallery = Gallery.load(gpath)
    rows = {p: row for p, row in _load_learned(state, _stamp_of(moves_log)).items() if row[0] in gallery.learned}
    if has_entries(moves_log):  # a damaged line may hide a unit that is still moved: look for the files
        away = pending_sources(moves_log)
        rows = {p: row for p, row in rows.items() if p not in away and os.path.lexists(p)}
    if not rows:
        return False
    gallery.without_learned(rows.values()).save(gpath)
    return True


# --- undo brings back the reviewed plan too -------------------------------
def _reviewed_path(state: Path, stamp: str) -> Path:
    """The units one apply moved, as reviewed, unless it moved the whole rest of the plan
    (then that is plan-applied-<stamp>.json)."""
    return state / f"reviewed-{stamp}.json"


def _archived_pending(state: Path, plan_id: str) -> Path:
    """pending.npz of a plan that was applied completely."""
    return state / f"pending-{plan_id}.npz"


def _restore_plan(output_root: Path, stamp: str, folders: dict[str, str]) -> bool:
    """Put the units of apply `stamp` that are back at their source into plan.json again, as they
    were reviewed. A newer analysis is left alone. `folders`: path_key of a unit -> the person
    folder it was in, which may have been renamed since. Returns whether there were any."""
    state, ppath = output_root / STATE, plan_path(output_root)
    source = next((p for p in (_reviewed_path(state, stamp), state / f"plan-applied-{stamp}.json") if p.exists()), None)
    old = {} if source is None else read_plan(source)
    current = read_plan(ppath) if ppath.exists() else None
    plan_id = old.get("id")
    if not plan_id or (current is not None and current.get("id") != plan_id):
        return False
    skip = logged_sources(state) | {path_key(u["path"]) for u in (current or {}).get("units", ())}
    back = [u for u in old["units"] if path_key(u["path"]) not in skip and os.path.lexists(u["path"])]
    if not back:
        return False
    if current is None:  # first the data: a plan without it can't be applied
        if (archived := _archived_pending(state, plan_id)).exists():
            os.replace(archived, state / "pending.npz")
        _load_pending(state / "pending.npz", old)
    model = ReviewModel({**old, "units": back})
    model.apply_names({u["person"]: now for u in back
                       if (now := folders.get(path_key(u["path"]), u["person"])) != u["person"]})
    plan = model.to_plan()
    if current is not None:
        plan = {**plan, **current, "units": current["units"] + plan["units"]}
        if renamed := {**model.renamed, **(current.get("renamed") or {})}:
            plan["renamed"] = renamed
    plan["units"].sort(key=lambda u: u["path"].lower())  # the order of the analysis
    write_plan_data(ppath, plan)
    return True


@_exclusive
def undo_last(
    output_root: Path, progress: Callable[[int, int, str], None] | None = None,
    cancel: threading.Event | None = None,
) -> tuple[int, list[str]] | None:
    """Undo the latest moves log, including what it taught the gallery, and bring back the
    reviewed plan (unless there is a newer analysis).
    Returns (restored, errors), or None if there is nothing to undo. Setting `cancel` ends it
    after the entry being restored (see mover.undo); the next undo goes on with the rest."""
    state = output_root / STATE
    while (log := latest_log(state)) is not None:
        had_entries = has_entries(log)
        folders = {src: dst.parent.name for src, dst in placed_by(log).items()}
        restored, errors = undo(log, progress, retire=False, stop=None if cancel is None else cancel.is_set
                                ) if had_entries else (0, [])
        reviewed = False
        try:
            reviewed = _restore_plan(output_root, _stamp_of(log), folders)
        except (OSError, TypeError, *_DAMAGED) as e:
            errors.append(f"{LEFTOVER}the reviewed result could not be brought back, run analysis again: {e}")
        try:
            unlearned = _unlearn(state, log)
        except (OSError, *_DAMAGED) as e:  # the log stays, so the next undo tries this again
            errors.append(f"failed: the gallery still knows the faces of the restored files: {e}")
            return restored, errors
        if not has_entries(log):
            _quietly(lambda: _retire(state, log))  # if not, the next undo skips it
        if had_entries or unlearned or reviewed:  # without entries: the rest of an interrupted undo
            return restored, errors
        if log.exists():  # an empty log (left by a crash) that can't be renamed either
            break
    return None


def _retire(state: Path, moves_log: Path) -> None:
    retire_log(moves_log)
    for path in (_learned_path(state, _stamp_of(moves_log)), _reviewed_path(state, _stamp_of(moves_log))):
        _quietly(lambda: path.unlink(missing_ok=True))


@_exclusive
def skip_undo(output_root: Path) -> bool:
    """Give up on what is left of the latest moves log, so undo can go on with the one before
    it. The files it lists stay where they are. False if there is no log."""
    log = latest_log(output_root / STATE)
    if log is None:
        return False
    _retire(output_root / STATE, log)
    return True


def _renamed_plan(output_root: Path, old: str, new: str) -> dict | None:
    """The unapplied plan with person `old` renamed, or None if it doesn't mention them.
    Raises ValueError if `new` is somebody else in it."""
    try:
        plan = load_plan(output_root)
        model = None if plan is None else ReviewModel(plan)
    except (ValueError, KeyError, TypeError):  # old format or damaged: not usable anyway
        return None
    if model is None:
        return None
    if model.is_taken(new, by_other_than=old):
        raise ValueError(f"{new} is another person in the current analysis (plan.json)")
    if all(n.casefold() != old.casefold() for n in model.names()):
        return None
    model.rename(old, new)
    return model.to_plan()


@_exclusive
def rename_person(output_root: Path, old: str, new: str, expected: str | None = None) -> None:
    """Rename a person: folder, gallery entry, undo logs and unapplied plan.
    Raises ValueError with a user-facing message (PlanChanged if plan.json is not the one with the
    token `expected`), or OSError if the folder or a state file is in use. Either way nothing is
    changed, unless the error says what could not be put back."""
    _check_token(output_root, expected)
    for label, name in (("OLD", old), ("NEW", new)):
        err = validate_person_name(name, output_root, existing=label == "OLD")
        if err:
            raise ValueError(f"invalid {label} name {name!r}: {err}")
    if old.casefold() in SPECIAL or new.startswith("_"):
        raise ValueError("invalid name: names starting with '_' are reserved (_unsure, _noface)")
    src, dst = output_root / old, output_root / new
    had_folder = os.path.lexists(src)
    if had_folder and (not src.is_dir() or is_dir_link(src)):
        raise ValueError(f"not a person folder: {src}")
    # Windows folder names are case-insensitive: match gallery names the same way,
    # and allow a case-only rename of an existing folder (dst "exists" as src).
    # `old` may also spell the folder of `new` itself (recorded as "Kim." but stored as "Kim")
    if os.path.lexists(dst) and not (had_folder and dst.exists() and os.path.samefile(src, dst)):
        raise ValueError(f"already exists: {dst}")
    state = output_root / STATE
    gpath = state / "gallery.npz"
    before = _load_gallery(gpath, "the gallery")
    g = before.merged({})  # joins entries that differ only in case
    by_name = {n.casefold(): n for n in g.names}
    g_old, g_new = by_name.get(old.casefold()), by_name.get(new.casefold())
    if g_new is not None and old.casefold() != new.casefold():
        raise ValueError(f"already in gallery: {new}")
    plan = _renamed_plan(output_root, old, new)
    if not had_folder and g_old is None and plan is None:
        raise ValueError(f"no such person: {old}")

    # everything is read and checked by now; each step comes with the way back
    steps: list[tuple[str, Callable[[], object], Callable[[], object]]] = []
    if had_folder:
        steps.append((f"folder {dst}", lambda: src.rename(dst), lambda: dst.rename(src)))
    steps += [(f"undo log {c.path}", c.write, c.revert) for c in retargeted_logs(state, src, new)]
    if g_old is not None and g_old != new:
        g.rename(g_old, new)
        steps.append((f"gallery {gpath}", lambda: g.save(gpath), lambda: before.save(gpath)))
    if plan is not None:
        steps.append(("plan.json", lambda: write_plan_data(plan_path(output_root), plan), lambda: None))
    done = []
    try:
        for step in steps:
            step[1]()
            done.append(step)
    except BaseException as e:
        stuck = []
        for what, _, back in reversed(done):
            try:
                back()
            except OSError as again:
                stuck.append(f"{what}: {again}")
        if stuck:
            raise OSError(f"{e}. Already renamed to {new} and could not be put back: " + "; ".join(stuck)) from e
        raise
