from __future__ import annotations

import math
from datetime import datetime, timedelta
from pathlib import Path

import typer

from facesort.cache import FaceCache
from facesort.config import Config
from facesort.gallery import Gallery
from facesort.mover import (
    UNDONE_SUFFIX, apply_moves, groups_from_plan, latest_log, retarget_logs, undo, validate_person_name,
)
from facesort.pipeline import NOFACE, UNSURE, build_plan, extract_all
from facesort.planio import read_plan, write_plan, write_plan_data
from facesort.report import render_report
from facesort.scan import scan

app = typer.Typer(add_completion=False, help="Sort videos into per-person folders.")
STATE = ".facesort"
_DEFAULTS = Config()


def make_analyzer(cfg: Config, cpu: bool):
    from facesort.faces import OnnxFaceAnalyzer

    analyzer = OnnxFaceAnalyzer(cfg.det_size, ["CPUExecutionProvider"] if cpu else None)
    typer.echo(f"inference providers: {analyzer.providers}")
    return analyzer


class _LazyAnalyzer:
    """Loads the model only if some video misses the cache."""

    def __init__(self, factory):
        self._factory, self._a = factory, None

    def analyze(self, img, source):
        if self._a is None:
            self._a = self._factory()
        return self._a.analyze(img, source)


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


@app.command("run")
def run_cmd(
    input_root: Path = typer.Argument(..., exists=True, file_okay=False),
    output_root: Path = typer.Argument(...),
    do_apply: bool = typer.Option(False, "--apply", help="Move files right after planning."),
    merge_sim: float = typer.Option(_DEFAULTS.merge_sim, min=0.0, max=1.0, help="Cross-video same-person threshold."),
    within_sim: float = typer.Option(_DEFAULTS.within_sim, min=0.0, max=1.0, help="Within-video clustering threshold."),
    frames: int = typer.Option(_DEFAULTS.frames_per_video, min=1, help="Frames sampled per video."),
    no_sheet: bool = typer.Option(False, "--no-sheet", help="Ignore index sheets."),
    cpu: bool = typer.Option(False, "--cpu", help="Force CPU inference."),
):
    for opt, val in (("--merge-sim", merge_sim), ("--within-sim", within_sim)):
        if not math.isfinite(val):  # click's range check lets NaN through
            raise typer.BadParameter(f"must be a finite number in [0, 1], got {val}", param_hint=opt)
    cfg = Config(merge_sim=merge_sim, within_sim=within_sim, frames_per_video=frames, use_sheet=not no_sheet)
    output_root.mkdir(parents=True, exist_ok=True)
    state = output_root / STATE
    items = scan(input_root, exclude=output_root)
    if not items:
        typer.echo("no videos found")
        raise typer.Exit(1)

    cache = FaceCache(state / "cache.sqlite")
    analyzer = _LazyAnalyzer(lambda: make_analyzer(cfg, cpu))
    try:
        faces = extract_all(
            items, cfg, analyzer, cache,
            progress=lambda i, n, it: typer.echo(f"[{i}/{n}] {it.video.name}"),
        )
    finally:
        cache.close()

    gallery = Gallery.load(state / "gallery.npz")
    taken = {p.name for p in output_root.iterdir() if p.is_dir()}
    result = build_plan(items, faces, cfg, gallery, taken)
    write_plan(state / "plan.json", result, input_root, output_root)
    # per-video contributions, regrouped by the (possibly edited) plan at apply time
    contrib = [a for a in result.assignments if a.vec_sum is not None]
    Gallery(
        [str(a.item.video) for a in contrib], [a.vec_sum for a in contrib] if contrib else None
    ).save(state / "pending.npz")
    report = render_report(result.assignments, result.people, output_root / "facesort_report.html")

    persons = {a.person for a in result.assignments} - {UNSURE, NOFACE}
    n_unsure = sum(a.person == UNSURE for a in result.assignments)
    n_noface = sum(a.person == NOFACE for a in result.assignments)
    typer.echo(f"{len(items)} videos -> {len(persons)} people, {n_unsure} unsure, {n_noface} no face")
    typer.echo(f"report: {report}")
    if do_apply:
        _apply(output_root)
    else:
        typer.echo("dry-run. review the report, then: facesort apply OUTPUT")


def _apply(output_root: Path) -> None:
    state = output_root / STATE
    plan_path = state / "plan.json"
    if not plan_path.exists():
        typer.echo("no plan.json - run first")
        raise typer.Exit(1)
    plan = read_plan(plan_path)
    try:
        groups = groups_from_plan(plan)
    except ValueError as e:
        typer.echo(str(e))
        raise typer.Exit(1)
    stamp = _fresh_stamp(state)
    moved, errors, done = apply_moves(groups, state / f"moves-{stamp}.jsonl")
    done = set(done)
    typer.echo(f"moved {moved} files")
    for e in errors:
        typer.echo(f"  ! {e}")

    pending_path = state / "pending.npz"
    pending = Gallery.load(pending_path)
    contrib = dict(zip(pending.names, pending.sums))
    updates = {}
    for i in sorted(done):
        v = plan["videos"][i]
        s = contrib.get(v["video"])
        if s is not None and v["person"] not in (UNSURE, NOFACE):
            updates[v["person"]] = updates.get(v["person"], 0) + s

    # save the gallery before finalizing the plan: if this fails, plan.json still
    # lists the moved entries and the user sees the error instead of losing updates
    if updates:
        gpath = state / "gallery.npz"
        Gallery.load(gpath).merged(updates).save(gpath)
    failed = [v for i, v in enumerate(plan["videos"]) if i not in done]
    if failed:  # keep only what's left so a retry doesn't redo (or double-count) the rest
        write_plan_data(plan_path, {**plan, "videos": failed})
    else:
        plan_path.rename(state / f"plan-applied-{stamp}.json")
    if failed:
        typer.echo(f"{len(failed)} video(s) not moved; kept in {plan_path}. Fix and run apply again.")
        raise typer.Exit(1)
    pending_path.unlink(missing_ok=True)
    if errors:
        raise typer.Exit(1)


@app.command("apply")
def apply_cmd(output_root: Path = typer.Argument(..., exists=True, file_okay=False)):
    _apply(output_root)


@app.command("undo")
def undo_cmd(output_root: Path = typer.Argument(..., exists=True, file_okay=False)):
    log = latest_log(output_root / STATE)
    if log is None:
        typer.echo("nothing to undo")
        raise typer.Exit(1)
    restored, errors = undo(log)
    typer.echo(f"restored {restored} files")
    for e in errors:
        typer.echo(f"  ! {e}")


@app.command("rename")
def rename_cmd(
    output_root: Path = typer.Argument(..., exists=True, file_okay=False),
    old: str = typer.Argument(...),
    new: str = typer.Argument(...),
):
    for label, name in (("OLD", old), ("NEW", new)):
        err = validate_person_name(name, output_root)
        if err:
            typer.echo(f"invalid {label} name {name!r}: {err}")
            raise typer.Exit(1)
    src, dst = output_root / old, output_root / new
    if dst.exists():
        typer.echo(f"already exists: {dst}")
        raise typer.Exit(1)
    state = output_root / STATE
    gpath = state / "gallery.npz"
    g = Gallery.load(gpath)
    if old in g.names and new in g.names:
        typer.echo(f"already in gallery: {new}")
        raise typer.Exit(1)
    if src.exists():
        src.rename(dst)
    if old in g.names:
        g.rename(old, new)
        g.save(gpath)
    retarget_logs(state, src, new)
    typer.echo(f"{old} -> {new}")
