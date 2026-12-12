from __future__ import annotations

import math
from pathlib import Path

import typer

from facesort import service
from facesort.config import Config

app = typer.Typer(add_completion=False, help="Sort videos into per-person folders.")
_DEFAULTS = Config()


def make_analyzer(cfg: Config, cpu: bool):
    return service.make_analyzer(cfg, cpu, log=typer.echo)


@app.command("run")
def run_cmd(
    input_root: Path = typer.Argument(..., exists=True, file_okay=False),
    output_root: Path = typer.Argument(...),
    do_apply: bool = typer.Option(False, "--apply", help="Move files right after planning."),
    merge_sim: float = typer.Option(_DEFAULTS.merge_sim, min=0.0, max=1.0, help="Cross-video same-person threshold."),
    within_sim: float = typer.Option(_DEFAULTS.within_sim, min=0.0, max=1.0, help="Within-video clustering threshold."),
    frames: int = typer.Option(_DEFAULTS.frames_per_video, min=1, help="Frames sampled per video."),
    no_sheet: bool = typer.Option(False, "--no-sheet", help="Ignore index sheets."),
    per_video: bool = typer.Option(
        False, "--per-video", help="Sort every video on its own instead of moving top-level folders whole."
    ),
    cpu: bool = typer.Option(False, "--cpu", help="Force CPU inference."),
):
    for opt, val in (("--merge-sim", merge_sim), ("--within-sim", within_sim)):
        if not math.isfinite(val):  # click's range check lets NaN through
            raise typer.BadParameter(f"must be a finite number in [0, 1], got {val}", param_hint=opt)
    cfg = Config(
        merge_sim=merge_sim, within_sim=within_sim, frames_per_video=frames, use_sheet=not no_sheet,
        folder_units=not per_video,
    )
    try:
        summary = service.run_analysis(
            input_root, output_root, cfg, cpu=cpu, log=typer.echo,
            progress=lambda i, n, name: typer.echo(f"[{i}/{n}] {name}"),
            analyzer_factory=lambda: make_analyzer(cfg, cpu),
        )
    except service.NoVideos:
        typer.echo("no videos found")
        raise typer.Exit(1)
    except service.InvalidRoots as e:
        typer.echo(str(e))
        raise typer.Exit(1)
    typer.echo(f"report: {summary.report_path}")
    if do_apply:
        _apply(output_root)
    else:
        typer.echo("dry-run. review the report, then: facesort apply OUTPUT")


def _progress(i: int, n: int, text: str) -> None:
    """One self-overwriting status line on stderr; ends the line when all entries are done."""
    line = f"[{i}/{n}] {text}"[:100]
    typer.echo("\r" + line.ljust(100), nl=i >= n, err=True)


def _apply(output_root: Path) -> None:
    try:
        result = service.apply_plan(output_root, log=typer.echo, progress=_progress)
    except (FileNotFoundError, ValueError) as e:
        typer.echo(str(e))
        raise typer.Exit(1)
    if not result.ok:
        raise typer.Exit(1)


@app.command("apply")
def apply_cmd(output_root: Path = typer.Argument(..., exists=True, file_okay=False)):
    _apply(output_root)


@app.command("undo")
def undo_cmd(output_root: Path = typer.Argument(..., exists=True, file_okay=False)):
    res = service.undo_last(output_root, progress=_progress)
    if res is None:
        typer.echo("nothing to undo")
        raise typer.Exit(1)
    restored, errors = res
    typer.echo(f"restored {restored} files")
    for e in errors:
        typer.echo(f"  ! {e}")


@app.command("rename")
def rename_cmd(
    output_root: Path = typer.Argument(..., exists=True, file_okay=False),
    old: str = typer.Argument(...),
    new: str = typer.Argument(...),
):
    try:
        service.rename_person(output_root, old, new)
    except ValueError as e:
        typer.echo(str(e))
        raise typer.Exit(1)
    typer.echo(f"{old} -> {new}")
