from __future__ import annotations

import errno
import json
import os
import shutil
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

UNDONE_SUFFIX = ".undone.jsonl"

# progress(done, total, text): `done` of `total` entries finished; `text` names the entry
# being moved (plus copied/total size while a cross-drive copy runs)
Progress = Callable[[int, int, str], None]
_POLL_S = 0.25


def _fmt_size(n: float) -> str:
    if n < 1024:
        return f"{n:.0f} B"
    for unit in ("KB", "MB", "GB"):
        n /= 1024
        if n < 1024:
            return f"{n:.1f} {unit}"
    return f"{n / 1024:.1f} TB"


class _CopyMeter:
    """Progress text for one entry's cross-drive copy. The copy itself stays shutil.copy2
    (same metadata, streams and link handling as before); a watcher thread polls the size
    of the file being written."""

    def __init__(self, report: Callable[[str], None] | None, name: str, total: int):
        self.report, self.name, self.total, self.done = report, name, total, 0

    def _emit(self, done: int) -> None:
        self.report(f"{self.name}  {_fmt_size(min(done, self.total))} / {_fmt_size(self.total)}")

    def copy_file(self, src, dst, *, follow_symlinks=True):
        """shutil.copy2 plus progress (usable as copy_function of copytree and move)."""
        if self.report is None:
            return shutil.copy2(src, dst, follow_symlinks=follow_symlinks)
        base, stop = self.done, threading.Event()

        def watch() -> None:
            while not stop.wait(_POLL_S):
                try:
                    self._emit(base + os.path.getsize(dst))
                except OSError:
                    pass

        watcher = threading.Thread(target=watch, daemon=True)
        watcher.start()
        try:
            result = shutil.copy2(src, dst, follow_symlinks=follow_symlinks)
        finally:
            stop.set()
            watcher.join()
        try:
            self.done = base + os.path.getsize(dst)
        except OSError:
            pass
        self._emit(self.done)
        return result


def _tree_size(root: Path) -> int:
    total = 0
    for dirpath, _, files in os.walk(root):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(dirpath, f))
            except OSError:
                pass
    return total


@dataclass(frozen=True)
class MoveGroup:
    files: tuple[Path, ...]   # video first, then its sheet; or a single folder
    dst_dir: Path
    folder: bool = False      # files[0] is a directory, moved whole


_INVALID_CHARS = set('<>:"|?*/\\')


def validate_person_name(name, out: Path) -> str | None:
    """Error text if `name` can't be a person folder directly under `out`, else None."""
    if not isinstance(name, str) or not name:
        return "must be a non-empty string"
    if any(c in _INVALID_CHARS or ord(c) < 32 for c in name):
        return 'must not contain <>:"|?*/\\ or control characters'
    if name.startswith("."):
        return "must not start with '.' (reserved for the state folder)"
    try:
        if (out / name).resolve().parent != out.resolve():
            return "must be a single folder name directly inside the output folder"
    except (OSError, ValueError):
        return "is not a valid folder name"
    return None


def groups_from_plan(plan: dict) -> list[MoveGroup]:
    """One group per plan unit: a folder unit moves its directory whole into the person
    folder, a video unit moves the video and its sheet. Raises ValueError on bad entries."""
    out = Path(plan["output_root"])
    units = plan["units"]
    bad = sorted({repr(u["person"]) for u in units if validate_person_name(u["person"], out)})
    if bad:
        raise ValueError("unsafe person name(s) in plan: " + ", ".join(bad))
    groups = []
    for u in units:
        if u["kind"] == "folder":
            groups.append(MoveGroup((Path(u["path"]),), out / u["person"], folder=True))
        elif u["kind"] == "video":
            files = [Path(u["path"])] + ([Path(u["sheet"])] if u.get("sheet") else [])
            groups.append(MoveGroup(tuple(files), out / u["person"]))
        else:
            raise ValueError(f"unknown unit kind in plan: {u['kind']!r}")
    return groups


def _target_names(files: tuple[Path, ...], new_stem: str) -> list[str]:
    base = files[0].stem
    return [
        new_stem + f.name[len(base):] if f.name[:len(base)].lower() == base.lower() else f.name
        for f in files
    ]


def _free_names(group: MoveGroup) -> list[str]:
    """Same ' (k)' suffix for video and sheet so they stay paired; a folder gets 'name (k)'."""
    if group.folder:
        name = group.files[0].name
        k = 0
        while (group.dst_dir / (name if k == 0 else f"{name} ({k})")).exists():
            k += 1
        return [name if k == 0 else f"{name} ({k})"]
    base = group.files[0].stem
    k = 0
    while True:
        names = _target_names(group.files, base if k == 0 else f"{base} ({k})")
        if not any((group.dst_dir / n).exists() for n in names):
            return names
        k += 1


_ERROR_NOT_SAME_DEVICE = 17  # Windows


def _same_volume(src: Path, dst_dir: Path) -> bool:
    try:
        return os.stat(src).st_dev == os.stat(dst_dir).st_dev
    except OSError:
        def drive(p: Path) -> str:
            return os.path.normcase(os.path.splitdrive(os.path.abspath(p))[0])
        return drive(src) == drive(dst_dir)


def _is_cross_device(e: OSError) -> bool:
    return e.errno == errno.EXDEV or getattr(e, "winerror", None) == _ERROR_NOT_SAME_DEVICE


def _move_dir(
    src: Path, dst: Path, placed: Callable[[], None], report: Callable[[str], None] | None = None,
) -> str | None:
    """Move directory `src` to the not-yet-existing `dst` without risking data.
    Same volume: one atomic rename. Otherwise: copy the whole tree, call `placed()` once
    `dst` is complete (so the caller logs it), then delete `src`.
    Raises OSError when nothing was placed - `src` is untouched and a partial `dst` is
    removed (best effort). Returns an error text when `dst` is complete but `src` could not be
    fully removed (the leftover must be deleted by hand). `report` gets copy progress text."""
    if _same_volume(src, dst.parent):
        try:
            os.rename(src, dst)
        except OSError as e:
            if not _is_cross_device(e):
                raise
        else:
            placed()
            return None
    if dst.exists():
        raise FileExistsError(errno.EEXIST, "destination already exists", str(dst))
    meter = _CopyMeter(report, src.name, _tree_size(src))
    try:
        shutil.copytree(src, dst, copy_function=meter.copy_file)
    except OSError:  # includes shutil.Error
        shutil.rmtree(dst, ignore_errors=True)
        raise
    placed()
    try:
        shutil.rmtree(src)
    except OSError as e:
        return (f"copied to {dst}, but could not fully remove source {src}: {e} "
                f"- delete the leftover manually")
    return None


def _move_file(src: Path, dst: Path, report: Callable[[str], None] | None = None) -> None:
    """shutil.move for one file (rename, or copy2 + unlink across drives; symlinks are
    recreated as links), with copy progress when it copies."""
    try:
        size = os.path.getsize(src)
    except OSError:
        size = 0
    meter = _CopyMeter(report, src.name, size)
    shutil.move(str(src), str(dst), copy_function=meter.copy_file)


def apply_moves(
    groups: list[MoveGroup], log_path: Path, progress: Progress | None = None,
) -> tuple[int, list[str], list[int]]:
    """Returns (entries moved - a folder counts once, errors, indices of groups whose
    video or folder was moved). Folders are moved whole, so the log and undo treat
    them like a single file. `progress` is called before each group and once at the end."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    moved, errors, done = 0, [], []
    n = len(groups)
    with log_path.open("a", encoding="utf-8") as log:
        def write_log(src: Path, dst: Path) -> None:
            log.write(json.dumps({"src": str(src), "dst": str(dst)}, ensure_ascii=False) + "\n")
            log.flush()

        for i, g in enumerate(groups):
            report = None if progress is None else (lambda text, i=i: progress(i, n, text))
            if report is not None:
                report(g.files[0].name)
            if not g.files[0].exists():
                errors.append(f"missing: {g.files[0]}")
                continue
            try:
                g.dst_dir.mkdir(parents=True, exist_ok=True)
                names = _free_names(g)
            except OSError as e:
                errors.append(f"failed: {g.files[0]}: {e}")
                continue
            if g.folder:
                src, dst = g.files[0], g.dst_dir / names[0]
                try:
                    leftover = _move_dir(src, dst, lambda: write_log(src, dst), report)
                except OSError as e:
                    errors.append(f"failed: {src}: {e}")
                    continue
                if leftover:
                    errors.append(leftover)
                moved += 1
                done.append(i)
                continue
            for j, (src, name) in enumerate(zip(g.files, names)):
                if not src.exists():
                    errors.append(f"missing: {src}")
                    continue
                dst = g.dst_dir / name
                try:
                    _move_file(src, dst, report)
                except OSError as e:
                    errors.append(f"failed: {src}: {e}")
                    if j == 0:
                        break  # video stayed: leave its sheet with it
                    continue
                write_log(src, dst)
                moved += 1
                if j == 0:
                    done.append(i)
    if progress is not None:
        progress(n, n, "")
    if log_path.stat().st_size == 0:
        log_path.unlink()  # an empty log would shadow the previous one for undo
    return moved, errors, done


def _read_log(log_path: Path) -> list[str]:
    # split on "\n" only: str.splitlines() also breaks on U+0085/U+2028/U+2029
    lines = [ln.rstrip("\r") for ln in log_path.read_text(encoding="utf-8").split("\n")]
    return [ln for ln in lines if ln.strip()]


def _write_log(log_path: Path, lines: list[str]) -> None:
    with log_path.open("w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


def undo(log_path: Path, progress: Progress | None = None) -> tuple[int, list[str]]:
    restored, errors = 0, []
    lines = _read_log(log_path)
    unresolved = []
    n = len(lines)
    for k, line in enumerate(reversed(lines)):
        e = json.loads(line)
        src, dst = Path(e["src"]), Path(e["dst"])
        report = None if progress is None else (lambda text, k=k: progress(k, n, text))
        if report is not None:
            report(dst.name)
        if not dst.exists():
            errors.append(f"missing: {dst}")
            unresolved.append(line)
            continue
        if src.exists():
            errors.append(f"occupied: {src}")
            unresolved.append(line)
            continue
        src.parent.mkdir(parents=True, exist_ok=True)
        if dst.is_dir():
            try:
                leftover = _move_dir(dst, src, lambda: None, report)
            except OSError as ex:
                errors.append(f"failed: {dst}: {ex}")
                unresolved.append(line)
                continue
            if leftover:
                errors.append(leftover)
        else:
            try:
                _move_file(dst, src, report)
            except OSError as ex:
                errors.append(f"failed: {dst}: {ex}")
                unresolved.append(line)
                continue
        restored += 1
        try:
            dst.parent.rmdir()  # only succeeds when empty
        except OSError:
            pass
    if progress is not None:
        progress(n, n, "")
    if unresolved:
        unresolved.reverse()  # back to original order
        _write_log(log_path, unresolved)
    else:
        log_path.rename(log_path.with_name(log_path.name[: -len(".jsonl")] + UNDONE_SUFFIX))
    return restored, errors


def _active_logs(state_dir: Path) -> list[Path]:
    return sorted(p for p in state_dir.glob("moves-*.jsonl") if not p.name.endswith(UNDONE_SUFFIX))


def latest_log(state_dir: Path) -> Path | None:
    logs = _active_logs(state_dir)
    return logs[-1] if logs else None


def retarget_logs(state_dir: Path, old_dir: Path, new_name: str) -> int:
    """After renaming person folder `old_dir`, point active logs at the new folder so undo finds the files."""
    def key(p: Path) -> str:
        return os.path.normcase(str(p.resolve()))

    old_key = key(old_dir)
    changed = 0
    for log in _active_logs(state_dir):
        lines, hit = _read_log(log), False
        for k, line in enumerate(lines):
            e = json.loads(line)
            dst = Path(e["dst"])
            if key(dst.parent) == old_key:
                e["dst"] = str(dst.parent.with_name(new_name) / dst.name)
                lines[k] = json.dumps(e, ensure_ascii=False)
                hit = True
                changed += 1
        if hit:
            tmp = log.with_name(log.name + ".tmp")
            _write_log(tmp, lines)
            os.replace(tmp, log)
    return changed
