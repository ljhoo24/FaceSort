from __future__ import annotations

import errno
import filecmp
import json
import os
import shutil
import stat
import threading
import uuid
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

from facesort.config import IMAGE_EXTS, VIDEO_EXTS
from facesort.fsutil import atomic_write_text, is_dir_link

UNDONE_SUFFIX = ".undone.jsonl"
TMP_PREFIX = ".facesort-tmp-"  # unfinished cross-drive copies; scan skips them
# Prefix of messages about something left behind although the move itself succeeded
# (nothing to retry, only to clean up by hand)
LEFTOVER = "leftover: "
STOPPED = "stopped: "  # prefix of the message that an undo ended early because it was asked to

# progress(done, total, text): `done` of `total` entries finished; `text` names the entry
# being moved (plus copied/total size while a cross-drive copy runs)
Progress = Callable[[int, int, str], None]
Stop = Callable[[], bool]  # asked between entries (and between the files of a folder copy)
_POLL_S = 0.25


class Stopped(Exception):
    """A folder copy was given up because the user asked to stop; the folder is untouched."""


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

    def __init__(self, report: Callable[[str], None] | None, name: str, total: int, stop: Stop | None = None):
        self.report, self.name, self.total, self.done = report, name, total, 0
        self.stop = stop

    def _emit(self, done: int) -> None:
        self.report(f"{self.name}  {_fmt_size(min(done, self.total))} / {_fmt_size(self.total)}")

    def copy_file(self, src, dst, *, follow_symlinks=True):
        """shutil.copy2 plus progress (usable as copy_function of copytree and move)."""
        if self.stop is not None and self.stop():
            raise Stopped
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


def _file_sig(path) -> tuple[int, int]:
    st = os.stat(path)
    return st.st_size, st.st_mtime_ns


def _snapshot(root: Path) -> dict[str, tuple[int, int] | None]:
    """Relative path -> (size, mtime) of everything under `root` (None for folders).
    Raises OSError if something can't be read, or if the tree holds a link to another folder:
    copying would silently duplicate the link's target."""
    out: dict[str, tuple[int, int] | None] = {}
    stack = [str(root)]
    while stack:
        with os.scandir(stack.pop()) as entries:
            for e in entries:
                rel = os.path.relpath(e.path, root)
                if is_dir_link(e.path):
                    raise OSError(f"contains a link to another folder, move it by hand: {e.path}")
                if e.is_dir():
                    out[rel] = None
                    stack.append(e.path)
                else:
                    out[rel] = _file_sig(e.path)
    return out


def _sizes(snapshot: dict[str, tuple[int, int] | None]) -> dict[str, int | None]:
    return {rel: None if sig is None else sig[0] for rel, sig in snapshot.items()}


@dataclass(frozen=True)
class MoveGroup:
    files: tuple[Path, ...]   # video, optional sheet and timing file; or a single folder
    dst_dir: Path
    folder: bool = False      # files[0] is a directory, moved whole
    # (video, size, mtime_ns) as analyzed: a video that was replaced since must not be moved
    analyzed: tuple[tuple[Path, int, int], ...] = ()


_INVALID_CHARS = set('<>:"|?*/\\')
_RESERVED = {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$",
             *(f"{dev}{n}" for dev in ("COM", "LPT") for n in "123456789\u00b9\u00b2\u00b3")}
_MAX_NAME = 255


def validate_person_name(name, out: Path, existing: bool = False) -> str | None:
    """Error text if `name` can't be a person folder directly under `out`, else None.
    `existing` only checks that the name is safe to look up, so that a person recorded under
    a name that is no longer accepted can still be renamed."""
    if not isinstance(name, str) or not name:
        return "must be a non-empty string"
    if any(c in _INVALID_CHARS or ord(c) < 32 for c in name):
        return 'must not contain <>:"|?*/\\ or control characters'
    if name.startswith("."):
        return "must not start with '.' (reserved for the state folder)"
    if not existing:
        if name[-1] in " .":
            return "must not end with a space or '.' (Windows drops them from folder names)"
        if name.split(".")[0].rstrip(" ").upper() in _RESERVED:
            return "is a name reserved by Windows"
        if len(name.encode("utf-16-le")) // 2 > _MAX_NAME:
            return f"must be at most {_MAX_NAME} characters"
    try:
        if (out / name).resolve().parent != out.resolve():
            return "must be a single folder name directly inside the output folder"
    except (OSError, ValueError):
        return "is not a valid folder name"
    return None


def groups_from_plan(plan: dict) -> list[MoveGroup]:
    """One group per plan unit: a folder unit moves its directory whole into the person
    folder, a video unit moves the video and its sheet. Raises ValueError on bad entries.
    plan["files"] (video path -> [size, mtime_ns]) is optional: older plans don't have it."""
    out = Path(plan["output_root"])
    units = plan["units"]
    bad = sorted({f"{u['person']!r} {err}" for u in units if (err := validate_person_name(u["person"], out))})
    if bad:
        raise ValueError("unsafe person name(s) in plan: " + ", ".join(bad))
    seen = plan.get("files") or {}
    groups = []
    for u in units:
        videos = [v["path"] for v in u.get("videos") or []] if u["kind"] == "folder" else [u["path"]]
        analyzed = tuple((Path(p), *seen[p]) for p in videos if p in seen)
        if u["kind"] == "folder":
            groups.append(MoveGroup((Path(u["path"]),), out / u["person"], folder=True, analyzed=analyzed))
        elif u["kind"] == "video":
            files = [Path(u["path"])] + ([Path(u["sheet"])] if u.get("sheet") else [])
            groups.append(MoveGroup(tuple(files), out / u["person"], analyzed=analyzed))
        else:
            raise ValueError(f"unknown unit kind in plan: {u['kind']!r}")
    return groups


def _timing_path(group: MoveGroup) -> Path | None:
    """The reserved sidecar name, even if an interrupted move already took it away."""
    if group.folder or len(group.files) != 2:
        return None
    video, sheet = group.files
    if sheet.parent == video.parent and sheet.stem.lower() in {
        video.name.lower() + "_index", video.stem.lower() + "_index",
    }:
        return sheet.with_name(sheet.name + ".json")
    return None


def _with_timing(group: MoveGroup) -> MoveGroup:
    """Only take a regular timing file, not another application's similarly named JSON."""
    timing = _timing_path(group)
    if timing is None or not os.path.lexists(timing):
        return group
    sheet = group.files[1]
    if not sheet.is_file() or sheet.is_symlink() or not stat.S_ISREG(timing.lstat().st_mode):
        return group
    with timing.open("rb") as stream:
        raw = stream.read(65537)
    if len(raw) > 65536:
        return group
    try:
        data = json.loads(raw)
    except (ValueError, RecursionError):
        return group
    if (not isinstance(data, dict) or data.get("version") != 1
            or not isinstance(data.get("timestamps_ms"), list)
            or not isinstance(data.get("image_sha256"), str)):
        return group
    return replace(group, files=(*group.files, timing))


def _numbered_names(files: tuple[Path, ...], k: int) -> list[str]:
    """Names of a video and its sheet with the same ' (k)' suffix (k = 0: unchanged)."""
    if k == 0:
        return [f.name for f in files]
    base = files[0].stem.lower()
    names = []
    for f in files:
        # where the video's stem ends in this name: lower() can change the length ("\u0130" -> "i\u0307")
        n = next((n for n in range(len(f.name) + 1) if f.name[:n].lower() == base), len(f.stem))
        names.append(f"{f.name[:n]} ({k}){f.name[n:]}")
    return names


def _free_names(group: MoveGroup) -> list[str]:
    """Same ' (k)' suffix for video and sheet so they stay paired; a folder gets 'name (k)'."""
    # Even a legacy sheet must not inherit another video's orphaned timing file.
    reserve_timing = _timing_path(group) is not None
    k = 0
    while True:
        if group.folder:
            name = group.files[0].name
            names = [name if k == 0 else f"{name} ({k})"]
        else:
            names = _numbered_names(group.files, k)
        reserved = list(names)
        if reserve_timing:
            reserved.append(names[1] + ".json")
        if not group.folder:
            # A bare sheet needs an unambiguous video stem after merging folders,
            # regardless of whether the video with the sheet arrives first or last.
            stem = Path(names[0]).stem
            if len(names) > 1 and Path(names[1]).stem.lower() == stem.lower() + "_index":
                reserved.extend(stem + ext for ext in VIDEO_EXTS)
            else:
                reserved.extend(stem + "_index" + ext for ext in IMAGE_EXTS)
        if not any(os.path.lexists(group.dst_dir / n) for n in reserved):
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


def _tmp_sibling(dst: Path) -> Path:
    return dst.with_name(TMP_PREFIX + uuid.uuid4().hex[:12])


def _rename_new(src: Path, dst: Path) -> None:
    """os.rename that never replaces an existing `dst` (on Windows it never does)."""
    if os.name != "nt" and os.path.lexists(dst):
        raise FileExistsError(errno.EEXIST, "destination already exists", str(dst))
    os.rename(src, dst)


def _force(remove: Callable[[str], None], path) -> None:
    """remove(path), also if it is read-only (Windows refuses that). The attribute comes back
    if the removal fails for another reason."""
    try:
        remove(path)
        return
    except PermissionError:
        mode = os.lstat(path).st_mode
        if stat.S_ISLNK(mode) or mode & stat.S_IWRITE:
            raise
    os.chmod(path, stat.S_IWRITE)
    try:
        remove(path)
    except OSError:
        os.chmod(path, stat.S_IMODE(mode))
        raise


def _unlink(path) -> None:
    _force(os.unlink, path)


def _discard(path: Path) -> bool:
    """Remove a copy this module made. False if (some of) it is still there."""
    def retry(func, p, exc_info):
        if func not in (os.unlink, os.remove, os.rmdir):
            raise exc_info[1]
        _force(func, p)

    try:
        if path.is_dir() and not is_dir_link(path):
            shutil.rmtree(path, onerror=retry)
        elif os.path.lexists(path):
            _unlink(path)
    except OSError:
        return False
    return True


def _remove_copied(root: Path, snapshot: dict[str, tuple[int, int] | None]) -> OSError | None:
    """Delete the folder `root` after it was copied: only the files in `snapshot`, only if they
    are still the same, and only folders that end up empty. Whatever was added or changed since
    stays. Returns the first problem, or None if everything is gone."""
    problem = None
    for rel in [*sorted(snapshot, key=len, reverse=True), ""]:  # contents before their folder
        path, sig = os.path.join(root, rel) if rel else str(root), snapshot.get(rel)
        try:
            if sig is None:
                _force(os.rmdir, path)
            elif _file_sig(path) != sig:
                raise OSError(f"changed after it was copied: {path}")
            else:
                _unlink(path)
        except FileNotFoundError:
            continue
        except OSError as e:
            problem = problem or e
    return problem


def _move_dir(
    src: Path, dst: Path, report: Callable[[str], None] | None = None, stop: Stop | None = None,
) -> str | None:
    """Move directory `src` to the not-yet-existing `dst` without risking data.
    Same volume: one atomic rename. Otherwise: copy the tree to a temporary folder next to
    `dst`, check the copy is complete and `src` did not change meanwhile, rename it to `dst`,
    then delete `src`.
    Raises OSError, or Stopped if `stop` says so while copying, when nothing was moved
    (`src` is untouched). Returns a LEFTOVER text when
    `dst` is complete but `src` could not be fully removed. `report` gets copy progress text."""
    if _same_volume(src, dst.parent):
        try:
            os.rename(src, dst)
            return None
        except OSError as e:
            if not _is_cross_device(e):
                raise
    if os.path.lexists(dst):
        raise FileExistsError(errno.EEXIST, "destination already exists", str(dst))
    before = _snapshot(src)
    meter = _CopyMeter(report, src.name, sum(sig[0] for sig in before.values() if sig), stop)
    tmp = _tmp_sibling(dst)
    try:
        shutil.copytree(src, tmp, copy_function=meter.copy_file)
        if _sizes(_snapshot(tmp)) != _sizes(before):
            raise OSError("the copy is incomplete")
        if _snapshot(src) != before:
            raise OSError("files changed while they were being copied, try again")
        _rename_new(tmp, dst)
    except BaseException:
        _discard(tmp)
        raise
    if e := _remove_copied(src, before):
        return (f"{LEFTOVER}copied to {dst}, but could not fully remove source {src}: {e} "
                f"- check what is left there and delete it manually")
    return None


def _copy_file_into_place(src: Path, dst: Path, report: Callable[[str], None] | None) -> tuple[int, int]:
    """Copy `src` to the not-yet-existing `dst`; `dst` only ever appears complete.
    Returns the size and time of the `src` that was copied."""
    before = _file_sig(src)
    tmp = _tmp_sibling(dst)
    try:
        _CopyMeter(report, src.name, before[0]).copy_file(src, tmp)
        if os.path.getsize(tmp) != before[0] or _file_sig(src) != before:
            raise OSError("the file changed while it was being copied, try again")
        _rename_new(tmp, dst)
    except BaseException:
        _discard(tmp)
        raise
    return before


def _move_file(src: Path, dst: Path, report: Callable[[str], None] | None = None) -> str | None:
    """Move one file to the not-yet-existing `dst`: a rename, or copy + delete across drives
    (symlinks are recreated as links). Raises OSError with `src` still in place and no `dst`
    left behind; returns a LEFTOVER text if both copies had to stay. A locked file on the same
    drive is an error, never a copy."""
    if os.path.lexists(dst):
        raise FileExistsError(errno.EEXIST, "destination already exists", str(dst))
    try:
        _rename_new(src, dst)
        return None
    except FileExistsError:
        raise
    except OSError as e:
        if not _is_cross_device(e) and _same_volume(src, dst.parent):
            raise
    if os.path.islink(src):
        os.symlink(os.readlink(src), dst)
        copied = None
    else:
        copied = _copy_file_into_place(src, dst, report)
    try:
        if copied is not None and _file_sig(src) != copied:
            raise OSError("the file changed while it was being moved, try again")
        _unlink(src)
    except FileNotFoundError:  # deleted meanwhile, or its drive is gone: `dst` may be the only copy
        return f"{LEFTOVER}copied to {dst}, but {src} disappeared meanwhile - check that it is not in both places"
    except OSError as e:
        if _discard(dst):
            raise
        return f"{LEFTOVER}copied to {dst}, but could not remove source {src}: {e} - delete one of them manually"
    return None


class _MoveLog:
    """Append-only moves log. A line is written before its move starts, so a crash can't lose
    a finished move; `rollback` drops the lines of moves that did not happen. (undo ignores
    a line whose file is still at its source.) The file is created with the first line.
    `plan_id` goes into every line, so an interrupted apply can be continued."""

    def __init__(self, path: Path, plan_id: str = ""):
        self._path = path
        self._tag = {"plan": plan_id} if plan_id else {}
        self._f = None

    def mark(self) -> int:
        return 0 if self._f is None else self._f.seek(0, os.SEEK_END)

    def write(self, src: Path, dst: Path) -> None:
        if self._f is None:
            self._f = self._path.open("ab", buffering=0)  # nothing may linger in a buffer after a failure
        entry = {"src": str(src), "dst": str(dst), **self._tag}
        line = (json.dumps(entry, ensure_ascii=False) + "\n").encode("utf-8")
        if self._f.write(line) != len(line):
            raise OSError(errno.ENOSPC, "could not write the moves log", str(self._path))
        os.fsync(self._f.fileno())

    def rollback(self, mark: int) -> None:
        if self._f is not None:
            self._f.truncate(mark)

    def close(self) -> None:
        if self._f is None:
            return
        self._f.close()
        if self._path.stat().st_size == 0:
            self._path.unlink()  # an empty log would shadow the previous one for undo


def _logged_move(log: _MoveLog, src: Path, dst: Path, move: Callable[[], str | None]) -> str | None:
    mark = log.mark()
    try:
        log.write(src, dst)
        return move()
    except (OSError, Stopped):
        log.rollback(mark)
        raise


def _move_pair(
    log: _MoveLog, files: list[tuple[Path, Path]], report: Callable[[str], None] | None, errors: list[str],
) -> tuple[int, bool]:
    """Move (src, dst) pairs of one video unit, the video last: if any of them fails, the ones
    already moved go back, so the unit can be retried as a whole.
    Returns (files moved, whether the unit is done)."""
    start = log.mark()
    placed: list[tuple[Path, Path]] = []
    video = files[-1][0]
    for src, dst in files:
        if src != video and not src.is_file():  # doesn't hold up its video
            errors.append(f"failed: {src}: is no longer a file" if src.exists() else f"missing: {src}")
            continue
        try:
            leftover = _logged_move(log, src, dst, lambda: _move_file(src, dst, report))
        except OSError as e:
            errors.append(f"failed: {src}: {e}")
            break
        if leftover:
            errors.append(leftover)
        placed.append((src, dst))
    else:
        return len(placed), True
    stuck = 0
    for src, dst in reversed(placed):
        try:
            leftover = _move_file(dst, src, report)
        except OSError as e:
            errors.append(f"failed: could not move back {dst}: {e}")
            stuck += 1
        else:
            if leftover:
                errors.append(leftover)
    if not stuck:
        log.rollback(start)
    return stuck, False


def _behind_link(path: Path) -> bool:
    """True if a folder above `path` is a link now. Plans hold resolved paths, so it wasn't when
    the plan was made: the path leads to other files."""
    return os.path.normcase(os.path.realpath(path.parent)) != os.path.normcase(str(path.parent))


_MTIME_SLACK_NS = 2_000_000_000  # copying to FAT and back rounds file times to 2 s


def _replaced_video(group: MoveGroup) -> Path | None:
    """A video of the group that is another file than the one analyzed. Deleted ones don't count:
    nothing wrong would be moved."""
    for path, size, mtime_ns in group.analyzed:
        try:
            now = _file_sig(path)
        except FileNotFoundError:
            continue
        if now[0] != size or abs(now[1] - mtime_ns) > _MTIME_SLACK_NS:
            return path
    return None


def apply_moves(
    groups: list[MoveGroup], log_path: Path, progress: Progress | None = None, plan_id: str = "",
    stop: Stop | None = None,
) -> tuple[int, list[str], list[int]]:
    """Returns (entries moved - a folder counts once, errors, indices of groups that were
    moved). Folders are moved whole, so the log and undo treat them like a single file.
    `progress` is called before each group and once at the end. Once `stop` returns True the
    remaining groups are left alone."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    moved, errors, done = 0, [], []
    n, stopped = len(groups), False
    log = _MoveLog(log_path, plan_id)
    try:
        for i, g in enumerate(groups):
            if stop is not None and stop():
                stopped = True
                break
            report = None if progress is None else (lambda text, i=i: progress(i, n, text))
            main = g.files[0]
            if report is not None:
                report(main.name)
            if not main.exists():
                errors.append(f"missing: {main}")
                continue
            if main.is_dir() != g.folder or is_dir_link(main) or _behind_link(main):
                errors.append(f"failed: {main}: is no longer the {'folder' if g.folder else 'file'} "
                              "that was analyzed, analyze again")
                continue
            try:
                if replaced := _replaced_video(g):
                    raise OSError(f"{replaced.name} was changed or replaced after the analysis, analyze again")
                g = _with_timing(g)
                new_person = not g.dst_dir.exists()
                g.dst_dir.mkdir(parents=True, exist_ok=True)
                names = _free_names(g)
            except OSError as e:
                errors.append(f"failed: {main}: {e}")
                continue
            if g.folder:
                dst = g.dst_dir / names[0]
                try:
                    leftover = _logged_move(log, main, dst, lambda: _move_dir(main, dst, report, stop))
                except Stopped:
                    stopped = True
                    if new_person:  # don't leave an empty person behind
                        try:
                            g.dst_dir.rmdir()
                        except OSError:
                            pass
                    break
                except OSError as e:
                    errors.append(f"failed: {main}: {e}")
                    continue
                if leftover:
                    errors.append(leftover)
                count, ok = 1, True
            else:
                pairs = [(src, g.dst_dir / name) for src, name in zip(g.files, names)]
                count, ok = _move_pair(log, pairs[1:] + pairs[:1], report, errors)
            moved += count
            if ok:
                done.append(i)
    finally:
        log.close()
    if progress is not None and not stopped:
        progress(n, n, "")
    return moved, errors, done


def _read_log(log_path: Path) -> list[str]:
    # split on "\n" only: str.splitlines() also breaks on U+0085/U+2028/U+2029
    text = log_path.read_bytes().decode("utf-8", errors="replace")  # a crash may cut the last line
    lines = [ln.rstrip("\r") for ln in text.split("\n")]
    return [ln for ln in lines if ln.strip()]


def _parse(line: str) -> tuple[Path, Path] | None:
    """(src, dst) of a log line, or None if it is damaged."""
    try:
        e = json.loads(line)
        return Path(e["src"]), Path(e["dst"])
    except (ValueError, KeyError, TypeError):
        return None


def _write_log(log_path: Path, lines: list[str]) -> None:
    atomic_write_text(log_path, "".join(ln + "\n" for ln in lines))


def has_entries(log_path: Path) -> bool:
    return log_path.exists() and bool(_read_log(log_path))


def retire_log(log_path: Path) -> None:
    """Mark a log as finished, so undo continues with the one before it."""
    log_path.rename(log_path.with_name(log_path.name[: -len(".jsonl")] + UNDONE_SUFFIX))


def _undo_one(src: Path, dst: Path, report: Callable[[str], None] | None, stop: Stop | None) -> str | None:
    src.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_dir():
        return _move_dir(dst, src, report, stop)
    return _move_file(dst, src, report)


def undo(
    log_path: Path, progress: Progress | None = None, retire: bool = True, stop: Stop | None = None,
) -> tuple[int, list[str]]:
    """Move the logged entries back, newest first. Returns (entries restored, errors).
    Entries that could not be restored stay in the log; without any, the log is retired
    (with `retire` False it is left empty and the caller retires it). Once `stop` returns True
    the remaining entries stay moved and logged, and the last error starts with STOPPED."""
    restored, errors = 0, []
    lines = _read_log(log_path)
    cut_off = not log_path.read_bytes().endswith(b"\n")  # a crash while the last line was written
    resolved: set[int] = set()
    n, untried = len(lines), 0
    try:
        for k, idx in enumerate(range(n - 1, -1, -1)):
            if stop is not None and stop():
                untried = n - k
                break
            entry = _parse(lines[idx])
            if entry is None:
                if idx == n - 1 and cut_off:
                    resolved.add(idx)  # its move never started
                else:
                    errors.append(f"unreadable line {idx + 1} in {log_path}")
                continue
            src, dst = entry
            report = None if progress is None else (lambda text, k=k: progress(k, n, text))
            if report is not None:
                report(dst.name)
            if not os.path.lexists(dst):
                if os.path.lexists(src):
                    resolved.add(idx)  # already back (interrupted undo) or never moved
                else:
                    errors.append(f"missing: {dst}")
                continue
            if os.path.lexists(src):
                errors.append(f"occupied: {src}")
                continue
            try:
                leftover = _undo_one(src, dst, report, stop)
            except Stopped:
                untried = n - k
                break
            except OSError as ex:
                errors.append(f"failed: {dst}: {ex}")
                continue
            resolved.add(idx)
            restored += 1
            if leftover:
                errors.append(leftover)
            try:
                dst.parent.rmdir()  # only succeeds when empty
            except OSError:
                pass
    finally:  # also when interrupted: what was restored must not be tried again
        left = [ln for idx, ln in enumerate(lines) if idx not in resolved]
        if not left and retire:
            retire_log(log_path)
        elif resolved:
            _write_log(log_path, left)
    if untried:
        errors.append(f"{STOPPED}{untried} entries are still moved, run undo again to restore them")
    elif progress is not None:
        progress(n, n, "")
    return restored, errors


def path_key(path) -> str:
    return os.path.normcase(str(Path(path)))


def logged_sources(state_dir: Path) -> set[str]:
    """path_key of the sources of all entries that can still be undone."""
    return set().union(*map(pending_sources, _active_logs(state_dir)))


def pending_sources(log_path: Path) -> set[str]:
    """path_key of the sources of the entries still in a log (empty if the log was retired)."""
    if not log_path.exists():
        return set()
    return {path_key(e[0]) for e in map(_parse, _read_log(log_path)) if e}


def placed_by(log_path: Path, plan_id: str = "") -> dict[str, Path]:
    """path_key of a source -> where the log says it went, for what is really there.
    With `plan_id`, only what was moved for that plan."""
    out = {}
    if not log_path.exists():
        return out
    for line in _read_log(log_path):
        entry = _parse(line)
        if entry and os.path.lexists(entry[1]) and (not plan_id or json.loads(line).get("plan") == plan_id):
            out[path_key(entry[0])] = entry[1]
    return out


def resume(groups: list[MoveGroup], state_dir: Path, plan_id: str) -> tuple[
        dict[int, tuple[Path, Path]], set[int], list[str]]:
    """Clean up after an interrupted apply of the same plan. Returns
    - the groups that were already moved: index -> (destination, moves log),
    - the groups that can't be moved now because their sheet is stuck at the destination,
    - messages."""
    placed: dict[str, tuple[Path, Path]] = {}
    for log in _active_logs(state_dir) if plan_id else ():
        placed.update({src: (dst, log) for src, dst in placed_by(log, plan_id).items()})
    done: dict[int, tuple[Path, Path]] = {}
    blocked: set[int] = set()
    messages: list[str] = []
    for i, g in enumerate(groups if placed else ()):
        main = g.files[0]
        hit = placed.get(path_key(main))
        if hit is not None:
            done[i] = hit
            if os.path.lexists(main):  # the copy is complete, deleting the source was cut short
                messages.append(f"{LEFTOVER}already copied to {hit[0]}, but there still is {main} "
                                "- check what is left there and delete it manually")
            elif hit[0].parent.name.casefold() != g.dst_dir.name.casefold():
                messages.append(f"{LEFTOVER}{main} had already been moved to {hit[0]} "
                                f"when it was assigned to {g.dst_dir.name}")
            continue
        # Derive the timing path independently of existence. An interrupted
        # move may have moved both sidecars before moving the video itself.
        timing = _timing_path(g)
        companions = g.files[1:] + ((timing,) if timing else ())
        for sheet in companions:
            hit = placed.get(path_key(sheet))
            if hit is None:
                continue
            try:
                if not os.path.lexists(sheet):
                    if leftover := _move_file(hit[0], sheet):
                        messages.append(leftover)
                elif filecmp.cmp(hit[0], sheet, shallow=False):
                    _unlink(hit[0])  # an identical copy
            except OSError as e:
                messages.append(f"failed: {main}: could not take back its sheet {hit[0]}: {e}")
                blocked.add(i)
    return done, blocked, messages


def _active_logs(state_dir: Path) -> list[Path]:
    return sorted(p for p in state_dir.glob("moves-*.jsonl") if not p.name.endswith(UNDONE_SUFFIX))


def latest_log(state_dir: Path) -> Path | None:
    logs = _active_logs(state_dir)
    return logs[-1] if logs else None


@dataclass(frozen=True)
class LogChange:
    path: Path
    before: list[str]
    after: list[str]
    entries: int

    def write(self) -> None:
        _write_log(self.path, self.after)

    def revert(self) -> None:
        _write_log(self.path, self.before)


def retargeted_logs(state_dir: Path, old_dir: Path, new_name: str) -> list[LogChange]:
    """The active logs that mention person folder `old_dir`, with it renamed to `new_name`
    (nothing is written yet)."""
    def key(p: Path) -> str:
        return os.path.normcase(str(p.resolve()))

    old_key = key(old_dir)
    changes = []
    for log in _active_logs(state_dir):
        before = _read_log(log)
        after, changed = list(before), 0
        for k, line in enumerate(before):
            entry = _parse(line)
            if entry is None or key(entry[1].parent) != old_key:
                continue
            new_dst = entry[1].parent.with_name(new_name) / entry[1].name
            after[k] = json.dumps({**json.loads(line), "dst": str(new_dst)}, ensure_ascii=False)
            changed += 1
        if changed:
            changes.append(LogChange(log, before, after, changed))
    return changes


def retarget_logs(state_dir: Path, old_dir: Path, new_name: str) -> int:
    """After renaming person folder `old_dir`, point active logs at the new folder so undo finds the files."""
    changes = retargeted_logs(state_dir, old_dir, new_name)
    for change in changes:
        change.write()
    return sum(change.entries for change in changes)
