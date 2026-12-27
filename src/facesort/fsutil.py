"""Small filesystem helpers: atomic writes, a lock file and directory-link detection."""
from __future__ import annotations

import contextlib
import errno
import os
import stat
import tempfile
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import BinaryIO

_REPLACE_TRIES = 5


def _replace(tmp: Path, path: Path) -> None:
    """os.replace, retried briefly: a virus scanner or indexer may hold the old file open."""
    for i in range(_REPLACE_TRIES):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if i == _REPLACE_TRIES - 1:
                raise
            time.sleep(0.05 * (i + 1))


def atomic_write(path: Path, write: Callable[[BinaryIO], object]) -> None:
    """Fill a temporary sibling through `write(file)`, then put it in place of `path` in one step,
    so a crash or a full disk never leaves `path` truncated."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")  # never an existing file
    tmp = Path(name)
    try:
        with open(fd, "wb") as f:
            write(f)
            f.flush()
            os.fsync(f.fileno())
        _replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise


def atomic_write_text(path: Path, text: str) -> None:
    atomic_write(path, lambda f: f.write(text.encode("utf-8")))


class Busy(OSError):
    """Another process (or thread) holds the lock."""


if os.name == "nt":
    import msvcrt

    def _try_lock(f: BinaryIO) -> None:
        f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)

    def _unlock(f: BinaryIO) -> None:
        f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
else:
    import fcntl

    def _try_lock(f: BinaryIO) -> None:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def _unlock(f: BinaryIO) -> None:
        fcntl.flock(f, fcntl.LOCK_UN)

_LOCK_HELD = {errno.EACCES, errno.EAGAIN, errno.EDEADLK, getattr(errno, "EDEADLOCK", errno.EDEADLK)}


@contextlib.contextmanager
def lock_file(path: Path, wait_s: float = 1.0) -> Iterator[None]:
    """Hold an exclusive lock on `path` (created if needed; its folder must exist). Raises Busy if
    somebody else still has it after `wait_s`. The system releases it when the process ends, so a
    crash never leaves it locked. Not reentrant. Drives that don't support locks are used without."""
    with open(path, "a+b") as f:
        deadline, held = time.monotonic() + wait_s, False
        while not held:
            try:
                _try_lock(f)
                held = True
            except OSError as e:
                if e.errno not in _LOCK_HELD:
                    break
                if time.monotonic() >= deadline:
                    raise Busy(errno.EAGAIN, "in use by another FaceSort window or command", str(path)) from e
                time.sleep(0.05)
        try:
            yield
        finally:
            if held:
                with contextlib.suppress(OSError):  # closing the file releases it anyway
                    _unlock(f)


def is_dir_link(path) -> bool:
    """True for a symlink or NTFS junction to a directory. Other reparse points (such as
    OneDrive placeholders) are ordinary folders."""
    try:
        st = os.lstat(path)
    except OSError:
        return False
    if stat.S_ISLNK(st.st_mode):
        return os.path.isdir(path)
    return getattr(st, "st_reparse_tag", 0) == getattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", -1)


def same_path(a: Path, b: Path) -> bool:
    def key(p: Path) -> str:
        try:
            p = Path(p).resolve()
        except OSError:
            p = Path(os.path.abspath(p))
        return os.path.normcase(str(p))

    return key(a) == key(b)
