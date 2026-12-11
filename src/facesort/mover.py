from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path

UNDONE_SUFFIX = ".undone.jsonl"


@dataclass(frozen=True)
class MoveGroup:
    files: tuple[Path, ...]   # video first, then its sheet
    dst_dir: Path


_INVALID_CHARS = set('<>:"|?*/\\')


def _safe_person(out: Path, person) -> bool:
    if not isinstance(person, str) or person in ("", ".", ".."):
        return False
    if any(c in _INVALID_CHARS or ord(c) < 32 for c in person):
        return False
    try:
        return (out / person).resolve().parent == out.resolve()
    except (OSError, ValueError):
        return False


def groups_from_plan(plan: dict) -> list[MoveGroup]:
    out = Path(plan["output_root"])
    bad = sorted({repr(v["person"]) for v in plan["videos"] if not _safe_person(out, v["person"])})
    if bad:
        raise ValueError("unsafe person name(s) in plan: " + ", ".join(bad))
    groups = []
    for v in plan["videos"]:
        files = [Path(v["video"])] + ([Path(v["sheet"])] if v.get("sheet") else [])
        groups.append(MoveGroup(tuple(files), out / v["person"]))
    return groups


def _target_names(files: tuple[Path, ...], new_stem: str) -> list[str]:
    base = files[0].stem
    return [
        new_stem + f.name[len(base):] if f.name[:len(base)].lower() == base.lower() else f.name
        for f in files
    ]


def _free_names(group: MoveGroup) -> list[str]:
    """Same ' (k)' suffix for video and sheet so they stay paired."""
    base = group.files[0].stem
    k = 0
    while True:
        names = _target_names(group.files, base if k == 0 else f"{base} ({k})")
        if not any((group.dst_dir / n).exists() for n in names):
            return names
        k += 1


def apply_moves(groups: list[MoveGroup], log_path: Path) -> tuple[int, list[str]]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    moved, errors = 0, []
    with log_path.open("a", encoding="utf-8") as log:
        for g in groups:
            if not g.files[0].exists():
                errors.append(f"missing: {g.files[0]}")
                continue
            g.dst_dir.mkdir(parents=True, exist_ok=True)
            for src, name in zip(g.files, _free_names(g)):
                if not src.exists():
                    errors.append(f"missing: {src}")
                    continue
                dst = g.dst_dir / name
                shutil.move(str(src), str(dst))
                log.write(json.dumps({"src": str(src), "dst": str(dst)}, ensure_ascii=False) + "\n")
                log.flush()
                moved += 1
    return moved, errors


def undo(log_path: Path) -> tuple[int, list[str]]:
    restored, errors = 0, []
    # split on "\n" only: str.splitlines() also breaks on U+0085/U+2028/U+2029
    lines = [ln.rstrip("\r") for ln in log_path.read_text(encoding="utf-8").split("\n")]
    lines = [ln for ln in lines if ln.strip()]
    unresolved = []
    for line in reversed(lines):
        e = json.loads(line)
        src, dst = Path(e["src"]), Path(e["dst"])
        if not dst.exists():
            errors.append(f"missing: {dst}")
            unresolved.append(line)
            continue
        if src.exists():
            errors.append(f"occupied: {src}")
            unresolved.append(line)
            continue
        src.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(dst), str(src))
        restored += 1
        try:
            dst.parent.rmdir()  # only succeeds when empty
        except OSError:
            pass
    if unresolved:
        unresolved.reverse()  # back to original order
        with log_path.open("w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(unresolved) + "\n")
    else:
        log_path.rename(log_path.with_name(log_path.name[: -len(".jsonl")] + UNDONE_SUFFIX))
    return restored, errors


def latest_log(state_dir: Path) -> Path | None:
    logs = sorted(p for p in state_dir.glob("moves-*.jsonl") if not p.name.endswith(UNDONE_SUFFIX))
    return logs[-1] if logs else None
