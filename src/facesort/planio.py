from __future__ import annotations

import base64
import json
from pathlib import Path

from facesort.fsutil import atomic_write_text
from facesort.pipeline import PlanResult, Unit

PLAN_VERSION = 2


class OldPlanFormat(ValueError):
    """plan.json was written by an older version (before units); analyze again."""


def _unit_dict(u: Unit) -> dict:
    return {
        "kind": u.kind,
        "path": str(u.path),
        "sheet": str(u.sheet) if u.sheet else None,
        "person": u.person,
        "auto_person": u.auto_person,
        "confidence": None if u.confidence is None else round(u.confidence, 4),
        "votes": dict(u.votes),
        "others": list(u.others),
        "crops": [base64.b64encode(c).decode() for c in u.crops],
        "videos": [{"path": str(a.item.video), "person": a.person} for a in u.videos],
    }


def write_plan(path: Path, result: PlanResult, input_root: Path, output_root: Path, plan_id: str = "",
               files: dict[str, tuple[int, int]] | None = None) -> None:
    """`plan_id` ties the plan to its analysis data and to the moves made for it; `files` tells
    size and mtime_ns of the analyzed videos, to notice when one is replaced before it is moved."""
    data = {
        "version": PLAN_VERSION,
        **({"id": plan_id} if plan_id else {}),
        "input_root": str(input_root.resolve()),
        "output_root": str(output_root.resolve()),
        **({"files": files} if files else {}),
        "units": [_unit_dict(u) for u in result.units],
    }
    write_plan_data(path, data)


def write_plan_data(path: Path, data: dict) -> None:
    atomic_write_text(path, json.dumps(data, ensure_ascii=False, indent=2))


def read_plan(path: Path) -> dict:
    """Raises ValueError for plans written before the unit format (v1)."""
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict) or data.get("version") != PLAN_VERSION:
        raise OldPlanFormat("old plan format, run analysis again")
    return data
