from __future__ import annotations

import base64
import json
from pathlib import Path

from facesort.pipeline import PlanResult


def write_plan(path: Path, result: PlanResult, input_root: Path, output_root: Path) -> None:
    data = {
        "version": 1,
        "input_root": str(input_root.resolve()),
        "output_root": str(output_root.resolve()),
        "videos": [
            {
                "video": str(a.item.video),
                "sheet": str(a.item.sheet) if a.item.sheet else None,
                "person": a.person,
                "others": a.others,
                "crops": [base64.b64encode(c).decode() for c in a.crops],
            }
            for a in result.assignments
        ],
    }
    write_plan_data(path, data)


def write_plan_data(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def read_plan(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))
