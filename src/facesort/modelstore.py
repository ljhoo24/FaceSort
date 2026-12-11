from __future__ import annotations

import os
import shutil
import urllib.request
import zipfile
from collections.abc import Callable
from pathlib import Path

MODEL_URL = "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip"
DET_FILE = "det_10g.onnx"
REC_FILE = "w600k_r50.onnx"


def default_model_dir() -> Path:
    env = os.environ.get("FACESORT_MODEL_DIR")
    return Path(env) if env else Path.home() / ".facesort" / "models" / "buffalo_l"


def ensure_models(
    model_dir: Path | None = None,
    url: str = MODEL_URL,
    progress: Callable[[str], None] = print,
) -> tuple[Path, Path]:
    """Return (detector, recognizer) ONNX paths, downloading buffalo_l once."""
    d = model_dir or default_model_dir()
    det, rec = d / DET_FILE, d / REC_FILE
    if det.exists() and rec.exists():
        return det, rec
    d.mkdir(parents=True, exist_ok=True)
    part = d / "buffalo_l.zip.part"
    progress(f"downloading face models (~280MB) to {d}")
    try:
        with urllib.request.urlopen(url) as r, open(part, "wb") as f:
            shutil.copyfileobj(r, f, 1 << 20)
        with zipfile.ZipFile(part) as z:
            for name in z.namelist():
                base = name.rsplit("/", 1)[-1]
                if base in (DET_FILE, REC_FILE):
                    tmp = d / (base + ".part")
                    with z.open(name) as src, open(tmp, "wb") as dst:
                        shutil.copyfileobj(src, dst)
                    os.replace(tmp, d / base)  # publish only complete files
    finally:
        for leftover in d.glob("*.part"):
            leftover.unlink(missing_ok=True)
        part.unlink(missing_ok=True)
    if not (det.exists() and rec.exists()):
        raise RuntimeError(f"{DET_FILE}/{REC_FILE} not found in {url}")
    return det, rec
