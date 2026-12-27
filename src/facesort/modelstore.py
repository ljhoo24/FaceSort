from __future__ import annotations

import os
import shutil
import tempfile
import urllib.request
import zipfile
from collections.abc import Callable
from pathlib import Path

MODEL_URL = "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip"
DET_FILE = "det_10g.onnx"
REC_FILE = "w600k_r50.onnx"


_TIMEOUT_S = 30
_CHUNK = 1 << 20


def default_model_dir() -> Path:
    env = os.environ.get("FACESORT_MODEL_DIR")
    return Path(env) if env else Path.home() / ".facesort" / "models" / "buffalo_l"


def ensure_models(
    model_dir: Path | None = None,
    url: str = MODEL_URL,
    progress: Callable[[str], None] = print,
    check: Callable[[], None] | None = None,
    on_bytes: Callable[[int, int], None] | None = None,
) -> tuple[Path, Path]:
    """Return (detector, recognizer) ONNX paths, downloading buffalo_l once.
    `check` is called between chunks and may raise to abort the download; `on_bytes` gets the
    bytes downloaded so far and in total (0 if unknown)."""
    d = model_dir or default_model_dir()
    det, rec = d / DET_FILE, d / REC_FILE
    if det.exists() and rec.exists():
        return det, rec
    d.mkdir(parents=True, exist_ok=True)
    progress(f"downloading face models (~280MB) to {d}")
    # own folder: `d` may be shared, so nothing else in it is ever touched
    tmp = Path(tempfile.mkdtemp(prefix=".facesort-download-", dir=d))
    try:
        part = tmp / "buffalo_l.zip"
        with urllib.request.urlopen(url, timeout=_TIMEOUT_S) as r, open(part, "wb") as f:
            size = r.headers.get("Content-Length") or ""
            done, total = 0, int(size) if size.isdigit() else 0
            while chunk := r.read(_CHUNK):
                f.write(chunk)
                done += len(chunk)
                if check is not None:
                    check()
                if on_bytes is not None:
                    on_bytes(done, total)
        if total and done != total:
            raise OSError(f"the model download was cut off ({done} of {total} bytes), try again")
        with zipfile.ZipFile(part) as z:
            for name in z.namelist():
                base = name.rsplit("/", 1)[-1]
                if base in (DET_FILE, REC_FILE):
                    with z.open(name) as src, open(tmp / base, "wb") as dst:
                        shutil.copyfileobj(src, dst)
                    os.replace(tmp / base, d / base)  # publish only complete files
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    if not (det.exists() and rec.exists()):
        raise RuntimeError(f"{DET_FILE}/{REC_FILE} not found in {url}")
    return det, rec
