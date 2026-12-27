from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from facesort.align import estimate_yaw, norm_crop
from facesort.detector import SCRFD
from facesort.modelstore import ensure_models
from facesort.models import FaceRecord
from facesort.quality import laplacian_var
from facesort.recognizer import ArcFace

DEFAULT_PROVIDERS = ["DmlExecutionProvider", "CPUExecutionProvider"]


class Analyzer(Protocol):
    def analyze(self, img: np.ndarray, source: str) -> list[FaceRecord]: ...


def make_session(path: Path, providers: list[str]):
    import onnxruntime as ort

    so = ort.SessionOptions()
    if "DmlExecutionProvider" in providers:
        # required by the DirectML provider
        so.enable_mem_pattern = False
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    available = ort.get_available_providers()
    chosen = [p for p in providers if p in available] or ["CPUExecutionProvider"]
    return ort.InferenceSession(str(path), sess_options=so, providers=chosen)


class OnnxFaceAnalyzer:
    """SCRFD detection + 5-point alignment + ArcFace embedding (buffalo_l)."""

    def __init__(
        self,
        det_size: int = 640,
        providers: list[str] | None = None,
        model_dir: Path | None = None,
        det_threshold: float = 0.5,
        log: Callable[[str], None] = print,
        check: Callable[[], None] | None = None,
        on_download: Callable[[int, int], None] | None = None,
    ):
        """`check` is called regularly while models download, it may raise to abort;
        `on_download` gets the bytes downloaded so far and in total (0 if unknown)."""
        providers = providers or DEFAULT_PROVIDERS
        det_path, rec_path = ensure_models(model_dir, progress=log, check=check, on_bytes=on_download)
        self.detector = SCRFD(make_session(det_path, providers), det_size)
        self.recognizer = ArcFace(make_session(rec_path, providers))
        self.det_threshold = det_threshold

    @property
    def providers(self) -> list[str]:
        return self.detector.session.get_providers()

    def analyze(self, img: np.ndarray, source: str) -> list[FaceRecord]:
        dets, kpss = self.detector.detect(img, self.det_threshold)
        if len(dets) == 0:
            return []
        crops = [norm_crop(img, k) for k in kpss]
        embs = self.recognizer.embed(crops)
        out = []
        for (x1, y1, x2, y2, score), kps, crop, emb in zip(dets, kpss, crops, embs):
            out.append(FaceRecord(
                source=source,
                embedding=emb,
                det_score=float(score),
                size=float(min(x2 - x1, y2 - y1)),
                yaw=estimate_yaw(kps),
                blur=laplacian_var(crop),
                crop_jpg=cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes(),
                center=(float(x1 + x2) / 2, float(y1 + y2) / 2),
            ))
        return out
