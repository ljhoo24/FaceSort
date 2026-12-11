from __future__ import annotations

import cv2
import numpy as np


class ArcFace:
    """ArcFace embedder (insightface w600k_r50.onnx), 112x112 aligned crops."""

    def __init__(self, session):
        self.session = session
        inp = session.get_inputs()[0]
        self.input_name = inp.name
        self.output_name = session.get_outputs()[0].name
        # DirectML fails (BatchNormalization, 0x80070057) on this model for batch > 1,
        # so only batch when running on the plain CPU provider.
        self.fixed_batch = isinstance(inp.shape[0], int) or session.get_providers()[0] != "CPUExecutionProvider"

    def _run(self, crops: list[np.ndarray]) -> np.ndarray:
        blob = cv2.dnn.blobFromImages(crops, 1.0 / 127.5, (112, 112), (127.5, 127.5, 127.5), swapRB=True)
        return self.session.run([self.output_name], {self.input_name: blob})[0]

    def embed(self, crops: list[np.ndarray]) -> np.ndarray:
        if not crops:
            return np.zeros((0, 512), np.float32)
        if self.fixed_batch:
            feats = np.vstack([self._run([c]) for c in crops])
        else:
            feats = self._run(crops)
        feats = feats / np.maximum(np.linalg.norm(feats, axis=1, keepdims=True), 1e-12)
        return feats.astype(np.float32)
