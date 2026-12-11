from __future__ import annotations

import cv2
import numpy as np


def distance2bbox(points: np.ndarray, distance: np.ndarray) -> np.ndarray:
    return np.stack(
        [points[:, 0] - distance[:, 0], points[:, 1] - distance[:, 1],
         points[:, 0] + distance[:, 2], points[:, 1] + distance[:, 3]],
        axis=-1,
    )


def distance2kps(points: np.ndarray, distance: np.ndarray) -> np.ndarray:
    preds = []
    for i in range(0, distance.shape[1], 2):
        preds.append(points[:, 0] + distance[:, i])
        preds.append(points[:, 1] + distance[:, i + 1])
    return np.stack(preds, axis=-1)


def nms(dets: np.ndarray, thresh: float) -> list[int]:
    x1, y1, x2, y2, scores = (dets[:, i] for i in range(5))
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1 + 1) * np.maximum(0.0, yy2 - yy1 + 1)
        ovr = inter / (areas[i] + areas[order[1:]] - inter)
        order = order[np.where(ovr <= thresh)[0] + 1]
    return keep


class SCRFD:
    """SCRFD face detector (insightface det_10g.onnx) with 5-point keypoints."""

    def __init__(self, session, input_size: int = 640, nms_thresh: float = 0.4):
        self.session = session
        self.input_name = session.get_inputs()[0].name
        self.output_names = [o.name for o in session.get_outputs()]
        n = len(self.output_names)
        if n == 9:
            self.fmc, self.strides, self.num_anchors = 3, [8, 16, 32], 2
        elif n == 15:
            self.fmc, self.strides, self.num_anchors = 5, [8, 16, 32, 64, 128], 1
        else:
            raise ValueError(f"unsupported SCRFD model with {n} outputs (need keypoints)")
        self.input_size = input_size
        self.nms_thresh = nms_thresh
        self._centers: dict[tuple[int, int], np.ndarray] = {}

    def _anchor_centers(self, side: int, stride: int) -> np.ndarray:
        key = (side, stride)
        if key not in self._centers:
            c = np.stack(np.mgrid[:side, :side][::-1], axis=-1).astype(np.float32)
            c = (c * stride).reshape(-1, 2)
            if self.num_anchors > 1:
                c = np.stack([c] * self.num_anchors, axis=1).reshape(-1, 2)
            self._centers[key] = c
        return self._centers[key]

    def detect(self, img: np.ndarray, threshold: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
        """Returns dets (N,5: x1,y1,x2,y2,score) and kps (N,5,2) in img coords."""
        size = self.input_size
        h, w = img.shape[:2]
        scale = size / max(h, w)
        nh, nw = max(1, int(h * scale)), max(1, int(w * scale))
        canvas = np.zeros((size, size, 3), np.uint8)
        canvas[:nh, :nw] = cv2.resize(img, (nw, nh))
        blob = cv2.dnn.blobFromImage(canvas, 1.0 / 128.0, (size, size), (127.5, 127.5, 127.5), swapRB=True)
        outs = self.session.run(self.output_names, {self.input_name: blob})
        outs = [o[0] if o.ndim == 3 else o for o in outs]
        scores_l, boxes_l, kps_l = [], [], []
        for idx, stride in enumerate(self.strides):
            scores = outs[idx].reshape(-1)
            centers = self._anchor_centers(size // stride, stride)
            pos = np.where(scores >= threshold)[0]
            scores_l.append(scores[pos])
            boxes_l.append(distance2bbox(centers, outs[idx + self.fmc] * stride)[pos])
            kps = distance2kps(centers, outs[idx + 2 * self.fmc] * stride).reshape(-1, 5, 2)
            kps_l.append(kps[pos])
        scores = np.concatenate(scores_l)
        if scores.size == 0:
            return np.zeros((0, 5), np.float32), np.zeros((0, 5, 2), np.float32)
        dets = np.hstack([np.concatenate(boxes_l) / scale, scores[:, None]]).astype(np.float32)
        keep = nms(dets, self.nms_thresh)
        kps = (np.concatenate(kps_l) / scale).astype(np.float32)
        return dets[keep], kps[keep]
