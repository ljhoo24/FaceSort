import numpy as np

from facesort.detector import SCRFD, distance2bbox, nms


class _IO:
    def __init__(self, name):
        self.name = name
        self.shape = ["None", 3, "?", "?"]


class FakeSession:
    """Mimics det_10g outputs for a 640 input: one hit at stride-8 anchor 0."""

    def get_inputs(self):
        return [_IO("input.1")]

    def get_outputs(self):
        return [_IO(f"o{i}") for i in range(9)]

    def run(self, names, feeds):
        blob = feeds["input.1"]
        assert blob.shape == (1, 3, 640, 640)
        outs = []
        for kind in ("score", "bbox", "kps"):
            for stride in (8, 16, 32):
                n = (640 // stride) ** 2 * 2
                width = {"score": 1, "bbox": 4, "kps": 10}[kind]
                a = np.zeros((n, width), np.float32)
                if stride == 8 and kind == "score":
                    a[0, 0] = 0.9
                if stride == 8 and kind == "bbox":
                    a[0] = [1, 1, 2, 2]
                outs.append(a)
        return outs


def test_distance2bbox():
    b = distance2bbox(np.array([[10.0, 20.0]]), np.array([[1.0, 2.0, 3.0, 4.0]]))
    assert np.allclose(b, [[9, 18, 13, 24]])


def test_nms_drops_overlap():
    dets = np.array([[0, 0, 10, 10, 0.9], [1, 1, 11, 11, 0.8], [50, 50, 60, 60, 0.7]], np.float32)
    assert nms(dets, 0.4) == [0, 2]


def test_scrfd_decode_and_rescale():
    det = SCRFD(FakeSession(), input_size=640)
    img = np.zeros((1280, 640, 3), np.uint8)  # scale 0.5 -> coords doubled
    dets, kps = det.detect(img, 0.5)
    assert dets.shape == (1, 5) and kps.shape == (1, 5, 2)
    assert np.allclose(dets[0, :4], [-16, -16, 32, 32])
    assert np.isclose(dets[0, 4], 0.9)


def test_scrfd_no_hits():
    det = SCRFD(FakeSession(), input_size=640)
    dets, kps = det.detect(np.zeros((100, 100, 3), np.uint8), 0.95)
    assert dets.shape == (0, 5) and kps.shape == (0, 5, 2)
