import numpy as np
import pytest

from facesort.config import Config
from facesort.quality import laplacian_var, passes
from helpers import face

CFG = Config()
EMB = np.zeros(512, np.float32)


def test_good_face_passes():
    assert passes(face(EMB), CFG)


@pytest.mark.parametrize("kw", [{"det": 0.5}, {"size": 30.0}, {"yaw": 75.0}, {"yaw": -75.0}, {"blur": 5.0}])
def test_bad_face_rejected(kw):
    assert not passes(face(EMB, **kw), CFG)


def test_sheet_uses_smaller_size_threshold():
    assert passes(face(EMB, source="sheet:0,0", size=45.0), CFG)
    assert not passes(face(EMB, source="frame:1.0", size=45.0), CFG)


def test_laplacian_var_flat_vs_checker():
    flat = np.full((112, 112, 3), 128, np.uint8)
    checker = (np.indices((112, 112)).sum(axis=0) % 2 * 255).astype(np.uint8)
    assert laplacian_var(flat) == 0.0
    assert laplacian_var(checker) > 1000.0
