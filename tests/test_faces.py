import numpy as np
import pytest


@pytest.mark.slow
def test_real_models_load_and_run():
    from facesort.faces import OnnxFaceAnalyzer

    an = OnnxFaceAnalyzer(providers=["CPUExecutionProvider"])
    assert an.analyze(np.zeros((480, 640, 3), np.uint8), "frame:0") == []
    emb = an.recognizer.embed([np.random.default_rng(0).integers(0, 255, (112, 112, 3), dtype=np.uint8)])
    assert emb.shape == (1, 512)
    assert abs(float(np.linalg.norm(emb[0])) - 1.0) < 1e-3
