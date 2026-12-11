import numpy as np

from facesort.align import ARCFACE_DST, estimate_yaw, norm_crop, similarity_transform


def test_similarity_transform_recovers_known():
    th, s, t = np.deg2rad(20), 1.7, np.array([5.0, -3.0])
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    src = np.random.default_rng(0).normal(size=(5, 2)) * 30
    dst = (s * (R @ src.T)).T + t
    M = similarity_transform(src, dst)
    assert np.allclose(M[:, :2], s * R, atol=1e-6)
    assert np.allclose(M[:, 2], t, atol=1e-6)


def test_norm_crop_identity_keeps_pixels():
    img = np.random.default_rng(1).integers(0, 255, (112, 112, 3), dtype=np.uint8)
    crop = norm_crop(img, ARCFACE_DST.copy())
    assert crop.shape == (112, 112, 3)
    assert np.abs(crop.astype(int) - img.astype(int)).mean() < 1.0


def test_estimate_yaw_frontal_and_turned():
    frontal = ARCFACE_DST.copy()
    assert abs(estimate_yaw(frontal)) < 5
    turned = frontal.copy()
    turned[2, 0] = turned[1, 0] - 1.0  # nose almost at right eye
    assert abs(estimate_yaw(turned)) > 45
    collapsed = frontal.copy()
    collapsed[1, 0] = collapsed[0, 0]  # eyes overlap: profile
    assert abs(estimate_yaw(collapsed)) == 90.0


def test_estimate_yaw_ignores_in_plane_roll():
    th = np.deg2rad(45)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    rolled = (R @ (ARCFACE_DST - ARCFACE_DST.mean(0)).T).T
    assert abs(estimate_yaw(rolled)) < 5
