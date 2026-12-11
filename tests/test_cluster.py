import numpy as np

from facesort.cluster import build_tracks, cluster_within, normalize
from helpers import identities, samples


def test_normalize_unit_rows():
    x = normalize(np.array([[3.0, 4.0], [0.0, 2.0]]))
    assert np.allclose(np.linalg.norm(x, axis=1), 1.0)


def test_cluster_within_separates_two_people():
    a, b = identities(2)
    emb = np.vstack([samples(a, 10, seed=1), samples(b, 6, seed=2)])
    labels = cluster_within(emb, 0.35)
    assert len(set(labels[:10])) == 1
    assert len(set(labels[10:])) == 1
    assert labels[0] != labels[10]


def test_cluster_within_trivial_sizes():
    assert len(cluster_within(np.zeros((0, 512)), 0.35)) == 0
    assert list(cluster_within(samples(identities(1)[0], 1), 0.35)) == [0]


def test_build_tracks_drops_small_and_sorts():
    emb = samples(identities(1)[0], 9)
    labels = np.array([0] * 5 + [1] * 2 + [2] * 2)
    tracks = build_tracks(7, emb, labels, min_faces=3)
    assert [t.count for t in tracks] == [5]
    assert tracks[0].video_idx == 7
    assert tracks[0].face_idx == [0, 1, 2, 3, 4]
    assert np.allclose(tracks[0].vec_sum, emb[:5].sum(axis=0), atol=1e-5)


def test_build_tracks_keeps_largest_when_all_small():
    emb = samples(identities(1)[0], 3)
    tracks = build_tracks(0, emb, np.array([0, 0, 1]), min_faces=3)
    assert [t.count for t in tracks] == [2]
