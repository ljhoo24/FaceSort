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


from facesort.cluster import Track, merge_across, nearest_other_sim


def track(video_idx, emb):
    return Track(video_idx, list(range(len(emb))), np.asarray(emb, np.float64).sum(axis=0))


def test_merge_across_groups_same_person():
    a, b = identities(2)
    tracks = [track(0, samples(a, 8, seed=1)), track(1, samples(a, 8, seed=2)), track(2, samples(b, 8, seed=3))]
    labels = merge_across(tracks, 0.5)
    assert labels[0] == labels[1] != labels[2]


def test_merge_across_never_merges_same_video():
    a = identities(1)[0]
    tracks = [track(0, samples(a, 8, seed=1)), track(0, samples(a, 8, seed=2)), track(1, samples(a, 8, seed=3))]
    labels = merge_across(tracks, 0.5)
    assert labels[0] != labels[1]
    assert len(set(labels)) == 2


def test_merge_across_empty():
    assert len(merge_across([], 0.5)) == 0


def test_nearest_other_sim():
    c = normalize(np.array([[1.0, 0.0], [0.6, 0.8], [0.0, 1.0]]))
    assert np.allclose(nearest_other_sim(c), [0.6, 0.8, 0.8])
    assert list(nearest_other_sim(c[:1])) == [-1.0]
