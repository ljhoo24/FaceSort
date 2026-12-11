import numpy as np
import pytest

from facesort.gallery import Gallery
from helpers import identities


def test_load_missing_is_empty(tmp_path):
    g = Gallery.load(tmp_path / "none.npz")
    assert g.names == [] and g.sums.shape[0] == 0


def test_roundtrip_korean(tmp_path):
    a = identities(1)[0]
    Gallery(["홍길동"], a[None] * 3).save(tmp_path / "g.npz")
    g = Gallery.load(tmp_path / "g.npz")
    assert g.names == ["홍길동"]
    assert np.allclose(g.sums[0], a * 3)


def test_new_names_ordered_by_size():
    a, b = identities(2)
    names, matched = Gallery().assign_names(np.stack([a, b]), [1, 5], 0.5)
    assert names == ["Person_0002", "Person_0001"]
    assert matched == [False, False]


def test_existing_person_reused_and_numbering_continues():
    a, b = identities(2)
    g = Gallery(["Person_0004"], a[None] * 2)
    names, matched = g.assign_names(np.stack([b, a]), [3, 1], 0.5, taken={"Person_0007", "홍길동"})
    assert names == ["Person_0008", "Person_0004"]
    assert matched == [False, True]


def test_one_to_one_matching():
    a = identities(1)[0]
    names, matched = Gallery(["X"], a[None]).assign_names(np.stack([a, a]), [2, 1], 0.5)
    assert sorted(names) == ["Person_0001", "X"]


def test_merged_and_rename():
    a, b = identities(2)
    g = Gallery(["P"], a[None]).merged({"P": a, "Q": b})
    assert g.names == ["P", "Q"]
    assert np.allclose(g.sums[0], 2 * a)
    g.rename("P", "홍길동")
    assert g.names == ["홍길동", "Q"]
    with pytest.raises(ValueError):
        g.rename("Q", "홍길동")


def test_numbering_is_case_insensitive():
    a = identities(1)[0]
    names, _ = Gallery().assign_names(a[None], [1], 0.5, taken={"person_0001"})
    assert names == ["Person_0002"]
