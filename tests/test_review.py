import base64

import pytest

from facesort.pipeline import NOFACE, UNSURE
from facesort.review import ReviewModel


def _plan(tmp_path):
    def v(n, person, others=(), crops=()):
        return {"video": str(tmp_path / "in" / f"{n}.mp4"), "sheet": None, "person": person,
                "others": list(others), "crops": [base64.b64encode(c).decode() for c in crops]}
    return {
        "version": 1, "input_root": str(tmp_path / "in"), "output_root": str(tmp_path / "out"),
        "videos": [
            v("a", "Person_0010", ["Person_0002?"], [b"x1", b"x2"]),
            v("b", "Person_0002", ["Person_0010"]),
            v("c", UNSURE), v("d", NOFACE), v("e", "Person_0002"),
        ],
    }


def test_load_and_persons(tmp_path):
    m = ReviewModel(_plan(tmp_path), known={"person_0002"})
    assert m.entries[0].crops == [b"x1", b"x2"]
    rows = m.persons()
    assert [r.name for r in rows] == ["Person_0002", "Person_0010", UNSURE, NOFACE]
    assert rows[0].count == 2 and rows[0].known and not rows[1].known
    assert rows[2].special
    assert m.counts() == {"people": 2, "unsure": 1, "noface": 1, "videos": 5}
    assert m.videos_of("Person_0002") == [1, 4]


def test_old_plan_without_crops(tmp_path):
    p = _plan(tmp_path)
    for v in p["videos"]:
        v.pop("crops")
    assert ReviewModel(p).entries[0].crops == []


def test_move_merge_validation(tmp_path):
    m = ReviewModel(_plan(tmp_path))
    assert not m.dirty
    m.move([2], "Alice")
    assert m.dirty and m.entries[2].person == "Alice"
    m.move([0], UNSURE)
    with pytest.raises(ValueError):
        m.move([0], "a/b")
    with pytest.raises(ValueError):
        m.merge("Alice", "Alice")
    with pytest.raises(ValueError):
        m.merge(UNSURE, "Alice")
    m.merge("Person_0002", "Alice")
    assert m.videos_of("Alice") == [1, 2, 4]


def test_rename_updates_others(tmp_path):
    m = ReviewModel(_plan(tmp_path))
    m.rename("Person_0002", "Bob")
    assert m.entries[0].others == ["Bob?"]
    m.rename("Person_0010", "Carol")
    assert m.entries[1].others == ["Carol"]
    with pytest.raises(ValueError):
        m.rename("Bob", "carol")
    with pytest.raises(ValueError):
        m.rename("Bob", UNSURE)
    with pytest.raises(ValueError):
        m.rename(UNSURE, "X")


def test_next_person_name(tmp_path):
    m = ReviewModel(_plan(tmp_path), known={"PERSON_0050"})
    assert m.next_person_name() == "Person_0051"
    assert ReviewModel(_plan(tmp_path)).next_person_name() == "Person_0011"


def test_to_plan_roundtrip(tmp_path):
    p = _plan(tmp_path)
    m = ReviewModel(p)
    assert m.to_plan() == p
    m.move([2], "Alice")
    m2 = ReviewModel(m.to_plan())
    assert [e.person for e in m2.entries] == [e.person for e in m.entries]
    assert [e.crops for e in m2.entries] == [e.crops for e in m.entries]


def test_rename_replaces_known(tmp_path):
    m = ReviewModel(_plan(tmp_path), known={"person_0002"})
    m.rename("Person_0002", "Bob")
    assert m.known == {"Bob"}
    assert [r.known for r in m.persons() if r.name == "Bob"] == [True]


def test_merge_remaps_others(tmp_path):
    p = _plan(tmp_path)
    p["videos"][0]["others"] = ["Person_0002?", "Person_0002", "Person_0010?"]
    m = ReviewModel(p)
    m.merge("Person_0002", "Person_0010")
    assert m.entries[0].others == []
    assert m.entries[1].others == []


def test_move_canonicalizes_case(tmp_path):
    m = ReviewModel(_plan(tmp_path), known={"Zed"})
    m.move([2], "person_0010")
    assert m.entries[2].person == "Person_0010"
    m.move([3], "zed")
    assert m.entries[3].person == "Zed"
    m.merge("Person_0002", "PERSON_0010")
    assert m.videos_of("Person_0010") == [0, 1, 2, 4]
