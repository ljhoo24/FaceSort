import base64

import pytest

from facesort.pipeline import NOFACE, UNSURE
from facesort.review import ReviewModel


def _b64(crops):
    return [base64.b64encode(c).decode() for c in crops]


def _video(tmp_path, n, person, others=(), crops=()):
    path = str(tmp_path / "in" / f"{n}.mp4")
    return {"kind": "video", "path": path, "sheet": None, "person": person, "auto_person": person,
            "confidence": None, "votes": {}, "others": list(others), "crops": _b64(crops),
            "videos": [{"path": path, "person": person}]}


def _folder(tmp_path, n, person, votes, videos, crops=()):
    folder = tmp_path / "in" / n
    total = sum(votes.values())
    return {"kind": "folder", "path": str(folder), "sheet": None, "person": person, "auto_person": person,
            "confidence": votes[person] / total if total else None, "votes": dict(votes),
            "others": [p for p in votes if p != person], "crops": _b64(crops),
            "videos": [{"path": str(folder / f"{v}.mp4"), "person": who} for v, who in videos]}


def _plan(tmp_path):
    return {
        "version": 2, "input_root": str(tmp_path / "in"), "output_root": str(tmp_path / "out"),
        "units": [
            _video(tmp_path, "a", "Person_0010", ["Person_0002?"], [b"x1", b"x2"]),
            _video(tmp_path, "b", "Person_0002", ["Person_0010"]),
            _video(tmp_path, "c", UNSURE), _video(tmp_path, "d", NOFACE),
            _folder(tmp_path, "F", "Person_0002", {"Person_0002": 40, "Person_0010": 8},
                    [("f1", "Person_0002"), ("f2", "Person_0002"), ("f3", "Person_0010")]),
        ],
    }


def test_load_and_persons(tmp_path):
    m = ReviewModel(_plan(tmp_path), known={"person_0002"})
    assert m.entries[0].crops == [b"x1", b"x2"]
    f = m.entries[4]
    assert f.is_folder and f.n_videos == 3 and f.auto_person == "Person_0002"
    assert f.confidence == pytest.approx(40 / 48) and f.votes == {"Person_0002": 40, "Person_0010": 8}
    assert f.videos[2] == (tmp_path / "in" / "F" / "f3.mp4", "Person_0010")
    rows = m.persons()
    assert [r.name for r in rows] == ["Person_0002", "Person_0010", UNSURE, NOFACE]
    assert rows[0].count == 2 and rows[0].videos == 4 and rows[0].known and not rows[1].known
    assert rows[2].special
    assert m.counts() == {"people": 2, "unsure": 1, "noface": 1, "units": 5, "folders": 1, "videos": 7}
    assert m.units_of("Person_0002") == [1, 4]


def test_unit_without_optional_fields(tmp_path):
    p = _plan(tmp_path)
    for u in p["units"]:
        for k in ("crops", "votes", "videos", "auto_person", "confidence"):
            u.pop(k)
    m = ReviewModel(p)
    assert m.entries[0].crops == [] and m.entries[4].votes == {}
    assert m.entries[4].auto_person == "Person_0002" and m.entries[4].n_videos == 0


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
    assert m.units_of("Alice") == [1, 2, 4]


def test_edits_keep_analysis_record(tmp_path):
    m = ReviewModel(_plan(tmp_path))
    m.move([4], "Person_0010")
    m.rename("Person_0010", "Carol")
    f = m.entries[4]
    assert f.person == "Carol"
    assert f.auto_person == "Person_0002"
    assert f.votes == {"Person_0002": 40, "Person_0010": 8}
    assert [who for _, who in f.videos] == ["Person_0002", "Person_0002", "Person_0010"]
    u = m.to_plan()["units"][4]
    assert u["person"] == "Carol" and u["auto_person"] == "Person_0002"


def test_rename_updates_others(tmp_path):
    m = ReviewModel(_plan(tmp_path))
    m.rename("Person_0002", "Bob")
    assert m.entries[0].others == ["Bob?"]
    m.rename("Person_0010", "Carol")
    assert m.entries[1].others == ["Carol"]
    assert m.entries[4].others == ["Carol"]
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
    m.move([2, 4], "Alice")
    m2 = ReviewModel(m.to_plan())
    assert [e.person for e in m2.entries] == [e.person for e in m.entries]
    assert [e.crops for e in m2.entries] == [e.crops for e in m.entries]
    assert m2.entries[4].videos == m.entries[4].videos


def test_rename_replaces_known(tmp_path):
    m = ReviewModel(_plan(tmp_path), known={"person_0002"})
    m.rename("Person_0002", "Bob")
    assert m.known == {"Bob"}
    assert [r.known for r in m.persons() if r.name == "Bob"] == [True]


def test_merge_remaps_others(tmp_path):
    p = _plan(tmp_path)
    p["units"][0]["others"] = ["Person_0002?", "Person_0002", "Person_0010?"]
    m = ReviewModel(p)
    m.merge("Person_0002", "Person_0010")
    assert m.entries[0].others == []
    assert m.entries[1].others == []
    assert m.entries[4].others == []


def test_move_canonicalizes_case(tmp_path):
    m = ReviewModel(_plan(tmp_path), known={"Zed"})
    m.move([2], "person_0010")
    assert m.entries[2].person == "Person_0010"
    m.move([3], "zed")
    assert m.entries[3].person == "Zed"
    m.merge("Person_0002", "PERSON_0010")
    assert m.units_of("Person_0010") == [0, 1, 2, 4]
