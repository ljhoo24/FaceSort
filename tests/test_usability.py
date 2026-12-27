"""Stopping moves, taking back edits, units to check, sorting, download progress, fresh report."""
import threading

import pytest

pytest.importorskip("pytestqt")

from PySide6.QtWidgets import QMessageBox  # noqa: E402

from facesort import mover, service  # noqa: E402
from facesort.gui.review_widget import COL_CONF, COL_NAME, COL_PERSON  # noqa: E402
from facesort.modelstore import DET_FILE, REC_FILE, ensure_models  # noqa: E402
from facesort.mover import STOPPED, MoveGroup, apply_moves  # noqa: E402
from facesort.review import ReviewModel  # noqa: E402
from test_gui import _plan, review, window  # noqa: E402,F401 - fixtures
from test_modelstore import make_zip  # noqa: E402
from test_recovery import assert_same_gallery, gallery_of, moved_names, touch  # noqa: E402
from test_service import make_input, persons, run  # noqa: E402


# --- stopping ----------------------------------------------------------------

def cancel_at(event, entry):
    """A progress callback that asks to stop while entry number `entry` is being moved."""
    def progress(i, n, text):
        if i == entry:
            event.set()
    return progress


def test_stopped_apply_and_undo_can_be_continued(tmp_path):
    inp, out = make_input(tmp_path)
    run(inp, out)
    files, before = moved_names(inp), persons(out)

    cancel = threading.Event()
    r = service.apply_plan(out, progress=cancel_at(cancel, 1), cancel=cancel)
    assert r.stopped and not r.ok and r.errors == [] and r.failed == 2     # 4 units, 2 moved
    assert len(service.load_plan(out)["units"]) == 2
    learned = gallery_of(out)
    r = service.apply_plan(out, cancel=threading.Event())
    assert r.ok and not r.stopped and moved_names(inp) == []

    assert service.undo_last(out)[1] == []                                 # only the second part
    assert_same_gallery(gallery_of(out), learned)
    cancel = threading.Event()
    restored, errors = service.undo_last(out, progress=cancel_at(cancel, 0), cancel=cancel)
    assert restored == 1 and len(errors) == 1 and errors[0].startswith(STOPPED)
    assert service.undo_last(out)[1] == []
    assert moved_names(inp) == files and persons(out) == before
    assert gallery_of(out).names == []


def test_stop_during_a_folder_copy_leaves_the_folder_alone(tmp_path, monkeypatch):
    monkeypatch.setattr(mover, "_same_volume", lambda a, b: False)
    src, out = tmp_path / "in" / "F", tmp_path / "out"
    touch(src / "1.mp4"), touch(src / "2.mp4")
    asked = []

    def stop():
        asked.append(1)
        return len(asked) == 3                                             # before copying the second file

    log = out / "moves-1.jsonl"
    assert apply_moves([MoveGroup((src,), out / "P", folder=True)], log, stop=stop) == (0, [], [])
    assert moved_names(src) == ["1.mp4", "2.mp4"]
    assert not log.exists() and list(out.iterdir()) == []


# --- edit history ------------------------------------------------------------

def units_of(widget):
    return widget.model().to_plan()["units"]


def test_edits_can_be_taken_back_and_redone(review):  # noqa: F811
    states = [units_of(review)]
    for edit in (lambda: review.move_videos([1], "Person_0002"), lambda: review.remove_videos([0]),
                 lambda: review.merge_person("Person_0002", "Lee"), lambda: review.rename_person("Lee", "Kim")):
        edit()
        states.append(units_of(review))
    for state in reversed(states[:-1]):
        assert review.undo_action.isEnabled()
        review.undo_edit()
        assert units_of(review) == state
    assert not review.undo_action.isEnabled()
    assert review.current_person() == "Person_0001" and review.selected_indices() == [1]
    for state in states[1:]:
        review.redo_edit()
        assert units_of(review) == state
    review.undo_edit()
    review.move_videos([0], "New")
    assert not review.redo_action.isEnabled()                              # a new edit ends the redo
    review.set_model(ReviewModel(review.model().to_plan()))
    assert not review.undo_action.isEnabled()


def test_edit_without_effect_is_not_recorded(review):  # noqa: F811
    review.move_videos([0], "Person_0001")
    assert not review.undo_action.isEnabled()


def test_undoing_the_rename_of_an_existing_person_renames_the_folder_back(window, tmp_path):  # noqa: F811
    out = tmp_path / "out"
    touch(out / "Person_0001" / "old.mp4")
    service.save_plan(out, _plan(tmp_path))
    window.output_edit.setText(str(out))
    assert window._load_plan_into_review(out)
    window.review.rename_person("Person_0001", "Hong")
    assert (out / "Hong").is_dir()
    window.review.undo_edit()
    assert (out / "Person_0001" / "old.mp4").is_file() and not (out / "Hong").exists()
    assert service.load_plan(out)["units"][0]["person"] == "Person_0001"
    window.review.redo_edit()
    assert (out / "Hong" / "old.mp4").is_file()
    assert service.load_plan(out)["units"][0]["person"] == "Hong"


def test_no_undo_by_shortcut_while_files_are_moved(review):  # noqa: F811
    review.move_videos([0], "New")
    review.setEnabled(False)
    assert not review.undo_action.isEnabled()
    review.setEnabled(True)
    assert review.undo_action.isEnabled()


# --- units to check, sorting ---------------------------------------------------

def test_units_to_check_are_shown_together(review):  # noqa: F811
    assert "(2)" in review.check_btn.text()                                # low-confidence folder, unsure video
    assert review.video_table.isColumnHidden(COL_PERSON)
    review.check_btn.click()
    assert review.video_indices() == [1, 3] and review.current_person() is None
    assert not review.video_table.isColumnHidden(COL_PERSON)
    assert not review.rename_btn.isEnabled()
    review.move_videos([1], "Person_0002")                                 # decided by the user now
    assert review.video_indices() == [3]
    review.undo_edit()
    assert review.video_indices() == [1, 3] and review.selected_indices() == [1]
    review.move_videos([1, 3], "Person_0002")
    assert review.current_person() is not None and not review.check_btn.isChecked()
    assert not review.check_btn.isEnabled()


def test_choosing_a_person_leaves_the_units_to_check(review):  # noqa: F811
    review.check_btn.click()
    assert review.select_person("Person_0002")
    assert review.video_indices() == [2] and not review.check_btn.isChecked()


def test_renamed_person_still_has_to_be_checked(review):  # noqa: F811
    review.rename_person("Person_0001", "Hong")
    assert review.model().units_to_check() == [1, 3]


def test_header_click_sorts(review):  # noqa: F811
    review.move_videos([2, 3], "Person_0001")
    header = review.video_table.horizontalHeader()
    for expected in ([1, 0, 2, 3], [3, 2, 0, 1], [0, 1, 2, 3]):            # F, v0, v2, v3
        header.sectionClicked.emit(COL_NAME)
        assert review.video_indices() == expected
    for _ in range(2):
        header.sectionClicked.emit(COL_CONF)
        assert review.video_indices()[0] == 1                              # those without one go last


# --- download, report ------------------------------------------------------------

def test_download_reports_bytes(tmp_path):
    src = tmp_path / "m.zip"
    make_zip(src, [DET_FILE, REC_FILE])
    seen = []
    ensure_models(tmp_path / "m", url=src.as_uri(), progress=lambda m: None, on_bytes=lambda *a: seen.append(a))
    assert seen[-1] == (src.stat().st_size, src.stat().st_size)


def test_report_shows_edits_and_what_was_moved_already(tmp_path):
    inp, out = make_input(tmp_path)
    assert service.refresh_report(out) is None
    report = run(inp, out).report_path
    plan = service.load_plan(out)
    plan["units"][0]["person"] = "Alice"
    service.save_plan(out, plan)
    assert "Alice" not in report.read_text(encoding="utf-8")
    assert service.refresh_report(out) == report
    assert "Alice" in report.read_text(encoding="utf-8")

    cancel = threading.Event()
    service.apply_plan(out, progress=cancel_at(cancel, 0), cancel=cancel)
    assert len(service.load_plan(out)["units"]) == 3
    service.refresh_report(out)
    assert "Alice" in report.read_text(encoding="utf-8")


def test_stopped_apply_is_explained_and_can_go_on(window, tmp_path, monkeypatch):  # noqa: F811
    texts = []
    monkeypatch.setattr(QMessageBox, "exec", lambda self: texts.append(self.text()))
    out = tmp_path / "out"
    service.save_plan(out, _plan(tmp_path))
    window.output_edit.setText(str(out))
    window._load_plan_into_review(out)
    window._worker = type("W", (), {"output_root": out})()
    window._on_apply_finished(service.ApplyResult(2, [], 3, stopped=True))
    assert "중지" in texts[0] and window.current_label.text() == "이동 중지됨"
    assert window.apply_btn.isEnabled()
