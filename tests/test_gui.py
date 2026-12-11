import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402

pytest.importorskip("pytestqt")

from PySide6.QtCore import QSettings  # noqa: E402

from facesort.gui.main_window import MainWindow  # noqa: E402
from facesort.gui.thumbs import strip_pixmap  # noqa: E402
from helpers import TINY_JPG  # noqa: E402


@pytest.fixture
def window(qtbot, tmp_path):
    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    w = MainWindow(settings)
    qtbot.addWidget(w)
    return w


def test_main_window_starts_empty(window):
    assert window.windowTitle() == "FaceSort"
    assert window.review.model() is None
    assert not window.cancel_btn.isEnabled()
    assert not window.apply_btn.isEnabled()


def test_start_needs_both_folders(window, tmp_path):
    assert not window.start_btn.isEnabled()
    window.input_edit.setText(str(tmp_path))
    assert not window.start_btn.isEnabled()
    window.output_edit.setText(str(tmp_path / "out"))
    assert window.start_btn.isEnabled()
    window.input_edit.setText("  ")
    assert not window.start_btn.isEnabled()


def test_strip_pixmap(qtbot):
    assert strip_pixmap([TINY_JPG] * 5, size=20, max_n=3).width() == 3 * 20 + 2 * 2
    empty = strip_pixmap([], size=20)
    assert (empty.width(), empty.height()) == (20, 20)


# --- review widget (Task G4) ------------------------------------------------
import base64  # noqa: E402

from facesort.gui.review_widget import ReviewWidget  # noqa: E402
from facesort.review import ReviewModel  # noqa: E402


def _plan(tmp_path):
    crop = base64.b64encode(TINY_JPG).decode()
    people = ["Person_0001", "Person_0001", "Person_0002", "_unsure", "_noface"]
    return {
        "input_root": str(tmp_path / "in"),
        "output_root": str(tmp_path / "out"),
        "videos": [
            {"video": str(tmp_path / "in" / f"v{i}.mp4"), "sheet": None, "person": p,
             "others": ["Person_0002?"] if i == 0 else [], "crops": [crop] if p != "_noface" else []}
            for i, p in enumerate(people)
        ],
    }


@pytest.fixture
def review(qtbot, tmp_path):
    w = ReviewWidget()
    qtbot.addWidget(w)
    w.set_model(ReviewModel(_plan(tmp_path)))
    return w


def test_review_lists_people(review):
    assert review.person_names() == ["Person_0001", "Person_0002", "_unsure", "_noface"]
    assert review.current_person() == "Person_0001"
    assert review.video_indices() == [0, 1]
    review.select_person("_unsure")
    assert review.video_indices() == [3]
    assert not review.rename_btn.isEnabled()


def test_review_move_emits_and_refreshes(review, qtbot):
    with qtbot.waitSignal(review.model_changed):
        review.move_videos([1], "Person_0002")
    assert review.current_person() == "Person_0001"
    assert review.video_indices() == [0]
    review.select_person("Person_0002")
    assert review.video_indices() == [1, 2]


def test_review_move_to_new_and_emptied_person(review, qtbot):
    with qtbot.waitSignal(review.model_changed):
        review.move_videos([0, 1], review.model().next_person_name())
    assert "Person_0001" not in review.person_names()
    assert "Person_0003" in review.person_names()
    assert review.current_person() is not None


def test_review_merge_and_rename(review, qtbot):
    with qtbot.waitSignal(review.model_changed):
        review.merge_person("Person_0002", "Person_0001")
    assert review.person_names() == ["Person_0001", "_unsure", "_noface"]
    assert review.current_person() == "Person_0001"
    with qtbot.waitSignal(review.model_changed):
        review.rename_person("Person_0001", "Hong")
    assert review.current_person() == "Hong"
    assert [v["person"] for v in review.model().to_plan()["videos"]][:3] == ["Hong"] * 3


def test_review_rejects_bad_names(review, qtbot):
    with qtbot.assertNotEmitted(review.model_changed):
        with pytest.raises(ValueError):
            review.rename_person("Person_0001", "Person_0002")
        with pytest.raises(ValueError):
            review.move_videos([0], "_hidden")


# --- apply / undo (Task G5) -------------------------------------------------
from facesort import service  # noqa: E402


def test_apply_and_undo_buttons_follow_plan_and_log(window, tmp_path):
    out = tmp_path / "out"
    service.save_plan(out, _plan(tmp_path))
    window.output_edit.setText(str(out))
    assert not window.apply_btn.isEnabled()  # plan exists but isn't loaded
    assert not window.undo_btn.isEnabled()
    assert window._load_plan_into_review(out)
    assert window.apply_btn.isEnabled()

    (out / service.STATE / "moves-20260101-000000-000000.jsonl").write_text("", encoding="utf-8")
    window._update_buttons()
    assert window.undo_btn.isEnabled()


import threading  # noqa: E402

from PySide6.QtWidgets import QMessageBox  # noqa: E402

from facesort.config import Config  # noqa: E402
from facesort.gui.workers import AnalysisWorker, ApplyWorker, UndoWorker  # noqa: E402


def _fake_busy(window, worker):
    """Put the window in the busy state of `worker` without starting a thread."""
    window._worker, window._thread = worker, object()
    window._update_buttons()


def _clear_busy(window):
    window._worker = window._thread = None
    window._update_buttons()


def test_cancel_only_enabled_for_analysis(window, tmp_path, monkeypatch):
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: QMessageBox.StandardButton.Ok)
    window.show()
    try:
        for worker in (ApplyWorker(tmp_path), UndoWorker(tmp_path)):
            _fake_busy(window, worker)
            assert not window.cancel_btn.isEnabled()
            assert not window.review.isEnabled()
            assert not window.close()  # files are being moved: closing is refused
        analysis = AnalysisWorker(tmp_path, tmp_path / "out", Config())
        _fake_busy(window, analysis)
        assert window.cancel_btn.isEnabled()
        analysis.cancel()
        window._update_buttons()
        assert not window.cancel_btn.isEnabled()  # already cancelling
    finally:
        _clear_busy(window)
    assert not window.cancel_btn.isEnabled()


def test_close_accepted_if_analysis_ends_during_question(window, tmp_path, monkeypatch):
    _fake_busy(window, AnalysisWorker(tmp_path, tmp_path / "out", Config()))

    def question(*a, **k):
        _clear_busy(window)  # the analysis finishes while the dialog is open
        return QMessageBox.StandardButton.Yes

    monkeypatch.setattr(QMessageBox, "question", question)
    window.show()
    assert window.close()
    assert not window._close_pending


def test_undo_runs_in_worker_thread(window, qtbot, tmp_path, monkeypatch):
    ran_in = []

    def fake_undo(out):
        ran_in.append(threading.current_thread())
        return 2, []

    monkeypatch.setattr(service, "undo_last", fake_undo)
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: QMessageBox.StandardButton.Ok)
    window.output_edit.setText(str(tmp_path))
    window.undo_last(confirm=False)
    assert isinstance(window._worker, UndoWorker)
    assert window.is_busy()
    assert not window.undo_btn.isEnabled() and not window.apply_btn.isEnabled()
    assert not window.cancel_btn.isEnabled()
    assert not window.review.isEnabled()
    qtbot.waitUntil(lambda: not window.is_busy(), timeout=5000)
    assert ran_in and ran_in[0] is not threading.main_thread()
    assert window.current_label.text() == "되돌리기 완료"


def test_changing_output_drops_review_of_old_folder(window, tmp_path):
    out = tmp_path / "out"
    service.save_plan(out, _plan(tmp_path))
    window.output_edit.setText(str(out))
    window._load_plan_into_review(out)
    window.output_edit.setText(str(tmp_path / "other"))
    assert window.review.model() is None
    assert not window.apply_btn.isEnabled()
    assert not (tmp_path / "other").exists()
