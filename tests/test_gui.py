import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402

pytest.importorskip("pytestqt")

from PySide6.QtCore import QSettings, Qt  # noqa: E402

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
    """v2 plan: unit 1 is a folder with a low-confidence vote, the rest are root-level videos."""
    crop = base64.b64encode(TINY_JPG).decode()
    people = ["Person_0001", "Person_0001", "Person_0002", "_unsure", "_noface"]
    units = []
    for i, p in enumerate(people):
        path = str(tmp_path / "in" / f"v{i}.mp4")
        units.append({
            "kind": "video", "path": path, "sheet": None, "person": p, "auto_person": p,
            "confidence": None, "votes": {}, "others": ["Person_0002?"] if i == 0 else [],
            "crops": [crop] if p != "_noface" else [], "videos": [{"path": path, "person": p}],
        })
    folder = tmp_path / "in" / "F"
    units[1].update(
        kind="folder", path=str(folder), confidence=0.55, votes={"Person_0001": 11, "Person_0002": 9},
        others=["Person_0002"],
        videos=[{"path": str(folder / "f1.mp4"), "person": "Person_0001"},
                {"path": str(folder / "f2.mp4"), "person": "Person_0002"}],
    )
    return {"version": 2, "input_root": str(tmp_path / "in"), "output_root": str(tmp_path / "out"),
            "units": units}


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
    assert [u["person"] for u in review.model().to_plan()["units"]][:3] == ["Hong"] * 3


def test_review_shows_folder_rows(review):
    from facesort.gui.review_widget import COL_CONF, COL_KIND, COL_NAME, COLUMNS

    t = review.video_table
    assert [t.horizontalHeaderItem(c).text() for c in range(t.columnCount())] == COLUMNS
    assert review.video_indices() == [0, 1]
    video_row, folder_row = 0, 1
    assert t.item(folder_row, COL_NAME).text() == "F"
    assert t.item(folder_row, COL_KIND).text() == "폴더 · 영상 2"
    assert t.item(folder_row, COL_CONF).text() == "55%"
    assert "Person_0001 11 · Person_0002 9" in t.item(folder_row, COL_CONF).toolTip()
    assert t.item(folder_row, COL_NAME).background().color().alpha() > 0  # < 60%: warning colour
    assert t.item(video_row, COL_KIND).text() == "영상"
    assert t.item(video_row, COL_CONF).text() == ""
    assert t.item(video_row, COL_NAME).background().style() == Qt.BrushStyle.NoBrush
    assert review.meta_label.text() == "폴더 1 · 영상 3"
    assert review.person_list.item(0).text().startswith("Person_0001 (2)")
    assert "영상 총 3개" in review.person_list.item(0).toolTip()


def test_review_move_folder_unit(review, qtbot):
    with qtbot.waitSignal(review.model_changed):
        review.move_videos([1], "Person_0002")
    u = review.model().to_plan()["units"][1]
    assert u["kind"] == "folder" and u["person"] == "Person_0002" and u["auto_person"] == "Person_0001"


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


def test_every_operation_can_be_cancelled_once(window, tmp_path, monkeypatch):
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: QMessageBox.StandardButton.Ok)
    window.show()
    try:
        for worker in (ApplyWorker(tmp_path), UndoWorker(tmp_path)):
            _fake_busy(window, worker)
            assert window.cancel_btn.isEnabled() and "중지" in window.cancel_btn.text()
            assert not window.review.isEnabled()
            assert not window.close()  # files are being moved: closing is refused
            window.cancel_btn.click()
            assert worker.cancel_requested() and not window.cancel_btn.isEnabled()
        analysis = AnalysisWorker(tmp_path, tmp_path / "out", Config())
        _fake_busy(window, analysis)
        assert window.cancel_btn.isEnabled() and "취소" in window.cancel_btn.text()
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

    def fake_undo(out, progress=None, cancel=None):
        ran_in.append(threading.current_thread())
        return 2, []

    monkeypatch.setattr(service, "undo_last", fake_undo)
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: QMessageBox.StandardButton.Ok)
    window.output_edit.setText(str(tmp_path))
    window.undo_last(confirm=False)
    assert isinstance(window._worker, UndoWorker)
    assert window.is_busy()
    assert not window.undo_btn.isEnabled() and not window.apply_btn.isEnabled()
    assert window.cancel_btn.isEnabled()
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


def test_old_plan_is_not_loaded(window, tmp_path, monkeypatch):
    shown = []
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: shown.append(a[2]))
    out = tmp_path / "out"
    service.save_plan(out, {"input_root": str(tmp_path / "in"), "output_root": str(out), "videos": []})
    window.output_edit.setText(str(out))
    assert not window._load_plan_into_review(out)
    assert window.review.model() is None
    assert shown == ["이전 버전 분석 결과입니다. 다시 분석해 주세요."]


def test_folder_units_option(window, tmp_path, monkeypatch):
    assert window.folder_check.isChecked()
    assert window.config().folder_units
    window.folder_check.setChecked(False)
    assert not window.config().folder_units
    window._save_settings()
    w2 = MainWindow(window._settings)
    assert not w2.folder_check.isChecked()
    w2.deleteLater()

    calls = []

    def check_roots(inp, out, folder_units=True):
        calls.append(folder_units)
        if folder_units:
            raise service.InvalidRoots("nested")

    monkeypatch.setattr(service, "check_roots", check_roots)
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: QMessageBox.StandardButton.Ok)
    (tmp_path / "in").mkdir()
    window.input_edit.setText(str(tmp_path / "in"))
    window.output_edit.setText(str(tmp_path / "in" / "A" / "out"))
    window.folder_check.setChecked(True)
    window._start_analysis()
    assert calls == [False, True]
    assert not window.is_busy()


def test_summary_counts_units(window, tmp_path):
    out = tmp_path / "out"
    service.save_plan(out, _plan(tmp_path))
    window.output_edit.setText(str(out))
    assert window._load_plan_into_review(out)
    assert window.summary_label.text() == (
        "요약: 폴더 1 · 개별 영상 4 (영상 총 6) · 인물 2 · 미확정 1 · 얼굴 없음 1")
