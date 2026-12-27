"""The review area follows changes of plan.json made elsewhere or by undo."""
import pytest

pytest.importorskip("pytestqt")

from PySide6.QtWidgets import QMessageBox  # noqa: E402

from facesort import service  # noqa: E402
from test_gui import _plan, window  # noqa: E402,F401 - fixture


@pytest.fixture
def shown(monkeypatch):
    """Texts of the message boxes, which don't block."""
    texts = []
    for kind in ("information", "warning", "critical"):
        monkeypatch.setattr(QMessageBox, kind, lambda *a, **k: texts.append(a[2]))
    return texts


def test_edit_of_a_plan_changed_elsewhere_reloads_it(window, tmp_path, shown):  # noqa: F811
    out = tmp_path / "out"
    service.save_plan(out, _plan(tmp_path))
    window.output_edit.setText(str(out))
    assert window._load_plan_into_review(out)
    window.review.move_videos([0], "Alice")                           # own edits don't count as a change
    assert shown == [] and service.load_plan(out)["units"][0]["person"] == "Alice"

    other = service.load_plan(out)
    other["units"][0]["person"] = "Bob"
    service.save_plan(out, other)
    window.review.move_videos([1], "Carol")
    assert len(shown) == 1
    assert service.load_plan(out) == other
    assert window.review.model().entries[0].person == "Bob"
    assert "Carol" not in window.review.person_names()


def test_edit_is_dropped_when_the_plan_was_applied_elsewhere(window, tmp_path, shown):  # noqa: F811
    out = tmp_path / "out"
    service.save_plan(out, _plan(tmp_path))
    window.output_edit.setText(str(out))
    assert window._load_plan_into_review(out)
    service.plan_path(out).unlink()
    window.review.move_videos([0], "Alice")
    assert len(shown) == 1
    assert not service.plan_path(out).exists()
    assert window.review.model() is None and not window.apply_btn.isEnabled()


def test_undo_shows_the_plan_it_brought_back(window, qtbot, tmp_path, monkeypatch, shown):  # noqa: F811
    out = tmp_path / "out"
    out.mkdir()

    def fake_undo(output_root, progress=None, cancel=None):
        service.save_plan(output_root, _plan(tmp_path))
        return 5, []

    monkeypatch.setattr(service, "undo_last", fake_undo)
    window.output_edit.setText(str(out))
    window.undo_last(confirm=False)
    qtbot.waitUntil(lambda: not window.is_busy(), timeout=5000)
    assert window.review.model() is not None and window.apply_btn.isEnabled()
    assert len(shown) == 1
