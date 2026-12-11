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
