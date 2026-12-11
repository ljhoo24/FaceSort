"""Review area: people list + videos of the selected person (filled in by Task G4)."""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

from facesort.review import ReviewModel

EMPTY_TEXT = "입력·출력 폴더를 고른 뒤 [분석 시작]을 누르세요.\n분석 결과가 여기에 표시됩니다."


class ReviewWidget(QWidget):
    """Shows a ReviewModel; emits model_changed after every edit it makes to the model."""

    model_changed = Signal()

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._model: ReviewModel | None = None
        self._placeholder = QLabel(EMPTY_TEXT, alignment=Qt.AlignmentFlag.AlignCenter)
        self._placeholder.setObjectName("placeholder")
        self._placeholder.setWordWrap(True)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self._placeholder)

    def model(self) -> ReviewModel | None:
        return self._model

    def set_model(self, model: ReviewModel | None) -> None:
        self._model = model
        if model is None:
            self._placeholder.setText(EMPTY_TEXT)
        else:
            c = model.counts()
            self._placeholder.setText(f"영상 {c['videos']}개 · 인물 {c['people']}명을 불러왔습니다.")
