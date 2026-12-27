"""Review area: people list + units (folders / single videos) of the selected person, with in-app editing.

Every edit goes through the ReviewModel and is followed by `model_changed`, which the main
window answers by saving plan.json and refreshing the summary. Edits can be taken back until
another plan is loaded.
"""
from __future__ import annotations

import json
import os
import subprocess
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import (
    QByteArray, QEvent, QItemSelection, QItemSelectionModel, QMimeData, QPoint, QSignalBlocker, QSize, Qt, Signal,
    Slot,
)
from PySide6.QtGui import QAction, QBrush, QColor, QDrag, QFont, QIcon, QKeySequence, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView, QFrame, QHBoxLayout, QHeaderView, QInputDialog, QLabel, QListWidget,
    QListWidgetItem, QMenu, QMessageBox, QPushButton, QSplitter, QStackedWidget, QTableWidget,
    QTableWidgetItem, QVBoxLayout, QWidget,
)

from facesort import service
from facesort.gui.thumbs import strip_pixmap
from facesort.pipeline import LOW_CONFIDENCE, NOFACE, UNSURE
from facesort.review import SPECIAL, Entry, ReviewModel, _natural_key

EMPTY_TEXT = "입력·출력 폴더를 고른 뒤 [분석 시작]을 누르세요.\n분석 결과가 여기에 표시됩니다."
MIME = "application/x-facesort-unit-indices"
LABELS = {UNSURE: "미확정", NOFACE: "얼굴 없음"}
NAME_ROLE = Qt.ItemDataRole.UserRole       # person list: person name (None for the separator)
INDEX_ROLE = Qt.ItemDataRole.UserRole      # unit table col 0: entry index
COLUMNS = ["얼굴", "이름", "인물", "종류", "신뢰도", "위치", "기타 인물"]
COL_THUMB, COL_NAME, COL_PERSON, COL_KIND, COL_CONF, COL_WHERE, COL_OTHERS = range(len(COLUMNS))
WARN_ALPHA = 70
MAX_TIP_VIDEOS = 25
PERSON_ICON = 56
THUMB = 48
THUMB_N = 3
MAX_HISTORY = 100

STYLE = """
QLabel#personTitle { font-size: 13pt; font-weight: 600; }
QLabel#personMeta, QLabel#hint { color: palette(placeholder-text); }
"""


def display_name(name: str) -> str:
    return LABELS.get(name, name)


def votes_text(votes: dict[str, int]) -> str:
    """`Person_0001 40 · Person_0003 8` (highest first)."""
    return " · ".join(f"{display_name(p)} {n}" for p, n in sorted(votes.items(), key=lambda kv: -kv[1]))


def _sort_value(e: Entry, col: int):
    """What the rows are ordered by for a clicked column; None goes last in both directions."""
    return {
        COL_NAME: lambda: _natural_key(e.path.name),
        COL_PERSON: lambda: _natural_key(display_name(e.person)),
        COL_KIND: lambda: (e.is_folder, e.n_videos),
        COL_CONF: lambda: e.confidence,
        COL_WHERE: lambda: _natural_key(str(e.path.parent)),
        COL_OTHERS: lambda: _natural_key(", ".join(map(display_name, e.others))) if e.others else None,
    }[col]()


@dataclass(frozen=True)
class _Edit:
    label: str
    state: tuple                              # ReviewModel.state() to return to
    renamed: tuple[str, str] | None = None    # person folder to rename on disk for that (from, to)


def open_path(parent: QWidget, path: Path) -> None:
    """Open a file or folder with its default app; tells the user if that is not possible."""
    try:
        os.startfile(path)
    except OSError as e:
        QMessageBox.warning(parent, "FaceSort", f"열 수 없습니다:\n{path}\n\n{e.strerror or e}")


class _PersonList(QListWidget):
    """People list that accepts unit rows dropped onto a person."""

    videos_dropped = Signal(list, str)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.setDragDropMode(QAbstractItemView.DragDropMode.DropOnly)
        self.setDropIndicatorShown(False)
        self._hover: QListWidgetItem | None = None

    def mimeTypes(self) -> list[str]:  # noqa: N802 - Qt override
        return [MIME]

    def _accepts(self, event) -> bool:
        """Only rows of this window: they carry indices into the plan it shows."""
        source = event.source()
        return (event.mimeData().hasFormat(MIME) and isinstance(source, _VideoTable)
                and source.window() is self.window())

    def _target(self, event) -> QListWidgetItem | None:
        item = self.itemAt(event.position().toPoint())
        if item is None or item.data(NAME_ROLE) is None or item is self.currentItem():
            return None
        return item

    def _set_hover(self, item: QListWidgetItem | None) -> None:
        if item is self._hover:
            return
        if self._hover is not None:
            self._hover.setBackground(QBrush())
        self._hover = item
        if item is not None:
            color = QColor(self.palette().highlight().color())
            color.setAlpha(90)
            item.setBackground(color)

    def dragEnterEvent(self, event) -> None:  # noqa: N802 - Qt override
        if self._accepts(event):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragMoveEvent(self, event) -> None:  # noqa: N802 - Qt override
        super().dragMoveEvent(event)  # auto-scroll near the edges
        target = self._target(event) if self._accepts(event) else None
        self._set_hover(target)
        if target is not None:
            event.setDropAction(Qt.DropAction.MoveAction)
            event.accept()
        else:
            event.ignore()

    def dragLeaveEvent(self, event) -> None:  # noqa: N802 - Qt override
        self._set_hover(None)
        super().dragLeaveEvent(event)

    def dropEvent(self, event) -> None:  # noqa: N802 - Qt override
        target = self._target(event) if self._accepts(event) else None
        self._set_hover(None)
        if target is None:
            event.ignore()
            return
        try:
            idxs = [int(i) for i in json.loads(bytes(event.mimeData().data(MIME)).decode())]
        except (ValueError, TypeError):
            event.ignore()
            return
        event.setDropAction(Qt.DropAction.MoveAction)
        event.accept()
        self.videos_dropped.emit(idxs, target.data(NAME_ROLE))


class _VideoTable(QTableWidget):
    """Unit rows of one person; selected rows can be dragged onto the people list."""

    def selected_indices(self) -> list[int]:
        rows = sorted({i.row() for i in self.selectionModel().selectedRows(0)})
        return [self.item(r, 0).data(INDEX_ROLE) for r in rows]

    def startDrag(self, supported_actions) -> None:  # noqa: N802 - Qt override
        idxs = self.selected_indices()
        if not idxs:
            return
        mime = QMimeData()
        mime.setData(MIME, QByteArray(json.dumps(idxs).encode()))
        drag = QDrag(self)
        drag.setMimeData(mime)
        row = self.currentRow() if self.currentRow() >= 0 else self.selectionModel().selectedRows(0)[0].row()
        pm = self.item(row, 0).data(Qt.ItemDataRole.DecorationRole)
        if isinstance(pm, QPixmap) and not pm.isNull():
            drag.setPixmap(pm)
        drag.exec(Qt.DropAction.MoveAction)


class ReviewWidget(QWidget):
    """Shows a ReviewModel; emits model_changed after every edit it makes to the model."""

    model_changed = Signal()

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._model: ReviewModel | None = None
        self._strips: dict[int, QPixmap] = {}
        self._undo: list[_Edit] = []
        self._redo: list[_Edit] = []
        self._check_view = False              # the units to check of all people, not one person's
        self._last_person: str | None = None  # to return to from there
        self._sort: tuple[int, bool] | None = None  # (column, descending); None: as analyzed
        self.setStyleSheet(STYLE)
        # shown in the main window's menu; "되돌리기" is what moves files back, so not called that
        self.undo_action = QAction(self)
        self.undo_action.setShortcut(QKeySequence("Ctrl+Z"))
        self.undo_action.triggered.connect(lambda: self._guard(self.undo_edit))
        self.redo_action = QAction(self)
        self.redo_action.setShortcuts([QKeySequence("Ctrl+Y"), QKeySequence("Ctrl+Shift+Z")])
        self.redo_action.triggered.connect(lambda: self._guard(self.redo_edit))
        self._update_history()

        self._placeholder = QLabel(EMPTY_TEXT, alignment=Qt.AlignmentFlag.AlignCenter)
        self._placeholder.setObjectName("placeholder")
        self._placeholder.setWordWrap(True)

        self._stack = QStackedWidget()
        self._stack.addWidget(self._placeholder)
        self._stack.addWidget(self._build_editor())
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self._stack)

    # --- layout ------------------------------------------------------
    def _build_editor(self) -> QWidget:
        self.person_list = _PersonList()
        self.person_list.setIconSize(QSize(PERSON_ICON, PERSON_ICON))
        self.person_list.setSpacing(1)
        self.person_list.setMinimumWidth(220)
        self.person_list.currentItemChanged.connect(self._on_person_changed)
        self.person_list.videos_dropped.connect(self._on_videos_dropped)
        self.person_list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.person_list.customContextMenuRequested.connect(self._person_context_menu)

        self.check_btn = QPushButton(checkable=True)
        self.check_btn.setToolTip(f"신뢰도 {LOW_CONFIDENCE:.0%} 미만인 폴더와 미확정 항목을 인물 구분 없이 모아 봅니다.\n"
                                  "다른 인물로 옮기면 여기서 빠집니다.")
        self.check_btn.clicked.connect(self.show_units_to_check)

        self.title_label = QLabel(objectName="personTitle")
        self.title_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.meta_label = QLabel(objectName="personMeta")
        self.rename_btn = QPushButton("이름 변경…")
        self.rename_btn.clicked.connect(self._rename_clicked)
        self.merge_btn = QPushButton("다른 인물과 합치기")
        self.merge_btn.setMenu(QMenu(self.merge_btn))
        self.merge_btn.menu().aboutToShow.connect(lambda: self._fill_merge_menu(self.merge_btn.menu()))
        header = QHBoxLayout()
        header.addWidget(self.title_label)
        header.addWidget(self.meta_label)
        header.addStretch(1)
        header.addWidget(self.rename_btn)
        header.addWidget(self.merge_btn)

        self.video_table = _VideoTable(0, len(COLUMNS))
        t = self.video_table
        t.setHorizontalHeaderLabels(COLUMNS)
        t.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        t.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        t.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        t.setDragEnabled(True)
        t.setDragDropMode(QAbstractItemView.DragDropMode.DragOnly)
        t.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        t.setWordWrap(False)
        t.setAlternatingRowColors(True)
        t.setShowGrid(False)
        strip_w = THUMB_N * THUMB + (THUMB_N - 1) * 2
        t.setIconSize(QSize(strip_w, THUMB))
        t.verticalHeader().setVisible(False)
        t.verticalHeader().setDefaultSectionSize(THUMB + 8)
        hh = t.horizontalHeader()
        hh.setDefaultAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        for col in range(len(COLUMNS)):
            hh.setSectionResizeMode(col, QHeaderView.ResizeMode.Interactive)
        hh.setSectionResizeMode(COL_THUMB, QHeaderView.ResizeMode.Fixed)
        hh.setSectionResizeMode(COL_WHERE, QHeaderView.ResizeMode.Stretch)
        t.setColumnWidth(COL_THUMB, strip_w + 12)
        t.setColumnWidth(COL_NAME, 200)
        t.setColumnWidth(COL_PERSON, 110)
        t.setColumnWidth(COL_KIND, 100)
        t.setColumnWidth(COL_CONF, 64)
        t.setColumnWidth(COL_OTHERS, 120)
        hh.setToolTip("클릭하면 정렬합니다 (오름차순 → 내림차순 → 원래 순서)")
        hh.sectionClicked.connect(self._on_header_clicked)
        t.doubleClicked.connect(lambda _: self._open_video())
        t.itemSelectionChanged.connect(self._update_actions)
        t.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        t.customContextMenuRequested.connect(self._video_context_menu)

        self.move_btn = QPushButton("인물로 이동")
        self.move_btn.setMenu(QMenu(self.move_btn))
        self.move_btn.menu().aboutToShow.connect(lambda: self._fill_move_menu(self.move_btn.menu()))
        self.open_btn = QPushButton("열기")
        self.open_btn.setToolTip("폴더는 탐색기로 열고, 영상은 재생합니다")
        self.open_btn.clicked.connect(self._open_video)
        self.reveal_btn = QPushButton("폴더에서 보기")
        self.reveal_btn.clicked.connect(self._reveal_video)
        hint = QLabel("항목을 왼쪽 인물로 끌어다 놓아도 이동합니다. 편집 취소: Ctrl+Z", objectName="hint")
        actions = QHBoxLayout()
        actions.addWidget(QLabel("선택 항목:"))
        actions.addWidget(self.move_btn)
        actions.addWidget(self.open_btn)
        actions.addWidget(self.reveal_btn)
        actions.addStretch(1)
        actions.addWidget(hint)

        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.addLayout(header)
        rl.addWidget(self.video_table, 1)
        rl.addLayout(actions)

        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        ll.addWidget(self.check_btn)
        ll.addWidget(self.person_list, 1)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)
        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([280, 820])
        return splitter

    # --- public API --------------------------------------------------
    def model(self) -> ReviewModel | None:
        return self._model

    def set_model(self, model: ReviewModel | None) -> None:
        self._model = model
        self._strips.clear()
        self._undo.clear()
        self._redo.clear()
        self._update_history()
        self._check_view, self._last_person = False, None
        if model is None:
            self._stack.setCurrentIndex(0)
            self.person_list.clear()
            self.video_table.setRowCount(0)
            return
        self._stack.setCurrentIndex(1)
        self._refresh(person=None, keep_view=False)

    def person_names(self) -> list[str]:
        """Names in the people list, in display order (separator excluded)."""
        names = (self.person_list.item(r).data(NAME_ROLE) for r in range(self.person_list.count()))
        return [n for n in names if n is not None]

    def current_person(self) -> str | None:
        item = self.person_list.currentItem()
        return None if item is None else item.data(NAME_ROLE)

    def select_person(self, name: str) -> bool:
        for r in range(self.person_list.count()):
            if self.person_list.item(r).data(NAME_ROLE) == name:
                self.person_list.setCurrentRow(r)
                return True
        return False

    def video_indices(self) -> list[int]:
        """Entry (unit) indices shown in the table, in row order."""
        t = self.video_table
        return [t.item(r, 0).data(INDEX_ROLE) for r in range(t.rowCount())]

    def selected_indices(self) -> list[int]:
        return self.video_table.selected_indices()

    def select_videos(self, idxs: Iterable[int]) -> None:
        wanted = set(idxs)
        t = self.video_table
        selection = QItemSelection()
        for r in range(t.rowCount()):
            if t.item(r, 0).data(INDEX_ROLE) in wanted:
                selection.select(t.model().index(r, 0), t.model().index(r, t.columnCount() - 1))
        t.selectionModel().select(selection, QItemSelectionModel.SelectionFlag.ClearAndSelect)

    def move_videos(self, idxs: Iterable[int], person: str) -> None:
        """Move units to `person` (may be new or special). Raises ValueError/IndexError."""
        model = self._require_model()
        idxs = list(idxs)
        if not idxs:
            return
        before = model.state()
        model.move(idxs, self._check_new_name(person))
        self._record(f"{len(idxs)}개 이동 → {display_name(person)}", before)
        self._changed()

    def remove_videos(self, idxs: Iterable[int]) -> None:
        """Take units out of the plan; their files stay where they are. Raises IndexError."""
        model, idxs = self._require_model(), list(idxs)
        before = model.state()
        model.remove(idxs)
        self._record(f"{len(idxs)}개 목록에서 빼기", before)
        self._strips.clear()  # keyed by entry index
        self._changed(keep_view=False)

    def merge_person(self, src: str, dst: str) -> None:
        """Merge all of `src` into `dst` and select `dst`. Raises ValueError."""
        model = self._require_model()
        before = model.state()
        model.merge(src, self._check_new_name(dst))
        self._record(f"합치기 {src} → {dst}", before)
        target = next((r.name for r in model.persons() if r.name.casefold() == dst.casefold()), dst)
        self._changed(person=target, keep_view=False)

    def rename_person(self, old: str, new: str) -> None:
        """Rename `old`; for a person already in the output folder/gallery, renames those too.

        Raises ValueError (or OSError from the folder rename) without changing anything.
        """
        model = self._require_model()
        new = new.strip()
        self._check_new_name(new)
        if new == old:
            return
        if old in SPECIAL or new in SPECIAL:
            raise ValueError("미확정/얼굴 없음은 이름을 바꿀 수 없습니다.")
        if any(r.name != old and r.name.casefold() == new.casefold() for r in model.persons()):
            raise ValueError(f"이미 있는 인물입니다: {new}\n(합치려면 [다른 인물과 합치기]를 쓰세요)")
        if any(k.casefold() == new.casefold() and k.casefold() != old.casefold() for k in model.known):
            raise ValueError(f"출력 폴더에 이미 있는 인물입니다: {new}\n(합치려면 [다른 인물과 합치기]를 쓰세요)")
        if model.is_taken(new, by_other_than=old):
            raise ValueError(f"이번 분석에서 다른 인물이 쓰는 이름입니다: {new}")
        before, on_disk = model.state(), self.is_known(old)
        if on_disk:
            if not self._rename_on_disk(old, new):
                return
            try:
                model.rename(old, new)
            except ValueError:
                service.rename_person(model.output_root, new, old)  # keep disk and plan in step
                if model.token is not None:
                    model.token = service.plan_token(model.output_root)
                raise
        else:
            model.rename(old, new)
        self._record(f"이름 변경 {old} → {new}", before, (new, old) if on_disk else None)
        self._changed(person=new)

    def undo_edit(self) -> None:
        """Take back the last edit. Raises ValueError/OSError if a person folder can't be renamed back."""
        self._step(self._undo, self._redo)

    def redo_edit(self) -> None:
        self._step(self._redo, self._undo)

    @Slot(bool)
    def show_units_to_check(self, on: bool = True) -> None:
        """Show the units the analysis wasn't certain about, of all people, or one person's again."""
        self._check_view = on and self._model is not None
        if self._model is not None:
            self._refresh(person=None, keep_view=False)

    def is_known(self, name: str) -> bool:
        model = self._require_model()
        return any(k.casefold() == name.casefold() for k in model.known)

    # --- internals ---------------------------------------------------
    def _require_model(self) -> ReviewModel:
        if self._model is None:
            raise RuntimeError("no review model loaded")
        return self._model

    def _check_new_name(self, name: str) -> str:
        if name not in SPECIAL and name.startswith("_"):
            raise ValueError("'_'로 시작하는 이름은 쓸 수 없습니다.")
        return name

    def _rename_on_disk(self, old: str, new: str) -> bool:
        """Rename a person in the output folder. False if the plan was changed elsewhere."""
        model = self._require_model()
        try:
            service.rename_person(model.output_root, old, new, expected=model.token)
        except service.PlanChanged:
            self.model_changed.emit()  # the main window notices the same when saving, and reloads
            return False
        if model.token is not None:
            model.token = service.plan_token(model.output_root)
        return True

    def _record(self, label: str, before: tuple, renamed: tuple[str, str] | None = None) -> None:
        """Remember an edit just made, so it can be taken back."""
        if self._model.state() == before:
            return
        self._undo.append(_Edit(label, before, renamed))
        del self._undo[:-MAX_HISTORY]
        self._redo.clear()
        self._update_history()

    def _step(self, source: list[_Edit], target: list[_Edit]) -> None:
        """Go back to the state of the last edit in `source`; `target` gets the way back here."""
        model = self._require_model()
        if not source:
            return
        edit = source[-1]
        if edit.renamed is not None and not self._rename_on_disk(*edit.renamed):
            return
        source.pop()
        target.append(_Edit(edit.label, model.state(), edit.renamed and edit.renamed[::-1]))
        was = {e.path: e.person for e in model.entries}
        model.restore(edit.state)
        self._update_history()
        self._strips.clear()  # keyed by entry index
        changed = [i for i, e in enumerate(model.entries) if was.get(e.path) != e.person]
        # show what changed: here if possible, else at its person
        here = self._check_view and bool(set(changed) & set(model.units_to_check()))
        self._refresh(person=model.entries[changed[0]].person if changed and not here else None, keep_view=False)
        if shown := set(changed) & set(self.video_indices()):
            self.select_videos(shown)
            self.video_table.scrollToItem(self.video_table.item(self.video_indices().index(min(shown)), 0))
        self.model_changed.emit()

    def _update_history(self) -> None:
        for action, text, edits in ((self.undo_action, "편집 취소", self._undo),
                                    (self.redo_action, "편집 다시 실행", self._redo)):
            label = f": {edits[-1].label}" if edits else ""
            action.setText((text + label).replace("&", "&&"))
            action.setEnabled(bool(edits) and self.isEnabled())

    def changeEvent(self, event) -> None:  # noqa: N802 - Qt override
        super().changeEvent(event)
        if event.type() == QEvent.Type.EnabledChange:
            self._update_history()  # no edits while files are being moved, by shortcut neither

    def _changed(self, person: str | None = None, keep_view: bool = True) -> None:
        self._refresh(person=person, keep_view=keep_view)
        self.model_changed.emit()

    def _guard(self, fn: Callable, *args) -> bool:
        """Run an edit, reporting user errors in a message box."""
        try:
            fn(*args)
            return True
        except service.Busy:
            QMessageBox.warning(self, "FaceSort", "다른 FaceSort 창이나 명령이 이 출력 폴더에서 작업 중입니다.\n"
                                                  "끝난 뒤 다시 시도하세요.")
            return False
        except (ValueError, IndexError, OSError) as e:
            QMessageBox.warning(self, "FaceSort", str(e))
            return False

    def _strip(self, idx: int) -> QPixmap:
        pm = self._strips.get(idx)
        if pm is None:
            pm = self._strips[idx] = strip_pixmap(self._model.entries[idx].crops, THUMB, THUMB_N)
        return pm

    def _person_icon(self, name: str) -> QIcon:
        crops = next((self._model.entries[i].crops for i in self._model.units_of(name)
                      if self._model.entries[i].crops), [])
        return QIcon(strip_pixmap(crops[:1], PERSON_ICON, 1))

    def _refresh(self, person: str | None, keep_view: bool) -> None:
        """Rebuild both lists, keeping the selected person (or the units to check), row selection and
        scroll where possible. `person` is shown instead if given."""
        prev_row = max(self.person_list.currentRow(), 0)
        target = person or self.current_person() or self._last_person
        was_check_view = self._check_view
        self._check_view = was_check_view and person is None and bool(self._model.units_to_check())
        if was_check_view != self._check_view:
            keep_view = False
        selected = set(self.selected_indices()) if keep_view else set()
        first_sel_row = min((i.row() for i in self.video_table.selectionModel().selectedRows(0)), default=0)
        scroll = self.video_table.verticalScrollBar().value() if keep_view else 0
        list_scroll = self.person_list.verticalScrollBar().value()

        with QSignalBlocker(self.person_list):
            self._populate_people()
            rows = [r for r in range(self.person_list.count()) if self.person_list.item(r).data(NAME_ROLE)]
            row = next((r for r in rows if self.person_list.item(r).data(NAME_ROLE) == target), None)
            if self._check_view:
                row = None
            elif row is None and rows:  # the person is gone (all units moved away): take a neighbour
                row = min(rows, key=lambda r: abs(r - prev_row))
                keep_view = False
            if row is not None:
                self.person_list.setCurrentRow(row)
        self.person_list.verticalScrollBar().setValue(list_scroll)
        if row is not None:
            self.person_list.scrollToItem(self.person_list.item(row))

        self._populate_videos()
        t = self.video_table
        if keep_view:
            self.select_videos(selected)
            t.verticalScrollBar().setValue(scroll)
        if not self.selected_indices() and t.rowCount():
            t.selectRow(min(first_sel_row, t.rowCount() - 1) if keep_view else 0)
            if not keep_view:
                t.scrollToTop()
        self._update_actions()

    def _populate_people(self) -> None:
        n = len(self._model.units_to_check())
        self.check_btn.setText(f"⚠ 확인 필요 ({n})")
        self.check_btn.setEnabled(n > 0)
        self.check_btn.setChecked(self._check_view)
        lst = self.person_list
        lst.clear()
        rows = self._model.persons()
        added_regular = False
        for r in rows:
            if r.special and added_regular:
                sep = QListWidgetItem()
                sep.setFlags(Qt.ItemFlag.NoItemFlags)
                sep.setSizeHint(QSize(0, 9))
                lst.addItem(sep)
                line = QFrame()
                line.setFrameShape(QFrame.Shape.HLine)
                line.setFrameShadow(QFrame.Shadow.Sunken)
                lst.setItemWidget(sep, line)
                added_regular = False
            label = f"{display_name(r.name)} ({r.count})" + (" · 기존" if r.known else "")
            item = QListWidgetItem(self._person_icon(r.name), label)
            item.setData(NAME_ROLE, r.name)
            item.setToolTip(f"{r.name} — 항목 {r.count}개 (영상 총 {r.videos}개)"
                            + (" (출력 폴더에 이미 있는 인물)" if r.known else ""))
            if r.special:
                font = QFont(item.font())
                font.setItalic(True)
                item.setFont(font)
            lst.addItem(item)
            added_regular = added_regular or not r.special

    def _populate_videos(self) -> None:
        t = self.video_table
        name = self.current_person()
        if self._check_view:
            idxs = self._model.units_to_check()
        else:
            idxs = self._model.units_of(name) if name else []
            self._last_person = name
        idxs = self._sorted(idxs)
        t.setColumnHidden(COL_PERSON, not self._check_view)
        t.clearSelection()
        t.setRowCount(len(idxs))
        flags = Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsDragEnabled
        warn = QColor(255, 170, 0, WARN_ALPHA)
        for row, i in enumerate(idxs):
            e = self._model.entries[i]
            low = e.low_confidence
            for col, it in enumerate(self._unit_items(i, e)):
                it.setFlags(flags)
                if low:
                    it.setBackground(warn)
                t.setItem(row, col, it)

        if self._check_view:
            self.title_label.setText("확인 필요")
            self.meta_label.setText(f"신뢰도 {LOW_CONFIDENCE:.0%} 미만 폴더와 미확정 항목 · 모든 인물")
        elif name is None:
            self.title_label.setText("")
            self.meta_label.setText("")
        else:
            self.title_label.setText(display_name(name))
            known = not self._is_special(name) and self.is_known(name)
            folders = sum(self._model.entries[i].is_folder for i in idxs)
            videos = sum(self._model.entries[i].n_videos for i in idxs)
            parts = ([f"폴더 {folders}"] if folders else []) + [f"영상 {videos}"]
            self.meta_label.setText(" · ".join(parts) + (" · 기존" if known else ""))

    def _sorted(self, idxs: list[int]) -> list[int]:
        if self._sort is None:
            return idxs
        col, descending = self._sort
        keyed = [(_sort_value(self._model.entries[i], col), i) for i in idxs]
        known = sorted((k for k in keyed if k[0] is not None), key=lambda k: k[0], reverse=descending)
        return [i for _, i in known] + [i for key, i in keyed if key is None]

    @Slot(int)
    def _on_header_clicked(self, col: int) -> None:
        """Order by the clicked column: ascending, then descending, then as analyzed."""
        if self._model is None or col == COL_THUMB:
            return
        self._sort = {(col, False): (col, True), (col, True): None}.get(self._sort, (col, False))
        header = self.video_table.horizontalHeader()
        header.setSortIndicatorShown(self._sort is not None)
        if self._sort is not None:
            header.setSortIndicator(col, Qt.SortOrder.DescendingOrder if self._sort[1] else Qt.SortOrder.AscendingOrder)
        selected = self.selected_indices()
        self._populate_videos()
        self.select_videos(selected)
        self._update_actions()

    def _unit_items(self, i: int, e: Entry) -> list[QTableWidgetItem]:
        """Cells of one unit row, in COLUMNS order."""
        thumb = QTableWidgetItem()
        thumb.setData(Qt.ItemDataRole.DecorationRole, self._strip(i))
        thumb.setData(INDEX_ROLE, i)

        name_item = QTableWidgetItem(e.path.name)
        name_tip = str(e.path) + (f"\n인덱스 시트: {e.sheet.name}" if e.sheet else "")
        if e.is_folder:
            kind_item = QTableWidgetItem(f"폴더 · 영상 {e.n_videos}")
            lines = [f"{p.name} → {display_name(who)}" for p, who in e.videos[:MAX_TIP_VIDEOS]]
            if len(e.videos) > MAX_TIP_VIDEOS:
                lines.append(f"… 외 {len(e.videos) - MAX_TIP_VIDEOS}개")
            kind_item.setToolTip("영상별 판정 (폴더째 이동)\n" + "\n".join(lines))
        else:
            kind_item = QTableWidgetItem("영상")

        conf_item = QTableWidgetItem("" if e.confidence is None else f"{e.confidence:.0%}")
        conf_item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        if e.is_folder:
            conf_tip = f"득표: {votes_text(e.votes)}" if e.votes else "득표 없음 (판정된 얼굴 없음)"
            conf_item.setToolTip(conf_tip)
            if e.low_confidence:
                name_tip += f"\n신뢰도 낮음 — {conf_tip}"
        name_item.setToolTip(name_tip)

        where_item = QTableWidgetItem(str(e.path.parent))
        where_item.setToolTip(str(e.path.parent))
        others = ", ".join(display_name(o) for o in e.others)
        others_item = QTableWidgetItem(others)
        if others:
            others_item.setToolTip("폴더 안 다른 영상에서 판정된 인물" if e.is_folder
                                   else "함께 등장 (끝에 ?가 붙은 이름은 불확실)")
        return [thumb, name_item, QTableWidgetItem(display_name(e.person)), kind_item, conf_item, where_item, others_item]

    @staticmethod
    def _is_special(name: str | None) -> bool:
        return name in SPECIAL

    @Slot()
    def _update_actions(self) -> None:
        name = self.current_person()
        editable = name is not None and not self._is_special(name)
        self.rename_btn.setEnabled(editable)
        self.merge_btn.setEnabled(editable)
        n = len(self.selected_indices()) if self._model is not None else 0
        self.move_btn.setEnabled(n > 0)
        self.move_btn.setText(f"인물로 이동 ({n})" if n > 1 else "인물로 이동")
        self.open_btn.setEnabled(n == 1)
        self.reveal_btn.setEnabled(n >= 1)

    # --- menus -------------------------------------------------------
    def _add_person_actions(self, menu: QMenu, on_pick: Callable[[str], None], exclude: str | None) -> None:
        """Regular people of the model, then people only present in the output folder."""
        model = self._model
        rows = [r for r in model.persons() if not r.special and r.name != exclude]
        for r in rows:
            menu.addAction(f"{r.name} ({r.count})").triggered.connect(lambda _=False, n=r.name: on_pick(n))
        in_model = {r.name.casefold() for r in model.persons()}
        extra = sorted((k for k in model.known if k.casefold() not in in_model and not k.startswith("_")),
                       key=_natural_key)
        if extra:
            sub = menu.addMenu("출력 폴더의 기존 인물")
            for k in extra:
                sub.addAction(k).triggered.connect(lambda _=False, n=k: on_pick(n))

    def _fill_move_menu(self, menu: QMenu) -> None:
        menu.clear()
        if self._model is None:
            return
        current = self.current_person()
        on_pick = lambda name: self._guard(self.move_videos, self.selected_indices(), name)  # noqa: E731
        self._add_person_actions(menu, on_pick, current)
        if not menu.isEmpty():
            menu.addSeparator()
        menu.addAction("새 인물…").triggered.connect(self._move_to_new_person)
        menu.addSeparator()
        for name in SPECIAL:
            if name != current:
                menu.addAction(display_name(name)).triggered.connect(lambda _=False, n=name: on_pick(n))

    def _fill_merge_menu(self, menu: QMenu) -> None:
        menu.clear()
        src = self.current_person()
        if self._model is None or src is None or self._is_special(src):
            return
        self._add_person_actions(menu, lambda dst: self._merge_into(src, dst), src)
        if menu.isEmpty():
            menu.addAction("(합칠 다른 인물이 없습니다)").setEnabled(False)

    @Slot()
    def _move_to_new_person(self) -> None:
        idxs = self.selected_indices()
        if not idxs:
            return
        name, ok = QInputDialog.getText(self, "새 인물", f"선택한 항목 {len(idxs)}개를 옮길 새 인물 이름:",
                                        text=self._model.next_person_name())
        name = name.strip()
        if ok and name:
            self._guard(self.move_videos, idxs, name)

    @Slot()
    def _remove_clicked(self) -> None:
        idxs = self.selected_indices()
        if not idxs or QMessageBox.question(
            self, "FaceSort",
            f"선택한 항목 {len(idxs)}개를 목록에서 뺄까요?\n파일은 옮기지 않고 지금 위치에 그대로 둡니다. "
            "다시 넣으려면 편집 취소(Ctrl+Z)를 하거나, 나중에는 새로 분석해야 합니다.",
        ) != QMessageBox.StandardButton.Yes:
            return
        self._guard(self.remove_videos, idxs)

    def _merge_into(self, src: str, dst: str) -> None:
        n = len(self._model.units_of(src))
        text = f"{src}의 항목 {n}개를 {dst}(으)로 합칠까요?"
        if self.is_known(src):
            text += (f"\n\n이번 분석의 항목만 합칩니다. 출력 폴더에 이미 있는 {src} 폴더와 "
                     "학습된 얼굴은 그대로 남습니다.")
        if QMessageBox.question(self, "FaceSort", text) != QMessageBox.StandardButton.Yes:
            return
        self._guard(self.merge_person, src, dst)

    @Slot()
    def _rename_clicked(self) -> None:
        old = self.current_person()
        if self._model is None or old is None or self._is_special(old):
            return
        new, ok = QInputDialog.getText(self, "이름 변경", f"{old}의 새 이름:", text=old)
        new = new.strip()
        if not ok or not new or new == old:
            return
        if self.is_known(old) and QMessageBox.question(
            self, "FaceSort",
            f"{old}은(는) 출력 폴더에 이미 있는 인물입니다.\n"
            f"기존 폴더와 갤러리 이름도 {new}(으)로 변경합니다. 계속할까요?",
        ) != QMessageBox.StandardButton.Yes:
            return
        self._guard(self.rename_person, old, new)

    @Slot(QPoint)
    def _video_context_menu(self, pos) -> None:
        if self._model is None or not self.selected_indices():
            return
        menu = QMenu(self)
        self._fill_move_menu(menu.addMenu("인물로 이동"))
        menu.addSeparator()
        menu.addAction("열기").triggered.connect(self._open_video)
        menu.addAction("폴더에서 보기").triggered.connect(self._reveal_video)
        menu.addSeparator()
        menu.addAction("목록에서 빼기 (이동 안 함)…").triggered.connect(self._remove_clicked)
        menu.exec(self.video_table.viewport().mapToGlobal(pos))

    @Slot(QPoint)
    def _person_context_menu(self, pos) -> None:
        item = self.person_list.itemAt(pos)
        if self._model is None or item is None or item.data(NAME_ROLE) is None:
            return
        self.person_list.setCurrentItem(item)
        if self._is_special(item.data(NAME_ROLE)):
            return
        menu = QMenu(self)
        menu.addAction("이름 변경…").triggered.connect(self._rename_clicked)
        self._fill_merge_menu(menu.addMenu("다른 인물과 합치기"))
        menu.exec(self.person_list.viewport().mapToGlobal(pos))

    # --- slots -------------------------------------------------------
    @Slot(QListWidgetItem, QListWidgetItem)
    def _on_person_changed(self, current, previous) -> None:
        if self._model is None:
            return
        self._check_view = False
        self.check_btn.setChecked(False)
        self._populate_videos()
        self.video_table.scrollToTop()
        if self.video_table.rowCount():
            self.video_table.selectRow(0)
        self._update_actions()

    @Slot(list, str)
    def _on_videos_dropped(self, idxs: list, person: str) -> None:
        self._guard(self.move_videos, idxs, person)

    def _selected_paths(self) -> list[Path]:
        return [self._model.entries[i].path for i in self.selected_indices()] if self._model else []

    @Slot()
    def _open_video(self) -> None:
        """Open a selected folder in Explorer, or play a selected video."""
        paths = self._selected_paths()
        if not paths:
            return
        if not paths[0].exists():
            QMessageBox.warning(self, "FaceSort", f"찾을 수 없습니다:\n{paths[0]}")
            return
        open_path(self, paths[0])

    @Slot()
    def _reveal_video(self) -> None:
        paths = self._selected_paths()
        if not paths:
            return
        p = paths[0]
        if p.exists():
            subprocess.Popen(f'explorer /select,"{p}"')
        elif p.parent.is_dir():
            open_path(self, p.parent)
        else:
            QMessageBox.warning(self, "FaceSort", f"폴더가 없습니다:\n{p.parent}")
