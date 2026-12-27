"""Main window: folders, options, analysis progress, review area, summary and actions."""
from __future__ import annotations

import os
from pathlib import Path

from PySide6.QtCore import QObject, QSettings, Qt, Slot
from PySide6.QtWidgets import (
    QCheckBox, QDockWidget, QDoubleSpinBox, QFileDialog, QFormLayout, QHBoxLayout, QLabel,
    QLineEdit, QMainWindow, QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QSpinBox,
    QToolButton, QVBoxLayout, QWidget,
)

from facesort import service
from facesort.config import Config
from facesort.fsutil import same_path
from facesort.gui.review_widget import ReviewWidget, open_path
from facesort.gui.workers import AnalysisWorker, ApplyWorker, UndoWorker, start_worker
from facesort.mover import LEFTOVER, STOPPED, latest_log
from facesort.planio import OldPlanFormat
from facesort.review import ReviewModel

_DEFAULTS = Config()
OLD_PLAN_TEXT = "이전 버전 분석 결과입니다. 다시 분석해 주세요."

STYLE = """
QLabel#summary { font-weight: 600; }
QLabel#placeholder { color: palette(placeholder-text); font-size: 11pt; }
QLabel#current { color: palette(placeholder-text); }
"""


def _path(edit: QLineEdit) -> Path | None:
    text = edit.text().strip()
    return Path(text) if text else None


class MainWindow(QMainWindow):
    def __init__(self, settings: QSettings | None = None):
        super().__init__()
        self._settings = settings if settings is not None else QSettings("FaceSort", "FaceSort")
        self._thread = None
        self._worker = None  # AnalysisWorker, ApplyWorker or UndoWorker
        self._model: ReviewModel | None = None  # always bound to model.output_root
        self._plan_offered_for: Path | None = None  # don't ask twice for the same folder
        self._close_pending = False  # close once the cancelled analysis has stopped

        self.setWindowTitle("FaceSort")
        self.setMinimumSize(1100, 720)
        self.setStyleSheet(STYLE)
        self._build_ui()
        self._restore_settings()
        self._refresh_summary()
        self._update_buttons()

    # --- layout ------------------------------------------------------
    def _build_ui(self) -> None:
        central = QWidget()
        root = QVBoxLayout(central)
        root.setContentsMargins(12, 12, 12, 8)
        root.setSpacing(8)
        root.addLayout(self._build_folder_row())
        root.addLayout(self._build_run_row())
        root.addWidget(self._build_options())
        root.addLayout(self._build_progress_row())
        self.review = ReviewWidget()
        self.review.model_changed.connect(self._on_model_changed)
        root.addWidget(self.review, 1)
        root.addLayout(self._build_bottom_row())
        self.setCentralWidget(central)
        edit_menu = self.menuBar().addMenu("편집")
        edit_menu.addAction(self.review.undo_action)
        edit_menu.addAction(self.review.redo_action)
        self._build_log_dock()
        self.statusBar()

    def _build_folder_row(self) -> QHBoxLayout:
        self.input_edit = QLineEdit(placeholderText="정리할 영상이 있는 폴더")
        self.output_edit = QLineEdit(placeholderText="인물별 폴더를 만들 곳")
        self.input_browse = QPushButton("찾아보기…")
        self.output_browse = QPushButton("찾아보기…")
        self.input_edit.textChanged.connect(self._update_buttons)
        self.output_edit.textChanged.connect(self._on_output_changed)
        self.output_edit.editingFinished.connect(self.offer_previous_plan)
        self.input_browse.clicked.connect(self._browse_input)
        self.output_browse.clicked.connect(self._browse_output)
        row = QHBoxLayout()
        row.setSpacing(6)
        for label, edit, button in (("입력 폴더", self.input_edit, self.input_browse),
                                    ("출력 폴더", self.output_edit, self.output_browse)):
            row.addWidget(QLabel(label))
            row.addWidget(edit, 1)
            row.addWidget(button)
            row.addSpacing(12)
        row.takeAt(row.count() - 1)  # no trailing spacing
        return row

    def _build_run_row(self) -> QHBoxLayout:
        self.start_btn = QPushButton("▶ 분석 시작")
        self.start_btn.setDefault(True)
        self.cancel_btn = QPushButton("■ 취소")
        self.start_btn.clicked.connect(self._start_analysis)
        self.cancel_btn.setToolTip("이동과 되돌리기는 지금 옮기는 항목까지 마친 뒤 멈추고, 나중에 이어서 할 수 있습니다")
        self.cancel_btn.clicked.connect(self._cancel_worker)
        self.options_toggle = QToolButton(text="고급 설정", checkable=True)
        self.options_toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.options_toggle.setAutoRaise(True)
        self.options_toggle.setArrowType(Qt.ArrowType.RightArrow)
        self.options_toggle.toggled.connect(self._set_options_visible)
        row = QHBoxLayout()
        row.addWidget(self.start_btn)
        row.addWidget(self.cancel_btn)
        row.addSpacing(12)
        row.addWidget(self.options_toggle)
        row.addStretch(1)
        return row

    def _build_options(self) -> QWidget:
        self.merge_spin = self._sim_spin(_DEFAULTS.merge_sim, "다른 영상끼리 같은 인물로 묶는 기준 (높을수록 엄격)")
        self.within_spin = self._sim_spin(_DEFAULTS.within_sim, "한 영상 안에서 얼굴을 묶는 기준")
        self.gallery_spin = self._sim_spin(
            _DEFAULTS.gallery_sim, "출력 폴더에 이미 있는 인물로 판정하는 기준 (높을수록 엄격)")
        self.frames_spin = QSpinBox(minimum=1, maximum=500, value=_DEFAULTS.frames_per_video)
        self.frames_spin.setToolTip("영상마다 뽑아 볼 프레임 수 (많을수록 정확하지만 느림)")
        self.sheet_check = QCheckBox("인덱스 시트 사용", checked=_DEFAULTS.use_sheet)
        self.sheet_check.setToolTip("영상과 같은 이름의 이미지(썸네일 시트)도 얼굴 분석에 쓰고 영상과 함께 옮깁니다.\n"
                                    "끄면 분석하지도 옮기지도 않습니다(폴더째 이동하면 폴더 안의 이미지는 함께 옮겨집니다).")
        self.cpu_check = QCheckBox("CPU 강제")
        self.cpu_check.setToolTip("GPU(DirectML) 대신 CPU로 추론")
        self.folder_check = QCheckBox("루트 아래 폴더를 한 인물로 보고 폴더째 이동", checked=_DEFAULTS.folder_units)
        self.folder_check.setToolTip(
            "입력 폴더 바로 아래의 각 폴더를 한 단위로 보고, 안의 영상들의 판정을 투표해\n"
            "가장 많이 나온 인물 폴더로 폴더째 옮깁니다. 끄면 영상마다 따로 분류합니다.")

        box = QWidget()
        form = QFormLayout(box)
        form.setContentsMargins(24, 0, 0, 4)
        form.setHorizontalSpacing(12)
        form.setVerticalSpacing(4)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.FieldsStayAtSizeHint)
        form.addRow("병합 임계값", self.merge_spin)
        form.addRow("기존 인물 임계값", self.gallery_spin)
        form.addRow("영상 내 임계값", self.within_spin)
        form.addRow("영상당 프레임", self.frames_spin)
        form.addRow(self.folder_check)
        form.addRow(self.sheet_check)
        form.addRow(self.cpu_check)
        self.options_box = box
        box.setVisible(False)
        return box

    @staticmethod
    def _sim_spin(value: float, tip: str) -> QDoubleSpinBox:
        spin = QDoubleSpinBox(minimum=0.0, maximum=1.0, singleStep=0.01, decimals=2, value=value)
        spin.setToolTip(tip)
        return spin

    def _build_progress_row(self) -> QHBoxLayout:
        self.progress = QProgressBar(minimum=0, maximum=1, value=0, format="%v / %m")
        self.progress.setTextVisible(False)  # shown once a run reports progress
        self.current_label = QLabel(objectName="current")
        self.current_label.setMinimumWidth(260)
        row = QHBoxLayout()
        row.addWidget(self.progress, 1)
        row.addWidget(self.current_label)
        return row

    def _build_bottom_row(self) -> QHBoxLayout:
        self.summary_label = QLabel(objectName="summary")
        self.report_btn = QPushButton("리포트 열기")
        self.open_output_btn = QPushButton("출력 폴더 열기")
        self.undo_btn = QPushButton("되돌리기")
        self.undo_btn.setToolTip("마지막 이동 작업을 되돌려 파일을 원래 위치로 옮깁니다")
        self.apply_btn = QPushButton("이동 실행")
        self.report_btn.clicked.connect(self._open_report)
        self.open_output_btn.clicked.connect(self._open_output)
        self.undo_btn.clicked.connect(lambda: self.undo_last())
        self.apply_btn.clicked.connect(lambda: self.apply_plan())
        row = QHBoxLayout()
        row.addWidget(self.summary_label, 1)
        for b in (self.report_btn, self.open_output_btn, self.undo_btn, self.apply_btn):
            row.addWidget(b)
        return row

    def _build_log_dock(self) -> None:
        self.log_view = QPlainTextEdit(readOnly=True)
        self.log_view.setMaximumBlockCount(5000)
        self.log_view.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.log_dock = QDockWidget("로그", self)
        self.log_dock.setObjectName("log_dock")
        self.log_dock.setWidget(self.log_view)
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, self.log_dock)
        self.log_dock.hide()
        view_menu = self.menuBar().addMenu("보기")
        action = self.log_dock.toggleViewAction()
        action.setText("로그 보기")
        action.setShortcut("Ctrl+L")
        view_menu.addAction(action)

    # --- state -------------------------------------------------------
    def input_root(self) -> Path | None:
        return _path(self.input_edit)

    def output_root(self) -> Path | None:
        return _path(self.output_edit)

    def is_busy(self) -> bool:
        return self._thread is not None

    def config(self) -> Config:
        return Config(
            merge_sim=round(self.merge_spin.value(), 2),
            within_sim=round(self.within_spin.value(), 2),
            frames_per_video=self.frames_spin.value(),
            use_sheet=self.sheet_check.isChecked(),
            folder_units=self.folder_check.isChecked(),
            gallery_sim=round(self.gallery_spin.value(), 2),
        )

    def _input_matches(self) -> bool:
        """Whether the loaded review was made from the input folder now shown."""
        if self._model is None or self._model.input_root is None:
            return True
        inp = self.input_root()
        return inp is not None and same_path(inp, self._model.input_root)

    @Slot()
    def _update_buttons(self) -> None:
        busy = self.is_busy()
        out = self.output_root()
        for w in (self.input_edit, self.output_edit, self.input_browse, self.output_browse, self.options_box):
            w.setEnabled(not busy)
        self.start_btn.setEnabled(not busy and self.input_root() is not None and out is not None)
        moving = busy and not isinstance(self._worker, AnalysisWorker)
        self.cancel_btn.setText("■ 중지" if moving else "■ 취소")
        self.cancel_btn.setEnabled(busy and not self._worker.cancel_requested())
        self.review.setEnabled(not busy)  # edits would rewrite plan.json under a running apply
        out_dir = not busy and out is not None and out.is_dir()
        self.report_btn.setEnabled(out_dir and (out / service.REPORT_NAME).is_file())
        self.open_output_btn.setEnabled(out_dir)
        self.undo_btn.setEnabled(out_dir and latest_log(out / service.STATE) is not None)
        matches = self._input_matches()
        self.apply_btn.setEnabled(not busy and self._model is not None and matches)
        self.apply_btn.setToolTip(
            "검토한 분류대로 폴더·영상을 인물별 폴더로 옮깁니다" if matches else
            f"지금 목록은 다른 입력 폴더의 분석 결과입니다:\n{self._model.input_root}\n"
            "입력 폴더를 되돌리거나 다시 분석하세요.")

    def _refresh_summary(self) -> None:
        if self._model is None:
            self.summary_label.setText("분석 결과 없음")
            return
        c = self._model.counts()
        units = f"폴더 {c['folders']} · 개별 영상 {c['units'] - c['folders']}" if c["folders"] else f"항목 {c['units']}"
        self.summary_label.setText(
            f"요약: {units} (영상 총 {c['videos']}) · 인물 {c['people']} · "
            f"미확정 {c['unsure']} · 얼굴 없음 {c['noface']}"
        )

    def _set_model(self, model: ReviewModel | None) -> None:
        self._model = model
        self.review.set_model(model)
        self._refresh_summary()
        self._update_buttons()

    def _load_plan_into_review(self, output_root: Path) -> bool:
        """Load output_root's plan.json into the review area. False if there is none or it is unreadable."""
        try:
            token = service.plan_token(output_root)  # before reading: a change in between is noticed later
            plan = service.load_plan(output_root)
            model = None if plan is None else ReviewModel(plan, service.known_people(output_root))
            if model is not None:
                model.token = token
        except OldPlanFormat:  # written before folder units: not loadable, analyze again
            QMessageBox.information(self, "FaceSort", OLD_PLAN_TEXT)
            model = None
        except Exception as e:  # noqa: BLE001 - corrupt plan.json etc.
            QMessageBox.warning(self, "FaceSort", f"분석 결과를 불러오지 못했습니다:\n{e}")
            model = None
        if model is not None and not same_path(model.output_root, output_root):
            # edits are saved to (and apply moves into) the plan's own output folder
            QMessageBox.warning(
                self, "FaceSort",
                f"이 분석 결과는 다른 출력 폴더용입니다:\n{model.output_root}\n\n이 폴더로 다시 분석해 주세요.")
            model = None
        self._set_model(model)
        if model is not None and not self._input_matches():
            self.input_edit.setText(str(model.input_root))  # show where these files come from
        return model is not None

    def _save_model(self) -> bool:
        """Write the review model to the plan.json of the output folder it belongs to. If another
        window or command changed that file, show its version instead."""
        model = self._model
        try:
            model.token = service.save_plan(model.output_root, model.to_plan(), expected=model.token)
        except service.PlanChanged:
            QMessageBox.warning(
                self, "FaceSort",
                "다른 FaceSort 창이나 명령이 이 분석 결과를 바꿨습니다.\n"
                "방금 한 수정은 저장하지 않고, 바뀐 결과를 다시 불러옵니다.")
            self._load_plan_into_review(model.output_root)
            return False
        except service.Busy:
            QMessageBox.warning(
                self, "FaceSort",
                "다른 FaceSort 창이나 명령이 이 출력 폴더에서 작업 중이라 변경 내용을 저장하지 못했습니다.\n"
                "끝난 뒤 다시 시도하세요.")
            return False
        except OSError as e:
            QMessageBox.warning(self, "FaceSort", f"변경 내용을 저장하지 못했습니다:\n{e}")
            return False
        return True

    @Slot()
    def _on_model_changed(self) -> None:
        if self._model is not None:
            self._save_model()
        self._refresh_summary()
        self._update_buttons()

    @Slot()
    def _on_output_changed(self) -> None:
        """A loaded review belongs to one output folder; drop it once the folder changes."""
        out = self.output_root()
        if self._model is not None and (out is None or not same_path(self._model.output_root, out)):
            self._plan_offered_for = None  # switching back may offer it again
            self._set_model(None)
        self._update_buttons()

    # --- folders -----------------------------------------------------
    def _browse_into(self, edit: QLineEdit, title: str) -> bool:
        start = edit.text().strip() or str(Path.home())
        chosen = QFileDialog.getExistingDirectory(self, title, start)
        if chosen:
            edit.setText(os.path.normpath(chosen))
        return bool(chosen)

    @Slot()
    def _browse_input(self) -> None:
        self._browse_into(self.input_edit, "입력 폴더 선택")

    @Slot()
    def _browse_output(self) -> None:
        if self._browse_into(self.output_edit, "출력 폴더 선택"):
            self._plan_offered_for = None  # an explicit choice may ask again
            self.offer_previous_plan()

    @Slot()
    def offer_previous_plan(self) -> None:
        """If the output folder holds an unapplied plan that isn't loaded, offer to load it."""
        out = self.output_root()
        if self.is_busy() or out is None or not service.plan_path(out).is_file():
            return
        if out == self._plan_offered_for or (self._model is not None and same_path(self._model.output_root, out)):
            return
        self._plan_offered_for = out
        answer = QMessageBox.question(
            self, "FaceSort", f"이 출력 폴더에 이전 분석 결과가 있습니다.\n{out}\n\n불러올까요?"
        )
        if answer == QMessageBox.StandardButton.Yes:
            self._load_plan_into_review(out)

    @Slot()
    def _open_report(self) -> None:
        out = self.output_root()
        if out is None:
            return
        try:
            service.refresh_report(out)  # show what was edited in the review
        except (OSError, ValueError, KeyError, TypeError) as e:
            self._append_log(f"리포트를 새로 쓰지 못해 이전 리포트를 엽니다: {e}")
        if (out / service.REPORT_NAME).is_file():
            open_path(self, out / service.REPORT_NAME)

    @Slot()
    def _open_output(self) -> None:
        out = self.output_root()
        if out is not None and out.is_dir():
            open_path(self, out)

    # --- analysis ----------------------------------------------------
    @Slot()
    def _start_analysis(self) -> None:
        inp, out = self.input_root(), self.output_root()
        if inp is None or out is None or self.is_busy():
            return
        if not inp.is_dir():
            QMessageBox.warning(self, "FaceSort", f"입력 폴더가 없습니다:\n{inp}")
            return
        cfg = self.config()
        try:
            service.check_roots(inp, out, folder_units=False)
        except service.InvalidRoots:
            QMessageBox.warning(self, "FaceSort", "출력 폴더는 입력 폴더와 달라야 하며, 입력 폴더를 포함할 수 없습니다.")
            return
        try:
            service.check_roots(inp, out, folder_units=cfg.folder_units)
        except service.InvalidRoots as e:
            QMessageBox.warning(
                self, "FaceSort",
                f"{e}.\n\n출력 폴더를 입력 폴더 밖(또는 입력 폴더 바로 아래)으로 바꾸거나, "
                "고급 설정에서 폴더째 이동을 끄세요.")
            return
        if service.plan_path(out).is_file() and QMessageBox.question(
            self, "FaceSort", "이 출력 폴더의 이전 분석 결과(검토 중 수정 포함)를 새 분석으로 덮어씁니다.\n계속할까요?"
        ) != QMessageBox.StandardButton.Yes:
            return
        self._save_settings()
        self._set_model(None)
        self.progress.setRange(0, 0)  # busy indicator until the first video reports
        self.progress.setTextVisible(False)
        self.current_label.setText("준비 중…")
        self._append_log(f"분석 시작: {inp} → {out}")

        worker = AnalysisWorker(inp, out, cfg, cpu=self.cpu_check.isChecked())
        worker.progress.connect(self._on_progress)
        worker.download.connect(self._on_download)
        worker.log.connect(self._on_log)
        worker.finished.connect(self._on_analysis_finished)
        worker.failed.connect(self._on_analysis_failed)
        worker.cancelled.connect(self._on_analysis_cancelled)
        self._run_worker(worker)

    def _run_worker(self, worker: QObject) -> None:
        self._worker = worker
        self._thread = start_worker(self, worker)
        self._thread.finished.connect(self._on_worker_done)
        self._update_buttons()

    @Slot()
    def _cancel_worker(self) -> None:
        if self._worker is None:
            return
        self._worker.cancel()
        self.cancel_btn.setEnabled(False)
        self.current_label.setText(
            "취소하는 중… (현재 영상 처리 후 멈춥니다)" if isinstance(self._worker, AnalysisWorker) else
            "중지하는 중… (지금 옮기는 항목까지 마치고 멈춥니다)")

    @Slot(int, int, str)
    def _on_progress(self, i: int, n: int, name: str) -> None:
        self.progress.setRange(0, n)
        self.progress.setValue(i)
        self.progress.setFormat("%v / %m")
        self.progress.setTextVisible(True)
        if self._worker is None or not self._worker.cancel_requested():
            self.current_label.setText(name)
        elif not isinstance(self._worker, AnalysisWorker):
            self.current_label.setText(f"중지하는 중… {name}")  # a big file may still take a while

    @Slot(int, int)
    def _on_download(self, done: int, total: int) -> None:
        """The first analysis downloads the face models."""
        complete = done == total
        self.progress.setRange(0, 0 if complete else total >> 20)  # 0: busy indicator
        self.progress.setValue(done >> 20)
        self.progress.setFormat("%p%")
        self.progress.setTextVisible(total > 0 and not complete)
        if self._worker is not None and self._worker.cancel_requested():
            return
        self.current_label.setText(
            "얼굴 인식 모델 준비 중…" if complete else
            f"얼굴 인식 모델 받는 중 (처음 한 번)  {done >> 20}" + (f" / {total >> 20} MB" if total else " MB"))

    @Slot(str)
    def _on_log(self, msg: str) -> None:
        self._append_log(msg)
        line = msg.strip().splitlines()[-1] if msg.strip() else ""
        self.statusBar().showMessage(line, 15000)

    def _append_log(self, msg: str) -> None:
        self.log_view.appendPlainText(msg.rstrip())

    @Slot(object)
    def _on_analysis_finished(self, summary: service.RunSummary) -> None:
        self.current_label.setText("완료")
        self.statusBar().showMessage(
            f"분석 완료: 영상 {summary.n_videos} (폴더 {summary.n_folders}) · 인물 {summary.n_people} · "
            f"미확정 {summary.n_unsure} · 얼굴 없음 {summary.n_noface}", 15000)
        if not self._close_pending:
            self._load_plan_into_review(summary.plan_path.parent.parent)
            if summary.n_unreadable:
                QMessageBox.warning(
                    self, "FaceSort",
                    f"영상 {summary.n_unreadable}개는 열 수 없어 분석에서 뺐습니다"
                    "(다른 프로그램이 사용 중이거나, 삭제 또는 손상됨).\n"
                    "개별 영상은 옮기지 않지만, 폴더 안의 영상은 폴더를 옮길 때 함께 옮겨집니다.\n\n"
                    "목록은 [보기 > 로그 보기]에 있습니다.")

    @Slot(str)
    def _on_analysis_failed(self, msg: str) -> None:
        self.current_label.setText("실패")
        self._append_log(f"분석 실패: {msg}")
        if not self._close_pending:
            QMessageBox.critical(self, "FaceSort", f"분석에 실패했습니다.\n\n{msg}")

    @Slot()
    def _on_analysis_cancelled(self) -> None:
        self.current_label.setText("취소됨")
        self._append_log("분석이 취소되었습니다.")
        self.statusBar().showMessage("분석이 취소되었습니다.", 15000)

    @Slot()
    def _on_worker_done(self) -> None:
        """The worker thread has finished (after its result signal was delivered)."""
        thread = self._thread
        self._thread = None
        self._worker = None  # also releases the analyzer
        if self.progress.maximum() == 0:  # never got a progress report
            self.progress.setRange(0, 1)
        self._update_buttons()
        if self._close_pending:
            if thread is not None:
                thread.wait()  # already past run(); returns at once
            self.close()

    # --- apply / undo ------------------------------------------------
    def apply_plan(self, confirm: bool = True) -> None:
        """Move the files as reviewed (the loaded plan.json) in the background."""
        model = self._model
        if model is None or self.is_busy() or not self._input_matches():
            return
        if confirm:
            c = model.counts()
            single = c["units"] - c["folders"]
            text = f"폴더 {c['folders']}개, 영상 {single}개 → 인물 폴더 {c['people']}개로 이동합니다."
            if c["folders"]:
                text += f"\n(폴더는 안의 영상 {c['videos'] - single}개와 함께 통째로 옮깁니다)"
            text += f"\n\n입력: {model.input_root or '-'}\n출력: {model.output_root}\n"
            text += f"\n(미확정 {c['unsure']} · 얼굴 없음 {c['noface']})"
            if c["unsure"] or c["noface"]:
                text += "\n\n미확정/얼굴 없음 항목도 해당 폴더로 이동됩니다."
            if QMessageBox.question(self, "FaceSort", text + "\n\n계속할까요?") != QMessageBox.StandardButton.Yes:
                return
        if not self._save_model():  # apply reads plan.json: make sure it matches the review
            return
        self._append_log(f"이동 시작: {model.output_root}")
        self.current_label.setText("이동 중…")
        self.progress.setRange(0, 0)
        worker = ApplyWorker(model.output_root, model.token)
        worker.log.connect(self._on_log)
        worker.progress.connect(self._on_progress)
        worker.finished.connect(self._on_apply_finished)
        worker.failed.connect(self._on_apply_failed)
        self._run_worker(worker)

    @Slot(object)
    def _on_apply_finished(self, result: service.ApplyResult) -> None:
        out = self._worker.output_root
        if result.ok:
            self.current_label.setText("이동 완료")
            self._set_model(None)  # plan.json was archived
            QMessageBox.information(self, "FaceSort", f"항목 {result.moved}개(폴더는 1개로 계산)를 이동했습니다.")
            return
        self.current_label.setText("이동 중지됨" if result.stopped else
                                   "일부 이동 실패" if result.failed else "이동 완료 (확인 필요)")
        text = f"항목 {result.moved}개(폴더는 1개로 계산)를 이동했지만 확인할 문제가 있습니다.\n"
        if result.stopped:
            text = (f"이동을 중지했습니다. 항목 {result.moved}개(폴더는 1개로 계산)를 이동했고, "
                    f"남은 {result.failed}개는 원래 위치와 검토 목록에 그대로 있습니다.\n"
                    "이어서 하려면 다시 이동 실행하고, 이미 옮긴 것을 취소하려면 되돌리기를 누르세요.")
            if result.errors:
                text += "\n\n확인할 문제도 있습니다. 자세한 내용을 보세요."
        elif result.failed:
            text += (f"이동하지 못한 항목 {result.failed}개는 검토 목록에 남겨 두었습니다. "
                     "원인을 해결한 뒤 다시 이동 실행하거나, 목록에서 오른쪽 클릭해 빼세요.")
        else:
            text += ("다시 실행할 항목은 없습니다. 없어진 시트나 원래 위치에 남은 파일이 있는지 "
                     "자세한 내용을 확인하세요.")
        icon = QMessageBox.Icon.Warning if result.errors else QMessageBox.Icon.Information
        box = QMessageBox(icon, "FaceSort", text, parent=self)
        if result.errors:
            box.setDetailedText("\n".join(result.errors))
        box.exec()
        if service.plan_path(out).is_file():
            self._load_plan_into_review(out)
        else:
            self._set_model(None)

    @Slot(str)
    def _on_apply_failed(self, msg: str) -> None:
        self.current_label.setText("이동 실패")
        self._append_log(f"이동 실패: {msg}")
        model = self._model
        QMessageBox.critical(self, "FaceSort", f"이동에 실패했습니다.\n\n{msg}")
        if model is None or model is not self._model:
            return
        if not service.plan_path(model.output_root).is_file():
            self._set_model(None)  # all moved, it failed afterwards: saving this plan again would revive it
        elif service.plan_token(model.output_root) != model.token:
            self._load_plan_into_review(model.output_root)

    def undo_last(self, confirm: bool = True) -> None:
        """Undo the latest apply in the output folder (files go back to where they were) in the background."""
        out = self.output_root()
        if out is None or self.is_busy():
            return
        if confirm and QMessageBox.question(
            self, "FaceSort", "마지막 이동 작업을 되돌려 파일을 원래 위치로 옮깁니다.\n계속할까요?"
        ) != QMessageBox.StandardButton.Yes:
            return
        self._append_log(f"되돌리기 시작: {out}")
        self.current_label.setText("되돌리는 중…")
        self.progress.setRange(0, 0)
        worker = UndoWorker(out)
        worker.log.connect(self._on_log)
        worker.progress.connect(self._on_progress)
        worker.finished.connect(self._on_undo_finished)
        worker.failed.connect(self._on_undo_failed)
        self._run_worker(worker)

    @Slot(str)
    def _on_undo_failed(self, msg: str) -> None:
        self.current_label.setText("되돌리기 실패")
        self._append_log(f"되돌리기 실패: {msg}")
        QMessageBox.critical(self, "FaceSort", f"되돌리기에 실패했습니다.\n\n{msg}")

    @Slot(object)
    def _on_undo_finished(self, res: tuple[int, list[str]] | None) -> None:
        if res is None:
            self.current_label.setText("")
            QMessageBox.information(self, "FaceSort", "되돌릴 작업이 없습니다.")
            return
        restored, errors = res
        out = self._worker.output_root  # the worker is released while the message box is open
        stopped = any(e.startswith(STOPPED) for e in errors)
        stuck = [e for e in errors if not e.startswith((LEFTOVER, STOPPED))]
        self.current_label.setText("되돌리기 중지됨" if stopped else
                                   "일부 되돌리기 실패" if stuck else "되돌리기 완료")
        self._append_log(f"되돌리기: 항목 {restored}개 복원")
        for e in errors:
            self._append_log(f"  ! {e}")
        # undo brings the reviewed plan back, and people whose folder is gone are no longer known
        reviewable = service.plan_path(out).is_file() and self._load_plan_into_review(out)
        if not errors:
            text = f"항목 {restored}개(폴더는 1개로 계산)를 원래 위치로 되돌렸습니다."
            if reviewable:
                text += "\n\n검토 목록에서 고친 뒤 다시 이동 실행할 수 있습니다."
            QMessageBox.information(self, "FaceSort", text)
            return
        if stopped:
            text = (f"되돌리기를 중지했습니다. 항목 {restored}개(폴더는 1개로 계산)를 원래 위치로 되돌렸고, "
                    "나머지는 인물 폴더에 그대로 있습니다.\n이어서 하려면 되돌리기를 다시 누르세요.")
            if len(errors) > 1:
                text += "\n\n확인할 문제도 있습니다. 자세한 내용을 보세요."
        elif stuck:
            text = (f"항목 {restored}개를 되돌렸지만 {len(stuck)}개는 되돌리지 못했습니다.\n"
                    "원인을 해결한 뒤 다시 되돌리기를 실행하세요.\n\n"
                    "되돌릴 수 없는 항목이면(파일을 지웠거나 직접 옮긴 경우) [남은 항목 포기]를 누르세요. "
                    "그 파일들은 지금 위치에 두고, 다음 되돌리기는 그 이전 이동을 되돌립니다.")
        else:
            text = (f"항목 {restored}개를 모두 되돌렸지만 정리하지 못한 것이 있습니다.\n"
                    "되돌리기를 다시 누르지 마세요(그 이전 이동이 되돌려집니다). "
                    "자세한 내용을 보고 직접 정리하세요.")
        box = QMessageBox(QMessageBox.Icon.Warning, "FaceSort", text, parent=self)
        box.addButton(QMessageBox.StandardButton.Ok)
        skip = box.addButton("남은 항목 포기", QMessageBox.ButtonRole.DestructiveRole) if stuck and not stopped else None
        box.setDetailedText("\n".join(errors))
        box.exec()
        if skip is not None and box.clickedButton() is skip:
            try:
                service.skip_undo(out)
            except OSError as e:
                QMessageBox.warning(self, "FaceSort", f"되돌리기 기록을 바꾸지 못했습니다:\n{e}")
                return
            self._append_log("되돌리지 못한 항목을 포기했습니다.")
            self._update_buttons()

    # --- settings ----------------------------------------------------
    def _restore_settings(self) -> None:
        s = self._settings
        self.input_edit.setText(s.value("input", "", type=str))
        self.output_edit.setText(s.value("output", "", type=str))
        self.merge_spin.setValue(s.value("merge_sim", _DEFAULTS.merge_sim, type=float))
        self.within_spin.setValue(s.value("within_sim", _DEFAULTS.within_sim, type=float))
        self.gallery_spin.setValue(s.value("gallery_sim", _DEFAULTS.gallery_sim, type=float))
        self.frames_spin.setValue(s.value("frames", _DEFAULTS.frames_per_video, type=int))
        self.sheet_check.setChecked(s.value("use_sheet", _DEFAULTS.use_sheet, type=bool))
        self.cpu_check.setChecked(s.value("cpu", False, type=bool))
        self.folder_check.setChecked(s.value("folder_units", _DEFAULTS.folder_units, type=bool))
        self.options_toggle.setChecked(s.value("options_open", False, type=bool))
        if geometry := s.value("geometry"):
            self.restoreGeometry(geometry)
        if state := s.value("window_state"):
            self.restoreState(state)

    def _save_settings(self) -> None:
        s = self._settings
        s.setValue("input", self.input_edit.text().strip())
        s.setValue("output", self.output_edit.text().strip())
        s.setValue("merge_sim", self.merge_spin.value())
        s.setValue("within_sim", self.within_spin.value())
        s.setValue("gallery_sim", self.gallery_spin.value())
        s.setValue("frames", self.frames_spin.value())
        s.setValue("use_sheet", self.sheet_check.isChecked())
        s.setValue("cpu", self.cpu_check.isChecked())
        s.setValue("folder_units", self.folder_check.isChecked())
        s.setValue("options_open", self.options_toggle.isChecked())
        s.setValue("geometry", self.saveGeometry())
        s.setValue("window_state", self.saveState())
        s.sync()

    @Slot(bool)
    def _set_options_visible(self, visible: bool) -> None:
        self.options_toggle.setArrowType(Qt.ArrowType.DownArrow if visible else Qt.ArrowType.RightArrow)
        self.options_box.setVisible(visible)

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt override
        if self.is_busy():
            # never block here (the analysis may be downloading models): close when its thread ends
            event.ignore()
            if not isinstance(self._worker, AnalysisWorker):  # apply / undo: the result must be seen
                doing = "되돌리는" if isinstance(self._worker, UndoWorker) else "이동하는"
                QMessageBox.information(self, "FaceSort", f"파일을 {doing} 중입니다. 끝난 뒤에 닫거나, "
                                        "먼저 [중지]를 눌러 주세요.")
                return
            if self._close_pending or QMessageBox.question(
                self, "FaceSort", "분석이 진행 중입니다. 분석을 취소하고 닫을까요?\n(현재 작업이 멈추면 창이 닫힙니다)"
            ) != QMessageBox.StandardButton.Yes:
                return
            if self.is_busy():  # still running: close once it has stopped
                self._close_pending = True
                self._cancel_worker()
                return
            # the analysis ended while the question was open: close right away
        self._save_settings()
        event.accept()
        super().closeEvent(event)
