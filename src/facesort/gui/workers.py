"""Background workers (QObject moved to a QThread) for long-running service calls.

Every worker emits exactly one result signal (finished / failed / cancelled)
followed by `done`, which stops its thread.
"""
from __future__ import annotations

import threading
import traceback
from pathlib import Path

from PySide6.QtCore import QObject, QThread, Signal, Slot

from facesort import service
from facesort.config import Config


def _describe(e: BaseException) -> str:
    if isinstance(e, service.Busy):
        return "다른 FaceSort 창이나 명령이 이 출력 폴더에서 작업 중입니다.\n끝난 뒤 다시 시도하세요."
    if isinstance(e, service.PlanChanged):
        return "다른 FaceSort 창이나 명령이 분석 결과를 바꿨습니다."
    return f"{type(e).__name__}: {e}"


class _Worker(QObject):
    """Can be asked to stop early from any thread."""

    def __init__(self):
        super().__init__()
        self._cancel = threading.Event()

    def cancel(self) -> None:
        self._cancel.set()

    def cancel_requested(self) -> bool:
        return self._cancel.is_set()


class AnalysisWorker(_Worker):
    """Cancelling takes effect after the current video (or at once during the model download)."""

    progress = Signal(int, int, str)  # done, total, current file name
    download = Signal(int, int)  # face models: bytes so far, total (0 if unknown)
    log = Signal(str)
    finished = Signal(object)  # service.RunSummary
    failed = Signal(str)
    cancelled = Signal()
    done = Signal()

    def __init__(self, input_root: Path, output_root: Path, cfg: Config, cpu: bool = False):
        super().__init__()
        self.input_root, self.output_root = Path(input_root), Path(output_root)
        self.cfg, self.cpu = cfg, cpu
        self._at: tuple[int, int, str] | None = None  # last progress
        self._downloaded = False
        # held for the worker's whole life: releasing DirectML sessions early has crashed before
        self.analyzer = None

    def _on_progress(self, i: int, n: int, name: str) -> None:
        self._at = (i, n, name)
        self.progress.emit(i, n, name)

    def _on_download(self, done: int, total: int) -> None:
        self._downloaded = True
        self.download.emit(done, total)

    def _make_analyzer(self):
        self.analyzer = service.make_analyzer(self.cfg, self.cpu, log=self.log.emit, cancel=self._cancel,
                                              on_download=self._on_download)
        if self._downloaded and self._at is not None:
            self.progress.emit(*self._at)  # back from the download to the video it was needed for
        return self.analyzer

    @Slot()
    def run(self) -> None:
        try:
            summary = service.run_analysis(
                self.input_root, self.output_root, self.cfg, cpu=self.cpu,
                log=self.log.emit, progress=self._on_progress, cancel=self._cancel,
                analyzer_factory=self._make_analyzer,
            )
        except service.Cancelled:
            self.cancelled.emit()
        except service.NoVideos:
            self.failed.emit(f"입력 폴더에 영상이 없습니다:\n{self.input_root}")
        except Exception as e:  # noqa: BLE001 - reported to the user
            self.log.emit(traceback.format_exc())
            self.failed.emit(_describe(e))
        else:
            self.finished.emit(summary)
        finally:
            self.done.emit()


class ApplyWorker(_Worker):
    """Cancelling takes effect after the entry being moved; the rest stays in the plan."""

    log = Signal(str)
    progress = Signal(int, int, str)  # entries done, total, current entry (with copy size)
    finished = Signal(object)  # service.ApplyResult
    failed = Signal(str)
    done = Signal()

    def __init__(self, output_root: Path, plan_token: str | None = None):
        super().__init__()
        self.output_root, self.plan_token = Path(output_root), plan_token

    @Slot()
    def run(self) -> None:
        try:
            result = service.apply_plan(self.output_root, log=self.log.emit, progress=self.progress.emit,
                                        expected=self.plan_token, cancel=self._cancel)
        except Exception as e:  # noqa: BLE001 - reported to the user
            self.log.emit(traceback.format_exc())
            self.failed.emit(_describe(e))
        else:
            self.finished.emit(result)
        finally:
            self.done.emit()


class UndoWorker(_Worker):
    """Cancelling takes effect after the entry being restored; the next undo does the rest."""

    log = Signal(str)
    progress = Signal(int, int, str)  # entries done, total, current entry (with copy size)
    finished = Signal(object)  # (restored, errors) or None if there was nothing to undo
    failed = Signal(str)
    done = Signal()

    def __init__(self, output_root: Path):
        super().__init__()
        self.output_root = Path(output_root)

    @Slot()
    def run(self) -> None:
        try:
            result = service.undo_last(self.output_root, progress=self.progress.emit, cancel=self._cancel)
        except Exception as e:  # noqa: BLE001 - reported to the user
            self.log.emit(traceback.format_exc())
            self.failed.emit(_describe(e))
        else:
            self.finished.emit(result)
        finally:
            self.done.emit()


def start_worker(parent: QObject, worker: QObject) -> QThread:
    """Run worker.run() in a new thread; thread and worker are deleted after `done`.

    The caller must keep a Python reference to the worker until `done` arrives.
    """
    thread = QThread(parent)
    worker.moveToThread(thread)
    thread.started.connect(worker.run)
    worker.done.connect(thread.quit)
    thread.finished.connect(worker.deleteLater)
    thread.finished.connect(thread.deleteLater)
    thread.start()
    return thread
