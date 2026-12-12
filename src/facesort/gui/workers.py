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
    return f"{type(e).__name__}: {e}"


class AnalysisWorker(QObject):
    progress = Signal(int, int, str)  # done, total, current file name
    log = Signal(str)
    finished = Signal(object)  # service.RunSummary
    failed = Signal(str)
    cancelled = Signal()
    done = Signal()

    def __init__(self, input_root: Path, output_root: Path, cfg: Config, cpu: bool = False):
        super().__init__()
        self.input_root, self.output_root = Path(input_root), Path(output_root)
        self.cfg, self.cpu = cfg, cpu
        self._cancel = threading.Event()
        # held for the worker's whole life: releasing DirectML sessions early has crashed before
        self.analyzer = None

    def cancel(self) -> None:
        """Thread-safe; takes effect after the current video."""
        self._cancel.set()

    def cancel_requested(self) -> bool:
        return self._cancel.is_set()

    def _make_analyzer(self):
        self.analyzer = service.make_analyzer(self.cfg, self.cpu, log=self.log.emit)
        return self.analyzer

    @Slot()
    def run(self) -> None:
        try:
            summary = service.run_analysis(
                self.input_root, self.output_root, self.cfg, cpu=self.cpu,
                log=self.log.emit, progress=self.progress.emit, cancel=self._cancel,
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


class ApplyWorker(QObject):
    log = Signal(str)
    progress = Signal(int, int, str)  # entries done, total, current entry (with copy size)
    finished = Signal(object)  # service.ApplyResult
    failed = Signal(str)
    done = Signal()

    def __init__(self, output_root: Path):
        super().__init__()
        self.output_root = Path(output_root)

    @Slot()
    def run(self) -> None:
        try:
            result = service.apply_plan(self.output_root, log=self.log.emit, progress=self.progress.emit)
        except Exception as e:  # noqa: BLE001 - reported to the user
            self.log.emit(traceback.format_exc())
            self.failed.emit(_describe(e))
        else:
            self.finished.emit(result)
        finally:
            self.done.emit()


class UndoWorker(QObject):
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
            result = service.undo_last(self.output_root, progress=self.progress.emit)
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
