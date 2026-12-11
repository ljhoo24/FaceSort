"""GUI entry point: `facesort-gui` / `python -m facesort.gui.app [--smoke MS]`."""
from __future__ import annotations

import argparse
import sys
import traceback

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication, QMessageBox

from facesort.gui.main_window import MainWindow


def _install_excepthook(dialog: bool = True) -> None:
    """Show uncaught exceptions (e.g. raised in slots) instead of dying silently in a windowed exe."""
    showing = False

    def hook(etype, value, tb):
        nonlocal showing
        text = "".join(traceback.format_exception(etype, value, tb))
        if sys.stderr is not None:  # None in a windowed (no console) build
            sys.stderr.write(text)
        if not dialog or showing or QApplication.instance() is None:
            return
        showing = True
        try:
            box = QMessageBox(QMessageBox.Icon.Critical, "FaceSort - 오류", f"예기치 못한 오류가 발생했습니다.\n\n{value}")
            box.setDetailedText(text)
            box.exec()
        finally:
            showing = False

    sys.excepthook = hook


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv if argv is None else argv)
    parser = argparse.ArgumentParser(prog="facesort-gui")
    parser.add_argument("--smoke", type=int, metavar="MS", help="quit after MS milliseconds (build check)")
    args, qt_args = parser.parse_known_args(argv[1:])

    app = QApplication.instance() or QApplication(argv[:1] + qt_args)
    app.setOrganizationName("FaceSort")
    app.setApplicationName("FaceSort")
    app.setStyle("Fusion")  # follows the Windows light/dark setting consistently
    _install_excepthook(dialog=args.smoke is None)  # never block a smoke run on a dialog

    win = MainWindow()
    win.show()
    if args.smoke is not None:
        QTimer.singleShot(args.smoke, app.quit)
    else:
        QTimer.singleShot(0, win.offer_previous_plan)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
