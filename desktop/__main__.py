"""Run with:  python -m desktop   (from the app folder, like the Streamlit app)"""
import gc
import sys
import time

_T0 = time.perf_counter()       # before the heavy imports: they are part of the wait

from PySide6.QtWidgets import QApplication   # noqa: E402

from . import startup                         # noqa: E402
from .main_window import MainWindow           # noqa: E402

startup.mark("loading the app", since=_T0)

_APP = None      # kept for the life of the process — see main()


def main() -> int:
    """Open the window and tear it down IN ORDER when it closes.

    The first cut was `app = QApplication(...); win = MainWindow(); return
    app.exec()`. On return Python released the application and the window in
    whatever order it liked, and PySide then destroyed widgets whose Qt side
    was already gone: a segmentation fault in a combo box's destructor on
    every close (two macOS crash reports, 2026-11-25 — it read as "the app
    crashed", though the work was already done). So: the application object
    outlives everything (module global), and the window is stopped, deleted
    and collected while the application is still alive."""
    global _APP
    _APP = QApplication.instance() or QApplication(sys.argv)
    win = MainWindow()
    win.show()
    code = _APP.exec()
    win.shutdown()
    win.deleteLater()
    del win
    _APP.processEvents()
    gc.collect()
    _APP.processEvents()
    return code


if __name__ == "__main__":
    sys.exit(main())
