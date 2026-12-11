"""The mouse wheel scrolls the page; it never changes a value.

Qt's spin boxes, drop-downs and sliders step their value when the wheel turns
over them. In a scrolling panel of inputs that means scrolling the panel
edits whichever input passes under the pointer (user report, 2026-12-11: it
"happened a lot" in the assumptions panel). So the wheel is taken away from
every such input in the app and handed to whatever is behind it, which is
normally the scroll area. Values change by typing, the arrow keys, the
input's own up/down buttons, or picking from the opened list.

The opened list of a drop-down is a separate view and still scrolls."""
from PySide6.QtCore import QEvent, QObject
from PySide6.QtWidgets import QAbstractSlider, QAbstractSpinBox, QApplication, QComboBox

_GUARDED = (QAbstractSpinBox, QComboBox, QAbstractSlider)
_guard = None        # one per process; kept alive here


class WheelGuard(QObject):
    def eventFilter(self, obj, ev):
        if ev.type() == QEvent.Wheel and isinstance(obj, _GUARDED):
            ev.ignore()      # not accepted: Qt offers it to the parent (the scroll area)
            return True      # and the input itself never sees it
        return False


def install() -> None:
    global _guard
    app = QApplication.instance()
    if app is None or _guard is not None:
        return
    _guard = WheelGuard(app)
    app.installEventFilter(_guard)
