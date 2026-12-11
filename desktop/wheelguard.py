"""The mouse wheel scrolls the page; it never changes a value.

Qt's spin boxes, drop-downs and sliders step their value when the wheel turns
over them. In a scrolling panel of inputs that means scrolling the panel
edits whichever input passes under the pointer (user report, 2026-12-11: it
"happened a lot" in the assumptions panel). So the wheel is taken away from
every such input in the app and handed to the scroll area the input sits in. Values change by typing, the arrow keys, the
input's own up/down buttons, or picking from the opened list.

The opened list of a drop-down is a separate view and still scrolls."""
from PySide6.QtCore import QEvent, QObject
from PySide6.QtWidgets import (QAbstractScrollArea, QAbstractSpinBox, QApplication, QComboBox,
                               QDial, QSlider)

# NEVER QAbstractSlider here: a scroll BAR is one, and every scroll area hands
# its wheel turns to its scroll bar — guarding it stopped all scrolling in the
# app (shipped that way for an hour, 2026-12-11).
_GUARDED = (QAbstractSpinBox, QComboBox, QSlider, QDial)
_guard = None        # one per process; kept alive here


class WheelGuard(QObject):
    def eventFilter(self, obj, ev):
        if ev.type() == QEvent.Wheel and isinstance(obj, _GUARDED):
            # Hand the turn to the scroll area the input sits in, explicitly.
            # (Leaving it "ignored" for Qt to pass up works only for wheel
            # turns from the real device, not for ones sent in code, so a
            # check could never see it.)
            area = _scroll_area_of(obj)
            if area is not None:
                QApplication.sendEvent(area.viewport(), ev)
            ev.accept()
            return True      # the input itself never sees it
        return False


def _scroll_area_of(w):
    """The nearest scroll area whose CONTENT holds `w` (None in a toolbar)."""
    child, parent = w, w.parentWidget()
    while parent is not None:
        if isinstance(parent, QAbstractScrollArea) and child is parent.viewport():
            return parent
        child, parent = parent, parent.parentWidget()
    return None


def install() -> None:
    global _guard
    app = QApplication.instance()
    if app is None or _guard is not None:
        return
    _guard = WheelGuard(app)
    app.installEventFilter(_guard)
