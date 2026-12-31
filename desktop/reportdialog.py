"""The leadership report's export window.

What it offers, every figure and every sentence are `leadership`'s: the
browser app's window asks the same questions and writes the same file. This
file only lays the questions out, asks where to save, and writes the bytes.
Nothing here changes the team plan, so it needs no edit control.
"""
from __future__ import annotations

import os
import re

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QFileDialog, QGridLayout, QHBoxLayout,
                               QLabel, QLineEdit, QPlainTextEdit, QPushButton, QStackedWidget,
                               QVBoxLayout, QWidget)

import leadership

from .budgetpage import scroll_layout


class ReportDialog(QDialog):
    """`line` is the line on screen, or None for the all-lines view, which
    starts on the lines `scope` (phones, chat, both) adds up."""

    def __init__(self, line: str | None = None, scope: str | None = None,
                 start_dir: str = "", parent=None):
        super().__init__(parent)
        self.setWindowTitle(leadership.TITLE)
        self.start_dir = start_dir
        self.saved = ""                       # the path of the last file written
        self.choices = leadership.plan_choices()
        self.ranges = leadership.range_choices()
        self._quiet = True                    # no rebuild while the window fills

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        body = QWidget(objectName="root")
        outer.addWidget(body)
        lay = scroll_layout(body)             # a short screen scrolls it
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(8)
        lay.addWidget(self._words(leadership.INTRO))

        lay.addWidget(QLabel("Lines of business", objectName="section"))
        grid = QGridLayout()
        self.ticks: dict[str, QCheckBox] = {}
        for i, (name, label, on) in enumerate(leadership.line_choices(line, scope)):
            box = QCheckBox(label.replace("&", "&&"))
            box.setChecked(on)
            box.toggled.connect(self.refresh)
            self.ticks[name] = box
            grid.addWidget(box, i // 2, i % 2)
        lay.addLayout(grid)

        start = self.ranges["default"]
        self.kind_box = self._combo(self.ranges["kinds"], start["kind"])
        self.month_box = self._combo(self.ranges["months"], start["month"])
        self.quarter_box = self._combo(self.ranges["quarters"], start["quarter"])
        self.from_box = self._combo(self.ranges["weeks"], start["from"])
        self.to_box = self._combo(self.ranges["weeks"], start["to"])
        weeks = QWidget()
        row = QHBoxLayout(weeks)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self._labelled("First week", self.from_box))
        row.addWidget(self._labelled("Last week", self.to_box))
        self.which = QStackedWidget()         # the picker that goes with "Dates"
        for page in (self._labelled("Month", self.month_box),
                     self._labelled("Quarter", self.quarter_box), weeks, QWidget()):
            self.which.addWidget(page)
        pick = QGridLayout()
        pick.setColumnStretch(0, 1)
        pick.setColumnStretch(1, 1)
        pick.setHorizontalSpacing(12)
        pick.addWidget(self._labelled("Dates", self.kind_box), 0, 0)
        pick.addWidget(self.which, 0, 1)

        self.plan_box = self._combo([], None)
        self._fill_plans()
        self.cmp_box = QComboBox()
        self._fill_comparisons()
        self.cmp_box.currentIndexChanged.connect(self.refresh)
        self.plan_box.setToolTip(leadership.PLAN_HELP)
        self.cmp_box.setToolTip(leadership.CMP_HELP)
        pick.addWidget(self._labelled(leadership.PLAN_LABEL, self.plan_box), 1, 0)
        pick.addWidget(self._labelled(leadership.CMP_LABEL, self.cmp_box), 1, 1)
        lay.addLayout(pick)

        self.name_edit = QLineEdit()
        self.name_edit.setMaxLength(leadership.NAME_MAX)
        self.name_edit.setToolTip(leadership.NAME_HELP)
        self.name_edit.textChanged.connect(self._typed)
        self.name_row = self._labelled(leadership.NAME_LABEL, self.name_edit)
        lay.addWidget(self.name_row)

        self.note_edit = QPlainTextEdit()
        self.note_edit.setTabChangesFocus(True)
        self.note_edit.setFixedHeight(70)
        self.note_edit.textChanged.connect(self._typed)
        lay.addWidget(self._labelled(leadership.NOTE_LABEL, self.note_edit))

        self.notice = self._words(self.choices["notice"], "warn")
        self.problem = self._words("", "warn")
        self.headline = self._words("", "reportHeadline")
        self.headline.setStyleSheet("font-size: 14px; font-weight: 700;")
        self.details = self._words("")
        for w in (self.notice, self.problem, self.headline, self.details):
            lay.addWidget(w)
        lay.addStretch(1)

        self.said = self._words("", "caption")
        self.said.setTextInteractionFlags(Qt.TextSelectableByMouse)
        lay.addWidget(self.said)
        self.export_btn = QPushButton(leadership.EXPORT_LABEL + "…")
        self.export_btn.setDefault(True)
        self.export_btn.clicked.connect(lambda: self.export())
        self.open_btn = QPushButton("Open the report")
        self.open_btn.setAutoDefault(False)
        self.open_btn.clicked.connect(lambda: self.open_file(self.saved))
        self.open_btn.setVisible(False)
        close = QPushButton("Close")
        close.setAutoDefault(False)
        close.clicked.connect(self.accept)
        row = QHBoxLayout()
        row.setContentsMargins(16, 6, 16, 12)
        row.addWidget(self.export_btn)
        row.addWidget(self.open_btn)
        row.addStretch(1)
        row.addWidget(close)
        outer.addLayout(row)                  # always in reach, never scrolled away
        self.resize(660, 600)
        self._quiet = False
        self.report: dict = {}
        self.refresh()

    # ---- small parts ----------------------------------------------------------------
    @staticmethod
    def _words(text: str, name: str = "caption") -> QLabel:
        lab = QLabel(text, objectName=name)
        lab.setTextFormat(Qt.PlainText)       # names planners typed, shown as typed
        lab.setWordWrap(True)
        lab.setVisible(bool(text))
        return lab

    @staticmethod
    def _labelled(text: str, widget: QWidget) -> QWidget:
        box = QWidget()
        lay = QVBoxLayout(box)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(3)
        lab = QLabel(text)
        lab.setBuddy(widget)
        lay.addWidget(lab)
        lay.addWidget(widget)
        return box

    def _combo(self, options, start) -> QComboBox:
        box = QComboBox()
        # a long what-if name must not set the window's width
        box.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        box.setMinimumContentsLength(12)
        for key, label in options:
            box.addItem(label, key)
        box.setCurrentIndex(max(0, box.findData(start)))
        box.currentIndexChanged.connect(self._picked)
        return box

    def _fill_plans(self) -> None:
        now = self.plan_box.currentData()
        self.plan_box.blockSignals(True)
        self.plan_box.clear()
        for p in self.choices["plans"]:
            self.plan_box.addItem(p["label"], p["id"])
        self.plan_box.setCurrentIndex(max(0, self.plan_box.findData(now)) if self.choices["plans"] else -1)
        self.plan_box.blockSignals(False)

    def _fill_comparisons(self) -> None:
        now, plan = self.cmp_box.currentData(), self.plan_box.currentData()
        self.cmp_box.blockSignals(True)
        self.cmp_box.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.cmp_box.setMinimumContentsLength(12)
        self.cmp_box.clear()
        if plan is not None:
            for key, label in leadership.comparisons(self.choices, plan):
                self.cmp_box.addItem(label, key)
            want = leadership.next_comparison(self.choices, plan, now)
            self.cmp_box.setCurrentIndex(max(0, self.cmp_box.findData(want)))
        self.cmp_box.blockSignals(False)

    # ---- picks -------------------------------------------------------------------------
    def _picked(self) -> None:
        if self._quiet:
            return
        if self.sender() is self.plan_box:
            self._fill_comparisons()          # another plan: does the comparison still fit?
        self.refresh()

    def picks(self) -> dict:
        """What is picked, as `leadership.build` takes it."""
        return {"lines": [n for n, b in self.ticks.items() if b.isChecked()],
                "dates": {"kind": self.kind_box.currentData(),
                          "month": self.month_box.currentData(),
                          "quarter": self.quarter_box.currentData(),
                          "from": self.from_box.currentData(), "to": self.to_box.currentData()},
                "plan": self.plan_box.currentData(), "compare": self.cmp_box.currentData(),
                "name": self.name_edit.text() if self.asks_name() else "",
                "note": self.note_edit.toPlainText()}

    def asks_name(self) -> bool:
        return leadership.has_sandbox(self.choices, self.plan_box.currentData(),
                                      self.cmp_box.currentData())

    def _typed(self) -> None:
        """The name and the note change no figure, so typing works nothing out;
        `export` reads them."""
        note = self.note_edit.toPlainText()
        if len(note) > leadership.NOTE_MAX:   # a text box has no length limit of its own
            self.note_edit.blockSignals(True)
            self.note_edit.setPlainText(note[:leadership.NOTE_MAX])
            self.note_edit.moveCursor(self.note_edit.textCursor().MoveOperation.End)
            self.note_edit.blockSignals(False)
        self._say("")

    def refresh(self) -> None:
        """The headline leadership would read, for what is picked now."""
        if self._quiet:
            return
        self.which.setCurrentIndex({"month": 0, "quarter": 1, "weeks": 2}.get(
            self.kind_box.currentData(), 3))
        self.name_row.setVisible(self.asks_name())
        self.report = r = leadership.build(**self.picks(), choices=self.choices)
        bad = r["problem"]
        if bad and bad == self.choices["notice"]:
            bad = ""                          # already said above
        for lab, text in ((self.problem, bad), (self.headline, r.get("headline", "")),
                          (self.details, " ".join([r.get("summary", ""), *r.get("remarks", [])]))):
            lab.setText(text)
            lab.setVisible(bool(text.strip()))
        self.export_btn.setEnabled(not r["problem"])
        self._say("")                         # what was saved is not what is picked now

    def _say(self, text: str, saved: str = "") -> None:
        self.saved = saved
        self.said.setText(text)
        self.said.setVisible(bool(text))
        self.open_btn.setVisible(bool(saved))

    # ---- the file ----------------------------------------------------------------------
    def ask_path(self, name: str) -> str:
        """Where to save; "" when cancelled. A hook: checks replace it."""
        start = self.start_dir
        if not start or not os.path.isdir(start):
            start = os.path.join(os.path.expanduser("~"), "Downloads")
            if not os.path.isdir(start):
                start = os.path.expanduser("~")
        path, _ = QFileDialog.getSaveFileName(self, leadership.EXPORT_LABEL,
                                              os.path.join(start, name), "HTML files (*.html)")
        return path

    def open_file(self, path: str) -> None:
        """Show the file in the PC's browser. A hook, like `ask_path`."""
        QDesktopServices.openUrl(QUrl.fromLocalFile(path))

    def export(self) -> str:
        """Ask where, write the file, say so. Returns the path, or ""."""
        now = leadership.plan_choices(self.choices["own"], fresh=True)
        moved = leadership.changed(self.choices, now, self.plan_box.currentData(),
                                   self.cmp_box.currentData())
        if moved:                             # never a version the planner has not looked at
            self.choices = now
            self._fill_plans()
            self._fill_comparisons()
            self.refresh()
            self._say(moved)
            return ""
        self.refresh()                        # takes the name and the note; clears what was said
        r = self.report
        if r["problem"]:
            return ""
        path = self.ask_path(r["file"])
        if not path:
            return ""
        if not re.search(r"\.html?$", path, re.I):
            path += ".html"
        try:
            with open(path, "wb") as fh:
                fh.write(leadership.file_bytes(r))
        except OSError as exc:
            self._say(f"Could not write {path}: {exc}")
            return ""
        self.start_dir = os.path.dirname(path)
        kept = leadership.keep_sandbox(self.name_edit.text()) if r["sandbox"] else ""
        self._say(" ".join(x for x in (f"Saved to {path}.", kept) if x), path)
        return path
