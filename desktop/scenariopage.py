"""The Hiring Scenarios page: change a COPY of one line's classes and read
what it does to staffing and to the headcount budget.

Nothing here computes or words anything: the page draws
`engine.hiring_scenario_view` — the same dict the browser page draws. The
class table edits the copy only; the plan changes when Apply is pressed, as
one undo step."""
from __future__ import annotations

import pandas as pd
from PySide6.QtCore import QAbstractTableModel, QModelIndex, Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QAbstractItemView, QComboBox, QHBoxLayout, QHeaderView, QLabel,
                               QLineEdit, QPushButton, QScrollArea, QSpinBox, QStyledItemDelegate,
                               QTableView, QVBoxLayout, QWidget)

import time

import engine
import palette as P

from .budgetpage import FmtModel, _note, _table
from .charts import ScenarioChart
from .execview import _section, rich

WEEK_COL = "Class Start Week"
PCT_COLS = ("Training Attr %", "Coaching Attr %")


def _text(md: str = "") -> QLabel:
    lab = QLabel(rich(md))
    lab.setWordWrap(True)
    lab.setTextFormat(Qt.RichText)
    return lab


class ScenarioModel(QAbstractTableModel):
    """The scenario's classes, editable. A refused entry changes nothing and is
    said (`refused`); the model never resets itself inside `setData`."""
    edited = Signal()
    refused = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.df = pd.DataFrame()
        self.weeks: list[str] = []

    def set_frame(self, df: pd.DataFrame, weeks: list[str]) -> None:
        self.beginResetModel()
        self.df, self.weeks = df.reset_index(drop=True), list(weeks)
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self.df)

    def columnCount(self, parent=QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self.df.columns)

    def flags(self, index):
        return Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsEditable

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        if role != Qt.DisplayRole:
            return None
        return str(self.df.columns[section]) if orientation == Qt.Horizontal else str(section + 1)

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid() or role not in (Qt.DisplayRole, Qt.EditRole):
            return None
        v = self.df.iat[index.row(), index.column()]
        if v is None or (not isinstance(v, str) and pd.isna(v)):
            return ""
        return v if isinstance(v, str) else f"{float(v):g}"

    def setData(self, index, value, role=Qt.EditRole) -> bool:
        if role != Qt.EditRole or not index.isValid():
            return False
        col = self.df.columns[index.column()]
        text = str(value).strip()
        if col == WEEK_COL:
            if text and text not in self.weeks:
                self.refused.emit(f"{text} is not a week of this plan — pick one from the list.")
                return False
            new = text or None
        elif not text:
            new = float("nan")
        else:
            num = pd.to_numeric(text.replace(",", ""), errors="coerce")
            if pd.isna(num):
                self.refused.emit(f"{col}: “{text}” is not a number — nothing changed.")
                return False
            if num < 0 or (col in PCT_COLS and num > 100):
                self.refused.emit(f"{col} cannot be {'negative' if num < 0 else 'above 100'} "
                                  "— nothing changed.")
                return False
            new = float(num)
        old = self.df.iat[index.row(), index.column()]
        if (new == old) or (not isinstance(new, str) and new is not None and pd.isna(new)
                            and not isinstance(old, str) and old is not None and pd.isna(old)):
            return True
        self.df.iat[index.row(), index.column()] = new
        self.dataChanged.emit(index, index, [Qt.DisplayRole, Qt.EditRole])
        self.edited.emit()
        return True


class _WeekDelegate(QStyledItemDelegate):
    """Class Start Week is picked from the plan's own weeks."""

    def createEditor(self, parent, option, index):
        if index.model().df.columns[index.column()] != WEEK_COL:
            return super().createEditor(parent, option, index)
        box = QComboBox(parent)
        box.addItem("")
        box.addItems(index.model().weeks)
        return box

    def setEditorData(self, editor, index):
        if isinstance(editor, QComboBox):
            editor.setCurrentText(index.data(Qt.EditRole) or "")
        else:
            super().setEditorData(editor, index)

    def setModelData(self, editor, model, index):
        if isinstance(editor, QComboBox):
            model.setData(index, editor.currentText(), Qt.EditRole)
        else:
            super().setModelData(editor, model, index)


class _BudgetModel(FmtModel):
    """Months the scenario is over budget read in amber (and the sentence
    above the table says so in words)."""

    def __init__(self, parent=None):
        super().__init__(row_names=True, parent=parent)
        self.over: set[str] = set()

    def data(self, index, role=Qt.DisplayRole):
        if role == Qt.ForegroundRole and index.isValid() \
                and self.df.columns[index.column()] == "Scenario − budget" \
                and str(self.df.index[index.row()]) in self.over:
            return QColor(P.AMBER_LT)
        return super().data(index, role)


class ScenarioPage(QScrollArea):
    def __init__(self, session, *, say, on_change, on_line=None, export=None, ask=None,
                 parent=None):
        super().__init__(parent)
        self.session, self.say, self._on_change = session, say, on_change
        self._on_line = on_line              # tells the window which line this page is on
        self.stale, self.sv = True, None
        # Keyed by (plan year, line): a scenario belongs to ONE year's calendar
        # (audit 2026-12-12, 1.1 — keyed by line alone, a 2026 class showed up
        # in 2027 whenever both years' class tables matched).
        self.scen: dict[tuple, pd.DataFrame] = {}    # (year, line) -> the scenario's classes
        self.seed: dict[tuple, pd.DataFrame] = {}    # (year, line) -> the plan classes it began from
        # (year, line) -> up to four named alternatives; kept for the session
        # only, and never dropped when the plan's own classes move
        self.saved: dict[tuple, list] = {}
        self._disk_years: set = set()        # plan years already read from disk
        self._disk_tried: dict = {}
        self._disk_noted: set = set()
        self._export, self.cmp = export, None
        # (year, line) -> {"name", "base"}: the saved scenario the class table
        # was LOADED from, with the plan classes it was saved against
        self.loaded: dict[tuple, dict] = {}
        self._ask, self.review = ask or (lambda text: False), None
        self.setWidgetResizable(True)
        body = QWidget()
        self.setWidget(body)
        lay = QVBoxLayout(body)
        lay.setContentsMargins(14, 10, 14, 10)

        lay.addWidget(_section(engine.HIRING_SCENARIOS_PAGE))
        lay.addWidget(_note(engine.HIRING_SCENARIOS_INTRO))
        self.message = QLabel("", objectName="warn")
        self.message.setWordWrap(True)
        lay.addWidget(self.message)

        row = QHBoxLayout()
        row.addWidget(QLabel("Line of business"))
        self.lob_box = QComboBox()
        row.addWidget(self.lob_box)
        row.addSpacing(18)
        row.addWidget(QLabel(engine.SCENARIO_WINDOW_LABEL))
        self.window_box = QComboBox()
        self.window_box.setToolTip(engine.SCENARIO_WINDOW_HELP)
        row.addWidget(self.window_box)
        row.addStretch(1)
        lay.addLayout(row)

        # ---- the classes -------------------------------------------------------------
        self.class_title = _section("")
        lay.addWidget(self.class_title)
        lay.addWidget(_note(engine.SCENARIO_CLASSES_NOTE))
        brow = QHBoxLayout()
        brow.addWidget(QLabel("Seats"))
        self.seats = QSpinBox()
        self.seats.setRange(-500, 500)
        self.seats.setToolTip(engine.SCENARIO_ADD_HELP)
        brow.addWidget(self.seats)
        self.add_btn = QPushButton(engine.SCENARIO_ADD_LABEL)
        self.add_btn.setToolTip(engine.SCENARIO_ADD_HELP)
        self.new_btn = QPushButton(engine.SCENARIO_NEW_CLASS_LABEL)
        self.remove_btn = QPushButton("Remove selected class")
        self.reset_btn = QPushButton(engine.SCENARIO_RESET_LABEL)
        for b in (self.add_btn, self.new_btn, self.remove_btn, self.reset_btn):
            brow.addWidget(b)
        brow.addStretch(1)
        lay.addLayout(brow)
        mrow = QHBoxLayout()
        mrow.addWidget(QLabel("Weeks"))
        self.shift_weeks = QSpinBox()
        self.shift_weeks.setRange(-26, 26)
        self.shift_weeks.setValue(4)
        self.shift_weeks.setToolTip(engine.SCENARIO_MOVE_HELP)
        mrow.addWidget(self.shift_weeks)
        self.move_btn = QPushButton(engine.SCENARIO_MOVE_LABEL)
        self.move_btn.setToolTip(engine.SCENARIO_MOVE_HELP)
        self.dup_btn = QPushButton(engine.SCENARIO_DUP_LABEL)
        for b in (self.move_btn, self.dup_btn):
            mrow.addWidget(b)
        mrow.addStretch(1)
        lay.addLayout(mrow)
        self.class_model = ScenarioModel()
        self.class_table = QTableView()
        self.class_table.setModel(self.class_model)
        self.class_table.setItemDelegate(_WeekDelegate(self.class_table))
        self.class_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.class_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.class_table.verticalHeader().setDefaultSectionSize(24)
        self.class_table.setFixedHeight(24 * 3 + 30)      # fitted to its rows in _draw
        lay.addWidget(self.class_table)
        self.skipped = _text()
        self.skipped.setObjectName("warn")
        lay.addWidget(self.skipped)
        # Apply sits with the table it applies (UX review 2026-12-12)
        arow = QHBoxLayout()
        self.apply_btn = QPushButton(engine.SCENARIO_APPLY_LABEL)
        self.apply_btn.setObjectName("primary")
        arow.addWidget(self.apply_btn)
        self.apply_note = _note()
        arow.addWidget(self.apply_note, 1)
        lay.addLayout(arow)
        # shown only for a scenario saved against OLDER plan classes
        self.review_text = _text()
        self.review_text.setObjectName("warn")
        lay.addWidget(self.review_text)
        self.review_model = FmtModel()
        self.review_table = _table(self.review_model)
        lay.addWidget(self.review_table)

        # ---- named alternatives, side by side ---------------------------------------------
        lay.addWidget(_section(engine.SCENARIO_COMPARE_TITLE))
        lay.addWidget(_note(engine.SCENARIO_COMPARE_NOTE))
        srow = QHBoxLayout()
        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText(engine.SCENARIO_NAME_LABEL)
        self.name_edit.setMaxLength(engine.SCENARIO_NAME_MAX)
        self.name_edit.setMaximumWidth(220)
        srow.addWidget(self.name_edit)
        self.save_btn = QPushButton(engine.SCENARIO_SAVE_LABEL)
        srow.addWidget(self.save_btn)
        srow.addSpacing(16)
        self.saved_box = QComboBox()
        self.saved_box.setMinimumWidth(180)
        srow.addWidget(self.saved_box)
        self.load_btn = QPushButton(engine.SCENARIO_LOAD_LABEL)
        self.delete_btn = QPushButton(engine.SCENARIO_DELETE_LABEL)
        self.cmp_export_btn = QPushButton("Export CSV…")
        for b in (self.load_btn, self.delete_btn, self.cmp_export_btn):
            srow.addWidget(b)
        srow.addStretch(1)
        lay.addLayout(srow)
        self.cmp_status = _text()
        lay.addWidget(self.cmp_status)
        self.cmp_model = FmtModel()
        self.cmp_table = _table(self.cmp_model)
        self.cmp_table.setFixedHeight(24 * len(engine.SCENARIO_COMPARE_MEASURES) + 30)
        lay.addWidget(self.cmp_table)
        self.cmp_notes = _text()
        self.cmp_notes.setObjectName("warn")
        lay.addWidget(self.cmp_notes)

        # ---- staffing ------------------------------------------------------------------
        lay.addWidget(_section("Staffing"))
        self.headline = _text()
        lay.addWidget(self.headline)
        self.window_note = _note()
        lay.addWidget(self.window_note)
        self.gaps = _text()
        self.gaps.setObjectName("warn")
        lay.addWidget(self.gaps)
        self.facts_model = FmtModel()
        self.facts_table = _table(self.facts_model)
        self.facts_table.setFixedHeight(24 * 7 + 30)
        lay.addWidget(self.facts_table)
        self.chart = ScenarioChart()
        self.chart.setMinimumHeight(260)
        lay.addWidget(self.chart)

        lay.addWidget(_section("Class timeline"))
        lay.addWidget(_note(engine.SCENARIO_TIMELINE_NOTE))
        self.timeline_model = FmtModel()
        self.timeline_table = _table(self.timeline_model)
        self.timeline_table.setFixedHeight(24 * 3 + 30)
        lay.addWidget(self.timeline_table)

        # ---- headcount against budget -------------------------------------------------------
        lay.addWidget(_section("Headcount against budget"))
        self.budget_line = _text()
        lay.addWidget(self.budget_line)
        self.budget_notes = _note()
        lay.addWidget(self.budget_notes)
        self.budget_model = _BudgetModel()
        self.budget_table = _table(self.budget_model)
        self.budget_table.setFixedHeight(24 * 13 + 30)
        lay.addWidget(self.budget_table)
        lay.addWidget(_note(engine.SCENARIO_HC_DEFINITION))

        lay.addWidget(_section("Week by week"))
        self.weekly_model = FmtModel()
        self.weekly_table = _table(self.weekly_model)
        self.weekly_table.setMinimumHeight(260)
        lay.addWidget(self.weekly_table)
        lay.addStretch(1)

        for key, label in engine.SCENARIO_WINDOWS:
            self.window_box.addItem(label, key)
        self.window_key = "auto"             # until the planner picks one
        self.lob_box.currentTextChanged.connect(lambda _t: self.refresh(force=True))
        self.lob_box.activated.connect(self._line_picked)
        self.window_box.activated.connect(self._window_picked)
        self.move_btn.clicked.connect(self.move_classes)
        self.dup_btn.clicked.connect(self.duplicate_classes)
        self.class_model.edited.connect(self._edited)
        self.class_model.refused.connect(self._say_here)
        self.add_btn.clicked.connect(self.add_seats)
        self.new_btn.clicked.connect(self.new_class)
        self.remove_btn.clicked.connect(self.remove_class)
        self.reset_btn.clicked.connect(self.reset)
        self.apply_btn.clicked.connect(self.apply)
        self.save_btn.clicked.connect(self.save_scenario)
        self.name_edit.returnPressed.connect(self.save_scenario)
        self.load_btn.clicked.connect(self.load_scenario)
        self.delete_btn.clicked.connect(self.delete_scenario)
        self.cmp_export_btn.clicked.connect(lambda: self.export_compare())

    # ---- named alternatives ------------------------------------------------------------------
    def saved_list(self, lob: str | None = None) -> list:
        self._hydrate()
        return self.saved.get(self._key(lob or self.lob()), [])

    RETRY_SEC = 30.0          # a file that could not be reached is not retried per redraw

    def _hydrate(self, force: bool = False) -> bool:
        """Read this user's saved scenarios for the plan year ONCE per window
        (one small file, off the share) — never at startup. True once the
        file HAS been read for the year. A read that failed is tried again
        (at most every `RETRY_SEC`, or at once before a write): until it
        succeeds nothing is written, so a failed read never costs a scenario."""
        year = self.session.year
        if year in self._disk_years:
            return True
        now = time.monotonic()
        if not force and now - self._disk_tried.get(year, -1e9) < self.RETRY_SEC:
            return False
        self._disk_tried[year] = now
        got = engine.hiring_saved_read()
        if got["state"] != "unreachable":
            self._disk_years.add(year)
            for line, entries in got["lines"].items():
                k = (year, line)
                self.saved[k] = engine.hiring_saved_merge(self.saved.get(k, []), entries)
        if got["note"] and (year, got["state"]) not in self._disk_noted:
            self._disk_noted.add((year, got["state"]))
            self._say_here(got["note"])
        return year in self._disk_years

    def _store(self, lob: str) -> str:
        if not self._hydrate(force=True):
            return engine.SCENARIO_NOT_KEPT.format(what="read")
        return engine.hiring_saved_write(lob, self.saved.get(self._key(lob), []))

    def _draw_compare(self, lob: str) -> None:
        saved = self.saved_list(lob)
        names = [sc["name"] for sc in saved]
        if [self.saved_box.itemText(i) for i in range(self.saved_box.count())] != names:
            keep = self.saved_box.currentText()
            self.saved_box.clear()
            self.saved_box.addItems(names)
            if keep in names:
                self.saved_box.setCurrentText(keep)
        for w in (self.saved_box, self.load_btn, self.delete_btn, self.cmp_export_btn,
                  self.cmp_status, self.cmp_table):
            w.setVisible(bool(saved))
        if not saved:
            self.cmp = None
            self.cmp_notes.setVisible(False)
            return
        cmp = self.cmp = self.session.hiring_scenario_compare(
            lob, saved, self.scen_frame(lob), self.window_key)
        self.cmp_status.setText(rich(cmp["status"] + " " + cmp["window_note"]))
        self.cmp_model.set_table(cmp["frame"])
        self.cmp_notes.setText(rich("<br>".join(cmp["notes"])))
        self.cmp_notes.setVisible(bool(cmp["notes"]))

    def save_scenario(self) -> bool:
        lob = self.lob()
        # only a TYPED name: an empty box never overwrites the one selected
        name = self.name_edit.text()
        new, said, ok = engine.scenario_save(self.saved_list(lob), name, self.scen_frame(lob),
                                             base=engine.scenario_classes(lob))
        if ok:
            self.saved[self._key(lob)] = new
            self.name_edit.clear()
            said += self._store(lob)
        self._say_here(said)
        self._draw_compare(lob)
        if ok:
            self.saved_box.setCurrentText(" ".join(name.split()))
        return ok

    def load_scenario(self) -> None:
        lob, name = self.lob(), self.saved_box.currentText()
        sc = next((s for s in self.saved_list(lob) if s["name"] == name), None)
        if sc is None:
            return
        self.loaded[self._key(lob)] = {"name": name, "base": sc.get("base")}
        # a COPY: editing the table afterwards never changes what was saved
        self._replace(lob, sc["classes"].copy(),
                      f"'{name}' loaded into the class table — nothing is applied yet.")

    def delete_scenario(self) -> None:
        lob = self.lob()
        before = len(self.saved_list(lob))
        self.saved[self._key(lob)], said = engine.scenario_delete(
            self.saved_list(lob), self.saved_box.currentText())
        if len(self.saved[self._key(lob)]) < before:
            said += self._store(lob)
        self._say_here(said)
        self._draw_compare(lob)

    def export_compare(self, path: str | None = None):
        if self._export is None:
            return None
        return self._export(self.cmp["export"] if self.cmp else None, path)

    # ---- state -------------------------------------------------------------------------
    def mark_stale(self) -> None:
        self.stale = True

    def lob(self) -> str:
        return self.lob_box.currentText()

    def _say_here(self, text: str) -> None:
        self.message.setText(text)
        self.message.setVisible(bool(text))
        if text:
            self.say(text)

    def _weeks(self, lob: str) -> list[str]:
        return self.session.state.lobs[lob]["demand"]["Week"].astype(str).tolist()

    def _fill_lines(self) -> None:
        names = list(self.session.state.lobs)
        if [self.lob_box.itemText(i) for i in range(self.lob_box.count())] == names:
            return
        keep = self.lob()
        self.lob_box.blockSignals(True)
        self.lob_box.clear()
        self.lob_box.addItems(names)
        if names:
            cur = getattr(self.session, "lob", None)
            pick = keep if keep in names else (cur if cur in names else engine._default_lob(names))
            self.lob_box.setCurrentText(pick)
        self.lob_box.blockSignals(False)

    def _key(self, lob: str) -> tuple:
        return (self.session.year, lob)

    def scen_frame(self, lob: str | None = None) -> pd.DataFrame:
        """The scenario's classes for `lob` (the line on screen) in this plan year."""
        return self.scen[self._key(lob or self.lob())]

    def _sync_seed(self, lob: str) -> bool:
        """The scenario for `lob`, started from the plan's classes — and
        started AGAIN when the plan's own classes moved under it. True when it
        was (re)started."""
        plan_now, k = engine.scenario_classes(lob), self._key(lob)
        if k in self.scen and self.seed[k].equals(plan_now):
            return False
        lost = k in self.scen and not self.scen[k].equals(self.seed[k]) \
            and not self.scen[k].equals(plan_now)
        self.scen[k], self.seed[k] = plan_now.copy(), plan_now.copy()
        self.loaded.pop(k, None)             # the table is the plan's again
        if lost:
            self._say_here("The plan's classes changed, so the scenario was reset to them.")
        return True

    # ---- drawing -----------------------------------------------------------------------
    def refresh(self, force: bool = False) -> None:
        if not (self.stale or force):
            return
        self.stale = False
        self._fill_lines()
        lob = self.lob()
        if not lob or lob not in self.session.state.lobs:
            return
        year = self.session.year
        for gone in [k for k in self.scen
                     if k[0] == year and k[1] not in self.session.state.lobs]:
            self.scen.pop(gone), self.seed.pop(gone, None)
        restarted = self._sync_seed(lob)
        if restarted or self.class_model.df is not self.scen[self._key(lob)] \
                or self.class_model.weeks != self._weeks(lob):
            self._load_classes(lob)
        self._draw(lob)

    def _load_classes(self, lob: str) -> None:
        # set_frame keeps the frame it is given, so an edit lands in the stored scenario
        k = self._key(lob)
        self.scen[k] = self.scen[k].reset_index(drop=True)
        self.class_model.set_frame(self.scen[k], self._weeks(lob))
        self.scen[k] = self.class_model.df

    def _edited(self) -> None:
        self._say_here("")
        self._draw(self.lob())

    def _draw(self, lob: str) -> None:
        sv = self.sv = self.session.hiring_scenario_view(lob, self.scen_frame(lob),
                                                         self.window_key)
        self.window_box.blockSignals(True)
        self.window_box.setCurrentIndex(self.window_box.findData(sv["window"]["key"]))
        self.window_box.blockSignals(False)
        self.window_note.setText(rich(sv["window"]["note"]))
        rows = len(self.scen_frame(lob))
        self.class_table.setFixedHeight(24 * min(max(rows, 3), 8) + 30)
        self.timeline_model.set_table(sv["timeline"], sv["timeline_formats"])
        self.timeline_table.setFixedHeight(24 * min(max(len(sv["timeline"]), 2), 8) + 30)
        self.class_title.setText(f"Classes — {lob}")
        self.skipped.setText(rich("<br>".join(sv["skipped"])))
        self.skipped.setVisible(bool(sv["skipped"]))
        self.headline.setText(rich(sv["headline"]))
        self.gaps.setText(rich(sv["gaps_note"]))
        self.gaps.setVisible(bool(sv["gaps_note"]))
        self.facts_model.set_table(sv["facts"])
        self.chart.set_data(sv["chart"])
        self.budget_line.setText(rich(sv["budget_line"]))
        self.budget_notes.setText(rich(" ".join(sv["budget_notes"])))
        self.budget_notes.setVisible(bool(sv["budget_notes"]))
        self.budget_model.over = set(sv["over_months"])
        self.budget_model.set_table(sv["budget"], sv["budget_formats"])
        self.weekly_model.set_table(sv["weekly"], sv["weekly_formats"])
        can = self.session.editable()
        self.apply_btn.setEnabled(can and sv["can_apply"])
        self.apply_note.setText(
            "Applying needs edit control or a Sandbox; the scenario itself is yours to change "
            "either way." if not can else
            "Fix or remove the classes named above before applying." if sv["problems"] else
            "Not applied yet — the plan is unchanged until you apply." if sv["changed"] else "")
        self.reset_btn.setEnabled(sv["changed"])
        self.remove_btn.setEnabled(len(self.scen_frame(lob)) > 0)
        ld = self.loaded.get(self._key(lob))
        rv = self.review = engine.scenario_apply_review(
            lob, self.scen_frame(lob), ld["base"] if ld else None)
        show = rv["needs_confirm"] and sv["changed"]
        self.review_text.setText(rich(rv["text"]))
        self.review_model.set_table(rv["frame"])
        self.review_table.setFixedHeight(24 * min(max(len(rv["frame"]), 1), 8) + 30)
        self.review_text.setVisible(show)
        self.review_table.setVisible(show)
        self._draw_compare(lob)

    # ---- actions on the scenario copy ----------------------------------------------------
    def _replace(self, lob: str, df: pd.DataFrame, said: str = "") -> None:
        self.scen[self._key(lob)] = df
        self._load_classes(lob)
        self._say_here(said)
        self._draw(lob)

    def _line_picked(self, _i: int) -> None:
        if self._on_line:
            self._on_line(self.lob())

    def set_line(self, lob: str) -> None:
        """Follow the window's line (one line context across the app)."""
        self._fill_lines()               # the box is empty until the page first draws
        if lob and self.lob_box.findText(lob) >= 0 and lob != self.lob():
            self.lob_box.blockSignals(True)      # one redraw, and only when on screen
            self.lob_box.setCurrentText(lob)
            self.lob_box.blockSignals(False)
            self.mark_stale()
            if self.isVisible():
                self.refresh()

    def _window_picked(self, _i: int) -> None:
        self.window_key = self.window_box.currentData()
        self._draw(self.lob())

    def _selected_rows(self) -> list[int]:
        return sorted({i.row() for i in self.class_table.selectionModel().selectedIndexes()})

    def move_classes(self) -> None:
        lob = self.lob()
        df, said = engine.scenario_shift(self.scen_frame(lob), self._selected_rows(),
                                         self.shift_weeks.value(), lob)
        self._replace(lob, df, said)

    def duplicate_classes(self) -> None:
        lob = self.lob()
        df, said = engine.scenario_duplicate(self.scen_frame(lob), self._selected_rows(), lob)
        self._replace(lob, df, said)

    def add_seats(self) -> None:
        lob = self.lob()
        df, said = engine.scenario_add_seats(self.scen_frame(lob), self.seats.value(), lob)
        self._replace(lob, df, said)

    def new_class(self) -> None:
        lob = self.lob()
        df, said = engine.scenario_new_class(self.scen_frame(lob), lob)
        self._replace(lob, df, said)

    def remove_class(self) -> None:
        lob = self.lob()
        rows = sorted({i.row() for i in self.class_table.selectionModel().selectedIndexes()})
        if not rows:
            self._say_here("Select a class in the table first, then remove it.")
            return
        self._replace(lob, self.scen_frame(lob).drop(index=rows).reset_index(drop=True),
                      f"{len(rows)} class(es) removed from the scenario.")

    def reset(self) -> None:
        lob = self.lob()
        self.loaded.pop(self._key(lob), None)
        self._replace(lob, engine.scenario_classes(lob), "Scenario reset to the plan's classes.")

    def apply(self) -> bool:
        lob = self.lob()
        ld = self.loaded.get(self._key(lob))
        base = ld["base"] if ld else None
        res = self.session.apply_hiring_scenario(lob, self.scen_frame(lob), base=base)
        if res.get("needs_confirm"):
            # the review is on the page; the question repeats its headline
            rv = res["review"]
            if not self._ask(rv["text"].replace("**", "") + "\n\nReplace the plan's classes "
                             "with this scenario?"):
                self._say_here("Not applied — the plan's classes are unchanged.")
                return False
            res = self.session.apply_hiring_scenario(lob, self.scen_frame(lob), base=base,
                                                     confirmed=True)
        if res["ok"]:
            self.loaded.pop(self._key(lob), None)
            self._on_change()             # recompute; the page restarts from the new plan
        self._say_here(res["message"])
        return res["ok"]
