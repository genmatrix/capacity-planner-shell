"""The Budget page: the typed monthly headcount budget (months down, lines
across) and how the working plan's monthly average compares.

Nothing here computes a figure. The budget file, the plan's monthly headcount,
the difference and the save gate are the engine's (`hc_budget_*`), shared with
the browser app; this page draws them and collects what is typed."""
from __future__ import annotations

import math

import pandas as pd
from PySide6.QtCore import QAbstractTableModel, QModelIndex, Qt
from PySide6.QtGui import QBrush, QColor, QGuiApplication, QKeySequence
from PySide6.QtWidgets import (QCheckBox, QComboBox, QHBoxLayout, QHeaderView, QLabel,
                               QPushButton, QSplitter, QTableView, QVBoxLayout, QWidget)

import engine
import palette

from .frames import NA, FrameModel

SHOW = engine.HC_BUDGET_VIEWS


def rich(md: str) -> str:
    import re
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", md or "")


class BudgetModel(QAbstractTableModel):
    """The input grid. Months are the rows, the plan's lines the columns."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.df = pd.DataFrame(index=engine.HC_BUDGET_MONTHS)
        self.can_edit = False
        self.on_change = lambda: None
        self.rejected = ""

    def set_frame(self, df: pd.DataFrame) -> None:
        self.beginResetModel()
        self.df = df
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self.df)

    def columnCount(self, parent=QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self.df.columns)

    def flags(self, index):
        f = Qt.ItemIsEnabled | Qt.ItemIsSelectable
        return f | Qt.ItemIsEditable if self.can_edit else f

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid():
            return None
        v = self.df.iat[index.row(), index.column()]
        blank = v is None or (isinstance(v, float) and math.isnan(v))
        if role == Qt.DisplayRole:
            return "" if blank else f"{float(v):,.1f}"
        if role == Qt.EditRole:
            return "" if blank else f"{float(v):g}"
        if role == Qt.TextAlignmentRole:
            return int(Qt.AlignRight | Qt.AlignVCenter)
        return None

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        if role != Qt.DisplayRole:
            return None
        return (str(self.df.columns[section]) if orientation == Qt.Horizontal
                else str(self.df.index[section]))

    def apply(self, cells) -> bool:
        """[(row, column, text)] → the frame. Never resets the model: this is
        called from `setData` while a cell editor is still committing."""
        done, bad = [], 0
        for r, c, text in cells:
            if not (0 <= r < len(self.df) and 0 <= c < len(self.df.columns)):
                continue
            ok, v = engine.parse_hc_budget_value(text)
            if not ok:
                bad += 1
                continue
            self.df.iat[r, c] = float("nan") if v is None else v
            done.append((r, c))
        self.rejected = (f"{bad} cell(s) were not numbers between 0 and "
                         f"{engine.HC_BUDGET_LIMITS[1]:,.0f} and were left as they were."
                         if bad else "")
        if done:
            rows, cols = [d[0] for d in done], [d[1] for d in done]
            self.dataChanged.emit(self.index(min(rows), min(cols)),
                                  self.index(max(rows), max(cols)))
        if done or bad:
            self.on_change()
        return bool(done)

    def setData(self, index, value, role=Qt.EditRole):
        if role != Qt.EditRole or not index.isValid() or not self.can_edit:
            return False
        return self.apply([(index.row(), index.column(), value)])


class BudgetGrid(QTableView):
    """Copy, paste (a block from Excel) and clear on the selected cells."""

    def keyPressEvent(self, event):
        if event.matches(QKeySequence.Paste):
            self.paste_text(QGuiApplication.clipboard().text())
        elif event.matches(QKeySequence.Copy):
            QGuiApplication.clipboard().setText(self.selection_text())
        elif event.key() in (Qt.Key_Delete, Qt.Key_Backspace) and \
                self.state() != QTableView.EditingState:
            self.clear_selection()
        else:
            super().keyPressEvent(event)

    def _cells(self):
        idx = self.selectionModel().selectedIndexes()
        if not idx and self.currentIndex().isValid():
            idx = [self.currentIndex()]
        return idx

    def selection_text(self) -> str:
        idx = self._cells()
        if not idx:
            return ""
        m = self.model()
        r0, r1 = min(i.row() for i in idx), max(i.row() for i in idx)
        c0, c1 = min(i.column() for i in idx), max(i.column() for i in idx)
        return "\n".join("\t".join(m.data(m.index(r, c), Qt.EditRole) or ""
                                   for c in range(c0, c1 + 1)) for r in range(r0, r1 + 1))

    def paste_text(self, text: str) -> bool:
        idx, m = self._cells(), self.model()
        if not idx or not text or not m.can_edit:
            return False
        r0, c0 = min(i.row() for i in idx), min(i.column() for i in idx)
        lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
        if lines and lines[-1] == "":
            lines.pop()
        return m.apply([(r0 + dr, c0 + dc, cell) for dr, line in enumerate(lines)
                        for dc, cell in enumerate(line.split("\t"))])

    def clear_selection(self) -> bool:
        m = self.model()
        if not m.can_edit:
            return False
        return m.apply([(i.row(), i.column(), "") for i in self._cells()])


class DeltaModel(FrameModel):
    """The comparison table. A positive difference (the plan carries more
    people than budgeted) is amber — never red, which in this app means
    understaffed. `signed`: every column is a difference; in the side-by-side
    view only the Δ columns are."""
    signed = False

    def _is_delta(self, col: int) -> bool:
        c = self.df.columns[col]
        return self.signed or (isinstance(c, tuple) and c[-1] == engine.HC_BUDGET_DELTA)

    def data(self, index, role=Qt.DisplayRole):
        v = self.df.iat[index.row(), index.column()]
        if self._is_delta(index.column()) and not isinstance(v, str) \
                and v is not None and pd.notna(v):
            if role == Qt.DisplayRole:
                return f"{float(v):+,.1f}"
            if role == Qt.ForegroundRole and float(v) >= 0.05:
                return QBrush(QColor(palette.TIGHT))
        return super().data(index, role)

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        if role == Qt.DisplayRole and orientation == Qt.Horizontal \
                and isinstance(self.df.columns[section], tuple):
            return "\n".join(str(x) for x in self.df.columns[section])
        return super().headerData(section, orientation, role)


class ClassBudgetModel(FrameModel):
    """The New-hire classes tab's budget strip: three rows (budget, plan,
    difference), months across. The difference row is signed, and amber
    where the plan is over budget."""
    signed_row = ""

    def data(self, index, role=Qt.DisplayRole):
        v = self.df.iat[index.row(), index.column()]
        if str(self.df.index[index.row()]) == self.signed_row and v is not None and pd.notna(v):
            if role == Qt.DisplayRole:
                return f"{float(v):+,.1f}"
            if role == Qt.ForegroundRole and float(v) >= 0.05:
                return QBrush(QColor(palette.TIGHT))
        return super().data(index, role)


class BudgetView(QWidget):
    def __init__(self, session, say=lambda t: None, export=lambda pair, path: None,
                 parent=None):
        super().__init__(parent)
        self.setObjectName("budgetPage")
        self.session, self.say, self._export = session, say, export
        self._edits: dict = {}        # year -> {"frame", "base", "leads", "base_leads", "stamp"}
        self.stale = True
        self.cmp = None

        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(6)
        self.title = QLabel()
        self.title.setObjectName("h2")
        self.definition = QLabel(rich(engine.HC_BUDGET_DEFINITION))
        self.definition.setWordWrap(True)
        self.definition.setObjectName("muted")
        self.state_note = QLabel()
        self.state_note.setWordWrap(True)
        self.state_note.setObjectName("muted")
        lay.addWidget(self.title)
        lay.addWidget(self.definition)
        lay.addWidget(self.state_note)

        self.model = BudgetModel(self)
        self.model.on_change = self._edited
        self.grid = BudgetGrid()
        self.grid.setModel(self.model)
        self.grid.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.grid.verticalHeader().setDefaultSectionSize(24)

        self.leads_row = QHBoxLayout()
        self.leads_row.setSpacing(10)
        self.leads_label = QLabel("Budget includes leads for:")
        self.leads_boxes: dict[str, QCheckBox] = {}
        self.fte_box = QCheckBox(engine.HC_BUDGET_FTE_LABEL)
        self.fte_box.setToolTip(engine.HC_BUDGET_FTE_HELP)
        self.fte_box.toggled.connect(self._fte_toggled)
        self.save_btn = QPushButton("Save budget")
        self.save_btn.clicked.connect(self.save)
        self.saved_note = QLabel()
        self.saved_note.setObjectName("muted")
        act = QHBoxLayout()
        act.addWidget(self.save_btn)
        act.addWidget(self.saved_note, 1)

        top = QWidget()
        tl = QVBoxLayout(top)
        tl.setContentsMargins(0, 0, 0, 0)
        tl.addWidget(self.grid, 1)
        tl.addLayout(self.leads_row)
        tl.addWidget(self.fte_box)
        tl.addLayout(act)

        self.show_box = QComboBox()
        self.show_box.addItems(SHOW)
        self.show_box.currentIndexChanged.connect(lambda _i: self._draw_compare())
        self.export_btn = QPushButton("Export CSV…")
        self.export_btn.clicked.connect(lambda: self.export())
        head = QHBoxLayout()
        head.addWidget(QLabel("Budget vs. the working plan — show"))
        head.addWidget(self.show_box)
        head.addStretch(1)
        head.addWidget(self.export_btn)
        self.cmp_model = DeltaModel(row_names=True)
        self.cmp_table = QTableView()
        self.cmp_table.setModel(self.cmp_model)
        self.cmp_table.setEditTriggers(QTableView.NoEditTriggers)
        self.cmp_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.cmp_table.verticalHeader().setDefaultSectionSize(24)
        self.cmp_note = QLabel()
        self.cmp_note.setWordWrap(True)
        self.cmp_note.setObjectName("muted")
        bottom = QWidget()
        bl = QVBoxLayout(bottom)
        bl.setContentsMargins(0, 0, 0, 0)
        bl.addLayout(head)
        bl.addWidget(self.cmp_table, 1)
        bl.addWidget(self.cmp_note)

        split = QSplitter(Qt.Vertical)
        split.addWidget(top)
        split.addWidget(bottom)
        lay.addWidget(split, 1)

    # ---- state ---------------------------------------------------------------------
    def _stamp(self):
        rec = self.session.hc_budget_saved() or {}
        return (rec.get("saved_at"), rec.get("saved_by"), len(rec.get("history") or []),
                tuple(self.session.lob_names()))

    def _entry(self) -> dict:
        """This year's grid. Re-read from the file when it moved and nothing
        unsaved is on screen; unsaved typing is never thrown away."""
        year, stamp = self.session.year, self._stamp()
        e = self._edits.get(year)
        # A grid for a different set of lines (the plan was replaced) is never
        # kept: saving it would write blanks over lines it has no column for.
        if e is not None and list(e["frame"].columns) != self.session.lob_names():
            e = None
        if e is None or (e["stamp"] != stamp and not self._dirty(e)):
            f = self.session.hc_budget_frame()
            leads = self.session.hc_budget_leads()
            fte = self.session.hc_budget_fte()
            e = {"frame": f.copy(), "base": f.copy(), "leads": list(leads),
                 "base_leads": list(leads), "fte": fte, "base_fte": fte,
                 "stamp": stamp, "moved": False}
            self._edits[year] = e
        elif e["stamp"] != stamp:
            e["moved"] = True
        return e

    @staticmethod
    def _dirty(e: dict) -> bool:
        return ((not e["frame"].equals(e["base"])) or list(e["leads"]) != list(e["base_leads"])
                or bool(e["fte"]) != bool(e["base_fte"]))

    def dirty(self) -> bool:
        e = self._edits.get(self.session.year)
        return bool(e) and self._dirty(e)

    def unsaved_years(self) -> list[int]:
        """Every year with typed budget figures that are not in the file."""
        return sorted(y for y, e in self._edits.items() if self._dirty(e))

    def mark_stale(self) -> None:
        self.stale = True

    # ---- drawing -------------------------------------------------------------------
    def refresh(self, force: bool = False) -> None:
        """Redraw — only while the page is on screen, like the Executive View."""
        if not (self.stale or force) or not self.isVisible() and not force:
            return
        self.stale = False
        s = self.session
        e = self._entry()
        can = s.can_edit_budget()
        self.title.setText(f"Headcount budget — {s.year}")
        if self.model.df is not e["frame"]:
            self.model.set_frame(e["frame"])
        self.model.can_edit = can
        names = list(e["frame"].columns)
        if list(self.leads_boxes) != names:
            while self.leads_row.count():
                w = self.leads_row.takeAt(0).widget()
                if w is not None and w is not self.leads_label:
                    w.deleteLater()
            self.leads_boxes = {}
            self.leads_row.addWidget(self.leads_label)
            for n in names:
                box = QCheckBox(n)
                box.toggled.connect(self._leads_toggled)
                self.leads_boxes[n] = box
                self.leads_row.addWidget(box)
            self.leads_row.addStretch(1)
        for n, box in self.leads_boxes.items():
            box.blockSignals(True)
            box.setChecked(n in e["leads"])
            box.setEnabled(can)
            box.blockSignals(False)
        self.fte_box.blockSignals(True)
        self.fte_box.setChecked(bool(e["fte"]))
        self.fte_box.setEnabled(can)
        self.fte_box.blockSignals(False)
        self.definition.setText(rich(engine.hc_budget_definition(bool(e["fte"]))))
        self.state_note.setText(
            "" if can else f"Read-only — take edit control of {s.year} (Team plan) to change "
                           "the budget. It is one shared file for the team, so a Sandbox "
                           "cannot save it.")
        self.state_note.setVisible(not can)
        self._draw_saved(e, can)
        try:
            self.cmp = s.hc_budget_compare(e["frame"], e["leads"], e["fte"])
        except Exception as exc:                     # noqa: BLE001
            self.cmp = None
            self.cmp_note.setText(f"The comparison could not be drawn "
                                  f"({type(exc).__name__}: {exc}).")
        self._draw_compare()

    def _draw_saved(self, e: dict, can: bool) -> None:
        rec = self.session.hc_budget_saved() or {}
        dirty = self._dirty(e)
        bits = []
        if rec.get("saved_at"):
            bits.append(f"Last saved {rec['saved_at']} by {rec.get('saved_by', '?')}")
            bits.append(f"{len(rec.get('history') or [])} earlier save(s) kept in the file")
        else:
            bits.append("Nothing saved for this year yet")
        if dirty:
            bits.append("<b>unsaved changes on screen</b>")
        if e.get("moved") and dirty:
            bits.append("<b>the saved budget changed while you were editing — saving "
                        "replaces it with what is on your screen</b>")
        if self.model.rejected:
            bits.append(self.model.rejected)
        self.saved_note.setText(" · ".join(bits))
        self.save_btn.setEnabled(can and dirty)

    def _draw_compare(self) -> None:
        c = self.cmp
        if c is None:
            self.cmp_model.set_frame(None)
            return
        frame, signed = engine.hc_budget_view(c, self.show_box.currentText())
        self.cmp_model.signed = signed
        self.cmp_model.set_frame(frame)
        has_delta = signed or isinstance(frame.columns[0], tuple)
        legend = ("Difference = plan − budget. Amber = the plan carries more people than the "
                  "budget; a negative figure is room under the budget; — = no budget typed. "
                  if has_delta else "")
        self.cmp_note.setText(legend + (c["note"] or ""))

    # ---- actions -------------------------------------------------------------------
    def _edited(self) -> None:
        self.stale = True
        self.refresh(force=True)

    def _leads_toggled(self, _on: bool) -> None:
        e = self._entry()
        e["leads"] = [n for n, b in self.leads_boxes.items() if b.isChecked()]
        self._edited()

    def _fte_toggled(self, on: bool) -> None:
        self._entry()["fte"] = bool(on)
        self._edited()

    def save(self) -> bool:
        e = self._entry()
        rec, why = self.session.save_hc_budget(e["frame"], e["leads"], e["fte"])
        if why:
            self.say(why)
            return False
        e["base"], e["base_leads"] = e["frame"].copy(), list(e["leads"])
        e["base_fte"] = bool(e["fte"])
        e["stamp"], e["moved"] = self._stamp(), False
        self.model.rejected = ""
        self.say(f"Saved the {self.session.year} headcount budget.")
        self.stale = True
        self.refresh(force=True)
        return True

    def export(self, path: str | None = None):
        if self.cmp is None:
            return self._export(None, path)
        return self._export(engine.hc_budget_export(self.cmp, self.session.year), path)
