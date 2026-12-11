"""The editing grids: weekly demand, roster and new-hire classes.

The model is a thin view over the LOB's own DataFrame. It decides nothing
about the plan: every typed or pasted cell goes to `Session.edit_cells`, which
applies the engine's rules (validation, carry-forward, the org-wide actual
membership mirror). What this module adds is the spreadsheet handling —
multi-cell paste, copy, clear, and the weeks-down / weeks-across switch.
"""
from __future__ import annotations

import math

import pandas as pd
from PySide6.QtCore import QAbstractTableModel, QModelIndex, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QGuiApplication, QKeySequence
from PySide6.QtWidgets import QComboBox, QHeaderView, QStyledItemDelegate, QTableView

import engine
import palette

WEEK_COL = {"demand": "Week", "roster": "Week"}       # the row identity, shown as a header


def show_number(value) -> str:
    """A grid cell as text: blank for empty, whole numbers with separators,
    otherwise up to 4 decimals with trailing zeros dropped (CPM 1.45, not 1.4500)."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    try:
        v = float(value)
    except (TypeError, ValueError):
        return str(value)
    if math.isnan(v):
        return ""
    if v == int(v) and abs(v) < 1e15:
        return f"{int(v):,}"
    return f"{v:,.4f}".rstrip("0").rstrip(".")


class GridModel(QAbstractTableModel):
    edited = Signal(dict)            # the engine's report for the last edit

    def __init__(self, session, kind: str, parent=None):
        super().__init__(parent)
        self.session, self.kind = session, kind
        self.lob: str | None = None
        self.across = False          # False: weeks down. True: weeks across.
        self._shape = (0, 0)         # what the views have been TOLD (rows, cols)

    # ---- shape --------------------------------------------------------------------
    def frame(self) -> pd.DataFrame:
        if self.lob is None or self.lob not in self.session.state.lobs:
            return pd.DataFrame()
        return self.session.state.lobs[self.lob][self.kind]

    def fields(self) -> list[str]:
        skip = WEEK_COL.get(self.kind)
        return [c for c in self.frame().columns if c != skip]

    def weeks(self) -> list[str]:
        f = self.frame()
        return f["Week"].astype(str).tolist() if "Week" in f.columns else []

    def set_lob(self, lob: str | None) -> None:
        self.beginResetModel()
        self.lob = lob
        self._shape = self._live_shape()
        self.endResetModel()

    def set_across(self, across: bool) -> None:
        if self.kind == "nh":        # classes are rows; there is no week axis
            return
        self.beginResetModel()
        self.across = bool(across)
        self._shape = self._live_shape()
        self.endResetModel()

    def refresh(self) -> None:
        """Tell the views the data moved — WITHOUT resetting the model.

        This runs inside `setData`, i.e. while the cell's editor is still
        being committed. A model reset there destroys that editor under Qt's
        feet ("commitData called with an editor that does not belong to this
        view", then a crash — the first real typing session, 2026-11-25). So:
        same shape -> dataChanged; rows or columns added/removed (a new class
        row, a deleted one, the ＋ row appearing) -> the matching insert/remove
        notification. Only a different LOB or orientation resets."""
        old_r, old_c = self._shape
        new_r, new_c = self._live_shape()
        root = QModelIndex()
        if new_r > old_r:
            self.beginInsertRows(root, old_r, new_r - 1)
            self._shape = (new_r, old_c)
            self.endInsertRows()
        elif new_r < old_r:
            self.beginRemoveRows(root, new_r, old_r - 1)
            self._shape = (new_r, old_c)
            self.endRemoveRows()
        if new_c > old_c:
            self.beginInsertColumns(root, old_c, new_c - 1)
            self._shape = (new_r, new_c)
            self.endInsertColumns()
        elif new_c < old_c:
            self.beginRemoveColumns(root, new_c, old_c - 1)
            self._shape = (new_r, new_c)
            self.endRemoveColumns()
        if new_r and new_c:
            self.dataChanged.emit(self.index(0, 0), self.index(new_r - 1, new_c - 1))
            self.headerDataChanged.emit(Qt.Vertical, 0, new_r - 1)
            self.headerDataChanged.emit(Qt.Horizontal, 0, new_c - 1)

    def _live_shape(self) -> tuple[int, int]:
        if self.lob is None or self.lob not in self.session.state.lobs:
            return (0, 0)
        recs, flds = self._n_records(), len(self.fields())
        return (flds, recs) if self.across else (recs, flds)

    def _n_records(self) -> int:
        n = len(self.frame())
        # The new-hire grid shows one blank row to type a new class into.
        return n + 1 if self.kind == "nh" and self.editable() else n

    # The counts the views were last told, never the live frame: between an
    # edit and its notification the two differ, and Qt must not see that.
    def rowCount(self, parent=QModelIndex()) -> int:
        return 0 if parent.isValid() else self._shape[0]

    def columnCount(self, parent=QModelIndex()) -> int:
        return 0 if parent.isValid() else self._shape[1]

    def cell(self, index) -> tuple[int, str]:
        """(frame row, column name) for a model index, in either orientation."""
        r, c = (index.column(), index.row()) if self.across else (index.row(), index.column())
        return r, self.fields()[c]

    # ---- permissions ----------------------------------------------------------------
    def editable(self) -> bool:
        return self.lob is not None and self.session.editable()

    def flags(self, index):
        base = Qt.ItemIsEnabled | Qt.ItemIsSelectable
        if not index.isValid():
            return base
        _, col = self.cell(index)
        if self.editable() and col not in engine.GRID_READONLY_COLS.get(self.kind, ()):
            return base | Qt.ItemIsEditable
        return base

    # ---- data ------------------------------------------------------------------------
    def value(self, index):
        row, col = self.cell(index)
        f = self.frame()
        return f.at[row, col] if row < len(f) else None

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid():
            return None
        row, col = self.cell(index)
        if role in (Qt.DisplayRole, Qt.EditRole):
            v = self.value(index)
            return "" if v is None or (not isinstance(v, str) and pd.isna(v)) \
                else (v if isinstance(v, str) else show_number(v))
        if role == Qt.TextAlignmentRole:
            return int((Qt.AlignLeft if col in engine.TEXT_GRID_COLS else Qt.AlignRight)
                       | Qt.AlignVCenter)
        if role == Qt.BackgroundRole and col in engine.GRID_READONLY_COLS.get(self.kind, ()):
            return QBrush(QColor(palette.BG))
        if role == Qt.ForegroundRole and col in engine.GRID_READONLY_COLS.get(self.kind, ()):
            return QBrush(QColor(palette.MUTED))
        if role == Qt.ToolTipRole:
            if col in engine.GRID_READONLY_COLS.get(self.kind, ()):
                return "Read-only: set from the membership figures, the same for every line."
            if col in engine.GRID_FILL_COLS.get(self.kind, ()):
                return "Carries forward to later weeks until you edit a later week."
        return None

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        field_axis = (orientation == Qt.Vertical) if self.across else (orientation == Qt.Horizontal)
        if field_axis:
            if role == Qt.DisplayRole:
                return engine.display_label(self.fields()[section])
            return None
        if self.kind == "nh":
            if role == Qt.DisplayRole:
                return "＋" if section >= len(self.frame()) else str(section + 1)
            return None
        weeks = self.weeks()
        if section >= len(weeks):
            return None
        if role == Qt.DisplayRole:
            return weeks[section][5:]
        if role == Qt.ToolTipRole:
            return f"Week of {weeks[section]}"
        return None

    def setData(self, index, value, role=Qt.EditRole) -> bool:
        if role != Qt.EditRole or not index.isValid():
            return False
        row, col = self.cell(index)
        return self.apply([(row, col, value)], explicit=False, label=f"edit {col}")

    def apply(self, changes, *, explicit: bool, label: str) -> bool:
        """Send cells to the session; redraw everything (a carried-forward
        column or a mirrored membership cell moves more than what was typed)."""
        if self.lob is None:
            return False
        report = self.session.edit_cells(self.lob, self.kind, changes,
                                         explicit=explicit, label=label)
        if report["changed"]:
            self.refresh()
        self.edited.emit(report)
        return bool(report["changed"])


class WeekChoiceDelegate(QStyledItemDelegate):
    """New-hire grid: Class Start Week is picked from the plan's own weeks."""

    def createEditor(self, parent, option, index):
        model = index.model()
        _, col = model.cell(index)
        if col != "Class Start Week":
            return super().createEditor(parent, option, index)
        box = QComboBox(parent)
        box.addItem("")
        box.addItems(model.session.state.lobs[model.lob]["demand"]["Week"].astype(str).tolist())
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


class GridView(QTableView):
    """A table that behaves like a spreadsheet range: copy, paste and clear
    work on the selected block."""

    def __init__(self, model: GridModel, parent=None):
        super().__init__(parent)
        self.setModel(model)
        self.setSelectionMode(QTableView.ContiguousSelection)
        self.setEditTriggers(QTableView.DoubleClicked | QTableView.EditKeyPressed
                             | QTableView.AnyKeyPressed | QTableView.SelectedClicked)
        self.verticalHeader().setDefaultSectionSize(24)
        self.verticalHeader().setDefaultAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        if model.kind == "nh":
            self.setItemDelegate(WeekChoiceDelegate(self))
        self.fit_columns()
        model.modelReset.connect(self.fit_columns)
        model.columnsInserted.connect(lambda *_: self.fit_columns())

    def fit_columns(self) -> None:
        """Weeks down: each column as wide as its name needs (a clipped
        "ttrition (actua" header is how two columns get confused). Weeks
        across: 52 equal week columns."""
        head, m = self.horizontalHeader(), self.model()
        if m.across:
            head.setSectionResizeMode(QHeaderView.Interactive)
            head.setDefaultSectionSize(78)
            for c in range(m.columnCount()):
                self.setColumnWidth(c, 78)
            return
        head.setMinimumSectionSize(84)
        fm = head.fontMetrics()
        for c in range(m.columnCount()):
            name = m.headerData(c, Qt.Horizontal) or ""
            self.setColumnWidth(c, max(84, fm.horizontalAdvance(str(name)) + 34))

    def keyPressEvent(self, event):
        if event.matches(QKeySequence.Paste):
            self.paste_text(QGuiApplication.clipboard().text())
        elif event.matches(QKeySequence.Copy):
            QGuiApplication.clipboard().setText(self.selection_text())
        elif event.key() in (Qt.Key_Delete, Qt.Key_Backspace) and \
                self.state() != QTableView.EditingState:
            self.clear_selection()
        elif event.modifiers() & Qt.ControlModifier and event.key() == Qt.Key_D:
            self.fill(down=True)
        elif event.modifiers() & Qt.ControlModifier and event.key() == Qt.Key_R:
            self.fill(down=False)
        else:
            super().keyPressEvent(event)

    def _block(self) -> tuple[int, int, int, int] | None:
        idx = self.selectionModel().selectedIndexes()
        if not idx:
            cur = self.currentIndex()
            return (cur.row(), cur.column(), cur.row(), cur.column()) if cur.isValid() else None
        rows, cols = [i.row() for i in idx], [i.column() for i in idx]
        return min(rows), min(cols), max(rows), max(cols)

    def selection_text(self) -> str:
        b = self._block()
        if b is None:
            return ""
        r0, c0, r1, c1 = b
        m = self.model()
        return "\n".join("\t".join((m.data(m.index(r, c), Qt.EditRole) or "").replace(",", "")
                                   for c in range(c0, c1 + 1))
                         for r in range(r0, r1 + 1))

    def paste_text(self, text: str) -> bool:
        """Paste a tab/newline block (what Excel copies) starting at the
        top-left of the selection. Cells that fall outside the grid are
        dropped; the new-hire grid grows to take extra rows."""
        b = self._block()
        m = self.model()
        if b is None or not text or not m.editable():
            return False
        r0, c0 = b[0], b[1]
        lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
        if lines and lines[-1] == "":
            lines.pop()                              # Excel ends the block with a newline
        fields = m.fields()
        n_rec_max = None if m.kind == "nh" else len(m.frame())
        changes = []
        for dr, line in enumerate(lines):
            for dc, cell in enumerate(line.split("\t")):
                r, c = r0 + dr, c0 + dc
                rec, fld = (c, r) if m.across else (r, c)
                if fld >= len(fields) or (n_rec_max is not None and rec >= n_rec_max):
                    continue
                changes.append((rec, fields[fld], cell))
        return m.apply(changes, explicit=True, label="paste") if changes else False

    def fill(self, down: bool) -> bool:
        """Excel's Ctrl+D / Ctrl+R: copy the first row (or first column) of the
        selected block into the rest of it."""
        b = self._block()
        m = self.model()
        if b is None or not m.editable():
            return False
        r0, c0, r1, c1 = b
        changes = []
        for r in range(r0, r1 + 1):
            for c in range(c0, c1 + 1):
                if (down and r == r0) or (not down and c == c0):
                    continue
                src = m.index(r0, c) if down else m.index(r, c0)
                dst = m.index(r, c)
                if not (m.flags(dst) & Qt.ItemIsEditable):
                    continue
                rec, col = m.cell(dst)
                if rec < len(m.frame()):
                    changes.append((rec, col, m.data(src, Qt.EditRole)))
        return m.apply(changes, explicit=True,
                       label="fill down" if down else "fill right") if changes else False

    def clear_selection(self) -> bool:
        m = self.model()
        if not m.editable():
            return False
        changes = []
        for i in self.selectionModel().selectedIndexes() or [self.currentIndex()]:
            if i.isValid() and (m.flags(i) & Qt.ItemIsEditable):
                rec, col = m.cell(i)
                if rec < len(m.frame()):
                    changes.append((rec, col, ""))
        return m.apply(changes, explicit=True, label="clear") if changes else False

    def selected_records(self) -> list[int]:
        m = self.model()
        return sorted({m.cell(i)[0] for i in self.selectionModel().selectedIndexes()})
