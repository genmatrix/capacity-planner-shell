"""The plan table: weeks across, metrics down — the Capacity Plan page's
table as a Qt model. Formatting rules come from the engine's own constants so
the two front ends cannot print a row differently."""
from __future__ import annotations

import math

import pandas as pd
from PySide6.QtCore import QAbstractTableModel, QModelIndex, Qt
from PySide6.QtGui import QBrush, QColor, QFont

import engine
import palette

NA = "—"


def format_cell(row: str, value) -> str:
    """One plan cell as text: counts at 0dp with separators, FTE at 1dp, and
    the rows whose meaning is in the decimals at their own precision."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return NA
    try:
        v = float(value)
    except (TypeError, ValueError):
        return str(value)
    if math.isnan(v):
        return NA
    if row in engine._PLAN_COUNT_ROWS:
        return f"{v:,.0f}"
    return f"{v:,.{engine._PLAN_PRECISION.get(row, 1)}f}"


class PlanTableModel(QAbstractTableModel):
    def __init__(self, plan: pd.DataFrame | None = None, parent=None):
        super().__init__(parent)
        self._rows: list[str] = []
        self._weeks: list[str] = []
        self._grid = pd.DataFrame()
        self._notes: dict[str, str] = {}
        if plan is not None:
            self.set_plan(plan)

    def set_plan(self, plan: pd.DataFrame, notes: dict | None = None) -> None:
        """`notes` = {week: text}: those weeks' heads carry a dot and show
        the note on hover."""
        self.beginResetModel()
        self._notes = {str(w)[:10]: t for w, t in (notes or {}).items()}
        grid = plan.set_index("Week").T
        self._weeks = [str(w) for w in grid.columns]
        self._rows = [str(r) for r in grid.index]
        self._grid = grid
        self.endResetModel()

    # ---- Qt model ----------------------------------------------------------------
    def rowCount(self, parent=QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self._rows)

    def columnCount(self, parent=QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self._weeks)

    def raw(self, row: int, col: int):
        return self._grid.iat[row, col]

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid():
            return None
        name = self._rows[index.row()]
        value = self._grid.iat[index.row(), index.column()]
        if role == Qt.DisplayRole:
            return format_cell(name, value)
        if role == Qt.TextAlignmentRole:
            return int(Qt.AlignRight | Qt.AlignVCenter)
        if name == "Net FTE" and value is not None and not pd.isna(value):
            # The colour IS the verdict: the reserved status colours, never
            # brand red (red on this screen always means understaffed).
            short = float(value) < 0
            if role == Qt.BackgroundRole:
                return QBrush(QColor(palette.SHORT_BG if short else palette.COVERED_BG))
            if role == Qt.ForegroundRole:
                return QBrush(QColor(palette.SHORT if short else palette.COVERED))
            if role == Qt.FontRole:
                f = QFont()
                f.setBold(True)
                return f
        return None

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        if orientation == Qt.Horizontal:
            note = self._notes.get(self._weeks[section][:10])
            if role == Qt.DisplayRole:                   # mm-dd, as the web table
                return self._weeks[section][5:] + (" •" if note else "")
            if role == Qt.ToolTipRole:
                return f"Week of {self._weeks[section]}" + (f"\n{note}" if note else "")
        else:
            if role == Qt.DisplayRole:
                return engine.display_label(self._rows[section])
            if role == Qt.ToolTipRole:
                return engine._PLAN_ROW_FORMULAS.get(self._rows[section])
        return None
