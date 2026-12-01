"""A read-only table over any DataFrame — the reconciliation (metrics down,
weeks across) and the month-by-month attrition table."""
from __future__ import annotations

import math

import pandas as pd
from PySide6.QtCore import QAbstractTableModel, QModelIndex, Qt
from PySide6.QtGui import QBrush, QColor

import palette

NA = "—"


class FrameModel(QAbstractTableModel):
    """`row_names=True`: the frame's index is the row header (reconciliation).
    `tone_var=True`: rows whose name ends in "Var" get coloured ink only —
    never a tint, or every third row of a Plan/Actual/Var triple reads as
    stripes rather than as meaning."""

    def __init__(self, row_names: bool = False, tone_var: bool = False,
                 week_headers: bool = False, parent=None):
        super().__init__(parent)
        self.df = pd.DataFrame()
        self.row_names, self.tone_var, self.week_headers = row_names, tone_var, week_headers

    def set_frame(self, df: pd.DataFrame | None) -> None:
        self.beginResetModel()
        self.df = pd.DataFrame() if df is None else df
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self.df)

    def columnCount(self, parent=QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self.df.columns)

    @staticmethod
    def text(v) -> str:
        if v is None:
            return NA
        if isinstance(v, str):
            return v
        try:
            f = float(v)
        except (TypeError, ValueError):
            return str(v)
        return NA if math.isnan(f) else f"{f:,.1f}"

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid():
            return None
        v = self.df.iat[index.row(), index.column()]
        if role == Qt.DisplayRole:
            return self.text(v)
        if role == Qt.TextAlignmentRole:
            return int((Qt.AlignLeft if isinstance(v, str) else Qt.AlignRight) | Qt.AlignVCenter)
        if role == Qt.ForegroundRole and self.tone_var and \
                str(self.df.index[index.row()]).endswith("Var") and not isinstance(v, str) \
                and pd.notna(v):
            return QBrush(QColor(palette.SHORT if float(v) < 0 else palette.COVERED))
        return None

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        if role != Qt.DisplayRole:
            return None
        if orientation == Qt.Horizontal:
            name = str(self.df.columns[section])
            return name[5:] if self.week_headers else name
        return str(self.df.index[section]) if self.row_names else str(section + 1)
