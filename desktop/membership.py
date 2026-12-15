"""Membership by month — the tab where month-end counts are typed or pasted.

Months down, a forecast and an actual column per membership base (org-wide,
then each line with its own count). The table, the rules and every sentence
are the engine's (`membership_view`, `set_membership_cells`); the browser app
draws the same.
"""
from __future__ import annotations

import math

from PySide6.QtCore import QAbstractTableModel, QModelIndex, Qt
from PySide6.QtWidgets import QHeaderView, QLabel, QVBoxLayout, QWidget

import engine

from .budgetview import BudgetGrid, rich


class MembershipModel(QAbstractTableModel):
    def __init__(self, session, parent=None):
        super().__init__(parent)
        self.session = session
        self.view = session.membership_view()
        self.can_edit = False
        self.on_change = lambda: None
        self.rejected = ""
        self.editing = False

    @property
    def df(self):
        return self.view["frame"]

    def reload(self) -> None:
        """Another plan, an undo, a line switched to its own base. Never
        called for this table's own edits (see `apply`)."""
        self.beginResetModel()
        self.view = self.session.membership_view()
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
            return "" if blank else f"{float(v):,.0f}"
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
        """[(row, column, text)] → the plan, as ONE undo step. Never resets
        the model: this runs from `setData` while a cell editor is committing."""
        cols = self.view["columns"]
        todo = [(cols[c][1], cols[c][2], r, text) for r, c, text in cells
                if 0 <= r < len(self.df) and 0 <= c < len(cols)]
        if not todo or not self.can_edit:
            return False
        self.editing = True
        try:
            changed, refused, replaced = self.session.set_membership_cells(todo)
            self.rejected = engine.membership_refusal(refused, replaced)
            if changed:
                self.view = self.session.membership_view()
                self.dataChanged.emit(self.index(0, 0),
                                      self.index(self.rowCount() - 1, self.columnCount() - 1))
            if changed or refused:
                self.on_change()
        finally:
            self.editing = False
        return bool(changed)

    def setData(self, index, value, role=Qt.EditRole):
        if role != Qt.EditRole or not index.isValid() or not self.can_edit:
            return False
        return self.apply([(index.row(), index.column(), value)])


class MembershipTab(QWidget):
    def __init__(self, session, on_change, parent=None):
        super().__init__(parent)
        self.session = session
        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 8, 6, 8)
        lay.addWidget(QLabel("Membership by month", objectName="section"))
        self.help = self._caption(engine.MEMBERSHIP_HELP + " " + engine.MEMBERSHIP_OWN_HELP
                                  + " Paste a column or a block straight from Excel.")
        lay.addWidget(self.help)
        self.model = MembershipModel(session)
        self.model.on_change = on_change
        self.grid = BudgetGrid()
        self.grid.setModel(self.model)
        self.grid.verticalHeader().setDefaultSectionSize(24)
        self.grid.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.grid.setFixedHeight(self.grid.horizontalHeader().sizeHint().height() + 12 * 24 + 8)
        lay.addWidget(self.grid)
        self.said = self._caption("")
        lay.addWidget(self.said)
        self.notes = self._caption("")
        lay.addWidget(self.notes)
        lay.addStretch(1)

    @staticmethod
    def _caption(md: str) -> QLabel:
        lab = QLabel(rich(md), objectName="caption")
        lab.setWordWrap(True)
        lab.setTextFormat(Qt.RichText)
        return lab

    def refresh(self) -> None:
        self.model.can_edit = self.session.editable()
        if not self.model.editing:
            self.model.reload()
        self.said.setText(rich(self.model.rejected))
        self.said.setVisible(bool(self.model.rejected))
        self.notes.setText("<br>".join(rich(n) for n in self.model.view["notes"]))
