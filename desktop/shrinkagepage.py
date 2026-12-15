"""ACD Shrinkage — measured in-office shrinkage from the ACD export.

Draws `engine.shrinkage_view` (the browser page draws the same dict). The two
mapping tables are edited here cell by cell through the engine, saved to the
team's `acd_maps.json`, and govern every ACD-derived figure in both apps.
"""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QAbstractTableModel, QModelIndex, Qt
from PySide6.QtWidgets import (
    QComboBox, QHBoxLayout, QHeaderView, QLabel, QStyledItemDelegate, QTableView,
    QVBoxLayout, QWidget,
)

import engine
import palette as P

from .budgetpage import scroll_layout
from .charts import _brush, _pen
from .frames import FrameModel
from .budgetview import rich

BOOL_COLS = ("Include", "Count as In-Office Shrink")
KEY_COLS = ("Split", "Code")


class MapModel(QAbstractTableModel):
    """One of the two mapping tables, straight from the session. Tick boxes
    for the yes/no column; the key column is read-only. It never resets
    itself inside `setData` — the page redraws the figures, not this table."""

    def __init__(self, session, which: str, on_edit, parent=None):
        super().__init__(parent)
        self.session, self.which, self.on_edit = session, which, on_edit

    def frame(self):
        return self.session.acd_map(self.which)

    def reload(self) -> None:
        self.beginResetModel()
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()) -> int:
        f = self.frame()
        return 0 if parent.isValid() or f is None else len(f)

    def columnCount(self, parent=QModelIndex()) -> int:
        f = self.frame()
        return 0 if parent.isValid() or f is None else len(f.columns)

    def col(self, c: int) -> str:
        return str(self.frame().columns[c])

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        if role == Qt.DisplayRole and orientation == Qt.Horizontal:
            return self.col(section)
        return None

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid():
            return None
        name = self.col(index.column())
        v = self.frame().iat[index.row(), index.column()]
        if name in BOOL_COLS:
            if role == Qt.CheckStateRole:
                return Qt.Checked if bool(v) else Qt.Unchecked
            return None
        if role in (Qt.DisplayRole, Qt.EditRole):
            return str(int(v)) if name in KEY_COLS else str(v)
        return None

    def flags(self, index):
        name = self.col(index.column())
        base = Qt.ItemIsEnabled | Qt.ItemIsSelectable
        if name in BOOL_COLS:
            return base | Qt.ItemIsUserCheckable
        return base if name in KEY_COLS else base | Qt.ItemIsEditable

    def setData(self, index, value, role=Qt.EditRole):
        if not index.isValid():
            return False
        name = self.col(index.column())
        if name in BOOL_COLS:
            if role != Qt.CheckStateRole:
                return False
            value = value in (Qt.Checked, Qt.Checked.value, 2, True)
        elif role != Qt.EditRole:
            return False
        if not self.session.set_acd_map_cell(self.which, index.row(), name, value):
            return False
        self.dataChanged.emit(index, index)
        self.on_edit()
        return True


class _LobDelegate(QStyledItemDelegate):
    """The LOB cell picks from the page's own list (plan lines, mapped lines
    and "unmapped")."""

    def __init__(self, options, parent=None):
        super().__init__(parent)
        self.options = options

    def createEditor(self, parent, option, index):
        box = QComboBox(parent)
        box.addItems(list(self.options()))
        return box

    def setEditorData(self, editor, index):
        # A line that is no longer offered (renamed, or left the plan) stays
        # selectable: opening the editor must never change the cell.
        now = str(index.data(Qt.EditRole))
        if editor.findText(now) < 0:
            editor.insertItem(0, now)
        editor.setCurrentIndex(editor.findText(now))

    def setModelData(self, editor, model, index):
        if editor.currentText() != str(index.data(Qt.EditRole)):
            model.setData(index, editor.currentText(), Qt.EditRole)


def _table(model, edit: bool = False) -> QTableView:
    v = QTableView()
    v.setModel(model)
    v.verticalHeader().setVisible(False)
    v.verticalHeader().setDefaultSectionSize(24)
    v.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
    if not edit:
        v.setEditTriggers(QTableView.NoEditTriggers)
        v.setSelectionMode(QTableView.NoSelection)
        v.setFocusPolicy(Qt.NoFocus)
    return v


def _fit(view: QTableView, rows: int, most: int = 10) -> None:
    view.setFixedHeight(view.horizontalHeader().sizeHint().height()
                        + max(1, min(rows, most)) * 24 + 6)


def _label(md: str = "", name: str = "caption") -> QLabel:
    lab = QLabel(rich(md), objectName=name)
    lab.setWordWrap(True)
    lab.setTextFormat(Qt.RichText)
    return lab


class _Plot(pg.PlotWidget):
    """A plain category chart: bars (hours by category) or a line (intraday)."""

    def __init__(self, y_label: str, parent=None):
        self.axis = pg.AxisItem("bottom")
        super().__init__(parent, axisItems={"bottom": self.axis})
        self.setMenuEnabled(False)
        self.setMouseEnabled(x=False, y=False)
        self.hideButtons()
        self.showGrid(x=False, y=True, alpha=0.25)
        self.setLabel("left", y_label)
        self.setMinimumHeight(180)
        self.setMaximumHeight(230)
        self.labels: list[str] = []
        self.values = np.zeros(0)

    def set_series(self, series, line: bool) -> None:
        self.clear()
        self.labels = [str(i) for i in getattr(series, "index", [])]
        self.values = np.asarray(getattr(series, "values", []), dtype=float)
        if not len(self.values):
            return
        x = np.arange(len(self.values))
        if line:
            self.addItem(pg.PlotDataItem(x, self.values, pen=_pen(P.DEMAND, 2.5)))
            step = max(1, len(x) // 12)
            self.axis.setTicks([[(i, self.labels[i]) for i in range(0, len(x), step)]])
        else:
            self.addItem(pg.BarGraphItem(x=x, height=self.values, width=0.6,
                                         brush=_brush(P.SUPPLY, 230), pen=_pen(P.SUPPLY, 1)))
            self.axis.setTicks([[(i, s) for i, s in enumerate(self.labels)]])
        self.enableAutoRange()


class ShrinkagePage(QWidget):
    def __init__(self, session, *, say, on_change, parent=None):
        super().__init__(parent)
        self.session, self.say, self._on_change = session, say, on_change
        self.sv: dict | None = None
        self.stale = True
        self.editing = False          # True while one of this page's own cell edits is being applied
        lay = scroll_layout(self)
        lay.setContentsMargins(6, 8, 6, 8)
        lay.addWidget(QLabel(engine.SHRINKAGE_TITLE, objectName="section"))
        lay.addWidget(_label(engine.SHRINKAGE_BASIS))
        self.msg_box = QVBoxLayout()
        lay.addLayout(self.msg_box)

        self.body = QWidget()
        bl = QVBoxLayout(self.body)
        bl.setContentsMargins(0, 0, 0, 0)
        tiles = QHBoxLayout()
        self.tiles: list[tuple[QLabel, QLabel]] = []
        for _ in engine.SHRINKAGE_TILES:
            box = QWidget(objectName="tile")
            tl = QVBoxLayout(box)
            cap, val = QLabel("", objectName="tileLabel"), QLabel("—", objectName="tileValue")
            tl.addWidget(cap)
            tl.addWidget(val)
            tiles.addWidget(box, 1)
            self.tiles.append((cap, val))
        bl.addLayout(tiles)

        bl.addWidget(QLabel("Split → LOB mapping", objectName="section"))
        bl.addWidget(_label(engine.SHRINKAGE_SPLIT_HELP))
        self.split_model = MapModel(session, "splits", self._edited)
        self.split_view = _table(self.split_model, edit=True)
        self.split_view.setItemDelegateForColumn(
            1, _LobDelegate(lambda: (self.sv or {}).get("lob_options", []), self.split_view))
        bl.addWidget(self.split_view)

        bl.addWidget(QLabel("AUX reason code → category mapping", objectName="section"))
        bl.addWidget(_label(engine.SHRINKAGE_AUX_HELP))
        self.aux_model = MapModel(session, "aux", self._edited)
        self.aux_view = _table(self.aux_model, edit=True)
        bl.addWidget(self.aux_view)
        bl.addWidget(_label(engine.SHRINKAGE_SAVED_NOTE))
        self.save_note = _label("")
        bl.addWidget(self.save_note)

        bl.addWidget(QLabel("By LOB", objectName="section"))
        self.lob_model = FrameModel(row_names=True)
        self.lob_view = _table(self.lob_model)
        bl.addWidget(self.lob_view)
        bl.addWidget(QLabel("By category (% of staffed time)", objectName="section"))
        self.cat_model = FrameModel(row_names=True)
        self.cat_view = _table(self.cat_model)
        self.cat_view.verticalHeader().setVisible(True)
        bl.addWidget(self.cat_view)
        bl.addWidget(_label("Hours by category"))
        self.hours_plot = _Plot("Hours")
        bl.addWidget(self.hours_plot)
        bl.addWidget(QLabel("Intraday shape", objectName="section"))
        self.intra_plot = _Plot("In-Office Shrink %")
        bl.addWidget(self.intra_plot)
        bl.addWidget(_label(engine.SHRINKAGE_NOTE))
        lay.addWidget(self.body)
        lay.addStretch(1)

    # ---- drawing ---------------------------------------------------------------------
    def mark_stale(self) -> None:
        self.stale = True

    def messages(self) -> list[tuple[str, str]]:
        return list((self.sv or {}).get("messages") or [])

    def refresh(self, force: bool = False) -> None:
        if not (self.stale or force):
            return
        self.stale = False
        sv = self.sv = self.session.shrinkage_view()
        while self.msg_box.count():
            w = self.msg_box.takeAt(0).widget()
            if w is not None:
                w.deleteLater()
        for tone, text in sv["messages"]:
            self.msg_box.addWidget(_label(text, "warn" if tone in ("warning", "error") else "caption"))
        ok = sv["status"] == "ok"
        self.body.setVisible(ok)
        if not ok:
            return
        self.split_model.reload()
        self.aux_model.reload()
        _fit(self.split_view, self.split_model.rowCount())
        _fit(self.aux_view, self.aux_model.rowCount())
        self._draw(sv)

    def _draw(self, fig: dict) -> None:
        for (cap, val), (label, value) in zip(self.tiles, fig["tiles"]):
            cap.setText(label.upper())
            val.setText(value)
        self.lob_model.set_frame(fig["by_lob"])
        _fit(self.lob_view, 1)
        self.cat_model.set_frame(fig["pivot"].round(2))
        _fit(self.cat_view, len(fig["pivot"]), most=12)
        self.hours_plot.set_series(fig["hours"], line=False)
        self.intra_plot.set_series(fig["intraday"], line=True)

    def _edited(self) -> None:
        """A mapping cell changed: remember it for the team, redraw the
        figures (not the tables), and let the rest of the app re-roll the
        actuals with the new choices."""
        warn = self.session.save_acd_maps()
        self.save_note.setText(rich(warn))
        if self.sv and self.sv.get("df") is not None:
            self._draw(self.session.shrinkage_figures(self.sv["df"]))
        self.editing = True
        try:
            self._on_change(feeds=True)
        finally:
            self.editing = False
