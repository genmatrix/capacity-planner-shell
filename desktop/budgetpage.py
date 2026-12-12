"""The Budget page: Grain and Metric pickers over four sections — the volume
and FTE rollup, the typed headcount budget (`budgetview.BudgetView`), the
locked budget with its drift, and scenario compare.

Nothing here computes a figure or words a message. Every table, tile, format
string and gate is the engine's (`budget_rollup`, `budget_lock_view`,
`lock_budget`, `budget_drift_view`, `budget_assumption_view`,
`scenario_compare`, `save_member_variants`), shared with the browser app."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QHBoxLayout, QHeaderView,
                               QLabel, QLineEdit, QListWidget, QListWidgetItem, QPushButton,
                               QSplitter, QTableView, QTabWidget, QVBoxLayout, QWidget)

import engine
import palette as P

from .budgetview import BudgetView, rich
from .charts import _Legend, _brush, _pen
from .execview import ROLE, StatTile
from .frames import NA, FrameModel

ROLES = {**ROLE, "tight": P.TIGHT}


class FmtModel(FrameModel):
    """A read-only table printed with the engine's own format strings — one
    for the whole table, or one per column (the strings the browser's table
    uses, so both apps print a figure the same way)."""

    def __init__(self, row_names: bool = False, short_periods: bool = False, parent=None):
        super().__init__(row_names=row_names, parent=parent)
        self.formats = None
        self.short_periods = short_periods      # "2026-01 Jan" heads read "Jan"

    def set_table(self, df, formats=None) -> None:
        self.formats = formats
        self.set_frame(df)

    def _fmt(self, col: int):
        f = self.formats
        return f.get(self.df.columns[col]) if isinstance(f, dict) else f

    def data(self, index, role=Qt.DisplayRole):
        if role == Qt.DisplayRole and index.isValid():
            v = self.df.iat[index.row(), index.column()]
            if isinstance(v, str):
                return v
            if v is None or pd.isna(v):
                return NA
            fmt = self._fmt(index.column())
            try:
                if fmt:
                    return fmt.format(float(v))
                if isinstance(v, (int, np.integer)) and not isinstance(v, bool):
                    return f"{int(v):,}"
                if self.formats is None:        # as stored: no invented precision
                    return f"{float(v):,.3f}".rstrip("0").rstrip(".")
            except (TypeError, ValueError):
                return str(v)
        return super().data(index, role)

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        if role == Qt.DisplayRole and orientation == Qt.Horizontal and self.short_periods:
            return _period_tick(self.df.columns[section])
        if role == Qt.ToolTipRole and orientation == Qt.Horizontal:
            return str(self.df.columns[section])
        return super().headerData(section, orientation, role)


def _table(model, stretch: bool = True) -> QTableView:
    t = QTableView()
    t.setModel(model)
    t.verticalHeader().setVisible(model.row_names)
    t.setEditTriggers(QTableView.NoEditTriggers)
    t.verticalHeader().setDefaultSectionSize(24)
    if stretch:
        t.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
    else:
        t.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        t.horizontalHeader().setStretchLastSection(True)
    return t


def _note(text: str = "") -> QLabel:
    lab = QLabel(rich(text), objectName="muted")
    lab.setWordWrap(True)
    return lab


def _italic(html: str) -> str:
    """The lock note is Markdown italic at the end of the status line."""
    import re
    return re.sub(r" · _(.+)_$", r" · <i>\1</i>", html)


def _period_tick(p) -> str:
    return str(p).split(" ")[-1]


class PeriodBars(QWidget):
    """One bar per period, or a group of bars per period (one per scenario).
    Hovering reads the period's figures out underneath."""

    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)
        self.legend = _Legend()
        lay.addWidget(self.legend)
        self.axis = pg.AxisItem("bottom")
        self.plot = pg.PlotWidget(axisItems={"bottom": self.axis})
        self.plot.setMenuEnabled(False)
        self.plot.setMouseEnabled(x=False, y=False)
        self.plot.hideButtons()
        self.plot.showGrid(x=False, y=True, alpha=0.25)
        self.plot.getAxis("left").enableAutoSIPrefix(False)
        self.plot.getAxis("left").setWidth(78)
        self.plot.setMinimumHeight(150)
        lay.addWidget(self.plot, 1)
        self.readout = QLabel("", objectName="muted")
        lay.addWidget(self.readout)
        self.periods: list[str] = []
        self.series: dict[str, np.ndarray] = {}
        self.fmt = "{:,.1f}"
        self.plot.scene().sigMouseMoved.connect(self._moved)

    def set_data(self, periods, series: dict, colours: list, y_title: str,
                 fmt: str = "{:,.1f}") -> None:
        self.plot.clear()
        self.periods = [str(p) for p in periods]
        self.series = {k: np.asarray(v, dtype=float) for k, v in series.items()}
        self.fmt = fmt
        self.plot.setLabel("left", y_title)
        n = max(1, len(self.series))
        width = 0.8 / n
        x = np.arange(len(self.periods))
        for i, (name, vals) in enumerate(self.series.items()):
            ok = np.isfinite(vals)
            colour = colours[i % len(colours)]
            self.plot.addItem(pg.BarGraphItem(
                x=x[ok] - 0.4 + width * (i + 0.5), height=vals[ok], width=width * 0.92,
                brush=_brush(colour, 230), pen=_pen(colour, 1)))
        self.axis.setTicks([[(i, _period_tick(p)) for i, p in enumerate(self.periods)]])
        self.legend.set_items([(name, colours[i % len(colours)], "area")
                               for i, name in enumerate(self.series)] if n > 1 else [])
        self.plot.enableAutoRange()
        self.readout.setText("")

    def hover_text(self, i: int) -> str:
        if not (0 <= i < len(self.periods)):
            return ""
        parts = [self.periods[i]]
        for name, vals in self.series.items():
            if np.isfinite(vals[i]):
                parts.append(f"{name} {self.fmt.format(vals[i])}")
        return "   ·   ".join(parts)

    def _moved(self, pos) -> None:
        if not self.periods or not self.plot.sceneBoundingRect().contains(pos):
            self.readout.setText("")
            return
        i = int(round(self.plot.getPlotItem().vb.mapSceneToView(pos).x()))
        self.readout.setText(self.hover_text(max(0, min(len(self.periods) - 1, i))))


class _Tiles(QWidget):
    def __init__(self, n: int, parent=None):
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)
        self.tiles = [StatTile() for _ in range(n)]
        for t in self.tiles:
            lay.addWidget(t, 1)
        self.setMaximumHeight(96)

    def set_tiles(self, tiles) -> None:
        for i, w in enumerate(self.tiles):
            w.setVisible(i < len(tiles))
            if i < len(tiles):
                w.set_tile(tiles[i])
                w.spark.set_data(tiles[i].get("spark"),
                                 ROLES.get(tiles[i].get("spark_role", ""), P.SUPPLY))
                w.spark.setVisible(bool(tiles[i].get("spark")))


class _Section(QWidget):
    """A sub-page that redraws only while it is the one on screen."""

    def __init__(self, page, parent=None):
        super().__init__(parent)
        self.page = page
        self.stale = True

    @property
    def session(self):
        return self.page.session

    def mark_stale(self) -> None:
        self.stale = True

    def refresh(self, force: bool = False) -> None:
        if not (self.stale or force):
            return
        self.stale = False
        try:
            self.draw()
        except Exception as exc:                     # noqa: BLE001
            self.page.say(f"This part of the Budget page could not be drawn "
                          f"({type(exc).__name__}: {exc}).")

    def draw(self) -> None:                          # pragma: no cover
        raise NotImplementedError


class RollupView(_Section):
    """Contacts and FTE of the working plan, by month or quarter."""

    def __init__(self, page, parent=None):
        super().__init__(page, parent)
        self.roll = None
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 6, 0, 0)
        lay.setSpacing(6)
        self.caption = _note()
        self.warning = QLabel()
        self.warning.setWordWrap(True)
        self.warning.setStyleSheet(f"color: {P.AMBER_LT}; font-weight: 600;")
        self.drivers = QLabel()
        self.drivers.setWordWrap(True)
        self.tiles = _Tiles(4)
        self.model = FmtModel(row_names=True, short_periods=True)
        self.table = _table(self.model)
        self.note = _note()
        self.chart = PeriodBars()
        self.export_btn = QPushButton("Export CSV…")
        self.export_btn.clicked.connect(lambda: self.export())
        self.foot = _note()
        row = QHBoxLayout()
        row.addWidget(self.foot, 1)
        row.addWidget(self.export_btn)
        for w in (self.caption, self.warning, self.drivers, self.tiles):
            lay.addWidget(w)
        split = QSplitter(Qt.Vertical)
        split.addWidget(self.table)
        split.addWidget(self.chart)
        split.setSizes([320, 260])
        lay.addWidget(split, 1)
        lay.addWidget(self.note)
        lay.addLayout(row)

    def draw(self) -> None:
        s = self.session
        self.caption.setText(rich(engine.BUDGET_PAGE_CAPTION.format(yr=s.year)))
        r = self.roll = s.budget_rollup(self.page.grain(), self.page.metric())
        have = r is not None
        for w in (self.drivers, self.tiles, self.table, self.chart, self.export_btn):
            w.setVisible(have)
        if not have:
            self.warning.setText("No LOBs in the plan yet.")
            self.warning.setVisible(True)
            self.note.setText("")
            self.foot.setText("")
            return
        self.warning.setText(rich(r["no_demand"] or ""))
        self.warning.setVisible(bool(r["no_demand"]))
        self.drivers.setText(rich(r["drivers"]))
        self.tiles.set_tiles(r["tiles"])
        self.model.set_table(r["grid"], r["format"])
        self.note.setText(r["note"])
        self.note.setVisible(bool(r["note"]))
        ch = r["chart"]
        self.chart.set_data(ch["Period"], {r["metric"]: ch[r["metric"]]},
                            [ROLES[r["chart_role"]]], r["metric"], r["format"])
        self.foot.setText(r["caption"])

    def export(self, path: str | None = None):
        return self.page.export(None if self.roll is None else self.roll["export"], path)


class LockView(_Section):
    """The locked budget of the year, how far the working plan has drifted
    from it, and which assumptions moved."""

    def __init__(self, page, parent=None):
        super().__init__(page, parent)
        self.lk = self.dv = self.av = None
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 6, 0, 0)
        lay.setSpacing(6)
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.history = _note()
        self.pick = QComboBox()
        self.pick.setMinimumWidth(320)
        self.note_edit = QLineEdit()
        self.note_edit.setPlaceholderText("Note (optional) — approved by Finance")
        self.confirm = QCheckBox()
        self.lock_btn = QPushButton("Lock as the budget")
        self.clear_btn = QPushButton("Clear the baseline")
        self.why = _note()
        self.confirm.toggled.connect(lambda _on: self._enable())
        self.lock_btn.clicked.connect(lambda: self.lock())
        self.clear_btn.clicked.connect(lambda: self.clear())
        ctl = QHBoxLayout()
        ctl.addWidget(QLabel("Version to lock as the budget"))
        ctl.addWidget(self.pick, 1)
        ctl.addWidget(self.note_edit, 1)
        act = QHBoxLayout()
        act.addWidget(self.confirm)
        act.addWidget(self.lock_btn)
        act.addWidget(self.clear_btn)
        act.addStretch(1)
        self.controls = QWidget()
        cl = QVBoxLayout(self.controls)
        cl.setContentsMargins(0, 0, 0, 0)
        cl.addLayout(ctl)
        cl.addLayout(act)
        for w in (self.status, self.history, self.controls, self.why):
            lay.addWidget(w)

        # ---- drift
        self.drift_title = QLabel(objectName="h2")
        self.drift_note = _note()
        self.problem = QLabel()
        self.problem.setWordWrap(True)
        self.problem.setStyleSheet(f"color: {P.AMBER_LT}; font-weight: 600;")
        self.tiles = _Tiles(3)
        self.by_lob = QCheckBox("Break out by line of business")
        self.by_lob.toggled.connect(lambda _on: self.refresh(force=True))
        self.drift_export = QPushButton("Export CSV…")
        self.drift_export.clicked.connect(lambda: self.export_drift())
        drow = QHBoxLayout()
        drow.addWidget(self.by_lob)
        drow.addStretch(1)
        drow.addWidget(self.drift_export)
        self.drift_model = FmtModel()
        self.drift_table = _table(self.drift_model)
        self.drift_caption = _note()
        self.drift_box = QWidget()
        dl = QVBoxLayout(self.drift_box)
        dl.setContentsMargins(0, 0, 0, 0)
        for w in (self.drift_title, self.drift_note, self.tiles):
            dl.addWidget(w)
        dl.addLayout(drow)
        dl.addWidget(self.drift_table, 1)
        dl.addWidget(self.drift_caption)

        # ---- assumptions
        self.as_title = QLabel(objectName="h2")
        self.as_note = _note()
        self.as_head = QLabel()
        self.as_head.setWordWrap(True)
        self.only = QCheckBox("Show only what changed")
        self.only.setChecked(True)
        self.only.toggled.connect(lambda _on: self.refresh(force=True))
        self.as_export = QPushButton("Export CSV…")
        self.as_export.clicked.connect(lambda: self.export_assumptions())
        arow = QHBoxLayout()
        arow.addWidget(self.only)
        arow.addStretch(1)
        arow.addWidget(self.as_export)
        self.as_model = FmtModel()
        self.as_table = _table(self.as_model, stretch=False)
        self.as_empty = _note()
        self.as_caption = _note()
        self.as_box = QWidget()
        al = QVBoxLayout(self.as_box)
        al.setContentsMargins(0, 0, 0, 0)
        for w in (self.as_title, self.as_note, self.as_head):
            al.addWidget(w)
        al.addLayout(arow)
        al.addWidget(self.as_table, 1)
        al.addWidget(self.as_empty)
        al.addWidget(self.as_caption)

        lay.addWidget(self.problem)
        self.split = QSplitter(Qt.Vertical)
        self.split.addWidget(self.drift_box)
        self.split.addWidget(self.as_box)
        self.split.setSizes([460, 300])
        lay.addWidget(self.split, 1)

    def _enable(self) -> None:
        lk = self.lk or {}
        sure = (not lk.get("ptr")) or self.confirm.isChecked()
        self.lock_btn.setEnabled(bool(lk.get("can")) and sure and self.pick.count() > 0)
        self.clear_btn.setEnabled(bool(lk.get("can")) and sure)

    def draw(self) -> None:
        s = self.session
        lk = self.lk = s.budget_lock_view()
        ptr = lk["ptr"]
        # The "yes, replace it" tick belongs to ONE baseline: another year, or
        # a baseline someone else moved, needs its own confirmation.
        about = (s.year, (ptr or {}).get("version"), (ptr or {}).get("locked_at"))
        if about != getattr(self, "_confirm_about", about):
            self.confirm.blockSignals(True)
            self.confirm.setChecked(False)
            self.confirm.blockSignals(False)
        self._confirm_about = about
        self.status.setText(_italic(rich(lk["status"])) if ptr else lk["empty"])
        self.history.setText("<br>".join(lk["history"]))
        self.history.setVisible(bool(lk["history"]))
        self.controls.setVisible(lk["can"])
        self.why.setText(lk["why"])
        self.why.setVisible(bool(lk["why"]))
        keep = self.pick.currentText()
        self.pick.blockSignals(True)
        self.pick.clear()
        self.pick.addItems(list(lk["options"]))
        if keep in lk["options"]:
            self.pick.setCurrentText(keep)
        self.pick.blockSignals(False)
        self.lock_btn.setText(lk["lock_label"])
        self.confirm.setText(lk["confirm"])
        self.confirm.setVisible(bool(ptr))
        self.clear_btn.setVisible(bool(ptr))
        self._enable()

        dv = self.dv = s.budget_drift_view(self.page.grain(), self.by_lob.isChecked())
        problem = (dv or {}).get("problem", "")
        self.problem.setText(problem)
        self.problem.setVisible(bool(problem))
        show = dv is not None and not problem
        self.drift_box.setVisible(show)
        if show:
            self.drift_title.setText(dv["title"])
            self.drift_note.setText(dv["note"])
            self.tiles.set_tiles(dv["tiles"])
            self.tiles.setVisible(bool(dv["tiles"]))
            self.drift_model.set_table(dv["grid"], dv["formats"])
            self.drift_caption.setText(dv["caption"])
        av = self.av = s.budget_assumption_view(self.only.isChecked()) if show else None
        self.as_box.setVisible(av is not None)
        if av is not None:
            self.as_title.setText(av["title"])
            self.as_note.setText(av["note"])
            self.as_head.setText(rich(av["headline"]))
            self.as_model.set_table(av["grid"])
            self.as_table.setVisible(not av["grid"].empty)
            self.as_empty.setText(av["empty"])
            self.as_empty.setVisible(av["grid"].empty)
            self.as_caption.setText(rich(av["caption"]))

    def lock(self, label: str | None = None, note: str | None = None) -> bool:
        lk = self.lk or self.session.budget_lock_view()
        label = self.pick.currentText() if label is None else label
        j = lk["options"].get(label)
        if j is None:
            self.page.say("Pick a published version to lock.")
            return False
        ok, msg = self.session.lock_budget(j, self.note_edit.text() if note is None else note)
        self._after(ok, msg)
        return ok

    def clear(self) -> bool:
        ok, msg = self.session.clear_budget_lock()
        self._after(ok, msg)
        return ok

    def _after(self, ok: bool, msg: str) -> None:
        self.page.say(msg)
        if ok:
            self.confirm.setChecked(False)
            self.note_edit.clear()
            self.page.changed()

    def export_drift(self, path: str | None = None):
        return self.page.export(None if not self.dv or self.dv.get("problem")
                                else self.dv["export"], path)

    def export_assumptions(self, path: str | None = None):
        return self.page.export(None if self.av is None else self.av["export"], path)


class ScenarioView(_Section):
    """Two to four scenarios recomputed side by side, and the builder that
    saves member-growth variants of the working plan as personal what-ifs."""

    def __init__(self, page, parent=None):
        super().__init__(page, parent)
        self.sc = None
        self._picked: list[str] | None = None
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 6, 0, 0)
        lay.setSpacing(6)
        lay.addWidget(_note(engine.SCENARIO_CAPTION))

        # ---- builder
        self.build_note = _note()
        self.names = [QLineEdit(), QLineEdit()]
        self.targets = []
        brow = QHBoxLayout()
        for i, ed in enumerate(self.names):
            sp = QDoubleSpinBox()
            sp.setRange(0.0, 50_000_000.0)
            sp.setDecimals(0)
            sp.setSingleStep(1000.0)
            sp.setGroupSeparatorShown(True)
            self.targets.append(sp)
            brow.addWidget(QLabel(f"Variant {i + 1}"))
            brow.addWidget(ed)
            brow.addWidget(QLabel("year-end members"))
            brow.addWidget(sp)
        self.build_btn = QPushButton("Save as personal what-ifs")
        self.build_btn.clicked.connect(lambda: self.save_variants())
        brow.addWidget(self.build_btn)
        self.builder = QWidget()
        bl = QVBoxLayout(self.builder)
        bl.setContentsMargins(0, 0, 0, 0)
        bl.addLayout(brow)
        lay.addWidget(self.build_note)
        lay.addWidget(self.builder)
        self._seeded_for = None

        # ---- picker
        self.list = QListWidget()
        self.list.setMaximumHeight(120)
        self.list.itemChanged.connect(self._ticked)
        self.base = QComboBox()
        self.base.currentIndexChanged.connect(lambda _i: self.refresh(force=True))
        prow = QHBoxLayout()
        left = QVBoxLayout()
        left.addWidget(QLabel(f"Scenarios (2–{engine.SCENARIO_MAX})"))
        left.addWidget(self.list)
        right = QVBoxLayout()
        right.addWidget(QLabel("Base scenario (Δ reference)"))
        right.addWidget(self.base)
        self.export_btn = QPushButton("Export CSV…")
        self.export_btn.clicked.connect(lambda: self.export())
        right.addWidget(self.export_btn)
        right.addStretch(1)
        prow.addLayout(left, 2)
        prow.addLayout(right, 1)
        lay.addLayout(prow)
        self.message = QLabel()
        self.message.setWordWrap(True)
        lay.addWidget(self.message)

        self.head_model = FmtModel(row_names=True)
        self.head_table = _table(self.head_model, stretch=False)
        self.per_model = FmtModel(row_names=True)
        self.per_table = _table(self.per_model)
        self.chart = PeriodBars()
        self.note = _note()
        self.split = QSplitter(Qt.Vertical)
        for w in (self.head_table, self.per_table, self.chart):
            self.split.addWidget(w)
        self.split.setSizes([200, 220, 220])
        lay.addWidget(self.split, 1)
        lay.addWidget(self.note)

    # ---- state
    def picks(self) -> list[str]:
        return [self.list.item(i).text() for i in range(self.list.count())
                if self.list.item(i).checkState() == Qt.Checked]

    def set_picks(self, labels, base: str | None = None) -> None:
        self._picked = list(labels)[:engine.SCENARIO_MAX]
        self._want_base = base
        self.refresh(force=True)

    def _ticked(self, item: QListWidgetItem) -> None:
        picks = self.picks()
        if len(picks) > engine.SCENARIO_MAX:
            self.list.blockSignals(True)
            item.setCheckState(Qt.Unchecked)
            self.list.blockSignals(False)
            self.page.say(f"Compare at most {engine.SCENARIO_MAX} scenarios at a time.")
            return
        self._picked = picks
        self.refresh(force=True)

    def draw(self) -> None:
        s = self.session
        seed = s.member_variant_seed()
        self.builder.setVisible(seed is not None)
        self.build_note.setText(rich(seed["caption"] if seed else engine.MEMBER_VARIANT_NEEDS))
        key = (s.year, None if seed is None else tuple(seed["variants"]))
        if seed is not None and key != self._seeded_for:
            self._seeded_for = key
            for (nm, val), ed, sp in zip(seed["variants"], self.names, self.targets):
                ed.setText(nm)
                sp.setValue(val)

        labels = s.scenario_labels()
        if self._picked is None:
            self._picked = labels[:1]
        self._picked = [x for x in self._picked if x in labels]
        self.list.blockSignals(True)
        self.list.clear()
        for lab in labels:
            it = QListWidgetItem(lab)
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
            it.setCheckState(Qt.Checked if lab in self._picked else Qt.Unchecked)
            self.list.addItem(it)
        self.list.blockSignals(False)
        want = getattr(self, "_want_base", None) or self.base.currentText()
        self._want_base = None
        self.base.blockSignals(True)
        self.base.clear()
        self.base.addItems(self._picked)
        if want in self._picked:
            self.base.setCurrentText(want)
        self.base.blockSignals(False)

        enough = len(self._picked) >= 2
        sc = self.sc = (s.scenario_compare(self._picked, self.base.currentText(),
                                           self.page.grain(), self.page.metric())
                        if enough else None)
        ok = bool(sc and sc["ok"])
        self.message.setText(engine.SCENARIO_NEED_TWO if not enough else (sc["skipped"] or ""))
        self.message.setVisible(bool(self.message.text()))
        self.split.setVisible(ok)
        self.export_btn.setEnabled(ok)
        self.note.setVisible(ok and bool(sc["note"]))
        if not ok:
            return
        self.head_model.set_table(sc["headline"], sc["formats"])
        self.per_model.set_table(sc["per"], sc["format"])
        self.note.setText(sc["note"])
        per = sc["per"]
        self.chart.set_data(list(per.index), {c: per[c] for c in per.columns},
                            list(P.CATEGORICAL), sc["metric"], sc["format"])

    def save_variants(self, pairs=None) -> str:
        if pairs is None:
            pairs = [(ed.text(), sp.value()) for ed, sp in zip(self.names, self.targets)]
        msg = self.session.save_member_variants(pairs)
        self.page.say(msg or "Nothing saved — a variant needs a name and a member target.")
        if msg:
            self.page.changed(lists=True)
        return msg

    def export(self, path: str | None = None):
        return self.page.export(self.sc["export"] if self.sc and self.sc["ok"] else None, path)


def scroll_layout(page: QWidget) -> QVBoxLayout:
    """A page's layout INSIDE a scroll area the page owns. A page built
    straight on a layout forces the whole window to be at least as tall as
    everything on it (the window could not be made shorter than 991 px, taller
    than a 1366×768 laptop screen — audit 2026-12-12). This way a short window
    scrolls the page, and the page object itself is unchanged for its callers."""
    from PySide6.QtWidgets import QFrame, QScrollArea
    outer = QVBoxLayout(page)
    outer.setContentsMargins(0, 0, 0, 0)
    area = QScrollArea()
    area.setWidgetResizable(True)
    area.setFrameShape(QFrame.NoFrame)
    body = QWidget()
    area.setWidget(body)
    outer.addWidget(area)
    page.scroll_area = area
    return QVBoxLayout(body)


class BudgetPage(QWidget):
    """The page: pickers on top, four sections beneath. `hc` is the typed
    headcount budget; the others are drawn from the engine's page data."""

    def __init__(self, session, say=lambda t: None, export=lambda pair, path: None,
                 on_change=lambda lists=False: None, parent=None):
        super().__init__(parent)
        self.setObjectName("budgetPage")
        self.session, self.say, self.export, self._on_change = session, say, export, on_change
        lay = scroll_layout(self)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(6)
        self.grain_box = QComboBox()
        self.grain_box.addItems(engine.BUDGET_GRAINS)
        self.metric_box = QComboBox()
        self.metric_box.addItems(engine.BUDGET_METRICS)
        top = QHBoxLayout()
        top.addWidget(QLabel("Grain"))
        top.addWidget(self.grain_box)
        top.addWidget(QLabel("Metric"))
        top.addWidget(self.metric_box)
        top.addStretch(1)
        lay.addLayout(top)

        self.rollup = RollupView(self)
        self.hc = BudgetView(session, say=say, export=export)
        self.hc.layout().setContentsMargins(0, 6, 0, 0)
        self.lock = LockView(self)
        self.scenarios = ScenarioView(self)
        self.tabs = QTabWidget()
        self.tabs.addTab(self.rollup, "Volume && FTE")
        self.tabs.addTab(self.hc, "Headcount budget")
        self.tabs.addTab(self.lock, "Baseline && drift")
        self.tabs.addTab(self.scenarios, "Scenario compare")
        lay.addWidget(self.tabs, 1)
        self.tabs.currentChanged.connect(lambda _i: self.refresh())
        self.grain_box.currentIndexChanged.connect(lambda _i: self._picked())
        self.metric_box.currentIndexChanged.connect(lambda _i: self._picked())

    def grain(self) -> str:
        return self.grain_box.currentText()

    def metric(self) -> str:
        return self.metric_box.currentText()

    def sections(self):
        return (self.rollup, self.hc, self.lock, self.scenarios)

    def _picked(self) -> None:
        for sec in (self.rollup, self.lock, self.scenarios):
            sec.mark_stale()
        self.refresh()

    def mark_stale(self) -> None:
        for sec in self.sections():
            sec.mark_stale()

    def changed(self, lists: bool = False) -> None:
        """Something this page wrote changed what other parts show."""
        self.mark_stale()
        self._on_change(lists)
        self.refresh()

    def refresh(self, force: bool = False) -> None:
        """Redraw the section on screen; the others catch up when shown."""
        cur = self.tabs.currentWidget()
        if cur is not None:
            cur.refresh(force) if cur is not self.hc else self.hc.refresh(force)
