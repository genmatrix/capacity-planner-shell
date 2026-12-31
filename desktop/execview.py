"""The Executive View: verdict, headline tiles, who-is-short-and-when heat,
demand vs. supply, per-line health cards, the supply engine, service actuals
and the data-health band.

Every number, verdict and sentence is `engine.executive_view(scope)` — the
dict the Streamlit page draws too. Nothing is computed here; this file only
lays it out. Colours come from the palette by ROLE: red and green keep their
meanings (short / covered) and are never used for a plain series.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
import pyqtgraph as pg
from PySide6.QtCore import QPoint, QRect, QSize, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPen, QPolygonF
from PySide6.QtCore import QPointF
from PySide6.QtWidgets import (QCheckBox, QFrame, QGridLayout, QHBoxLayout, QLabel,
                               QLayout, QPushButton, QScrollArea, QSizePolicy, QTableView, QToolTip,
                               QVBoxLayout, QWidget)

import engine
import leadership
import palette as P

from .charts import DemandSupplyChart, WeekAxis, _Legend, _brush, _pen, basis_note
from .frames import NA, FrameModel

ROLE = {"demand": P.DEMAND, "supply": P.SUPPLY, "covered": P.COVERED, "short": P.SHORT}
# (ink, border, ground) per pill tone — the Streamlit .cc-pill rules.
PILL = {"blue": (P.TEAL_DK, P.TEAL, P.TEAL_BG), "green": (P.COVERED, P.COVERED, P.COVERED_BG),
        "amber": (P.AMBER_LT, P.TIGHT, P.TIGHT_BG), "pink": (P.SHORT, P.SHORT, P.SHORT_BG),
        "": (P.BODY, P.BORDER, P.BG)}


def rich(md: str) -> str:
    """Engine wording uses Markdown bold; labels want rich text."""
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", md)


def pill(text: str, tone: str) -> QLabel:
    ink, border, ground = PILL.get(tone, PILL[""])
    lab = QLabel(text)
    lab.setStyleSheet(f"color: {ink}; background: {ground}; border: 1px solid {border};"
                      "border-radius: 9px; padding: 2px 9px; font-size: 11px; font-weight: 600;")
    lab.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Fixed)
    return lab


class FlowLayout(QLayout):
    """Left-to-right, wrapping — pills take as many rows as the width needs."""

    def __init__(self, parent=None, spacing: int = 6):
        super().__init__(parent)
        self._items: list = []
        self._gap = spacing
        self.setContentsMargins(0, 0, 0, 0)

    def addItem(self, item) -> None:
        self._items.append(item)

    def count(self) -> int:
        return len(self._items)

    def itemAt(self, i):
        return self._items[i] if 0 <= i < len(self._items) else None

    def takeAt(self, i):
        return self._items.pop(i) if 0 <= i < len(self._items) else None

    def hasHeightForWidth(self) -> bool:
        return True

    def heightForWidth(self, width: int) -> int:
        return self._lay(QRect(0, 0, width, 0), dry=True)

    def setGeometry(self, rect) -> None:
        super().setGeometry(rect)
        self._lay(rect, dry=False)

    def sizeHint(self) -> QSize:
        return self.minimumSize()

    def minimumSize(self) -> QSize:
        s = QSize()
        for it in self._items:
            s = s.expandedTo(it.minimumSize())
        return s

    def _lay(self, rect: QRect, dry: bool) -> int:
        x, y, row_h = rect.x(), rect.y(), 0
        for it in self._items:
            hint = it.sizeHint()
            if x + hint.width() > rect.right() + 1 and row_h:
                x, y, row_h = rect.x(), y + row_h + self._gap, 0
            if not dry:
                it.setGeometry(QRect(QPoint(x, y), hint))
            x += hint.width() + self._gap
            row_h = max(row_h, hint.height())
        return y + row_h - rect.y()


def _clear(layout) -> None:
    while layout.count():
        it = layout.takeAt(0)
        w = it.widget()
        if w is not None:
            w.setParent(None)
            w.deleteLater()


class Spark(QWidget):
    """The year's shape behind a stat number."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.vals = np.array([])
        self.colour = P.SUPPLY
        self.setFixedHeight(30)

    def set_data(self, vals, colour: str) -> None:
        self.vals = np.asarray(list(vals) if vals is not None else [], dtype=float)
        self.colour = colour
        self.setVisible(self.vals.size > 1)
        self.update()

    def paintEvent(self, _e) -> None:
        v = self.vals[np.isfinite(self.vals)] if self.vals.size else self.vals
        if v.size < 2:
            return
        lo, hi = float(v.min()), float(v.max())
        span = (hi - lo) or 1.0
        w, h = self.width() - 2, self.height() - 4
        pts = [QPointF(1 + w * i / (v.size - 1), 2 + h * (1 - (x - lo) / span))
               for i, x in enumerate(v)]
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(QPen(QColor(self.colour), 1.6))
        p.drawPolyline(QPolygonF(pts))
        p.end()


class StatTile(QFrame):
    def __init__(self, parent=None):
        super().__init__(parent, objectName="card")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 9, 12, 8)
        lay.setSpacing(1)
        self.label = QLabel("", objectName="tileLabel")
        self.value = QLabel("", objectName="tileValue")
        self.delta = QLabel("")
        row = QHBoxLayout()
        row.setSpacing(8)
        row.addWidget(self.value)
        row.addWidget(self.delta)
        row.addStretch(1)
        self.sub = QLabel("", objectName="caption")
        self.sub.setWordWrap(True)
        self.spark = Spark()
        lay.addWidget(self.label)
        lay.addLayout(row)
        lay.addWidget(self.sub)
        lay.addWidget(self.spark)
        lay.addStretch(1)

    def set_tile(self, t: dict) -> None:
        self.label.setText(str(t["label"]).upper())
        self.value.setText(str(t["value"]))
        d = t.get("delta")
        self.delta.setVisible(bool(d))
        if d:
            tone = {"good": "green", "bad": "pink"}.get(t.get("delta_tone", ""), "")
            ink, border, ground = PILL[tone]
            self.delta.setText(d)
            self.delta.setStyleSheet(
                f"color: {ink}; background: {ground}; border: 1px solid {border};"
                "border-radius: 8px; padding: 0 6px; font-size: 10px; font-weight: 600;")
        sub = t.get("sub") or ""
        self.sub.setText(sub)
        self.sub.setVisible(bool(sub))
        self.sub.setStyleSheet(f"color: {P.AMBER_LT}; font-weight: 600;"
                               if t.get("sub_warn") else "")
        self.spark.set_data(t.get("spark"), ROLE.get(t.get("spark_role", ""), P.SUPPLY))


def heat_colour(pct: float, cap: float) -> QColor:
    """SHORT ← NEUTRAL → COVERED on Net ÷ Required %, saturating at ±cap."""
    t = max(-1.0, min(1.0, float(pct) / cap)) if cap else 0.0
    a, b = QColor(P.NEUTRAL), QColor(P.SHORT if t < 0 else P.COVERED)
    k = abs(t)
    return QColor(round(a.red() + (b.red() - a.red()) * k),
                  round(a.green() + (b.green() - a.green()) * k),
                  round(a.blue() + (b.blue() - a.blue()) * k))


class HeatMap(QWidget):
    """Line of business × week. COLOUR is relative depth (Net ÷ Required), so
    a small team's shortfall reads as deep as it is for them; the NUMBER in
    the cell is absolute Net FTE."""
    LEFT, TOP, ROW, BOTTOM = 150, 4, 30, 22
    cellClicked = Signal(str, str)       # (line of business, week)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.lobs: list[str] = []
        self.weeks: list[str] = []
        self.net = np.zeros((0, 0))
        self.pct = np.zeros((0, 0))
        self.cap = engine.HEAT_CAP_PCT
        self.numbers = True
        self.setMouseTracking(True)

    def set_data(self, heat: pd.DataFrame, lobs, weeks, cap: float) -> None:
        self.lobs, self.weeks, self.cap = list(lobs), [str(w) for w in weeks], float(cap)
        n = len(self.weeks)
        self.net = np.full((len(self.lobs), n), np.nan)
        self.pct = np.zeros((len(self.lobs), n))
        for r, lob in enumerate(self.lobs):
            g = heat[heat["LOB"] == lob]
            self.net[r, :len(g)] = g["Net FTE"].to_numpy(dtype=float)[:n]
            self.pct[r, :len(g)] = g["Short %"].to_numpy(dtype=float)[:n]
        self.setFixedHeight(self.TOP + self.ROW * max(1, len(self.lobs)) + self.BOTTOM)
        self.update()

    def set_numbers(self, on: bool) -> None:
        self.numbers = bool(on)
        self.update()

    def _cell_w(self) -> float:
        return max(1.0, (self.width() - self.LEFT - 4) / max(1, len(self.weeks)))

    def cell_at(self, pos) -> tuple[int, int] | None:
        c = int((pos.x() - self.LEFT) // self._cell_w())
        r = int((pos.y() - self.TOP) // self.ROW)
        if pos.x() >= self.LEFT and 0 <= c < len(self.weeks) and 0 <= r < len(self.lobs):
            return r, c
        return None

    def cell_text(self, r: int, c: int) -> str:
        return (f"{self.lobs[r]} · week of {self.weeks[c]}\n"
                f"Net FTE {self.net[r, c]:+.1f} · {self.pct[r, c]:+.0f}% of required\n"
                "Click to open this week in the Capacity Plan")

    def mouseMoveEvent(self, e) -> None:
        hit = self.cell_at(e.position().toPoint())
        if hit and np.isfinite(self.net[hit]):
            self.setCursor(Qt.PointingHandCursor)
            QToolTip.showText(e.globalPosition().toPoint(), self.cell_text(*hit), self)
        else:
            self.unsetCursor()
            QToolTip.hideText()

    def mouseReleaseEvent(self, e) -> None:
        # From "we're short" to the line and the week in one click.
        hit = self.cell_at(e.position().toPoint())
        if hit and e.button() == Qt.LeftButton:
            self.cellClicked.emit(self.lobs[hit[0]], self.weeks[hit[1]])

    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        cw = self._cell_w()
        small = QFont(self.font())
        small.setPointSizeF(max(7.0, self.font().pointSizeF() - 3))
        tight = QFont(small)
        tight.setPointSizeF(max(6.0, small.pointSizeF() - 1.5))
        tight.setStretch(72)
        for r, lob in enumerate(self.lobs):
            y = self.TOP + r * self.ROW
            p.setPen(QColor(P.BODY))
            p.setFont(self.font())
            p.drawText(QRect(0, y, self.LEFT - 8, self.ROW), Qt.AlignRight | Qt.AlignVCenter,
                       p.fontMetrics().elidedText(lob, Qt.ElideRight, self.LEFT - 10))
            for c in range(len(self.weeks)):
                rect = QRect(round(self.LEFT + c * cw) + 1, y + 1,
                             max(1, round(cw) - 2), self.ROW - 2)
                v, pct = self.net[r, c], self.pct[r, c]
                p.fillRect(rect, heat_colour(pct, self.cap))
                if self.numbers and np.isfinite(v):
                    # White on the saturated ends, ink on the pale middle — the
                    # switch points are the browser chart's (computed, per side).
                    lo, hi = engine.HEAT_INK_SWITCH
                    dark = pct <= lo * self.cap or pct >= hi * self.cap
                    p.setPen(QColor("#ffffff" if dark else P.TEXT))
                    text = f"{v:+.0f}"
                    # A full year makes narrow cells: use the condensed face
                    # when the number does not fit, and leave the cell bare
                    # (the tooltip still has it) rather than overlap its
                    # neighbours.
                    for f in (small, tight):
                        p.setFont(f)
                        if p.fontMetrics().horizontalAdvance(text) <= rect.width():
                            p.drawText(rect, Qt.AlignCenter, text)
                            break
        # Month names under the first week of each month (its Wednesday decides).
        p.setPen(QColor(P.MUTED))
        p.setFont(small)
        y = self.TOP + self.ROW * len(self.lobs) + 2
        for c, w in enumerate(self.weeks):
            try:
                d = engine.week_owner_date(pd.Timestamp(w).date())
            except ValueError:
                continue
            if d.day <= 7:
                p.drawText(QRect(round(self.LEFT + c * cw), y, 40, 16),
                           Qt.AlignLeft | Qt.AlignVCenter, d.strftime("%b"))
        p.end()


class _Bars(QWidget):
    """Weekly bars over the plan's weeks, with a hover readout."""

    def __init__(self, y_title: str, height: int, parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)
        self.legend = _Legend()
        lay.addWidget(self.legend)
        self.axis = WeekAxis()
        self.plot = pg.PlotWidget(axisItems={"bottom": self.axis})
        self.plot.setMenuEnabled(False)
        self.plot.setMouseEnabled(x=False, y=False)
        self.plot.hideButtons()
        self.plot.showGrid(x=False, y=True, alpha=0.25)
        self.plot.setLabel("left", y_title)
        # No "(x0.001)" rescaling: half a person a week must read as 0.5.
        self.plot.getAxis("left").enableAutoSIPrefix(False)
        self.plot.setFixedHeight(height)
        self.axis.setHeight(30)
        lay.addWidget(self.plot)
        self.readout = QLabel("", objectName="caption")
        lay.addWidget(self.readout)
        self.weeks: list[str] = []
        self.series: dict[str, np.ndarray] = {}
        self.plot.scene().sigMouseMoved.connect(self._moved)

    def _start(self, weeks) -> None:
        self.plot.clear()
        self.weeks = [str(w) for w in weeks]
        self.axis.set_weeks(self.weeks)
        self.series = {}
        tw = engine.today_week(self.weeks)
        if tw is not None:
            self.plot.addItem(pg.InfiniteLine(pos=self.weeks.index(tw), angle=90, movable=False,
                                              pen=_pen(P.TIGHT, 1.5, dash=True, alpha=200)),
                              ignoreBounds=True)

    def _add(self, name: str, vals, colour: str) -> None:
        vals = np.asarray(vals, dtype=float)
        self.series.setdefault(name, np.full(len(self.weeks), np.nan))
        ok = np.isfinite(vals)
        self.series[name][ok] = vals[ok]
        if ok.any():
            self.plot.addItem(pg.BarGraphItem(x=np.arange(len(vals))[ok], height=vals[ok],
                                              width=0.8, brush=_brush(colour, 225),
                                              pen=_pen(colour, 1)))

    def hover_text(self, i: int) -> str:
        if not (0 <= i < len(self.weeks)):
            return ""
        parts = [f"Week of {self.weeks[i]}"]
        for name, vals in self.series.items():
            if np.isfinite(vals[i]):
                parts.append(f"{name} {vals[i]:+,.1f}")
        return "   ·   ".join(parts)

    def _moved(self, pos) -> None:
        if not self.weeks or not self.plot.sceneBoundingRect().contains(pos):
            self.readout.setText("")
            return
        i = int(round(self.plot.getPlotItem().vb.mapSceneToView(pos).x()))
        self.readout.setText(self.hover_text(max(0, min(len(self.weeks) - 1, i))))


class NetBars(_Bars):
    """Net FTE by week: green where staffing covers, red where it is short."""

    def __init__(self, parent=None):
        super().__init__("Net FTE", 150, parent)
        self.legend.setVisible(False)

    def set_data(self, weeks, net) -> None:
        self._start(weeks)
        net = np.asarray(net, dtype=float)
        self._add("Net FTE", np.where(net >= 0, net, np.nan), P.COVERED)
        self._add("Net FTE", np.where(net < 0, net, np.nan), P.SHORT)
        self.plot.enableAutoRange()


class SupplyBars(_Bars):
    """New-hire graduates in (up) against attrition out (down), per week."""

    def __init__(self, parent=None):
        super().__init__("FTE / week", 180, parent)

    def set_data(self, supply: pd.DataFrame) -> None:
        self._start(supply["Week"].tolist())
        self._add("NH Grads", supply["NH Grads"].to_numpy(dtype=float), P.COVERED)
        exits = engine.display_label("Attrition")
        self._add(exits, supply["Attrition"].to_numpy(dtype=float), P.SHORT)
        self.legend.set_items([("NH Grads", P.COVERED, "area"), (exits, P.SHORT, "area")])
        self.plot.enableAutoRange()


class LobCard(QFrame):
    """One line of business: status pill (always a WORD, not only a colour),
    the forward outlook, then measured actual vs plan."""

    def __init__(self, card: dict, accent: tuple[str, str], parent=None):
        super().__init__(parent, objectName="card")
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 10)
        outer.setSpacing(0)
        bar = QFrame()
        bar.setFixedHeight(4)
        bar.setStyleSheet(
            "border: 0; border-top-left-radius: 7px; border-top-right-radius: 7px;"
            f"background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 {accent[0]},"
            f" stop:1 {accent[1]});")
        outer.addWidget(bar)
        lay = QVBoxLayout()
        lay.setContentsMargins(14, 10, 14, 0)
        lay.setSpacing(3)
        outer.addLayout(lay)
        self.title = QLabel(card["lob"])
        self.title.setStyleSheet("font-size: 14px; font-weight: 700;")
        lay.addWidget(self.title)
        lay.addWidget(QLabel(card["subtitle"], objectName="caption"))
        self.pill = pill(card["pill"], card["tone"])
        lay.addWidget(self.pill, 0, Qt.AlignLeft)
        self.body = QLabel("<br>".join(rich(x) for x in card["lines"]))
        self.pva = QLabel(self.pva_html(card["pva"]))
        for lab in (self.body, self.pva):
            lab.setTextFormat(Qt.RichText)
            lab.setWordWrap(True)
            lab.setStyleSheet(f"color: {P.BODY}; font-size: 12px;")
            lay.addWidget(lab)
        lay.addStretch(1)

    @staticmethod
    def pva_html(blk: dict) -> str:
        if "empty" in blk:
            return f'<span style="color:{P.MUTED}">{rich(blk["empty"])}</span>'
        tones = {"short": P.SHORT, "covered": P.COVERED}
        rows = []
        for r in blk["rows"]:
            ink = tones.get(r["tone"], P.TEXT)
            ytd = ("" if r["ytd"] is None
                   else f' <span style="color:{P.MUTED}">/ {r["ytd"]}</span>')
            rows.append(f'{r["label"]} <b style="color:{ink}">{r["now"]}</b>{ytd}{r["suffix"]}')
        return (f'<span style="color:{P.MUTED}">{rich(blk["head"])}</span><br>'
                + "<br>".join(rows))


class ServiceModel(FrameModel):
    """Service level & AHT, actuals vs. plan. Only the two Δ columns carry
    ink: SL below target and AHT above plan are the bad directions."""

    def __init__(self, parent=None):
        super().__init__(row_names=True, parent=parent)

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid():
            return None
        col = str(self.df.columns[index.column()])
        v = self.df.iat[index.row(), index.column()]
        if role == Qt.DisplayRole:
            if pd.isna(v):
                return NA
            return f"{float(v):,.0f}" if col == "Contacts (act)" else f"{float(v):,.1f}"
        if role == Qt.ForegroundRole and col in ("SL Δ", "AHT Δ") and pd.notna(v):
            bad = (float(v) > 0) == (col == "AHT Δ")
            return QBrush(QColor(P.SHORT if bad else P.COVERED))
        return super().data(index, role)


def _section(title: str) -> QLabel:
    return QLabel(title, objectName="section")


class ExecView(QScrollArea):
    """The page. `set_data(ev, series)` redraws everything from one engine
    dict; `ev=None` means the picked line is not in the plan."""

    openWeek = Signal(str, str)          # a heat cell was clicked: (line, week)
    openReport = Signal()                # "Leadership report…" was clicked

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        host = QWidget(objectName="execPage")
        self.setWidget(host)
        outer = QVBoxLayout(host)
        outer.setContentsMargins(14, 10, 14, 14)
        self.missing = QLabel("", objectName="warn")
        self.missing.setWordWrap(True)
        outer.addWidget(self.missing)
        # Everything else lives in `content`, hidden when there is nothing to
        # show — a notice must never sit above another line's numbers.
        self.content = QWidget()
        outer.addWidget(self.content, 1)
        lay = QVBoxLayout(self.content)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)

        self.caption = QLabel("", objectName="caption")
        self.caption.setWordWrap(True)
        self.report_btn = QPushButton(leadership.TITLE + "…")
        self.report_btn.setToolTip(leadership.INTRO)
        self.report_btn.clicked.connect(lambda: self.openReport.emit())
        top = QHBoxLayout()
        top.addWidget(self.caption, 1)
        top.addWidget(self.report_btn)
        lay.addLayout(top)
        self.pill_box = QWidget()
        self.pills = FlowLayout(self.pill_box)
        lay.addWidget(self.pill_box)

        self.tiles_actual = [StatTile() for _ in range(5)]
        self.tiles_plan = [StatTile() for _ in range(4)]
        for tiles in (self.tiles_actual, self.tiles_plan):
            row = QHBoxLayout()
            row.setSpacing(8)
            for t in tiles:
                row.addWidget(t, 1)
            lay.addLayout(row)
        self.ref_caption = QLabel("", objectName="caption")
        self.ref_caption.setTextFormat(Qt.RichText)
        lay.addWidget(self.ref_caption)

        head = QHBoxLayout()
        head.addWidget(_section("Net FTE heat — who & when"))
        head.addStretch(1)
        self.numbers_box = QCheckBox("Show numbers")
        self.numbers_box.setChecked(True)
        self.numbers_box.setToolTip(
            "Print each week's Net FTE in the cell. Cell colour shades by Net ÷ Required, "
            "so a small team's shortfall reads as deep as it is for them.")
        head.addWidget(self.numbers_box)
        lay.addLayout(head)
        self.heat = HeatMap()
        self.heat.cellClicked.connect(self.openWeek)
        lay.addWidget(self.heat)
        self.heat_legend = QLabel("", objectName="caption")
        self.heat_legend.setTextFormat(Qt.RichText)
        lay.addWidget(self.heat_legend)
        self.numbers_box.toggled.connect(self.heat.set_numbers)

        self.walk_title = _section("Demand vs. supply")
        lay.addWidget(self.walk_title)
        self.chart = DemandSupplyChart()
        self.chart.plot.setFixedHeight(280)
        lay.addWidget(self.chart)
        self.chart_note = QLabel("", objectName="caption")
        self.chart_note.setWordWrap(True)
        self.chart_note.setTextFormat(Qt.RichText)
        lay.addWidget(self.chart_note)
        self.net_bars = NetBars()
        lay.addWidget(self.net_bars)

        lay.addWidget(_section("LOB health"))
        self.card_box = QWidget()
        self.card_grid = QGridLayout(self.card_box)
        self.card_grid.setContentsMargins(0, 0, 0, 0)
        self.card_grid.setSpacing(8)
        lay.addWidget(self.card_box)
        self.cards: list[LobCard] = []

        lay.addWidget(_section("Supply engine — attrition out vs. new-hire grads in"))
        self.supply = SupplyBars()
        lay.addWidget(self.supply)

        self.svc_title = _section("Service level & AHT — actuals vs. plan")
        lay.addWidget(self.svc_title)
        self.svc_model = ServiceModel()
        self.svc_view = QTableView()
        self.svc_view.setModel(self.svc_model)
        self.svc_view.setEditTriggers(QTableView.NoEditTriggers)
        self.svc_view.verticalHeader().setDefaultSectionSize(24)
        self.svc_view.verticalHeader().setDefaultAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self.svc_view.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        lay.addWidget(self.svc_view)
        self.svc_note = QLabel("", objectName="caption")
        self.svc_note.setWordWrap(True)
        lay.addWidget(self.svc_note)

        self.health = QLabel("", objectName="banner")
        self.health.setWordWrap(True)
        self.health.setTextFormat(Qt.RichText)
        lay.addWidget(self.health)
        lay.addStretch(1)
        self.ev: dict | None = None

    def set_data(self, ev: dict | None, series: dict | None, missing: str = "") -> None:
        self.ev = ev
        self.missing.setText(missing)
        self.missing.setVisible(ev is None)
        self.content.setVisible(ev is not None)
        if ev is None:
            return
        self.caption.setText(ev["caption"] + ((" · " + ev["channel_note"].replace("**", ""))
                                              if ev.get("channel_note") else ""))
        _clear(self.pills)
        for text, tone in ev["pills"]:
            self.pills.addWidget(pill(text, tone))
        self.pill_box.updateGeometry()
        for tile, t in zip(self.tiles_actual, ev["tiles_actual"]):
            tile.set_tile(t)
        for tile, t in zip(self.tiles_plan, ev["tiles_plan"]):
            tile.set_tile(t)
        self.ref_caption.setText(rich(ev["ref_caption"] or ""))
        self.ref_caption.setVisible(bool(ev["ref_caption"]))

        self.heat.set_data(ev["heat"], ev["lobs"], ev["weeks"], ev["heat_cap"])
        cap = ev["heat_cap"]
        self.heat_legend.setText(
            "Colour = Net ÷ Required: "
            f'<span style="color:{P.SHORT}"><b>■</b> short −{cap:.0f}% or deeper</span> · '
            f'<span style="color:{P.MUTED}"><b>■</b> even</span> · '
            f'<span style="color:{P.COVERED}"><b>■</b> covered +{cap:.0f}% or more</span>. '
            "The number in a cell is Net FTE. Hover a cell for both.")

        self.walk_title.setText(f"Demand vs. supply — {ev['scope_name']}")
        self.chart.set_data(ev["weeks"], series)
        self.chart_note.setText(rich(basis_note(self.chart.has_actuals)))
        self.net_bars.set_data(ev["weeks"], ev["net"])

        _clear(self.card_grid)
        self.cards = []
        for i, c in enumerate(ev["cards"]):
            card = LobCard(c, P.accent_for(i))
            self.cards.append(card)
            self.card_grid.addWidget(card, i // 3, i % 3)
        for col in range(3):
            self.card_grid.setColumnStretch(col, 1)

        self.supply.set_data(ev["supply"])

        svc = ev["service"]
        has_table = bool(svc) and "table" in svc
        self.svc_title.setVisible(has_table)
        self.svc_view.setVisible(has_table)
        self.svc_note.setVisible(bool(svc))
        if has_table:
            self.svc_model.set_frame(svc["table"])
            self.svc_view.resizeColumnsToContents()
            self.svc_view.setFixedHeight(
                self.svc_view.horizontalHeader().height() + 24 * len(svc["table"]) + 6)
            self.svc_note.setText(svc["caption"])
        elif svc:
            self.svc_model.set_frame(None)
            self.svc_note.setText(svc["note"])

        self.health.setText("<b>Data health</b> — "
                            + " · ".join(rich(b) for b in ev["health"])
                            + ". " + ev["health_tail"])
