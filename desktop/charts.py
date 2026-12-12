"""Charts for the Capacity Plan view, drawn natively (pyqtgraph).

The DATA is the engine's (`demand_supply_fte`, `attrition_trend_frame`,
`attrition_by_month`) — the same frames the Streamlit charts plot — so the two
apps cannot disagree about a number; only the drawing is done here. Encoding
follows the house rules: Required is the DEMAND hue as LINES (planned dashed,
actual solid), Staffing is the SUPPLY hue as AREAS (planned pale, actual
deeper); status colours and brand red are never used for a series.
"""
from __future__ import annotations

from datetime import date

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QEvent, QPoint, Qt
from PySide6.QtGui import QColor, QFont
from PySide6.QtWidgets import QHBoxLayout, QLabel, QVBoxLayout, QWidget

import engine
import palette as P

pg.setConfigOptions(antialias=True, background=P.SURFACE, foreground=P.MUTED)


def _pen(colour: str, width: float = 2.0, dash: bool = False, alpha: int = 255):
    c = QColor(colour)
    c.setAlpha(alpha)
    return pg.mkPen(c, width=width, style=Qt.DashLine if dash else Qt.SolidLine)


def _brush(colour: str, alpha: int):
    c = QColor(colour)
    c.setAlpha(alpha)
    return pg.mkBrush(c)


class WeekAxis(pg.AxisItem):
    """A week axis labelled by month: one 'Jan / Feb / …' on the first week of
    each month, nothing between — as the browser charts do."""

    def __init__(self, orientation="bottom"):
        super().__init__(orientation)
        self.weeks: list[str] = []

    def set_weeks(self, weeks) -> None:
        self.weeks = [str(w) for w in weeks]
        ticks = []
        for i, w in enumerate(self.weeks):
            try:
                d = date.fromisoformat(w)
            except ValueError:
                continue
            d = engine.week_owner_date(d)   # the Wednesday decides the month
            if d.day <= 7:
                ticks.append((i, d.strftime("%b")))
        self.setTicks([ticks])


class _Legend(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.row = QHBoxLayout(self)
        self.row.setContentsMargins(2, 0, 2, 0)
        self.row.setSpacing(14)
        self.row.addStretch(1)

    def set_items(self, items) -> None:
        while self.row.count() > 1:
            w = self.row.takeAt(0).widget()
            if w is not None:
                w.deleteLater()
        for i, (name, colour, kind) in enumerate(items):
            style = {"line": f"border-top: 3px solid {colour};",
                     "dash": f"border-top: 3px dashed {colour};",
                     "area": f"background: {colour}; border: 1px solid {colour};",
                     "pale": f"background: {P.TEAL_BG}; border: 1px solid {colour};"}[kind]
            sw = QLabel()
            sw.setFixedSize(22, 10 if kind in ("area", "pale") else 3)
            sw.setStyleSheet(style)
            text = QLabel(name, objectName="caption")
            box = QWidget()
            lay = QHBoxLayout(box)
            lay.setContentsMargins(0, 0, 0, 0)
            lay.setSpacing(5)
            lay.addWidget(sw)
            lay.addWidget(text)
            self.row.insertWidget(i, box)


class _WeekChart(QWidget):
    """A plot over the plan's weeks with a legend, a 'today' marker and a
    crosshair with a pop-up of every series at the hovered week."""

    def __init__(self, y_title: str, parent=None):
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
        self.plot.setMinimumHeight(200)
        self.axis.setHeight(30)          # room for the month names
        lay.addWidget(self.plot, 1)
        # The pop-up: every series at the hovered week, beside the pointer —
        # the browser chart's tooltip. A child of the plot, so it can never
        # leave the chart or steal the mouse.
        self.tip = QLabel(self.plot, objectName="chartTip")
        self.tip.setTextFormat(Qt.RichText)
        self.tip.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.tip.hide()
        self.plot.installEventFilter(self)
        self.weeks: list[str] = []
        self.series: dict[str, np.ndarray] = {}
        self._colours: dict[str, str] = {}
        self._cross = pg.InfiniteLine(angle=90, pen=_pen(P.MUTED, 1), movable=False)
        self._cross.setVisible(False)
        self.plot.scene().sigMouseMoved.connect(self._moved)

    def _reset(self, weeks) -> None:
        self.plot.clear()
        self.weeks = [str(w) for w in weeks]
        self.axis.set_weeks(self.weeks)
        self.series = {}
        self._colours = {}
        self.tip.hide()
        self.plot.addItem(self._cross, ignoreBounds=True)
        tw = engine.today_week(self.weeks)
        if tw is not None:
            x = self.weeks.index(tw)
            self.plot.addItem(pg.InfiniteLine(pos=x, angle=90, movable=False,
                                              pen=_pen(P.TIGHT, 1.5, dash=True, alpha=200),
                                              label="today",
                                              labelOpts={"color": P.AMBER_LT, "position": 0.94}),
                              ignoreBounds=True)

    def hover_text(self, i: int) -> str:
        if not (0 <= i < len(self.weeks)):
            return ""
        parts = [f"Week of {self.weeks[i]}"]
        for name, vals in self.series.items():
            v = vals[i] if i < len(vals) else np.nan
            if np.isfinite(v):
                parts.append(f"{name} {v:,.1f}")
        return "   ·   ".join(parts)

    def hover_rows(self, i: int) -> list[tuple[str, str, str]]:
        """(series, colour, value as printed) for the week — blanks left out."""
        rows = []
        if 0 <= i < len(self.weeks):
            for name, vals in self.series.items():
                v = vals[i] if i < len(vals) else np.nan
                if np.isfinite(v):
                    rows.append((name, self._colours.get(name, P.MUTED), f"{v:,.1f}"))
        return rows

    def hover_html(self, i: int) -> str:
        if not (0 <= i < len(self.weeks)):
            return ""
        body = "".join(
            f"<tr><td style='color:{c};'>&#9632;&nbsp;</td>"
            f"<td style='color:{P.TEXT}; padding-right:14px;'>{n}</td>"
            f"<td align='right' style='color:{P.TEXT};'><b>{v}</b></td></tr>"
            for n, c, v in self.hover_rows(i))
        return (f"<div style='color:{P.MUTED};'>Week of {self.weeks[i]}</div>"
                f"<table cellspacing='0' cellpadding='1'>{body}</table>")

    def _hide_tip(self) -> None:
        self._cross.setVisible(False)
        self.tip.hide()

    def eventFilter(self, obj, ev):
        if obj is self.plot and ev.type() == QEvent.Leave:
            self._hide_tip()
        return super().eventFilter(obj, ev)

    def show_tip(self, i: int, at: QPoint) -> None:
        """Put the pop-up for week `i` beside `at` (plot coordinates), flipped
        to the other side of the pointer where it would leave the chart."""
        if not self.hover_rows(i):
            self._hide_tip()
            return
        self._cross.setPos(i)
        self._cross.setVisible(True)
        self.tip.setText(self.hover_html(i))
        self.tip.adjustSize()
        w, h = self.tip.width(), self.tip.height()
        x = at.x() + 14
        if x + w > self.plot.width() - 2:
            x = at.x() - 14 - w
        y = at.y() - h - 10
        if y < 2:
            y = at.y() + 14
        self.tip.move(max(2, x), max(2, min(y, self.plot.height() - h - 2)))
        self.tip.show()
        self.tip.raise_()

    def _moved(self, pos) -> None:
        vb = self.plot.getPlotItem().vb
        if not self.weeks or not vb.sceneBoundingRect().contains(pos):
            self._hide_tip()
            return
        i = int(round(vb.mapSceneToView(pos).x()))
        i = max(0, min(len(self.weeks) - 1, i))
        self.show_tip(i, self.plot.mapFromScene(pos))

    def _line(self, name, vals, colour, width=2.0, dash=False):
        vals = np.asarray(vals, dtype=float)
        self.series[name] = vals
        self._colours[name] = colour
        x = np.arange(len(vals))
        return self.plot.plot(x, vals, pen=_pen(colour, width, dash), connect="finite")

    def _area(self, name, vals, colour, alpha):
        vals = np.asarray(vals, dtype=float)
        self.series[name] = vals
        self._colours[name] = colour
        ok = np.isfinite(vals)
        if not ok.any():
            return
        x = np.arange(len(vals))[ok]
        self.plot.plot(x, vals[ok], pen=_pen(colour, 1.5, alpha=220),
                       fillLevel=0, brush=_brush(colour, alpha))


class DemandSupplyChart(_WeekChart):
    """Required as lines, Staffing as shaded areas, planned and actual of each
    — in the plan's own FTE, the numbers on the grid."""

    def __init__(self, parent=None):
        super().__init__("FTE", parent)
        self.has_actuals = False

    def set_data(self, weeks, ser: dict) -> None:
        self._reset(weeks)
        act = bool(np.isfinite(ser["req_act"]).any() or np.isfinite(ser["stf_act"]).any())
        self.has_actuals = act
        self._area("Staffing — planned", np.round(ser["stf_plan"], 1), P.SUPPLY, 50)
        if act:
            self._area("Staffing — actual", np.round(ser["stf_act"], 1), P.SUPPLY, 110)
        self._line("Required — planned", np.round(ser["req_plan"], 1), P.DEMAND, 2.0, dash=True)
        if act:
            self._line("Required — actual", np.round(ser["req_act"], 1), P.DEMAND, 2.6)
        items = [("Staffing — planned", P.SUPPLY, "pale")]
        if act:
            items.append(("Staffing — actual", P.SUPPLY, "area"))
        items.append(("Required — planned", P.DEMAND, "dash"))
        if act:
            items.append(("Required — actual", P.DEMAND, "line"))
        self.legend.set_items(items)
        self.plot.enableAutoRange()


class ScenarioChart(_WeekChart):
    """Hiring Scenarios: Required, and Staffed for the plan as it stands
    (muted, dashed) beside the scenario."""

    NAMES = ("Required FTE", "Staffed FTE — plan now", "Staffed FTE — scenario")

    def __init__(self, parent=None):
        super().__init__("FTE", parent)

    def set_data(self, ch: dict) -> None:
        self._reset(ch["weeks"])
        req, plan, scen = self.NAMES
        self._line(req, np.round(ch["required"], 1), P.DEMAND, 2.0)
        self._line(plan, np.round(ch["staffed_plan"], 1), P.MUTED, 2.0, dash=True)
        self._line(scen, np.round(ch["staffed_scenario"], 1), P.SUPPLY, 2.6)
        self.legend.set_items([(req, P.DEMAND, "line"), (plan, P.MUTED, "dash"),
                               (scen, P.SUPPLY, "line")])
        self.plot.enableAutoRange()


class AttritionTrendChart(_WeekChart):
    """Cumulative departures: modelled (dashed) against recorded (solid)."""

    def __init__(self, parent=None):
        super().__init__("Cumulative departures", parent)

    def set_data(self, df) -> None:
        if df is None:
            self._reset([])
            self.legend.set_items([])
            return
        self._reset(df["Week"].tolist())
        self._line("Modelled", df["Modelled"].to_numpy(dtype=float), P.MUTED, 2.0, dash=True)
        self._line("Recorded", df["Recorded"].to_numpy(dtype=float), P.DEMAND, 2.4)
        self.legend.set_items([("Modelled", P.MUTED, "dash"), ("Recorded", P.DEMAND, "line")])
        self.plot.enableAutoRange()


class MonthBarsChart(QWidget):
    """Recorded against Projected departures, a pair of bars per month."""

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
        self.plot.setLabel("left", "Departures")
        self.plot.setMinimumHeight(140)
        lay.addWidget(self.plot, 1)
        self.months: list[str] = []
        self.values: dict[str, np.ndarray] = {}

    def set_data(self, df) -> None:
        self.plot.clear()
        self.months, self.values = [], {}
        if df is None or df.empty:
            self.legend.set_items([])
            return
        self.months = [str(m) for m in df["Month"]]
        x = np.arange(len(self.months))
        for name, colour, off in (("Projected", P.MUTED, -0.2), ("Recorded", P.DEMAND, 0.2)):
            vals = df[name].to_numpy(dtype=float)
            self.values[name] = vals
            ok = np.isfinite(vals)
            self.plot.addItem(pg.BarGraphItem(x=x[ok] + off, height=vals[ok], width=0.36,
                                              brush=_brush(colour, 230), pen=_pen(colour, 1)))
        self.axis.setTicks([[(i, m.split()[-1]) for i, m in enumerate(self.months)]])
        self.legend.set_items([("Projected", P.MUTED, "area"), ("Recorded", P.DEMAND, "area")])
        self.plot.enableAutoRange()


def basis_note(has_actuals: bool) -> str:
    """The sentence under a demand vs. supply chart (Markdown bold) — one
    copy for every desktop page that shows the chart."""
    return engine.PLAN_BASIS_NOTE + (
        " Actuals run to the last complete ACD week." if has_actuals else
        " Planned only — the actual line and area appear for the weeks the "
        "loaded ACD export covers.")


def body_font() -> QFont:
    return QFont()
