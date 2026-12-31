"""The desktop window.

Loads the shared plan, lets the planner pick year and line of business, shows
who holds edit control and which version is live, shows the live plan table,
and (phase 3) edits the weekly inputs, new-hire classes and assumptions.

Phase 4 makes the edits keepable, by the SAME rules as the Streamlit app
(every decision is the engine's): take control of the year, publish with a
required note, save what-ifs from a Sandbox, open or restore a version, and a
per-user draft that survives closing the window. A window that is only
LOOKING still writes nothing to the share.
"""
from __future__ import annotations

import os

from PySide6.QtCore import QObject, QRunnable, Qt, QThreadPool, QTimer, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QSizePolicy,QCheckBox, QComboBox, QDialog, QDialogButtonBox,
                               QDoubleSpinBox, QFileDialog, QFrame,
                               QHBoxLayout, QHeaderView, QInputDialog, QLabel, QMenu,
                               QTableWidget, QTableWidgetItem,
                               QMainWindow, QMessageBox, QPushButton, QSplitter,
                               QTableView, QTabWidget, QVBoxLayout, QWidget)

import engine
import leadership
import palette
from . import startup, theme, wheelguard
from .assumptions import AssumptionsPanel
from .budgetpage import BudgetPage, FmtModel, scroll_layout
from .budgetview import ClassBudgetModel
from .advisorpage import AdvisorPage
from .scenariopage import ScenarioPage
from .changelogpage import ChangeLogPage
from .realdatapage import RealDataPage
from .guidepage import GuidePage
from .membership import MembershipTab
from .shrinkagepage import ShrinkagePage
from .charts import AttritionTrendChart, DemandSupplyChart, MonthBarsChart, basis_note
from .execview import ExecView
from .reportdialog import ReportDialog
from .frames import FrameModel
from .grids import GridModel, GridView
from .planview import PlanTableModel
from .teampanel import TeamPanel
from .session import CONSOLIDATED, Session

REFRESH_MS = 15_000      # how often the shared pointer and lock are re-read


class _Signals(QObject):
    done = Signal()


class _FeedLoad(QRunnable):
    """The ACD export is ~100 MB on a slow share: parse it off the UI thread."""

    def __init__(self, session: Session):
        super().__init__()
        self.session, self.signals = session, _Signals()

    def run(self):
        try:
            self.session.load_feeds()
        finally:
            self.signals.done.emit()


def rich(md: str) -> str:
    """The engine words its readouts in Markdown; Qt labels take a little HTML."""
    import re
    out = (md or "").replace("&", "&amp;").replace("<", "&lt;")
    out = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", out)
    return re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"<i>\1</i>", out)


def _tile(label: str) -> tuple[QFrame, QLabel]:
    box = QFrame(objectName="card")
    lay = QVBoxLayout(box)
    lay.setContentsMargins(12, 8, 12, 8)
    cap = QLabel(label.upper(), objectName="tileLabel")
    val = QLabel("—", objectName="tileValue")
    lay.addWidget(cap)
    lay.addWidget(val)
    return box, val


class WeekNotesDialog(QDialog):
    """Every week of one line with its note beside it. Nothing is stored
    until Save; `changes()` is what was typed, for the session to apply."""

    def __init__(self, lob: str, frame, editable: bool, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"Week notes — {lob}")
        self.resize(560, 620)
        self._before = dict(zip(frame["Week"].astype(str), frame["Note"].astype(str)))
        lay = QVBoxLayout(self)
        hint = QLabel(
            "A note belongs to one week of this line and is saved with the plan. "
            "Clear a cell to remove a note."
            + ("" if editable else "  Viewing only: take edit control or open a "
                                    "private copy to change notes."),
            objectName="caption")
        hint.setWordWrap(True)
        lay.addWidget(hint)
        self.table = QTableWidget(len(frame), 2, self)
        self.table.setHorizontalHeaderLabels(["Week", "Note"])
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        for r, (week, text) in enumerate(self._before.items()):
            wk = QTableWidgetItem(f"{engine.week_words(week)}  ({week})")
            wk.setData(Qt.UserRole, week)
            wk.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            note = QTableWidgetItem(text)
            if not editable:
                note.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            self.table.setItem(r, 0, wk)
            self.table.setItem(r, 1, note)
        lay.addWidget(self.table, 1)
        box = QDialogButtonBox(
            (QDialogButtonBox.Save | QDialogButtonBox.Cancel) if editable
            else QDialogButtonBox.Close)
        box.accepted.connect(self.accept)
        box.rejected.connect(self.reject)
        lay.addWidget(box)

    def changes(self) -> dict:
        """{week: text} for the rows whose note differs from what was opened."""
        out = {}
        for r in range(self.table.rowCount()):
            week = self.table.item(r, 0).data(Qt.UserRole)
            text = self.table.item(r, 1).text()
            if text.strip() != self._before.get(week, "").strip():
                out[week] = text
        return out


class MainWindow(QMainWindow):
    def __init__(self, session: Session | None = None, *, load_feeds: bool = True,
                 auto_refresh: bool = True):
        super().__init__()
        self.session = session or Session()
        if "lobs" not in self.session.state:
            self.session.boot()
        startup.mark("reading the plan")
        ident = palette.identity()
        self.setWindowTitle(f"{ident['word']} Capacity Planner — desktop")
        self.resize(1320, 820)
        theme.apply()
        wheelguard.install()     # scrolling never edits an input

        root = QWidget(objectName="root")
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # ---- masthead: the one place brand red appears --------------------------
        mast = QFrame(objectName="masthead")
        ml = QHBoxLayout(mast)
        ml.setContentsMargins(18, 10, 18, 10)
        ml.addWidget(QLabel(ident["mark"], objectName="mark"))
        names = QVBoxLayout()
        names.setSpacing(0)
        names.addWidget(QLabel(ident["word"], objectName="word"))
        names.addWidget(QLabel(ident["sub"].upper(), objectName="sub"))
        ml.addLayout(names)
        ml.addStretch(1)
        self.meta = QLabel("", objectName="meta")
        ml.addWidget(self.meta)
        outer.addWidget(mast)

        body = QVBoxLayout()
        body.setContentsMargins(18, 14, 18, 14)
        body.setSpacing(10)
        outer.addLayout(body, 1)

        # ---- pickers + team status ------------------------------------------------
        top = QHBoxLayout()
        top.addWidget(QLabel("Plan year"))
        self.year_box = QComboBox()
        top.addWidget(self.year_box)
        top.addSpacing(14)
        top.addWidget(QLabel("Line of business"))
        self.lob_box = QComboBox()
        self.lob_box.setMinimumWidth(240)
        top.addWidget(self.lob_box)
        # Add / remove a line of business — the browser app's "Add / remove
        # LOB". A menu, so the toolbar gains one button, not two.
        self.lines_btn = QPushButton("Lines…")
        _lm = QMenu(self.lines_btn)
        _lm.addAction("Add a line of business…", self.add_line)
        self.remove_line_act = _lm.addAction("Remove the selected line…", self.remove_line)
        self.basis_act = _lm.addAction("Staff every line on Erlang…", self.staff_on_erlang)
        self.lines_btn.setMenu(_lm)
        top.addWidget(self.lines_btn)
        # Which lines "all LOBs" adds up — only when the plan has both phone
        # and chat lines, and only while all LOBs is what is on screen.
        self.channel_label = QLabel(engine.CHANNEL_SCOPE_LABEL)
        self.channel_box = QComboBox()
        self.channel_box.addItems(list(engine.CHANNEL_SCOPES))
        self.channel_box.setToolTip(engine.CHANNEL_HELP)
        self.channel_box.activated.connect(self._channel_picked)
        top.addWidget(self.channel_label)
        top.addWidget(self.channel_box)
        top.addStretch(1)
        self.check_btn = QPushButton("Check for plan updates")
        # The side panel (Assumptions / Team plan) earns its width beside the
        # grids; on the Executive View it is mostly empty and the 52-week
        # heat needs the room, so it starts hidden there. The choice a planner
        # makes on a page is remembered for that page.
        self.side_btn = QPushButton("Show side panel")
        self.side_btn.setCheckable(True)
        self.side_btn.setToolTip("Assumptions and the Team plan (control, publish, versions).")
        self._side_pref: dict[int, bool] = {}
        top.addWidget(self.side_btn)
        top.addWidget(self.check_btn)
        body.addLayout(top)

        self.status = QLabel("", objectName="caption")
        self.status.setWordWrap(True)
        body.addWidget(self.status)

        # ---- editing bar ------------------------------------------------------------
        bar = QHBoxLayout()
        # What this window is doing to the team plan, and the next step, in
        # ONE place (UX review 2026-12-10): a new planner used to meet the
        # private Sandbox first while Take control sat in a side tab. These
        # buttons only START the Team panel's own actions — every warning and
        # confirm stays where it was.
        self.mode_label = QLabel("", objectName="modeChip")
        self.edit_team_btn = QPushButton("Edit team plan")
        self.edit_team_btn.setToolTip("Take edit control of this year's shared plan. "
                                      "Anything it would replace is asked about first.")
        self.publish_bar_btn = QPushButton("Publish…")
        self.publish_bar_btn.setToolTip("Opens the Team plan panel: a name and a note on "
                                        "what changed are needed to publish.")
        self._dirty_hint = False
        bar.addWidget(self.mode_label)
        bar.addWidget(self.edit_team_btn)
        bar.addWidget(self.publish_bar_btn)
        self.sandbox_btn = QPushButton("Try changes privately")
        self.sandbox_btn.setToolTip("A Sandbox: edit freely, nothing touches the team plan.")
        self.sandbox_btn.setCheckable(True)
        self.undo_btn = QPushButton("Undo")
        self.redo_btn = QPushButton("Redo")
        self.across_box = QCheckBox("Weeks across")
        self.across_box.setToolTip("Lay the weekly grids out like the workbook: "
                                   "weeks as columns, drivers as rows.")
        self.note = QLabel("", objectName="caption")
        # Wraps, and asks for no width of its own: the all-lines note is several
        # sentences and, on one line, made the window 3,392 px wide.
        self.note.setWordWrap(True)
        self.note.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        for w in (self.sandbox_btn, self.undo_btn, self.redo_btn, self.across_box):
            bar.addWidget(w)
        bar.addWidget(self.note, 1)
        for i in range(bar.count()):                 # a tall note must not stretch the buttons
            w = bar.itemAt(i).widget()
            if w is not None and w is not self.note:
                bar.setAlignment(w, Qt.AlignVCenter)
        body.addLayout(bar)

        banner_row = QHBoxLayout()
        self.banner = QLabel("", objectName="banner")
        self.reload_btn = QPushButton("Reload active plan")
        banner_row.addWidget(self.banner, 1)
        banner_row.addWidget(self.reload_btn)
        self.banner_row = QWidget()
        self.banner_row.setLayout(banner_row)
        # The plan was published by a newer version of the app than this one.
        self.build_warn = QLabel("", objectName="warn")
        self.build_warn.setWordWrap(True)
        self.build_warn.setTextFormat(Qt.RichText)
        self.build_warn.setVisible(False)
        banner_row.setContentsMargins(0, 0, 0, 0)
        body.addWidget(self.banner_row)
        body.addWidget(self.build_warn)

        draft_row = QHBoxLayout()
        draft_row.setContentsMargins(0, 0, 0, 0)
        self.draft_label = QLabel("", objectName="warn")
        self.resume_btn = QPushButton("Resume them")
        self.discard_btn = QPushButton("Discard")
        draft_row.addWidget(self.draft_label, 1)
        draft_row.addWidget(self.resume_btn)
        draft_row.addWidget(self.discard_btn)
        self.draft_row = QWidget()
        self.draft_row.setLayout(draft_row)
        body.addWidget(self.draft_row)

        # ---- headline tiles ---------------------------------------------------------
        tiles = QHBoxLayout()
        self.tiles = {}
        for key, label in (("avg_required", "Avg Required FTE"),
                           ("avg_staffed", "Avg Staffed FTE"),
                           ("worst_net", "Worst-Week Net FTE"),
                           ("weeks_short", "Weeks Understaffed")):
            box, val = _tile(label)
            self.tiles[key] = val
            tiles.addWidget(box)

        # ---- the plan table: weeks across, metrics down ------------------------------
        self.model = PlanTableModel()
        self.table = QTableView()
        self.table.setModel(self.model)
        self.table.setEditTriggers(QTableView.NoEditTriggers)
        self.table.setAlternatingRowColors(False)
        self.table.horizontalHeader().setDefaultSectionSize(62)
        self.table.verticalHeader().setDefaultSectionSize(24)
        self.table.verticalHeader().setDefaultAlignment(Qt.AlignLeft | Qt.AlignVCenter)

        # ---- the editing grids --------------------------------------------------------
        self.grids = {k: GridModel(self.session, k) for k in ("demand", "roster", "nh")}
        self.views = {k: GridView(m) for k, m in self.grids.items()}
        inputs = QSplitter(Qt.Vertical)
        for kind, title in (("demand", "Demand — weekly drivers"),
                            ("roster", "Roster — LOA, mentors, productive transfers and exits, support")):
            box = QWidget()
            lay = QVBoxLayout(box)
            lay.setContentsMargins(0, 4, 0, 0)
            lay.addWidget(QLabel(title, objectName="section"))
            lay.addWidget(self.views[kind])
            if kind == "roster":
                self.loa_note = QLabel("", objectName="caption")
                self.loa_note.setWordWrap(True)
                self.loa_note.setVisible(False)
                lay.addWidget(self.loa_note)
            if kind == "demand":
                # Measured CPM — the entered CPM checked against reality.
                crow = QHBoxLayout()
                self.cpm_note = QLabel("", objectName="caption")
                self.cpm_note.setWordWrap(True)
                self.cpm_note.setTextFormat(Qt.RichText)
                self.adopt_cpm_btn = QPushButton("Adopt measured CPM (all weeks)")
                crow.addWidget(self.cpm_note, 1)
                crow.addWidget(self.adopt_cpm_btn)
                lay.addLayout(crow)
                # Seasonality: the total-preserving readout, and the two tools
                # that write the whole column (wording and rules: the engine's).
                srow = QHBoxLayout()
                self.seas_note = QLabel("", objectName="caption")
                self.seas_note.setWordWrap(True)
                self.seas_note.setTextFormat(Qt.RichText)
                self.seas_toggle = QPushButton("Seasonality tools ▸")
                self.seas_toggle.setCheckable(True)
                srow.addWidget(self.seas_note, 1)
                srow.addWidget(self.seas_toggle)
                lay.addLayout(srow)
                self.seas_box = QFrame(objectName="seasTools")
                sl = QVBoxLayout(self.seas_box)
                sl.setContentsMargins(0, 2, 0, 2)
                # Typed vs generated: which the plan uses, the gap, a switch.
                crow2 = QHBoxLayout()
                self.seas_cmp = QLabel("", objectName="caption")
                self.seas_cmp.setWordWrap(True)
                self.seas_cmp.setTextFormat(Qt.RichText)
                self.seas_switch = QPushButton("")
                self.seas_detail = QPushButton("Week by week ▸")
                self.seas_detail.setCheckable(True)
                crow2.addWidget(self.seas_cmp, 1)
                crow2.addWidget(self.seas_detail)
                crow2.addWidget(self.seas_switch)
                sl.addLayout(crow2)
                self.seas_table = QTableView()
                self.seas_model = FmtModel()
                self.seas_table.setModel(self.seas_model)
                self.seas_table.verticalHeader().setVisible(False)
                self.seas_table.setMaximumHeight(150)
                self.seas_table.setVisible(False)
                sl.addWidget(self.seas_table)
                cap = QLabel(rich(engine.WOM_CAPTION), objectName="caption")
                cap.setWordWrap(True)
                cap.setTextFormat(Qt.RichText)
                sl.addWidget(cap)
                wrow = QHBoxLayout()
                self.wom_spins = {}
                lo, hi, step = engine.WOM_LIMITS
                for i in engine.WOM_POSITIONS:
                    wrow.addWidget(QLabel(f"WoM {i} %", objectName="caption"))
                    sp = QDoubleSpinBox()
                    sp.setRange(lo, hi)
                    sp.setSingleStep(step)
                    sp.setDecimals(1)
                    self.wom_spins[i] = sp
                    wrow.addWidget(sp)
                self.wom_all = QCheckBox(engine.WOM_ALL_LABEL)
                self.wom_btn = QPushButton(engine.WOM_BUTTON)
                wrow.addWidget(self.wom_all)
                wrow.addWidget(self.wom_btn)
                wrow.addStretch(1)
                sl.addLayout(wrow)
                drow = QHBoxLayout()
                dcap = QLabel(rich(engine.SEASONALITY_DERIVE_CAPTION), objectName="caption")
                dcap.setWordWrap(True)
                dcap.setTextFormat(Qt.RichText)
                self.derive_btn = QPushButton(engine.SEASONALITY_DERIVE_BUTTON)
                drow.addWidget(dcap, 1)
                drow.addWidget(self.derive_btn)
                sl.addLayout(drow)
                self.seas_msg = QLabel("", objectName="caption")
                self.seas_msg.setWordWrap(True)
                self.seas_msg.setTextFormat(Qt.RichText)
                sl.addWidget(self.seas_msg)
                self.seas_box.setVisible(False)
                lay.addWidget(self.seas_box)
            inputs.addWidget(box)

        # ---- plan tab: the demand vs. supply chart above the table --------------------
        self.chart = DemandSupplyChart()
        self.chart_note = QLabel("", objectName="caption")
        self.chart_note.setWordWrap(True)
        self.chart_note.setTextFormat(Qt.RichText)
        chart_box = QWidget()
        cl = QVBoxLayout(chart_box)
        cl.setContentsMargins(0, 4, 0, 0)
        # Which weeks the tiles count, and the line's light notes (the engine's).
        self.plan_notes = QLabel("", objectName="caption")
        self.plan_notes.setWordWrap(True)
        self.plan_notes.setTextFormat(Qt.RichText)
        self.plan_notes.setVisible(False)
        cl.addWidget(self.plan_notes)
        cl.addWidget(self.chart, 1)
        cl.addWidget(self.chart_note)
        self.export_plan_btn = QPushButton("Export CSV…")
        self.export_plan_btn.setToolTip(
            "Save this plan as a CSV file: one row per week, a column for every "
            "computed row, rounded to 3 decimals — for a workbook or another tool.")
        self.export_plan_btn.clicked.connect(lambda: self.export_plan())
        table_box = QWidget()
        tl = QVBoxLayout(table_box)
        tl.setContentsMargins(0, 0, 0, 0)
        tl.setSpacing(4)
        self.notes_btn = QPushButton("Week notes…")
        self.notes_btn.setToolTip(
            "Pin a note to any week of this line. Notes are saved with the plan, "
            "publish with it and show in the Change log.")
        self.notes_btn.clicked.connect(lambda: self.open_week_notes())
        self.notes_label = QLabel("", objectName="caption")
        self.notes_label.setWordWrap(True)
        self.notes_label.setTextFormat(Qt.RichText)
        trow = QHBoxLayout()
        trow.addStretch(1)
        self.report_btn = QPushButton(leadership.TITLE + "…")
        self.report_btn.setToolTip(leadership.INTRO)
        self.report_btn.clicked.connect(lambda: self.open_leadership_report())
        trow.addWidget(self.notes_btn)
        trow.addWidget(self.report_btn)
        trow.addWidget(self.export_plan_btn)
        tl.addLayout(trow)
        self.table.setMinimumHeight(190)     # the page scrolls before the grid is squeezed
        tl.addWidget(self.table, 1)
        tl.addWidget(self.notes_label)
        # The new-hire pipeline: the plan grid's weeks, for the stretch before
        # production. One line, or the all-lines set when all LOBs is picked.
        # On the PLAN tab, under the plan grid (user 2026-12-16), not the classes tab.
        self.pv_title = QLabel(engine.PIPELINE_TITLE, objectName="section")
        tl.addWidget(self.pv_title)
        self.pv_text = QLabel("", objectName="caption")
        self.pv_text.setWordWrap(True)
        self.pv_text.setTextFormat(Qt.RichText)
        tl.addWidget(self.pv_text)
        self.pv_model = FrameModel(row_names=True, week_headers=True)
        self.pv_view = QTableView()
        self.pv_view.setModel(self.pv_model)
        self.pv_view.setEditTriggers(QTableView.NoEditTriggers)
        self.pv_view.setSelectionMode(QTableView.NoSelection)
        self.pv_view.setFocusPolicy(Qt.NoFocus)
        self.pv_view.verticalHeader().setDefaultSectionSize(24)
        self.pv_view.horizontalHeader().setDefaultSectionSize(62)
        self.pv_view.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.pv_view.setToolTip(engine.PIPELINE_HELP.replace("**", ""))
        tl.addWidget(self.pv_view)
        # The two grids show the same weeks: scrolling either one moves the
        # other to the same week (both scroll a column at a time, so the bar's
        # value IS the first week showing, whatever each grid's width).
        self._week_sync = False
        for a, b in ((self.table, self.pv_view), (self.pv_view, self.table)):
            a.setHorizontalScrollMode(QTableView.ScrollPerItem)
            a.horizontalScrollBar().valueChanged.connect(
                lambda v, src=a, dst=b: self._follow_week(src, dst))
        # All lines only: what is behind one week of the totals, line by line.
        self.bd_box = QWidget()
        bl = QVBoxLayout(self.bd_box)
        bl.setContentsMargins(0, 2, 0, 0)
        bl.setSpacing(3)
        brow = QHBoxLayout()
        brow.addWidget(QLabel(engine.BREAKDOWN_LABEL, objectName="caption"))
        self.bd_week = QComboBox()
        self.bd_week.setToolTip("Pick a week here, or click any cell of that week in the grid above.")
        self.bd_week.currentIndexChanged.connect(lambda _i: self.refresh_breakdown())
        brow.addWidget(self.bd_week)
        self.bd_text = QLabel("", objectName="caption")
        self.bd_text.setTextFormat(Qt.RichText)
        brow.addWidget(self.bd_text, 1)
        bl.addLayout(brow)
        self.bd_model = FrameModel()
        self.bd_view = QTableView()
        self.bd_view.setModel(self.bd_model)
        self.bd_view.setEditTriggers(QTableView.NoEditTriggers)
        self.bd_view.setSelectionMode(QTableView.NoSelection)
        self.bd_view.setFocusPolicy(Qt.NoFocus)
        self.bd_view.verticalHeader().setVisible(False)
        self.bd_view.verticalHeader().setDefaultSectionSize(22)
        self.bd_view.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        bl.addWidget(self.bd_view)
        tl.addWidget(self.bd_box)
        self.table.clicked.connect(lambda ix: self._breakdown_follow(ix.column()))
        plan_tab = QSplitter(Qt.Vertical)
        plan_tab.addWidget(chart_box)
        plan_tab.addWidget(table_box)
        plan_tab.setSizes([330, 380])

        # ---- reconciliation ----------------------------------------------------------------
        self.recon_model = FrameModel(row_names=True, tone_var=True, week_headers=True)
        self.recon_view = QTableView()
        self.recon_view.setModel(self.recon_model)
        self.recon_view.setEditTriggers(QTableView.NoEditTriggers)
        self.recon_view.horizontalHeader().setDefaultSectionSize(66)
        self.recon_view.verticalHeader().setDefaultSectionSize(24)
        self.recon_view.verticalHeader().setDefaultAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self.recon_note = QLabel("", objectName="caption")
        self.recon_note.setWordWrap(True)
        recon_tab = QWidget()
        rl = QVBoxLayout(recon_tab)
        rl.setContentsMargins(0, 4, 0, 0)
        self.export_recon_btn = QPushButton("Export CSV…")
        self.export_recon_btn.setToolTip(
            "Save this reconciliation as a CSV file: one row per week the actuals "
            "cover, a column for each Plan, Actual and Var row.")
        self.export_recon_btn.clicked.connect(lambda: self.export_reconciliation())
        rhead = QHBoxLayout()
        rhead.addWidget(QLabel("Reconciliation — plan vs. measured actuals",
                               objectName="section"), 1)
        rhead.addWidget(self.export_recon_btn)
        rl.addLayout(rhead)
        rl.addWidget(self.recon_note)
        rl.addWidget(self.recon_view, 1)

        # ---- attrition: recorded vs. modelled --------------------------------------------
        attr_tab = QWidget()
        al = QVBoxLayout(attr_tab)
        al.setContentsMargins(0, 4, 0, 0)
        al.addWidget(QLabel("Attrition — recorded vs. modelled", objectName="section"))
        self.attr_readouts = {}
        for line, label in (("ft", "Adopt measured attrition"),
                            ("pt", "Adopt measured part-time attrition")):
            row = QHBoxLayout()
            note = QLabel("", objectName="caption")
            note.setWordWrap(True)
            note.setTextFormat(Qt.RichText)
            btn = QPushButton(label)
            btn.clicked.connect(lambda _c=False, ln=line: self.adopt_attrition(ln))
            row.addWidget(note, 1)
            row.addWidget(btn)
            holder = QWidget()
            holder.setLayout(row)
            row.setContentsMargins(0, 0, 0, 0)
            al.addWidget(holder)
            self.attr_readouts[line] = (holder, note, btn)
        self.attr_note = QLabel("", objectName="caption")
        self.attr_note.setWordWrap(True)
        self.attr_note.setTextFormat(Qt.RichText)
        al.addWidget(self.attr_note)
        self.trend_chart = AttritionTrendChart()
        self.month_chart = MonthBarsChart()
        self.month_model = FrameModel()
        self.month_view = QTableView()
        self.month_view.setModel(self.month_model)
        self.month_view.setEditTriggers(QTableView.NoEditTriggers)
        self.month_view.verticalHeader().setVisible(False)
        self.month_view.verticalHeader().setDefaultSectionSize(24)
        asplit = QSplitter(Qt.Vertical)
        asplit.addWidget(self.trend_chart)
        asplit.addWidget(self.month_chart)
        asplit.addWidget(self.month_view)
        asplit.setSizes([220, 160, 260])
        al.addWidget(asplit, 1)
        nh_tab = QWidget()
        nl = QVBoxLayout(nh_tab)
        nl.setContentsMargins(0, 4, 0, 0)
        nh_bar = QHBoxLayout()
        nh_bar.addWidget(QLabel("New-hire classes", objectName="section"))
        nh_bar.addStretch(1)
        self.del_class_btn = QPushButton("Delete selected class(es)")
        nh_bar.addWidget(self.del_class_btn)
        nl.addLayout(nh_bar)
        nh_cap = QLabel("Type into the ＋ row to add a class. A class needs a start "
                        "week, a size and its training/nesting weeks before it counts. "
                        "Revised Class Size, when filled, replaces Class Size. Actual End "
                        "Date (2026-03-27 or 3/27/2026) is for a class that shifted or ran "
                        "behind: its graduates reach production the week after that date.",
                        objectName="caption")
        nh_cap.setWordWrap(True)
        nl.addWidget(nh_cap)
        # The grid is as tall as its classes (plus the ＋ row), not the window:
        # on a maximised screen it used to stretch and push the budget strip to
        # the bottom, with a block of empty grid between them (field report
        # 2026-12-14). Many classes still get all the room there is and scroll.
        nl.addWidget(self.views["nh"], 100)
        self.nh_warn = QLabel("", objectName="warn")
        self.nh_warn.setWordWrap(True)
        nl.addWidget(self.nh_warn)
        # Where each class stands and when it reaches production: read only,
        # the engine's stage rule. A few rows tall, then it scrolls, so the
        # budget strip stays on screen.
        self.cs_text = QLabel("", objectName="caption")
        self.cs_text.setWordWrap(True)
        self.cs_text.setTextFormat(Qt.RichText)
        nl.addWidget(self.cs_text)
        self.cs_model = FrameModel()
        self.cs_view = QTableView()
        self.cs_view.setModel(self.cs_model)
        self.cs_view.setEditTriggers(QTableView.NoEditTriggers)
        self.cs_view.setSelectionMode(QTableView.NoSelection)
        self.cs_view.setFocusPolicy(Qt.NoFocus)
        self.cs_view.verticalHeader().setVisible(False)
        self.cs_view.verticalHeader().setDefaultSectionSize(24)
        self.cs_view.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        nl.addWidget(self.cs_view)
        # The headcount budget beside the classes, all lines added up: the
        # Budget page's own comparison, redrawn with every change to the plan.
        nl.addWidget(QLabel(engine.CLASS_BUDGET_TITLE, objectName="section"))
        self.cb_text = QLabel("", objectName="caption")
        self.cb_text.setWordWrap(True)
        self.cb_text.setTextFormat(Qt.RichText)
        nl.addWidget(self.cb_text)
        self.cb_model = ClassBudgetModel(row_names=True)
        self.cb_view = QTableView()
        self.cb_view.setModel(self.cb_model)
        self.cb_view.setEditTriggers(QTableView.NoEditTriggers)
        self.cb_view.setSelectionMode(QTableView.NoSelection)
        self.cb_view.setFocusPolicy(Qt.NoFocus)
        self.cb_view.verticalHeader().setDefaultSectionSize(24)
        self.cb_view.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.cb_view.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.cb_view.setFixedHeight(24 * 3 + 30)      # refit to its rows on refresh
        nl.addWidget(self.cb_view)
        self.cb_note = QLabel("", objectName="caption")
        self.cb_note.setWordWrap(True)
        nl.addWidget(self.cb_note)
        self.lab_note = QLabel("", objectName="caption")   # a note, below the strip so it never pushes it down
        self.lab_note.setWordWrap(True)
        self.lab_note.setTextFormat(Qt.RichText)
        self.lab_note.setVisible(False)
        nl.addWidget(self.lab_note)
        nl.addStretch(1)                  # spare height goes BELOW the budget strip

        self.tabs = QTabWidget()
        self.tabs.addTab(plan_tab, "Plan")
        self.tabs.addTab(inputs, "Weekly inputs")
        self.tabs.addTab(nh_tab, "New-hire classes")
        self.membership_tab = MembershipTab(self.session, on_change=self.after_edit)
        self.tabs.addTab(self.membership_tab, "Membership")
        self.tabs.addTab(recon_tab, "Reconciliation")
        self.tabs.addTab(attr_tab, "Attrition")
        self.panel = AssumptionsPanel(self.session)
        self.team = TeamPanel(self.session)
        self.side = QTabWidget()
        self.side.addTab(self.panel, "Assumptions")
        self.side.addTab(self.team, "Team plan")
        # ---- pages: the browser app's top navigation, as tabs ---------------------------
        # The headline tiles belong to the Capacity Plan page: the Executive
        # View carries its own (fuller) set.
        cap_page = QWidget()
        cpl = scroll_layout(cap_page)
        cpl.setContentsMargins(8, 8, 8, 8)
        cpl.setSpacing(8)
        cpl.addLayout(tiles)
        cpl.addWidget(self.tabs, 1)
        self.exec_view = ExecView()
        self.exec_view.openWeek.connect(self.open_week)
        self.exec_view.openReport.connect(lambda: self.open_leadership_report())
        self._exec_stale = True
        self.pages = QTabWidget()
        self.pages.addTab(self.exec_view, "Executive View")
        self.pages.addTab(cap_page, "Capacity Plan")
        self.budget_page = BudgetPage(self.session, say=self.say, export=self._export,
                                      on_change=self._budget_changed)
        self.budget_view = self.budget_page.hc          # the typed headcount budget
        # Same order as the browser app's navigation.
        self.advisor_page = AdvisorPage(self.session, say=self.say,
                                        on_change=self._advisor_changed)
        self.scenario_page = ScenarioPage(self.session, say=self.say,
                                          on_change=self._scenario_changed,
                                          on_line=self._scenario_line, export=self._export,
                                          ask=lambda text: self.ask(text))
        # Hiring Scenarios and the Hiring Advisor are HIDDEN (the browser app's
        # HIDDEN_PAGES): the pages are built and their checks run, but each is
        # a tab only when asked. Scenarios was hidden 2026-12-14 — the classes
        # tab carries the revised size, end date and budget instead.
        if os.environ.get("CP_SHOW_ALL_PAGES"):
            self.pages.insertTab(2, self.scenario_page, engine.HIRING_SCENARIOS_PAGE)
            self.pages.insertTab(3, self.advisor_page, "Hiring Advisor")
        self.pages.addTab(self.budget_page, "Budget")
        self.realdata_page = RealDataPage(self.session, say=self.say,
                                          on_change=self._realdata_changed,
                                          current_lob=self.current_lob)
        self.pages.addTab(self.realdata_page, "Real Data")
        self.shrinkage_page = ShrinkagePage(self.session, say=self.say,
                                            on_change=self._shrinkage_changed)
        self.pages.addTab(self.shrinkage_page, "ACD Shrinkage")
        self.changelog_page = ChangeLogPage(self.session, say=self.say, export=self._export)
        self.pages.addTab(self.changelog_page, "Change log")
        self.guide_page = GuidePage(
            self.session, goto=self.goto_page,
            pages=lambda: [self.pages.tabText(i) for i in range(self.pages.count())])
        self.pages.addTab(self.guide_page, engine.GUIDE_TITLE)
        self.pages.currentChanged.connect(self._page_changed)
        self.side_btn.toggled.connect(self._side_toggled)
        self.edit_team_btn.clicked.connect(self.take_control)
        self.publish_bar_btn.clicked.connect(self.show_publish)
        self._lob_chosen = False
        split = QSplitter(Qt.Horizontal)
        split.addWidget(self.pages)
        split.addWidget(self.side)
        split.setStretchFactor(0, 1)
        split.setStretchFactor(1, 0)
        split.setSizes([980, 340])
        body.addWidget(split, 1)

        foot = QHBoxLayout()
        self.feed_note = QLabel("", objectName="caption")
        self.startup_note = QLabel("", objectName="caption")
        self.startup_note.setToolTip(
            "How long the window took to open, and on what. The plan and the lists "
            "come from the shared folder; the app itself loads from this PC's Python.")
        foot.addWidget(self.feed_note, 1)
        self.build_note = QLabel("", objectName="caption")
        self.build_note.setToolTip(
            "Which version of the app this window is running, and which one published "
            "the plan. Two planners on different builds can see different figures.")
        foot.addWidget(self.build_note)
        foot.addWidget(self.startup_note)
        body.addLayout(foot)

        self.year_box.activated.connect(self._year_picked)
        self.lob_box.activated.connect(self._lob_picked)
        self.check_btn.clicked.connect(self.check_updates)
        self.reload_btn.clicked.connect(self._reload)
        self.sandbox_btn.clicked.connect(self._sandbox_clicked)
        self.undo_btn.clicked.connect(self.undo)
        self.redo_btn.clicked.connect(self.redo)
        self.across_box.toggled.connect(self.set_across)
        self.del_class_btn.clicked.connect(self.delete_selected_classes)
        self.adopt_cpm_btn.clicked.connect(self.adopt_cpm)
        self.seas_toggle.toggled.connect(self._seas_toggled)
        self.wom_btn.clicked.connect(self.apply_wom)
        self.derive_btn.clicked.connect(self.derive_seasonality)
        self.seas_switch.clicked.connect(self.switch_seasonality)
        self.seas_detail.toggled.connect(lambda _on: self.refresh_view())
        self.panel.changed.connect(self.after_edit)
        self.resume_btn.clicked.connect(self.resume_draft)
        self.discard_btn.clicked.connect(self.discard_draft)
        self.team.take_control.connect(self.take_control)
        self.team.release.connect(self.release_control)
        self.team.publish.connect(self.publish)
        self.team.save_whatif.connect(self.save_whatif)
        self.team.open_version.connect(self.open_version)
        self.team.restore.connect(self.restore_version)
        self.team.load_whatif.connect(self.load_whatif)
        for m in self.grids.values():
            m.edited.connect(self._grid_edited)
        QShortcut(QKeySequence.Undo, self, activated=self.undo)
        QShortcut(QKeySequence.Redo, self, activated=self.redo)

        startup.mark("building the window")
        self._fill_pickers()
        self.refresh_all()
        self._apply_side()
        startup.mark("version and what-if lists")
        self.startup_note.setText(startup.summary())
        startup.reset()

        self._pool = QThreadPool.globalInstance()
        if load_feeds:
            self.feed_note.setText("Loading actuals from the remembered locations…")
            job = _FeedLoad(self.session)
            job.signals.done.connect(self._feeds_loaded)
            self._pool.start(job)
        self._timer = QTimer(self)
        self._timer.timeout.connect(self.check_updates)
        if auto_refresh:
            self._timer.start(REFRESH_MS)

    # ---- pickers --------------------------------------------------------------------
    def current_lob(self) -> str:
        return self.lob_box.currentText() or CONSOLIDATED

    def _fill_pickers(self) -> None:
        s = self.session
        keep = self.lob_box.currentText()
        self.year_box.blockSignals(True)
        self.year_box.clear()
        for y in s.years():
            self.year_box.addItem(str(y), y)
        self.year_box.setCurrentIndex(max(0, self.year_box.findData(s.year)))
        self.year_box.blockSignals(False)
        self.lob_box.blockSignals(True)
        self.lob_box.clear()
        self.lob_box.addItems(s.lob_names() + [CONSOLIDATED])
        if keep and self.lob_box.findText(keep) >= 0:
            self.lob_box.setCurrentText(keep)
        elif not keep:
            # First fill: the window opens on the Executive View, which starts
            # on every line, as the browser page does.
            self.lob_box.setCurrentText(CONSOLIDATED)
        self.lob_box.blockSignals(False)

    def _channel_picked(self, _i: int) -> None:
        self.session.channel_scope = self.channel_box.currentText()
        self.refresh_all()

    def _sync_channel_box(self) -> None:
        now = self.session.channel_now()
        show = now is not None and self.current_lob() == CONSOLIDATED
        self.channel_label.setVisible(show)
        self.channel_box.setVisible(show)
        if now is not None:
            self.channel_box.blockSignals(True)
            self.channel_box.setCurrentText(now)
            self.channel_box.blockSignals(False)

    def _lob_picked(self, _i: int) -> None:
        self._lob_chosen = True          # the planner's own choice: never override it
        if self.current_lob() != CONSOLIDATED:
            self.scenario_page.set_line(self.current_lob())
        self.refresh_all()

    def _scenario_line(self, lob: str) -> None:
        """The Hiring Scenarios page changed line: the window follows, so the
        toolbar and the page never name two different lines."""
        # ...but "all LOBs" on the toolbar is the planner's own choice for the
        # other pages and is never replaced from here (reviewer, 2026-12-12).
        if (lob and self.lob_box.findText(lob) >= 0 and lob != self.current_lob()
                and self.current_lob() != CONSOLIDATED):
            self.lob_box.blockSignals(True)
            self.lob_box.setCurrentText(lob)
            self.lob_box.blockSignals(False)
            self.refresh_all()

    def _page_changed(self, _i: int) -> None:
        """The window opens on the Executive View with every line shown. The
        Capacity Plan page is for editing ONE line, so the first visit there
        moves the picker to the first line — unless the planner has picked
        something themselves (Consolidated totals are a legitimate view)."""
        if (self.pages.currentIndex() == 1 and not self._lob_chosen
                and self.current_lob() == CONSOLIDATED and self.session.lob_names()):
            # The line the Executive View was warning about, if there is one —
            # landing on the first line while the page said another was short
            # sent the planner to the wrong place (UX review 2026-12-10).
            worst = (self.exec_view.ev or {}).get("worst_lob")
            i = self.lob_box.findText(worst) if worst else -1
            self.lob_box.blockSignals(True)
            self.lob_box.setCurrentIndex(max(0, i))
            self.lob_box.blockSignals(False)
            self.refresh_all()
        if self.pages.currentWidget() is self.scenario_page and self.current_lob() != CONSOLIDATED:
            self.scenario_page.set_line(self.current_lob())
        if self.pages.currentWidget() is self.shrinkage_page:
            self.shrinkage_page.refresh()
        if self.pages.currentWidget() is self.guide_page:
            self.guide_page.refresh(force=True)      # a status panel: always current
        self._apply_side()
        self.refresh_exec()
        self.refresh_budget()

    def _side_default(self, page: int) -> bool:
        # Hidden on the two pages that are read, not edited: the Executive View
        # and the Change log (its tables need the width).
        return self.pages.widget(page) not in (self.exec_view, self.changelog_page,
                                               self.realdata_page, self.scenario_page,
                                               self.shrinkage_page, self.guide_page)

    def _apply_side(self) -> None:
        page = self.pages.currentIndex()
        on = self._side_pref.get(page, self._side_default(page))
        self.side.setVisible(on)
        self.side_btn.blockSignals(True)
        self.side_btn.setChecked(on)
        self.side_btn.setText("Hide side panel" if on else "Show side panel")
        self.side_btn.blockSignals(False)

    def _side_toggled(self, on: bool) -> None:
        self._side_pref[self.pages.currentIndex()] = bool(on)
        self._apply_side()

    def show_publish(self) -> None:
        """The toolbar's Publish…: open the Team plan panel at the name field.
        Publishing itself stays there, with its required note."""
        self._side_pref[self.pages.currentIndex()] = True
        self._apply_side()
        self.side.setCurrentWidget(self.team)
        self.team.pub_name.setFocus()

    def open_week(self, lob: str, week: str) -> None:
        """A heat cell was clicked: open the Capacity Plan on that line with
        that week in view and marked, in the plan table and both grids."""
        if self.lob_box.findText(lob) < 0:
            return
        self._lob_chosen = True
        self.lob_box.blockSignals(True)
        self.lob_box.setCurrentText(lob)
        self.lob_box.blockSignals(False)
        self.pages.setCurrentIndex(1)
        self.tabs.setCurrentIndex(0)
        self.refresh_all()
        weeks = [str(w) for w in self.session.plans[lob]["Week"].tolist()]
        if week not in weeks:
            return
        i = weeks.index(week)
        col = i                              # the plan table is weeks across
        self.table.selectColumn(col)
        self.table.scrollTo(self.model.index(0, col), QTableView.PositionAtCenter)
        for kind in ("demand", "roster"):
            m, v = self.grids[kind], self.views[kind]
            if m.across:
                v.selectColumn(i)
                v.scrollTo(m.index(0, i), QTableView.PositionAtCenter)
            else:
                v.selectRow(i)
                v.scrollTo(m.index(i, 0), QTableView.PositionAtCenter)
        net = float(engine.plan_known(self.session.plans[lob],
                                      self.session.state.lobs[lob])["Net FTE"].iloc[i])
        self.say(f"{lob} · week of {engine.week_words(week)} · Net FTE "
                 + ("unknown (forecast with no AHT)" if net != net else f"{net:+.1f}")
                 + ". The week is marked in the plan and in Weekly inputs.")

    def _year_picked(self, _i: int) -> None:
        year = self.year_box.currentData()
        if year is None or int(year) == self.session.year:
            return
        err = self.session.switch_year(int(year))
        if err:
            # The draft of the year being left could not be written: leaving
            # would throw the unpublished edits away. Stay unless told to go.
            if self.ask(f"Your unpublished changes to {self.session.year} could not be "
                        f"saved ({err}).\n\nSwitch to {year} anyway and lose them? "
                        "Choose No to stay and try again."):
                self.session.switch_year(int(year), force=True)
            else:
                self._fill_pickers()
                self.say(f"Still on {self.session.year}: the draft could not be saved "
                         f"({err}). Your changes are in this window.")
                return
        self._fill_pickers()
        self.refresh_all()

    # ---- editing ------------------------------------------------------------------------
    def edit_lob(self) -> str | None:
        lob = self.current_lob()
        return None if lob == CONSOLIDATED else lob

    def unsaved(self) -> int:
        """Edits made in this window since the plan was last loaded."""
        return len(self.session._undo)

    def ask_text(self, title: str, label: str) -> str | None:
        """A one-line text question; None when cancelled. A hook, like `ask`."""
        text, ok = QInputDialog.getText(self, title, label)
        return text if ok else None

    def add_line(self) -> None:
        name = self.ask_text("Add a line of business",
                             "Name of the new line\n\n" + engine.LINES_HELP)
        if name is None:
            return
        made, msg = self.session.add_line(name)
        if made:
            self._fill_pickers()
            self.lob_box.setCurrentText(made)
            self._lob_chosen = True
            self.after_edit()
            self.refresh_all()
        self.say(msg.replace("**", ""))

    def remove_line(self) -> None:
        lob = self.lob_box.currentText()
        if lob not in self.session.lob_names():
            self.say("Pick the line to remove in the Line of business box first.")
            return
        if not self.ask(self.session.remove_line_summary(lob)):
            return
        ok, msg = self.session.remove_line(lob)
        if ok:
            self._fill_pickers()
            self.after_edit()
            self.refresh_all()
        self.say(msg.replace("**", ""))

    def staff_on_erlang(self) -> None:
        """Every line still on Workload moves to Erlang C, after its effect on
        Required FTE has been shown."""
        view = self.session.basis_switch_view()
        if not view["lines"]:
            self.say(view["text"].replace("**", ""))
            return
        if not self.session.editable():
            self.say("Take edit control or use a Sandbox to change the plan.")
            return
        if not self.ask(engine.basis_switch_question(view)):
            return
        msg = self.session.use_erlang()
        self.after_edit()
        self.refresh_all()
        self.say(msg.replace("**", ""))

    def ask(self, text: str) -> bool:
        """A yes/no question. A hook: checks replace it to answer without a dialog."""
        return QMessageBox.question(self, "Please confirm", text,
                                    QMessageBox.Yes | QMessageBox.No,
                                    QMessageBox.No) == QMessageBox.Yes

    def say(self, text: str | None) -> None:
        self.note.setText(text or "")

    def _after_plan_action(self, msg: str | None, done: str = "") -> None:
        """The plan may have been replaced: redraw everything, then say what
        happened — a refusal, where rescued edits went, or the plain result."""
        self._fill_pickers()
        self.refresh_all()
        rescued = self.session.rescued_notice()
        self.say(msg or " ".join(x for x in (done, rescued) if x))

    def _sandbox_clicked(self, on: bool) -> None:
        self.set_sandbox(on)

    def set_sandbox(self, on: bool) -> bool:
        """Open a Sandbox on what is on screen, or leave it for the team plan
        (unpublished edits are saved as a what-if first — engine rule)."""
        if on:
            self.session.set_sandbox(True)
            self.session.autosave()
            self.refresh_all()
            return True
        if self.session.state.get("sandbox"):
            msg = self.session.replace("exit_sandbox", reason="exiting sandbox")
            self._after_plan_action(msg, "Back on the team plan.")
            return not self.session.state.get("sandbox")
        self.refresh_all()
        return True

    # ---- the team plan ---------------------------------------------------------------------
    def take_control(self) -> None:
        year = self.session.year
        act, clash = self.session.take_control_clash()
        if clash and not self.ask(
                f"Taking control will replace your unsaved work.\n\n"
                f"The plan advanced to v{act['version']} (by {act.get('author', '?')}) and "
                f"this window differs from it in {clash} field(s). Their published "
                f"version wins — otherwise you would republish over it — so your edits "
                f"are saved as the what-if “before taking control of {year}” rather "
                f"than merged.\n\nLoad v{act['version']} and set your edits aside?"):
            return
        msg = self.session.take_control()
        self._after_plan_action(msg, f"You have edit control of {year}."
                                if self.session.team_status()["i_edit"]
                                else f"Could not take control of {year}.")

    def release_control(self) -> None:
        year = self.session.year
        self.session.release_control()
        self.refresh_all()
        self.say(f"Released edit control of {year}."
                 + (" Your unpublished changes are kept as a draft on this PC's login."
                    if self.session.dirty() else ""))

    def publish(self, name: str, note: str, release: bool) -> None:
        meta, err = self.session.publish(name, note, release)
        self.refresh_all()
        if err:
            self.say(err)
            return
        self.team.clear_note()
        self.say(f"Published v{meta['version']}."
                 + (" Edit control released." if release else ""))

    def save_whatif(self, name: str) -> None:
        try:
            fname = self.session.save_whatif(name or "my what-if")
        except OSError as e:
            self.say(f"Could not save the what-if ({e}).")
            return
        self.team.reload()
        self.say(f"Saved → {fname}")

    def open_version(self, fname: str, version: int) -> None:
        msg = self.session.replace("open_version", file=fname,
                                   reason=f"opening v{version} in sandbox")
        self._after_plan_action(msg, f"v{version} opened in a Sandbox.")

    def restore_version(self, fname: str, version: int) -> None:
        msg = self.session.restore(fname)
        self._after_plan_action(msg, f"v{version} restored as the newest version.")

    def load_whatif(self, fname: str, name: str) -> None:
        msg = self.session.replace("load_whatif", file=fname,
                                   reason=f"loading what-if {name}".strip())
        self._after_plan_action(msg, f"What-if “{name}” opened in a Sandbox.")

    def resume_draft(self) -> None:
        msg = self.session.resume_draft()
        self._after_plan_action(msg, "Your unpublished changes are back.")

    def discard_draft(self) -> None:
        self.session.discard_draft()
        self.refresh_all()
        self.say("Draft discarded.")

    def set_across(self, across: bool) -> None:
        for kind in ("demand", "roster"):
            self.grids[kind].set_across(across)
            self.views[kind].fit_columns()
        if self.across_box.isChecked() != across:
            self.across_box.setChecked(across)

    def _grid_edited(self, report: dict) -> None:
        if report.get("refused"):
            self.note.setText("Read-only — choose Edit team plan, or Try changes privately.")
        elif report["rejected"]:
            # Which cells, and the rule — the engine's sentence, as in Streamlit.
            self.note.setText(engine.rejection_notice(
                report["rejected"], report.get("weeks")).replace("**", ""))
        elif report["changed"]:
            # How far the change went, in the engine's words; Undo is beside it.
            done = (report.get("summary") or "").replace("**", "")
            self.note.setText((done + " · Undo reverses it.") if done
                              else f"{report['applied']} cell(s) entered.")
        if report["changed"]:
            self.after_edit()

    def after_edit(self) -> None:
        """Something in the plan changed: every surface that shows it redraws."""
        self._dirty_hint = True
        for m in self.grids.values():
            m.refresh()
        self.panel.reload()
        self.team.reload()
        self.refresh_view()
        self._refresh_edit_state()
        self._refresh_warnings()

    def undo(self) -> None:
        label = self.session.undo()
        if label:
            self.note.setText(f"Undid: {label}.")
            self.after_edit()

    def redo(self) -> None:
        label = self.session.redo()
        if label:
            self.note.setText(f"Redid: {label}.")
            self.after_edit()

    def delete_selected_classes(self) -> None:
        lob = self.edit_lob()
        rows = [r for r in self.views["nh"].selected_records()
                if lob and r < len(self.session.state.lobs[lob]["nh"])]
        if lob and rows and self.session.delete_classes(lob, rows):
            self.note.setText(f"Deleted {len(rows)} class row(s).")
            self.after_edit()

    def _refresh_edit_state(self) -> None:
        s = self.session
        lob, can = self.edit_lob(), s.editable()
        self.lines_btn.setEnabled(can)
        self.lines_btn.setToolTip("Add or remove a line of business in your working plan."
                                  if can else "Take edit control or use a Sandbox to add or "
                                              "remove a line of business.")
        sandbox = bool(s.state.get("sandbox"))
        self.sandbox_btn.blockSignals(True)
        self.sandbox_btn.setChecked(sandbox)
        self.sandbox_btn.setText("Leave Sandbox → team plan" if sandbox
                                 else "Try changes privately")
        t = self.session.team_status()
        self.sandbox_btn.setEnabled(sandbox or not t["i_edit"])
        self.sandbox_btn.blockSignals(False)
        unpub = " · unpublished changes" if self._dirty_hint else ""
        if sandbox:
            mode = "Sandbox — private changes"
        elif t["i_edit"]:
            mode = "Editing the team plan" + unpub
        else:
            mode = "Viewing the team plan" + unpub
        self.mode_label.setText(mode)
        live = bool(t["lock"]) and not t["lock_stale"]
        self.edit_team_btn.setVisible(not sandbox and not t["i_edit"])
        self.edit_team_btn.setText(f"Take over from {t['lock'].get('user', '?')}" if live
                                   else "Edit team plan")
        self.publish_bar_btn.setVisible(not sandbox and t["i_edit"])
        self.undo_btn.setEnabled(s.can_undo())
        self.redo_btn.setEnabled(s.can_redo())
        self.del_class_btn.setEnabled(can and lob is not None)
        d = s.pending_draft()
        self.draft_row.setVisible(bool(d))
        if d:
            self.draft_label.setText(
                "You have unsaved changes from "
                f"{str(d.get('saved_at', '?'))[:16].replace('T', ' ')} that were never "
                "published.")
        self.nh_warn.setText("\n".join(s.class_warnings(lob)) if lob else "")
        self.nh_warn.setVisible(bool(self.nh_warn.text()))
        self.lab_note.setText(rich(engine.lab_missing_note(s.state.lobs[lob])) if lob else "")
        self.lab_note.setVisible(bool(self.lab_note.text()))
        self.loa_note.setText(rich(engine.loa_note(s.state.lobs[lob])) if lob else "")
        self.loa_note.setVisible(bool(self.loa_note.text()))
        if lob is None and not self.note.text():      # never over a message just shown
            cn = self.session.consolidated_notes()
            self.note.setText(" ".join(t for t in (self.session.scope_label() + ".",
                                                   self.session.channel_note(), cn["warning"],
                                                   cn["exposure"], engine.CONSOLIDATED_NOTE) if t)
                              .replace("**", ""))
        elif lob is not None and not self.note.text():
            self.note.setText(self.session.line_gap_note(lob).replace("**", ""))
        elif not can and not self.note.text():
            self.note.setText("")

    def refresh_all(self) -> None:
        self._sync_channel_box()
        lob = self.edit_lob()
        for m in self.grids.values():
            m.set_lob(lob)
        self.panel.set_lob(lob)
        self.team.reload()
        self.note.setText("")
        self.refresh_view()
        self.refresh_status()
        self._dirty_hint = self.session.dirty()     # the real test; not per keystroke
        self._refresh_edit_state()

    # ---- drawing ----------------------------------------------------------------------
    def adopt_cpm(self) -> None:
        lob = self.edit_lob()
        if lob and self.session.adopt_cpm(lob):
            self.say("Every week's CPM set to the measured rate.")
            self.after_edit()

    def _seas_toggled(self, on: bool) -> None:
        self.seas_toggle.setText("Seasonality tools ▾" if on else "Seasonality tools ▸")
        self.seas_box.setVisible(on)

    def switch_seasonality(self) -> None:
        lob = self.edit_lob()
        if not lob:
            return
        ok, msg = self.session.set_seasonality_source(
            lob, self.session.seasonality_compare(lob)["switch_to"])
        if ok:
            self.after_edit()
            self.seas_msg.setText(rich(msg))
            self.say(msg)

    def apply_wom(self) -> None:
        lob = self.edit_lob()
        if not lob:
            return
        msg = self.session.apply_wom(lob, {i: sp.value() for i, sp in self.wom_spins.items()},
                                     self.wom_all.isChecked())
        if msg:
            self.after_edit()
            self.seas_msg.setText(rich(msg))
            self.say(msg)

    def derive_seasonality(self) -> None:
        lob = self.edit_lob()
        if not lob:
            return
        ok, msg = self.session.derive_seasonality(lob)
        if ok:
            self.after_edit()
        # A refusal (history too thin) is the engine's own explanation.
        self.seas_msg.setText(rich(msg))
        if ok:
            self.say(msg.replace("**", ""))

    def adopt_attrition(self, line: str) -> None:
        lob = self.edit_lob()
        if lob and self.session.adopt_attrition(lob, line):
            self.say("Attrition assumption set to the measured rate.")
            self.after_edit()

    # ---- exports (shape and file name are the engine's) -----------------------------
    def _export(self, pair, path: str | None) -> str | None:
        """Write (file name, frame) as CSV; asks where unless `path` is given.
        Returns the path written, or None if there was nothing or it was cancelled."""
        if pair is None:
            self.say("Nothing to export yet.")
            return None
        fname, frame = pair
        if path is None:
            start = getattr(self, "_export_dir", None)
            if not start or not os.path.isdir(start):
                start = os.path.join(os.path.expanduser("~"), "Downloads")
                if not os.path.isdir(start):
                    start = os.path.expanduser("~")
            path, _ = QFileDialog.getSaveFileName(
                self, "Export CSV", os.path.join(start, fname), "CSV files (*.csv)")
            if not path:
                return None
        try:
            with open(path, "wb") as fh:
                fh.write(engine.csv_bytes(frame))
        except OSError as e:
            self.say(f"Could not write {path}: {e}")
            return None
        self._export_dir = os.path.dirname(path)
        self.say(f"Exported {len(frame)} weeks to {path}")
        return path

    def leadership_dialog(self) -> ReportDialog:
        """The export window, starting on the line (or lines) on screen."""
        return ReportDialog(self.edit_lob(), self.session.channel_scope,
                            getattr(self, "_export_dir", None) or "", self)

    def open_leadership_report(self) -> None:
        dlg = self.leadership_dialog()
        dlg.exec()
        self._export_dir = dlg.start_dir or getattr(self, "_export_dir", None)
        self.team.reload()                    # a Sandbox it saved is in My what-ifs now

    def week_notes_dialog(self) -> "WeekNotesDialog | None":
        lob = self.edit_lob()
        if lob is None:
            return None
        return WeekNotesDialog(lob, self.session.week_notes_view(lob)["frame"],
                               self.session.editable(), self)

    def apply_week_notes(self, changes: dict) -> bool:
        lob = self.edit_lob()
        if lob is None or not changes:
            return False
        done = self.session.set_week_notes(lob, changes)
        if done:
            self.refresh_all()
            self.note.setText("Week notes updated · Undo reverses it.")
        return done

    def open_week_notes(self) -> None:
        dlg = self.week_notes_dialog()
        if dlg is not None and dlg.exec() == QDialog.Accepted:
            self.apply_week_notes(dlg.changes())

    def export_plan(self, path: str | None = None) -> str | None:
        return self._export(self.session.plan_export(self.current_lob()), path)

    def export_reconciliation(self, path: str | None = None) -> str | None:
        return self._export(self.session.reconciliation_export(self.edit_lob()), path)

    def _breakdown_follow(self, col: int) -> None:
        """A click on the all-lines grid shows that week line by line."""
        if self.bd_box.isVisible() and 0 <= col < self.bd_week.count():
            self.bd_week.setCurrentIndex(col)

    def refresh_breakdown(self) -> None:
        on = self.edit_lob() is None
        self.bd_box.setVisible(on)
        if not on:
            return
        wk = self.bd_week.currentData()
        bd = self.session.breakdown(wk)
        if [self.bd_week.itemData(i) for i in range(self.bd_week.count())] != bd["weeks"]:
            self.bd_week.blockSignals(True)
            self.bd_week.clear()
            for w in bd["weeks"]:
                self.bd_week.addItem(engine.week_words(w), w)
            self.bd_week.blockSignals(False)
        self.bd_week.blockSignals(True)
        self.bd_week.setCurrentIndex(bd["weeks"].index(bd["week"]))
        self.bd_week.blockSignals(False)
        self.bd_text.setText(rich(bd["text"]))
        self.bd_model.set_frame(bd["shown"])
        self.bd_view.setFixedHeight(self.bd_view.horizontalHeader().sizeHint().height()
                                    + min(len(bd["shown"]), 8) * 22 + 4)

    def refresh_capacity_view(self) -> None:
        """The chart, the reconciliation, the attrition tab and the measured
        readouts — everything on the Capacity Plan view beyond the grids."""
        s, lob = self.session, self.edit_lob()
        weeks, ser = s.chart_series(self.current_lob())
        self.chart.set_data(weeks, ser)
        self.chart_note.setText(rich(basis_note(self.chart.has_actuals)))
        rec = s.reconciliation(lob)
        self.recon_model.set_frame(rec)
        self.recon_view.setVisible(rec is not None)
        self.export_recon_btn.setEnabled(rec is not None)
        self.recon_note.setText(
            "Each metric shows Plan, Actual and Var (Actual − Plan) for the weeks the "
            "loaded actuals cover. Variance ink: red below plan, green at or above."
            if rec is not None else
            ("Pick a line of business to see its reconciliation." if lob is None else
             "No actuals overlap this plan yet — load the ACD export (remembered "
             "locations) and the weeks it covers appear here."))
        trend, months = s.attrition(lob)
        self.trend_chart.set_data(trend)
        self.trend_chart.setVisible(trend is not None)
        self.month_chart.set_data(months)
        self.month_model.set_frame(months)
        has_m = months is not None and not months.empty
        self.month_chart.setVisible(has_m)
        self.month_view.setVisible(has_m)
        if has_m:
            self.month_view.resizeColumnsToContents()
        self.attr_note.setText(rich(
            engine.attrition_trend_caption(trend) if trend is not None else
            ("Org-wide month by month, each line counted through its own last "
             "recorded week." if lob is None and has_m else
             "No departures recorded yet — enter them week by week in the roster grid "
             "(*Productive Exits (actual)* / *PT Productive Exits (actual)*) and the trend "
             "appears here.")))
        can = s.editable()
        if lob is None:
            self.cpm_note.setText("")
            self.adopt_cpm_btn.setVisible(False)
            self.seas_note.setText("")
            self.seas_toggle.setVisible(False)
            self.seas_box.setVisible(False)
            for holder, _n, _b in self.attr_readouts.values():
                holder.setVisible(False)
            return
        r = s.cpm_readout(lob)
        self.cpm_note.setText(rich(r["text"]))
        self.adopt_cpm_btn.setVisible(r["value"] is not None)
        self.adopt_cpm_btn.setEnabled(can and r["can_adopt"])
        self.seas_note.setText(rich(s.seasonality_readout(lob)))
        self.seas_toggle.setVisible(True)
        self.seas_box.setVisible(self.seas_toggle.isChecked())
        for w in (*self.wom_spins.values(), self.wom_all, self.wom_btn, self.derive_btn):
            w.setEnabled(can)
        cmp = s.seasonality_compare(lob)
        self.seas_cmp.setText(rich(cmp["text"]))
        has = cmp["frame"] is not None
        self.seas_switch.setVisible(has)
        self.seas_switch.setText(cmp["switch_label"])
        self.seas_switch.setEnabled(can)
        self.seas_detail.setVisible(has)
        show = has and self.seas_detail.isChecked()
        self.seas_detail.setText("Week by week ▾" if show else "Week by week ▸")
        self.seas_table.setVisible(show)
        if show:
            self.seas_model.set_table(cmp["frame"], cmp["formats"])
            self.seas_table.resizeColumnsToContents()
        for line, (holder, note, btn) in self.attr_readouts.items():
            ar = s.attrition_readout(lob, line)
            holder.setVisible(bool(ar["text"]))
            note.setText(rich(ar["text"]))
            btn.setVisible(ar["value"] is not None)
            btn.setEnabled(can and ar["can_adopt"])

    def refresh_view(self) -> None:
        lob = self.current_lob()
        notes = self.session.week_notes_view(lob)
        self.model.set_plan(self.session.plan_frame(lob), notes["by_week"])
        self.notes_label.setText(rich(
            "**Week notes** (• in the table) · " + " · ".join(notes["lines"]))
            if notes["count"] else "")
        self.notes_label.setVisible(bool(notes["count"]))
        self.notes_btn.setEnabled(self.edit_lob() is not None)
        self.refresh_capacity_view()
        self.refresh_class_budget()
        self.refresh_breakdown()
        self.membership_tab.refresh()
        h = self.session.headline(lob)
        known = h["worst_net"] == h["worst_net"]        # NaN: no week's requirement is known
        req_known = h["avg_required"] == h["avg_required"]
        self.tiles["avg_required"].setText(f"{h['avg_required']:.1f}" if req_known else "—")
        self.tiles["avg_staffed"].setText(f"{h['avg_staffed']:.1f}")
        self.tiles["worst_net"].setText(f"{h['worst_net']:+.1f}" if known else "—")
        self.tiles["worst_net"].setStyleSheet(
            "" if not known else
            f"color: {palette.SHORT if h['worst_net'] < 0 else palette.COVERED};")
        self.tiles["weeks_short"].setText(str(h["weeks_short"]) if known else "—")
        said = [h["note"]] + (engine.line_notes(self.session.state.lobs[lob])
                              if lob in self.session.state.lobs else [])
        self.plan_notes.setText("<br>".join(rich(t) for t in said if t))
        self.plan_notes.setVisible(bool(self.plan_notes.text()))
        self.meta.setText(f"Plan year {self.session.year} · {engine._today():%b %d, %Y}")
        self._exec_stale = True
        self.refresh_exec()
        self.budget_page.mark_stale()
        self.changelog_page.mark_stale()
        self.advisor_page.mark_stale()
        self.scenario_page.mark_stale()
        self.realdata_page.mark_stale()
        # not for its OWN cell edits, which arrive here too: a table must not
        # be rebuilt from inside its own setData. Anything else (another plan,
        # a year switch, a line added) redraws it, on screen or not.
        if not self.shrinkage_page.editing:
            self.shrinkage_page.mark_stale()
            if self.pages.currentWidget() is self.shrinkage_page:
                self.shrinkage_page.refresh()
        self.guide_page.mark_stale()
        self.refresh_budget()

    def _follow_week(self, src, dst) -> None:
        """Put `dst` on the week `src` starts at. One direction at a time."""
        if self._week_sync:
            return
        if src.model() is None or dst.model() is None \
                or src.model().columnCount() != dst.model().columnCount():
            return                       # not the same weeks (nothing to line up)
        self._week_sync = True
        try:
            bar = dst.horizontalScrollBar()
            bar.setValue(min(src.horizontalScrollBar().value(), bar.maximum()))
        finally:
            self._week_sync = False

    def align_pipeline(self) -> None:
        """After a redraw: same row-header width as the plan grid, so the week
        columns sit under each other, and the same first week."""
        w = self.table.verticalHeader().width()
        if w > 0:
            self.pv_view.verticalHeader().setFixedWidth(w)
        self._follow_week(self.table, self.pv_view)

    def fit_class_grid(self) -> None:
        """Cap the class grid at the height its rows need."""
        v = self.views["nh"]
        rows = max(v.model().rowCount(), 3) if v.model() is not None else 3
        # Ten rows, then the grid scrolls: a long class list used to push
        # the status table and the budget strip off the bottom of the window.
        extra = (v.horizontalHeader().sizeHint().height()
                 + v.horizontalScrollBar().sizeHint().height() + 2 * v.frameWidth() + 4)
        row_h = v.verticalHeader().defaultSectionSize()
        v.setMaximumHeight(extra + min(rows, 10) * row_h)
        v.setMinimumHeight(extra + 3 * row_h)

    def refresh_class_budget(self) -> None:
        self.fit_class_grid()
        """The budget strip under the classes: all lines, months across."""
        cb = self.session.class_budget_view()
        self.cb_model.signed_row = cb["signed_row"]
        self.cb_model.set_frame(cb["table"])
        self.cb_view.setFixedHeight(24 * len(cb["table"]) + 30)
        lob = self.edit_lob() or (None if self.current_lob() in (None, CONSOLIDATED)
                                  else self.current_lob())
        cs = self.session.class_status_view(lob) if lob else {"table": None, "summary": ""}
        n = 0 if cs["table"] is None else len(cs["table"])
        self.cs_model.set_frame(cs["table"])
        self.cs_text.setText(rich(cs["summary"]))
        self.cs_text.setVisible(bool(n))
        self.cs_view.setVisible(bool(n))
        self.cs_view.setFixedHeight(24 * min(n, 5) + 30)
        shown = self.current_lob()             # what the Plan tab is showing
        one = shown not in (None, CONSOLIDATED)
        pv = self.session.pipeline_view(shown if one else CONSOLIDATED)
        self.pv_model.set_frame(None if pv["empty"] else pv["table"].set_index("Week").T)
        self.pv_title.setText(pv["title"] + ("" if one else " — "
                              + engine.channel_words(self.session.channel_now(),
                                                     self.session.state.lobs)))
        self.pv_text.setText(rich(pv["text"]) if not pv["empty"]
                             else "No class is in the plan yet.")
        keep = self.table.horizontalScrollBar().value()      # a reset model rewinds it
        self.pv_view.setVisible(not pv["empty"])
        self.pv_view.setFixedHeight(
            24 * max(1, len(pv["table"].columns) - 1)
            + self.pv_view.horizontalHeader().sizeHint().height()
            + self.pv_view.horizontalScrollBar().sizeHint().height() + 6)
        self.table.horizontalScrollBar().setValue(keep)
        self.align_pipeline()
        self.cb_text.setText(rich(cb["text"]))
        self.cb_note.setText((cb["definition"] + (" " + cb["note"] if cb["note"] else "")
                              + " Amber = over budget.").replace("**", ""))

    def _realdata_changed(self, feeds: bool = False, lines: bool = False) -> None:
        """The Real Data page saved team config or changed the plan."""
        if lines:
            self._fill_pickers()             # new lines of business
        self.after_edit()
        if feeds:
            self._feeds_loaded()

    def goto_page(self, name: str) -> None:
        """A Guide recipe's "Go to" button: open that page (found by NAME)."""
        for i in range(self.pages.count()):
            if self.pages.tabText(i) == name:
                self.pages.setCurrentIndex(i)
                return

    def _shrinkage_changed(self, feeds: bool = False) -> None:
        """ACD Shrinkage changed which splits or AUX codes count: every
        actuals figure is rolled up again with the new choices."""
        self.realdata_page.mark_stale()
        self._feeds_loaded()

    def _scenario_changed(self) -> None:
        """Hiring Scenarios applied a scenario to the working plan."""
        self.after_edit()
        self.scenario_page.refresh(force=True)

    def _advisor_changed(self) -> None:
        """The Hiring Advisor booked an interim or a class plan."""
        self.after_edit()
        self.advisor_page.refresh(force=True)

    def refresh_budget(self) -> None:
        """The Budget page, only while it is the page on screen."""
        if self.pages.currentWidget() is self.budget_page:
            self.budget_page.refresh()
        if self.pages.currentWidget() is self.advisor_page:
            self.advisor_page.refresh()
        if self.pages.currentWidget() is self.scenario_page:
            self.scenario_page.refresh()
        if self.pages.currentWidget() is self.realdata_page:
            self.realdata_page.refresh(inputs=False)
        if self.pages.currentWidget() is self.changelog_page:
            self.changelog_page.refresh()
        if self.pages.currentWidget() is self.guide_page:
            self.guide_page.refresh()

    def _budget_changed(self, lists: bool = False) -> None:
        """The Budget page locked/cleared the baseline or saved what-ifs: the
        Executive View's budget pill and the what-if list show those."""
        self._exec_stale = True
        if lists:
            self.team.reload()

    def refresh_exec(self) -> None:
        """Redraw the Executive View — only while it is the page on screen.
        It is marked stale by every change and caught up when it is shown, so
        typing in the grids never pays for a page nobody is looking at."""
        if not self._exec_stale or self.pages.currentWidget() is not self.exec_view:
            return
        lob = self.current_lob()
        self._exec_stale = False
        # This runs at the end of every refresh. A fault in a page nobody may
        # even be editing must not stop the grids, the status line and the
        # edit state behind it from updating — so it is shown ON the page.
        try:
            ev = self.session.executive(lob)
            series = self.session.chart_series(lob)[1] if ev is not None else None
            self.exec_view.set_data(ev, series, f"{lob} is no longer in the plan.")
        except Exception as e:                       # noqa: BLE001
            self.exec_view.set_data(
                None, None, f"The Executive View could not be drawn ({type(e).__name__}: {e}). "
                            "The Capacity Plan page is unaffected.")

    def status_text(self) -> str:
        t = self.session.team_status()
        act, lock = t["active"], t["lock"]
        parts = [f"{t['user']}",
                 (f"{t['year']} plan: v{act['version']} · {act['name']} — by "
                  f"{act['author']}" if act else f"{t['year']} plan: none published yet")]
        if not lock:
            parts.append("Plan unlocked — nobody holds edit control")
        elif t["i_edit"]:
            parts.append(f"You hold edit control of {t['year']} (since {t['lock_since']})")
        else:
            idle = (f", idle {t['lock_idle_min']} min — may be free to take over"
                    if t["lock_stale"] else f", active {t['lock_idle_min']} min ago")
            parts.append(f"{lock.get('user', '—')} holds edit control of {t['year']} "
                         f"(since {t['lock_since']}{idle})")
        if self.session.state.get("sandbox"):
            parts.append("SANDBOX — private edits; nothing here touches the team plan")
        elif not t["i_edit"]:
            parts.append("Read-only — choose Edit team plan, or Try changes privately")
        return "   ·   ".join(parts)

    def refresh_status(self) -> None:
        t = self.session.team_status()
        # The Executive View's pills say the version and who is editing. Judge
        # by THOSE, not by the status text: it counts idle minutes, and a
        # redraw every minute would drop whatever the planner was hovering.
        lock, act0 = t["lock"] or {}, t["active"] or {}
        # The locked budget is in the key too: a colleague locking or clearing
        # it must redraw an open Budget page and the Executive View's line.
        bud = engine.budget_baseline(t["year"]) or {}
        key = (t["year"], act0.get("version"), lock.get("user"), t["lock_stale"], t["i_edit"],
               bud.get("version"), bud.get("locked_at"), len(bud.get("history") or []))
        if key != getattr(self, "_exec_key", None):
            self._exec_key = key
            self._exec_stale = True
            self.budget_page.mark_stale()
            self.changelog_page.mark_stale()
        self.status.setText(self.status_text())
        self.refresh_exec()
        self.refresh_budget()
        act = t["active"]
        if t["advanced"]:
            self.banner.setText(f"The {t['year']} plan advanced to v{act['version']} "
                                f"(you're on v{t['loaded_version']}).")
        self.banner_row.setVisible(bool(t["advanced"]))
        b = self._refresh_warnings()
        self.build_note.setText(b["label"] + (" · " + b["plan"] if b["plan"] else ""))

    def _refresh_warnings(self) -> dict:
        """The warning strip: a plan from a newer build, and values in the
        plan that cannot be right. In-memory only (no share read), so it is
        also refreshed after every edit — a corrected cell clears the
        warning at once, not on the next timer tick."""
        b = self.session.build_status()
        parts = [rich(x) for x in (b["warning"], self.session.input_problems()) if x]
        self.build_warn.setText("<br><br>".join(parts))    # rich text: \n is not a break
        self.build_warn.setVisible(bool(parts))
        return b

    def check_updates(self) -> None:
        """The timer's tick: keep our lock alive, notice a takeover, notice a
        colleague's publish."""
        taken_by = self.session.heartbeat()
        self.refresh_status()
        self.team.reload()
        self._refresh_edit_state()          # the toolbar's mode and next step
        if taken_by:
            # We were editing and the lock moved. The grids go read-only; the
            # edits stay in this window (and in the draft).
            for m in self.grids.values():
                m.refresh()
            self.panel.reload()
            self._refresh_edit_state()
            self.say(f"Edit control for {self.session.year} was taken over by {taken_by}. "
                     "Your unsaved changes are still in this window — open a Sandbox "
                     "and save them as a what-if to keep them.")

    def _reload(self) -> None:
        t = self.session.team_status()
        act = t["active"] or {}
        msg = self.session.replace(
            "reload", reason=f"reloading {t['year']} v{act.get('version', '?')}")
        self._after_plan_action(msg, f"Loaded v{act.get('version', '?')}.")

    def shutdown(self) -> None:
        """Stop everything that could fire after the window is gone: the
        refresh timer, and the feed loader if it is still parsing."""
        self._timer.stop()
        self._pool.waitForDone(5000)
        self.session.shutdown()

    def closeEvent(self, event) -> None:
        # No "discard?" question when the draft is safely written: it is
        # offered the next time either app opens. But a draft that could NOT
        # be written (share unreachable) is the only copy of the work, so the
        # window stays open unless the planner says to close anyway.
        err = self.session.save_draft()
        if err and not self.ask(
                f"Your unpublished changes could not be saved ({err}).\n\n"
                "Close anyway and lose them? Choose No to keep the window open "
                "and try again."):
            self.say(f"Not closed: the draft could not be saved ({err}).")
            event.ignore()
            return
        # The typed headcount budget is its own team file with its own Save
        # button; it is in no draft, so closing would drop it without a word.
        years = self.budget_page.hc.unsaved_years()
        if years and not self.ask(
                f"The headcount budget for {', '.join(map(str, years))} has figures you "
                "have not saved.\n\nClose anyway and lose them? Choose No to go back "
                "and press Save budget."):
            self.say("Not closed: the headcount budget has unsaved figures.")
            event.ignore()
            return
        event.accept()

    def _feeds_loaded(self) -> None:
        s = self.session.state
        self.session.recompute()
        self.refresh_view()
        errs = s.get("_feed_errors") or []
        if errs:
            self.feed_note.setText("Actuals: " + " ".join(str(e) for e in errs)[:300])
        elif s.get("acd_weekly") is not None:
            weeks = s["acd_weekly"]["Week"].nunique()
            self.feed_note.setText(f"Actuals loaded — {weeks} week(s) of ACD data.")
        else:
            self.feed_note.setText("No actuals loaded (no remembered data locations).")
