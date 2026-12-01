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

from PySide6.QtCore import QObject, QRunnable, Qt, QThreadPool, QTimer, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (QCheckBox, QComboBox, QFrame, QHBoxLayout, QLabel,
                               QMainWindow, QMessageBox, QPushButton, QSplitter,
                               QTableView, QTabWidget, QVBoxLayout, QWidget)

import engine
import palette
from . import startup, theme
from .assumptions import AssumptionsPanel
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


def _tile(label: str) -> tuple[QFrame, QLabel]:
    box = QFrame(objectName="card")
    lay = QVBoxLayout(box)
    lay.setContentsMargins(12, 8, 12, 8)
    cap = QLabel(label.upper(), objectName="tileLabel")
    val = QLabel("—", objectName="tileValue")
    lay.addWidget(cap)
    lay.addWidget(val)
    return box, val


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
        top.addStretch(1)
        self.check_btn = QPushButton("Check for updates")
        top.addWidget(self.check_btn)
        body.addLayout(top)

        self.status = QLabel("", objectName="caption")
        self.status.setWordWrap(True)
        body.addWidget(self.status)

        # ---- editing bar ------------------------------------------------------------
        bar = QHBoxLayout()
        self.sandbox_btn = QPushButton("Open a Sandbox")
        self.sandbox_btn.setCheckable(True)
        self.undo_btn = QPushButton("Undo")
        self.redo_btn = QPushButton("Redo")
        self.across_box = QCheckBox("Weeks across")
        self.across_box.setToolTip("Lay the weekly grids out like the workbook: "
                                   "weeks as columns, drivers as rows.")
        self.note = QLabel("", objectName="caption")
        for w in (self.sandbox_btn, self.undo_btn, self.redo_btn, self.across_box):
            bar.addWidget(w)
        bar.addWidget(self.note, 1)
        body.addLayout(bar)

        banner_row = QHBoxLayout()
        self.banner = QLabel("", objectName="banner")
        self.reload_btn = QPushButton("Reload active plan")
        banner_row.addWidget(self.banner, 1)
        banner_row.addWidget(self.reload_btn)
        self.banner_row = QWidget()
        self.banner_row.setLayout(banner_row)
        banner_row.setContentsMargins(0, 0, 0, 0)
        body.addWidget(self.banner_row)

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
        body.addLayout(tiles)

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
                            ("roster", "Roster — LOA, mentors, transfers, attrition, support")):
            box = QWidget()
            lay = QVBoxLayout(box)
            lay.setContentsMargins(0, 4, 0, 0)
            lay.addWidget(QLabel(title, objectName="section"))
            lay.addWidget(self.views[kind])
            inputs.addWidget(box)
        nh_tab = QWidget()
        nl = QVBoxLayout(nh_tab)
        nl.setContentsMargins(0, 4, 0, 0)
        nh_bar = QHBoxLayout()
        nh_bar.addWidget(QLabel("New-hire classes", objectName="section"))
        nh_bar.addStretch(1)
        self.del_class_btn = QPushButton("Delete selected class(es)")
        nh_bar.addWidget(self.del_class_btn)
        nl.addLayout(nh_bar)
        nl.addWidget(QLabel("Type into the ＋ row to add a class. A class needs a start "
                            "week, a size and its training/coaching weeks before it counts.",
                            objectName="caption"))
        nl.addWidget(self.views["nh"], 1)
        self.nh_warn = QLabel("", objectName="warn")
        self.nh_warn.setWordWrap(True)
        nl.addWidget(self.nh_warn)

        self.tabs = QTabWidget()
        self.tabs.addTab(self.table, "Plan")
        self.tabs.addTab(inputs, "Weekly inputs")
        self.tabs.addTab(nh_tab, "New-hire classes")
        self.panel = AssumptionsPanel(self.session)
        self.team = TeamPanel(self.session)
        self.side = QTabWidget()
        self.side.addTab(self.panel, "Assumptions")
        self.side.addTab(self.team, "Team plan")
        split = QSplitter(Qt.Horizontal)
        split.addWidget(self.tabs)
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
        foot.addWidget(self.startup_note)
        body.addLayout(foot)

        self.year_box.activated.connect(self._year_picked)
        self.lob_box.activated.connect(lambda _i: self.refresh_all())
        self.check_btn.clicked.connect(self.check_updates)
        self.reload_btn.clicked.connect(self._reload)
        self.sandbox_btn.clicked.connect(self._sandbox_clicked)
        self.undo_btn.clicked.connect(self.undo)
        self.redo_btn.clicked.connect(self.redo)
        self.across_box.toggled.connect(self.set_across)
        self.del_class_btn.clicked.connect(self.delete_selected_classes)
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
        self.lob_box.blockSignals(False)

    def _year_picked(self, _i: int) -> None:
        year = self.year_box.currentData()
        if year is None or int(year) == self.session.year:
            return
        self.session.switch_year(int(year))      # drafts are per year: nothing is lost
        self._fill_pickers()
        self.refresh_all()

    # ---- editing ------------------------------------------------------------------------
    def edit_lob(self) -> str | None:
        lob = self.current_lob()
        return None if lob == CONSOLIDATED else lob

    def unsaved(self) -> int:
        """Edits made in this window since the plan was last loaded."""
        return len(self.session._undo)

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
        self.session.take_control()
        self._after_plan_action(None, f"You have edit control of {year}."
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
            self.note.setText("Read-only — take control (Team plan) or open a Sandbox.")
        elif report["rejected"]:
            row, col, value, why = report["rejected"][0]
            more = f" (+{len(report['rejected']) - 1} more)" if len(report["rejected"]) > 1 else ""
            self.note.setText(f"Not entered: “{value}” in {col} — {why}{more}.")
        elif report["changed"]:
            self.note.setText(f"{report['applied']} cell(s) entered.")
        if report["changed"]:
            self.after_edit()

    def after_edit(self) -> None:
        """Something in the plan changed: every surface that shows it redraws."""
        for m in self.grids.values():
            m.refresh()
        self.panel.reload()
        self.team.reload()
        self.refresh_view()
        self._refresh_edit_state()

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
        sandbox = bool(s.state.get("sandbox"))
        self.sandbox_btn.blockSignals(True)
        self.sandbox_btn.setChecked(sandbox)
        self.sandbox_btn.setText("Leave Sandbox → team plan" if sandbox else "Open a Sandbox")
        self.sandbox_btn.setEnabled(sandbox or not self.session.team_status()["i_edit"])
        self.sandbox_btn.blockSignals(False)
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
        if lob is None:
            self.note.setText("Consolidated totals — pick a line of business to edit its inputs.")
        elif not can and not self.note.text():
            self.note.setText("")

    def refresh_all(self) -> None:
        lob = self.edit_lob()
        for m in self.grids.values():
            m.set_lob(lob)
        self.panel.set_lob(lob)
        self.team.reload()
        self.note.setText("")
        self.refresh_view()
        self.refresh_status()
        self._refresh_edit_state()

    # ---- drawing ----------------------------------------------------------------------
    def refresh_view(self) -> None:
        lob = self.current_lob()
        self.model.set_plan(self.session.plan_frame(lob))
        h = self.session.headline(lob)
        self.tiles["avg_required"].setText(f"{h['avg_required']:.1f}")
        self.tiles["avg_staffed"].setText(f"{h['avg_staffed']:.1f}")
        self.tiles["worst_net"].setText(f"{h['worst_net']:+.1f}")
        self.tiles["worst_net"].setStyleSheet(
            f"color: {palette.SHORT if h['worst_net'] < 0 else palette.COVERED};")
        self.tiles["weeks_short"].setText(str(h["weeks_short"]))
        self.meta.setText(f"Plan year {self.session.year} · {engine._today():%b %d, %Y}")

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
            parts.append("Read-only — take control (Team plan) to edit, or open a Sandbox")
        return "   ·   ".join(parts)

    def refresh_status(self) -> None:
        t = self.session.team_status()
        self.status.setText(self.status_text())
        act = t["active"]
        if t["advanced"]:
            self.banner.setText(f"The {t['year']} plan advanced to v{act['version']} "
                                f"(you're on v{t['loaded_version']}).")
        self.banner_row.setVisible(bool(t["advanced"]))

    def check_updates(self) -> None:
        """The timer's tick: keep our lock alive, notice a takeover, notice a
        colleague's publish."""
        taken_by = self.session.heartbeat()
        self.refresh_status()
        self.team.reload()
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
        # No "discard?" question: unpublished work is in the draft and is
        # offered the next time either app opens.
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
