"""The Change log page: every published version of the year, which fields
moved between them, and what each revision did to the staffing position.

Nothing here computes or words anything: the page draws
`engine.changelog_view` and `engine.version_compare`, shared with the
browser app."""
from __future__ import annotations

import pandas as pd
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QCheckBox, QComboBox, QHBoxLayout, QLabel, QListWidget,
                               QListWidgetItem, QPushButton, QSplitter, QTabWidget,
                               QVBoxLayout, QWidget)

import engine

from .budgetpage import FmtModel, _note, _table, scroll_layout
from .execview import _section, rich

ALL = "All"


def plain(md: str) -> str:
    return md.replace("**", "")


class ChangeLogPage(QWidget):
    def __init__(self, session, *, say, export, parent=None):
        super().__init__(parent)
        self.session, self.say, self._export = session, say, export
        self.stale, self.cv, self.vc = True, None, None
        lay = scroll_layout(self)
        lay.setContentsMargins(14, 10, 14, 10)

        self.title = _section("Change log")
        lay.addWidget(self.title)
        self.message = QLabel("", objectName="warn")
        self.message.setWordWrap(True)
        lay.addWidget(self.message)

        # ---- unpublished changes: this window against the published plan ------
        self.working = QLabel("")
        self.working.setWordWrap(True)
        self.working.setTextFormat(Qt.RichText)
        lay.addWidget(self.working)
        self.working_model = FmtModel()
        self.working_table = _table(self.working_model, stretch=False)
        self.working_table.setMaximumHeight(150)
        lay.addWidget(self.working_table)

        self.tabs = QTabWidget()
        lay.addWidget(self.tabs, 1)

        # ---- history ------------------------------------------------------------
        hist = QWidget()
        hl = QVBoxLayout(hist)
        hl.setContentsMargins(0, 8, 0, 0)
        self.intro = _note()
        hl.addWidget(self.intro)
        self.cap_note = _note()
        hl.addWidget(self.cap_note)
        split = QSplitter(Qt.Vertical)
        hl.addWidget(split, 1)

        top = QWidget()
        tl = QVBoxLayout(top)
        tl.setContentsMargins(0, 0, 0, 0)
        tl.addWidget(_section("Staffing impact by revision"))
        self.impact_caption = _note()
        tl.addWidget(self.impact_caption)
        row = QSplitter(Qt.Horizontal)
        self.revisions = QListWidget()
        self.revisions.setWordWrap(True)
        row.addWidget(self.revisions)
        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        self.rev_head = QLabel("")
        self.rev_head.setWordWrap(True)
        self.rev_head.setTextFormat(Qt.RichText)
        rl.addWidget(self.rev_head)
        self.impact_model = FmtModel()
        self.impact_table = _table(self.impact_model, stretch=False)
        rl.addWidget(self.impact_table, 1)
        row.addWidget(right)
        row.setSizes([430, 720])
        tl.addWidget(row, 1)
        split.addWidget(top)

        bottom = QWidget()
        bl = QVBoxLayout(bottom)
        bl.setContentsMargins(0, 0, 0, 0)
        bar = QHBoxLayout()
        bar.addWidget(_section("Every change"))
        bar.addSpacing(12)
        bar.addWidget(QLabel("Line of business"))
        self.lob_box = QComboBox()
        bar.addWidget(self.lob_box)
        bar.addWidget(QLabel("Area"))
        self.area_box = QComboBox()
        bar.addWidget(self.area_box)
        self.only_box = QCheckBox("Only the selected version")
        bar.addWidget(self.only_box)
        bar.addStretch(1)
        self.export_btn = QPushButton("Export CSV…")
        bar.addWidget(self.export_btn)
        bl.addLayout(bar)
        self.table_note = _note()
        bl.addWidget(self.table_note)
        self.change_model = FmtModel()
        self.change_table = _table(self.change_model, stretch=False)
        bl.addWidget(self.change_table, 1)
        split.addWidget(bottom)
        split.setSizes([300, 360])
        self.tabs.addTab(hist, "History")

        # ---- compare any two ------------------------------------------------------
        cmp_ = QWidget()
        cl = QVBoxLayout(cmp_)
        cl.setContentsMargins(0, 8, 0, 0)
        cl.addWidget(_note("For a specific question — what moved between the version we "
                           "budgeted from and today's."))
        pick = QHBoxLayout()
        pick.addWidget(QLabel("From"))
        self.from_box = QComboBox()
        pick.addWidget(self.from_box, 1)
        pick.addWidget(QLabel("To"))
        self.to_box = QComboBox()
        pick.addWidget(self.to_box, 1)
        cl.addLayout(pick)
        self.cmp_caption = _note()
        cl.addWidget(self.cmp_caption)
        self.cmp_head = QLabel("")
        self.cmp_head.setWordWrap(True)
        self.cmp_head.setTextFormat(Qt.RichText)
        cl.addWidget(self.cmp_head)
        self.cmp_impact_model = FmtModel()
        self.cmp_impact_table = _table(self.cmp_impact_model, stretch=False)
        self.cmp_impact_table.setMaximumHeight(190)
        cl.addWidget(self.cmp_impact_table)
        self.cmp_model = FmtModel()
        cl.addWidget(_table(self.cmp_model, stretch=False), 1)
        self.tabs.addTab(cmp_, "Compare two versions")

        self.revisions.currentRowChanged.connect(lambda _r: self._show_revision())
        self.lob_box.activated.connect(lambda _i: self._filter_changed())
        self.area_box.activated.connect(lambda _i: self._filter_changed())
        self.only_box.toggled.connect(lambda _on: self._show_changes())
        self.from_box.activated.connect(lambda _i: self._compare())
        self.to_box.activated.connect(lambda _i: self._compare())
        self.export_btn.clicked.connect(lambda: self.export())

    # ---- drawing ----------------------------------------------------------------------
    def mark_stale(self) -> None:
        self.stale = True

    def _picked(self, box: QComboBox):
        t = box.currentText()
        return None if not t or t == ALL else [t]

    def refresh(self, force: bool = False) -> None:
        if not (self.stale or force):
            return
        self.stale = False
        cv = self.cv = engine.changelog_view(self._picked(self.lob_box),
                                             self._picked(self.area_box))
        self.title.setText(cv["title"])
        w = cv["working"]
        show_w = bool(w and w["changes"])
        self.working.setVisible(show_w)
        self.working_table.setVisible(show_w and not w["frame"].empty)
        if show_w:
            self.working.setText(rich(w["headline"]))
            self.working_model.set_table(w["frame"], w["formats"])
        ok = cv["status"] == "ok"
        self.message.setVisible(not ok)
        self.message.setText(cv["message"])
        self.tabs.setVisible(ok)
        if not ok:
            return
        self.intro.setText(rich(cv["intro"]))
        self.cap_note.setText(cv["cap_note"])
        self.cap_note.setVisible(bool(cv["cap_note"]))
        self.impact_caption.setText(engine.IMPACT_CAPTION)

        keep = self.revisions.currentRow()
        self.revisions.blockSignals(True)
        self.revisions.clear()
        for r in cv["revisions"]:
            QListWidgetItem(f"{r['version']} · {r['when']} · {r['who']} — {r['why']}\n"
                            f"{plain(r['headline'])}", self.revisions)
        self.revisions.setCurrentRow(keep if 0 <= keep < len(cv["revisions"]) else 0)
        self.revisions.blockSignals(False)

        for box, opts in ((self.lob_box, cv["lob_options"]), (self.area_box, cv["area_options"])):
            cur = box.currentText()
            box.blockSignals(True)
            box.clear()
            box.addItems([ALL] + list(opts))
            box.setCurrentText(cur if cur in opts else ALL)
            box.blockSignals(False)
        labels = list(cv["version_labels"])
        for box, default in ((self.from_box, min(1, len(labels) - 1)), (self.to_box, 0)):
            cur = box.currentText()
            box.blockSignals(True)
            box.clear()
            box.addItems(labels)
            box.setCurrentIndex(labels.index(cur) if cur in labels else default)
            box.blockSignals(False)
        self._show_revision()
        self._compare()

    def revision(self) -> dict | None:
        i = self.revisions.currentRow()
        revs = (self.cv or {}).get("revisions") or []
        return revs[i] if 0 <= i < len(revs) else None

    def _show_revision(self) -> None:
        r = self.revision()
        if r is None:
            self.rev_head.setText("")
            self.impact_model.set_table(pd.DataFrame())
        else:
            self.rev_head.setText(rich(
                f"**{r['version']}** · {r['when']} · {r['who']} — {r['why']}<br>{r['headline']}"
                f"<br>{r['changes']:,} field change(s) since {r['from']}."))
            self.impact_model.set_table(r["frame"], r["formats"])
        self._show_changes()

    def shown_changes(self) -> pd.DataFrame:
        f = self.cv["frame"]
        r = self.revision()
        if self.only_box.isChecked() and r is not None:
            f = f[f["Version"] == r["version"]].reset_index(drop=True)
        return f

    def _show_changes(self) -> None:
        if not self.cv or self.cv["status"] != "ok":
            return
        f = self.shown_changes()
        self.change_model.set_table(f)
        self.table_note.setText(self.cv["table_note"] if len(f) == len(self.cv["frame"])
                                else f"{len(f):,} row(s) in {self.revision()['version']}.")

    def _filter_changed(self) -> None:
        self.refresh(force=True)

    def _compare(self) -> None:
        labels = (self.cv or {}).get("version_labels") or {}
        a, b = labels.get(self.from_box.currentText()), labels.get(self.to_box.currentText())
        vc = self.vc = engine.version_compare(a, b)
        self.cmp_caption.setText(vc["caption"])
        imp = vc["impact"]
        self.cmp_head.setText(rich(imp["headline"]) if imp else "")
        self.cmp_impact_model.set_table(imp["frame"] if imp else pd.DataFrame(),
                                        imp["formats"] if imp else None)
        self.cmp_impact_table.setVisible(bool(imp) and not imp["frame"].empty)
        self.cmp_model.set_table(vc["frame"])

    def export(self, path: str | None = None):
        if not self.cv or self.cv["status"] != "ok":
            return self._export(None, path)
        return self._export((self.cv["export"][0], self.shown_changes()), path)
