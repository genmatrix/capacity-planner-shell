"""The Real Data page: where the ACD export lives, what loaded and what the
importers said, the plan beside the measured week, and calibration.

Nothing here loads, computes or words anything: the page draws
`engine.real_data_view` — built from the same functions the browser page
uses — and its buttons call the session. One difference from the browser
page, by design: no one-off uploads. The desktop reads the remembered
locations; Browse… fills one in."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QGroupBox,
                               QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem,
                               QPlainTextEdit, QPushButton,
                               QScrollArea, QTableWidget, QTableWidgetItem, QTabWidget,
                               QVBoxLayout, QWidget)

import engine

from .budgetpage import FmtModel, _note, _table
from .execview import _section, rich


def _text(md: str = "", name: str = "") -> QLabel:
    lab = QLabel(rich(md), objectName=name) if name else QLabel(rich(md))
    lab.setWordWrap(True)
    lab.setTextFormat(Qt.RichText)
    return lab


def _scroll_tab() -> tuple[QScrollArea, QVBoxLayout]:
    area = QScrollArea()
    area.setWidgetResizable(True)
    body = QWidget()
    area.setWidget(body)
    lay = QVBoxLayout(body)
    lay.setContentsMargins(4, 8, 4, 8)
    return area, lay


class RealDataPage(QWidget):
    def __init__(self, session, *, say, on_change, current_lob=None, parent=None):
        super().__init__(parent)
        self.session, self.say, self._on_change = session, say, on_change
        self._current_lob = current_lob or (lambda: "")
        self.stale, self.rv, self.pv = True, None, None
        self.map_tables: dict[str, QTableWidget] = {}
        top = QVBoxLayout(self)
        top.setContentsMargins(14, 10, 14, 10)
        top.addWidget(_section(engine.REAL_DATA_TITLE))
        top.addWidget(_note(engine.REAL_DATA_INTRO))
        # Three jobs, three tabs (2026-12-12): read what loaded, calibrate from
        # it, and — set once — say where it loads from.
        self.inner = QTabWidget()
        top.addWidget(self.inner, 1)
        self.actuals_tab, lay = _scroll_tab()
        self.cal_tab, cal_lay = _scroll_tab()
        self.setup_tab, setup = _scroll_tab()
        self.inner.addTab(self.actuals_tab, "Actuals and data quality")
        self.inner.addTab(self.cal_tab, "Calibration")
        self.inner.addTab(self.setup_tab, "Locations, closures and column mapping")
        self.period = engine.MEASURE_PERIOD_DEFAULT

        # ---- remembered locations ---------------------------------------------------
        loc = QGroupBox("Remembered data locations")
        ll = QVBoxLayout(loc)
        ll.addWidget(_note(engine.DATA_LOCATIONS_NOTE))
        self.paths: dict[str, QLineEdit] = {}
        for key, label in engine.DATA_LOCATION_FIELDS:
            row = QHBoxLayout()
            row.addWidget(QLabel(label))
            edit = QLineEdit()
            row.addWidget(edit, 1)
            browse = QPushButton("Browse…")
            browse.clicked.connect(lambda _c=False, k=key: self.browse(k))
            row.addWidget(browse)
            ll.addLayout(row)
            self.paths[key] = edit
        row = QHBoxLayout()
        self.save_paths_btn = QPushButton("Remember these locations")
        row.addWidget(self.save_paths_btn)
        row.addStretch(1)
        ll.addLayout(row)
        setup.addWidget(loc)

        # ---- holiday closures ---------------------------------------------------------
        clo = QGroupBox("Holiday closures")
        cl = QVBoxLayout(clo)
        cl.addWidget(_note(engine.CLOSURES_NOTE))
        row = QHBoxLayout()
        self.weekday = QDoubleSpinBox()
        self.saturday = QDoubleSpinBox()
        for lab, box, tip in (("Weekday open hours", self.weekday, engine.CLOSURES_WEEKDAY_HELP),
                              ("Saturday open hours", self.saturday,
                               engine.CLOSURES_SATURDAY_HELP)):
            box.setRange(0.0, 24.0)
            box.setSingleStep(0.5)
            box.setToolTip(tip)
            row.addWidget(QLabel(lab))
            row.addWidget(box)
            row.addSpacing(12)
        row.addStretch(1)
        cl.addLayout(row)
        self.closure_text = QPlainTextEdit()
        self.closure_text.setPlaceholderText("2026-11-26\n2026-12-24 7\n2026-12-25")
        self.closure_text.setFixedHeight(110)
        cl.addWidget(self.closure_text)
        row = QHBoxLayout()
        self.save_closures_btn = QPushButton("Save holiday closures")
        row.addWidget(self.save_closures_btn)
        self.closure_result = _text()
        row.addWidget(self.closure_result, 1)
        cl.addLayout(row)
        setup.addWidget(clo)

        # ---- column mapping -------------------------------------------------------------
        self.broken = _text(name="warn")
        top.insertWidget(2, self.broken)          # above the tabs: seen from either
        self.map_group = QGroupBox("")
        self.map_lay = QVBoxLayout(self.map_group)
        setup.addWidget(self.map_group)
        setup.addStretch(1)

        # ---- what loaded ------------------------------------------------------------------
        lay.addWidget(_section("Feed status"))
        self.msg_box = QVBoxLayout()
        lay.addLayout(self.msg_box)
        self.lobs_line = _text()
        lay.addWidget(self.lobs_line)

        self.quality_title = _section(engine.DATA_QUALITY_TITLE)
        lay.addWidget(self.quality_title)
        self.quality_line = _text()
        lay.addWidget(self.quality_line)
        self.quality_model = FmtModel()
        self.quality_table = _table(self.quality_model)
        self.quality_table.setFixedHeight(24 * 4 + 30)
        lay.addWidget(self.quality_table)

        # ---- plan vs actuals ----------------------------------------------------------------
        self.table_title = _section("Plan vs. actuals")
        lay.addWidget(self.table_title)
        self.table_model = FmtModel()
        self.table = _table(self.table_model, stretch=False)
        self.table.setMinimumHeight(260)
        lay.addWidget(self.table)
        self.table_caption = _note(engine.PLAN_VS_ACTUALS_CAPTION)
        lay.addWidget(self.table_caption)
        lay.addStretch(1)

        # ---- calibration ------------------------------------------------------------------------
        lay = cal_lay
        self.cal_title = _section("Calibrate the model from measured data")
        lay.addWidget(self.cal_title)
        self.cal_empty = _note("Nothing is loaded to measure yet — see the Actuals tab.")
        lay.addWidget(self.cal_empty)
        row = QHBoxLayout()
        self.period_label = QLabel(engine.MEASURE_PERIOD_LABEL)
        row.addWidget(self.period_label)
        self.period_box = QComboBox()
        self.period_box.setToolTip(engine.MEASURE_PERIOD_HELP)
        for key, label in engine.MEASURE_PERIODS:
            self.period_box.addItem(label, key)
        self.period_box.setCurrentIndex(self.period_box.findData(self.period))
        row.addWidget(self.period_box)
        row.addStretch(1)
        lay.addLayout(row)
        self.missing_note = _note()
        lay.addWidget(self.missing_note)
        row = QHBoxLayout()
        self.create_btn = QPushButton("")
        row.addWidget(self.create_btn)
        row.addStretch(1)
        lay.addLayout(row)
        self.meas_model = FmtModel(row_names=True)
        self.meas_table = _table(self.meas_model, stretch=False)
        self.meas_table.setMaximumHeight(220)
        lay.addWidget(self.meas_table)
        self.basis_note = _note("")
        lay.addWidget(self.basis_note)
        self.shrink_note = _note(engine.MEASURED_SHRINK_NOTE)
        lay.addWidget(self.shrink_note)
        row = QHBoxLayout()
        self.range_labels = [QLabel(t) for t in engine.APPLY_RANGE_LABELS]
        # Lines are TICKED, one or several — the same multi-select as the
        # browser app. Only the line the window is on starts ticked: applying
        # to every line at once is a choice, never the default (2026-12-12).
        self.lines_list = QListWidget()
        self.lines_list.setFixedHeight(24 * 4 + 6)
        self.lines_list.setMaximumWidth(260)
        self.all_lines_btn = QPushButton(engine.APPLY_ALL_LINES_LABEL)
        self.start_box, self.end_box = QComboBox(), QComboBox()
        col = QVBoxLayout()
        col.addWidget(self.range_labels[0])
        col.addWidget(self.lines_list)
        col.addWidget(self.all_lines_btn)
        row.addLayout(col)
        row.addSpacing(16)
        for lab, box in zip(self.range_labels[1:], (self.start_box, self.end_box)):
            row.addWidget(lab, 0, Qt.AlignTop)
            row.addWidget(box, 0, Qt.AlignTop)
            row.addSpacing(12)
        row.addStretch(1)
        lay.addLayout(row)
        self.shrink_box = QCheckBox(engine.APPLY_SHRINK_LABEL)
        self.shrink_box.setToolTip(engine.APPLY_SHRINK_HELP)
        lay.addWidget(self.shrink_box)
        self.preview_title = _section(engine.PREVIEW_TITLE)
        lay.addWidget(self.preview_title)
        self.preview_summary = _text()
        lay.addWidget(self.preview_summary)
        self.preview_model = FmtModel()
        self.preview_table = _table(self.preview_model, stretch=False)
        self.preview_table.setFixedHeight(24 * 4 + 30)
        lay.addWidget(self.preview_table)
        self.preview_notes = _text(name="warn")
        lay.addWidget(self.preview_notes)
        self.preview_caption = _note(engine.PREVIEW_NOTE)
        lay.addWidget(self.preview_caption)
        row = QHBoxLayout()
        self.apply_btn = QPushButton(engine.APPLY_MEASURED_LABEL)
        row.addWidget(self.apply_btn)
        row.addStretch(1)
        lay.addLayout(row)
        lay.addStretch(1)

        self.save_paths_btn.clicked.connect(self.save_locations)
        self.save_closures_btn.clicked.connect(self.save_closures)
        self.create_btn.clicked.connect(self.create_lobs)
        self.apply_btn.clicked.connect(self.apply_measured)
        self.period_box.activated.connect(self._period_picked)
        for box in (self.start_box, self.end_box):
            box.activated.connect(lambda _i: self._draw_preview())
        self.lines_list.itemChanged.connect(self._line_ticked)
        self.all_lines_btn.clicked.connect(lambda: self.set_lines(None))
        self.shrink_box.toggled.connect(lambda _on: self._draw_preview())

    def checked_lines(self) -> list[str]:
        return [self.lines_list.item(i).text() for i in range(self.lines_list.count())
                if self.lines_list.item(i).checkState() == Qt.Checked]

    def _line_ticked(self, _item) -> None:
        self._lines_touched = True           # the planner's own choice from here on
        self._draw_preview()

    def set_lines(self, names) -> None:
        """Tick exactly these lines (None = every measured line), then redraw."""
        self._lines_touched = True
        self.lines_list.blockSignals(True)
        for i in range(self.lines_list.count()):
            it = self.lines_list.item(i)
            it.setCheckState(Qt.Checked if names is None or it.text() in names else Qt.Unchecked)
        self.lines_list.blockSignals(False)
        self._draw_preview()

    def _period_picked(self, _i: int) -> None:
        self.period = self.period_box.currentData()
        self.refresh(force=True, inputs=False)

    def selection(self) -> dict:
        """What Apply would use: the lines, the week range and the shrink tick."""
        cal = (self.rv or {}).get("calibration") or {}
        return {"lines": [l for l in self.checked_lines() if l in cal.get("in_model", [])],
                # an unpicked box is "" (no weeks), never None (the whole year)
                "start_week": self.start_box.currentData() or "",
                "end_week": self.end_box.currentData() or "",
                "shrink": self.shrink_box.isChecked()}

    def _fill_range(self, cal: dict, aw: dict) -> None:
        names = list(cal["in_model"])
        have = [self.lines_list.item(i).text() for i in range(self.lines_list.count())]
        # Until the planner ticks something, the tick FOLLOWS the line the
        # window is on (so switching lines never leaves the old one armed).
        follow = not getattr(self, "_lines_touched", False)
        if have != names or (follow and self.checked_lines() != [
                l for l in names if l == self._current_lob()]):
            keep = set(self.checked_lines())
            if follow or not keep & set(names):
                self._lines_touched = False
                keep = {self._current_lob()}          # the line the window is on, if measured
            self.lines_list.blockSignals(True)
            self.lines_list.clear()
            for n in names:
                it = QListWidgetItem(n)
                it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
                it.setCheckState(Qt.Checked if n in keep else Qt.Unchecked)
                self.lines_list.addItem(it)
            self.lines_list.blockSignals(False)
        weeks = aw["weeks"]
        if [self.start_box.itemData(i) for i in range(self.start_box.count())] != weeks:
            for box, default in ((self.start_box, aw["start"]), (self.end_box, aw["end"])):
                box.clear()
                for w in weeks:
                    box.addItem(engine.week_words(w), w)
                box.setCurrentIndex(box.findData(default))   # -1: nothing ahead, nothing picked

    def _draw_preview(self) -> None:
        cal = (self.rv or {}).get("calibration")
        if not cal or cal["meas"].empty or not cal["in_model"]:
            self.pv = None
            return
        sel = self.selection()
        pv = self.pv = self.session.calibration_preview(cal["meas"], **sel)
        self.preview_summary.setText(rich(pv["summary"]))
        self.preview_model.set_table(pv["frame"], pv["formats"])
        self.preview_table.setFixedHeight(24 * min(max(len(pv["frame"]), 1), 8) + 30)
        self.preview_notes.setText(rich("<br>".join(pv["notes"])))
        self.preview_notes.setVisible(bool(pv["notes"]))
        can = self.session.editable() and not cal["sample"]
        self.apply_btn.setEnabled(can and pv["can_apply"])

    # ---- drawing ----------------------------------------------------------------------
    def mark_stale(self) -> None:
        self.stale = True

    def _clear(self, box) -> None:
        while box.count():
            item = box.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()
            elif item.layout() is not None:
                self._clear(item.layout())

    def messages(self) -> list[tuple[str, str]]:
        return list((self.rv or {}).get("messages") or [])

    def refresh(self, force: bool = False, inputs: bool = True) -> None:
        """`inputs=False` keeps what is typed in the location and closure
        boxes (a redraw after a plan edit must not undo typing)."""
        if not (self.stale or force):
            return
        first = self.rv is None
        self.stale = False
        rv = self.rv = self.session.real_data_view(self.period)
        if first and (rv["status"] in ("no_mapping", "no_feed") or rv["columns"]["broken"]):
            self.inner.setCurrentWidget(self.setup_tab)     # nothing to read yet: set it up
        if inputs or first:
            for key, edit in self.paths.items():
                edit.setText(rv["locations"].get(key, ""))
            self.weekday.setValue(rv["closures"]["weekday"])
            self.saturday.setValue(rv["closures"]["saturday"])
            self.closure_text.setPlainText(rv["closures"]["text"])
            self._draw_mapping(rv["columns"])

        self._clear(self.msg_box)
        for tone, text in rv["messages"]:
            self.msg_box.addWidget(_text(text, "warn" if tone in ("error", "warning") else ""))
        self.lobs_line.setText(rich(rv["lobs_line"]))
        self.lobs_line.setVisible(bool(rv["lobs_line"]))

        t, cal = rv["table"], rv["calibration"]
        can = self.session.editable()
        for w in (self.table_title, self.table, self.table_caption):
            w.setVisible(t is not None)
        q = rv["quality"]
        for w in (self.quality_title, self.quality_line, self.quality_table):
            w.setVisible(q is not None)
        if q is not None:
            self.quality_line.setText(rich(q["line"]))
            self.quality_model.set_table(q["frame"], q["formats"])
            self.quality_table.setFixedHeight(24 * min(max(len(q["frame"]), 1), 8) + 30)
        if t is not None:
            self.table_model.set_table(t["frame"], t["formats"])
        has_meas = cal is not None and not cal["meas"].empty
        self.cal_title.setVisible(cal is not None)
        self.missing_note.setVisible(bool(cal and cal["missing"]))
        self.create_btn.setVisible(bool(cal and cal["missing"]))
        for w in (self.meas_table, self.shrink_note, self.basis_note):
            w.setVisible(has_meas)
        applies = bool(has_meas and cal["in_model"])
        self.cal_empty.setVisible(cal is None)
        for w in (self.period_label, self.period_box):
            w.setVisible(cal is not None)
        for w in (self.shrink_box, self.lines_list, self.all_lines_btn, self.start_box,
                  self.end_box,
                  self.preview_title, self.preview_summary, self.preview_table,
                  self.preview_caption, *self.range_labels):
            w.setVisible(applies)
        if not applies:
            self.preview_notes.setVisible(False)
        self.apply_btn.setVisible(bool(has_meas and cal["in_model"]))
        if cal is not None:
            self.missing_note.setText(cal["missing_note"])
            self.create_btn.setText(cal["create_label"])
            # sample data never calibrates a real plan (audit 2026-12-12, 1.6)
            self.create_btn.setEnabled(can and not cal["sample"])
            self.apply_btn.setEnabled(can and not cal["sample"])
            self.shrink_box.setEnabled(can and not cal["sample"])
            self.basis_note.setText(rich(cal["basis_note"]))
            self.meas_model.set_table(cal["meas"], cal["formats"])
            if applies:
                self._fill_range(cal, rv["apply_weeks"])
                self._draw_preview()

    def _draw_mapping(self, cmv: dict) -> None:
        self.broken.setText(rich(cmv["broken"]))
        self.broken.setVisible(bool(cmv["broken"]))
        self.map_group.setTitle(cmv["title"])
        self._clear(self.map_lay)
        self.map_tables = {}
        self.map_lay.addWidget(_note(cmv["note"]))
        for entry in cmv["feeds"]:
            self.map_lay.addWidget(_text(f"**{entry['label']}**"))
            if not entry["loaded"]:
                self.map_lay.addWidget(_note("No file loaded for this feed yet."))
                continue
            f = entry["frame"]
            tab = QTableWidget(len(f), 4)
            tab.setHorizontalHeaderLabels(list(f.columns))
            tab.verticalHeader().setVisible(False)
            tab.setEditTriggers(QTableWidget.NoEditTriggers)
            for r, (_, rowv) in enumerate(f.iterrows()):
                for c, col in enumerate(f.columns):
                    if col == "Source column":
                        box = QComboBox()
                        box.addItems([""] + list(entry["headers"]))
                        box.setCurrentText(str(rowv[col] or ""))
                        tab.setCellWidget(r, c, box)
                    else:
                        tab.setItem(r, c, QTableWidgetItem(str(rowv[col])))
            tab.resizeColumnsToContents()
            tab.horizontalHeader().setStretchLastSection(True)
            tab.setFixedHeight(min(26 * (len(f) + 1) + 6, 300))
            self.map_lay.addWidget(tab)
            self.map_tables[entry["feed"]] = tab
        row = QHBoxLayout()
        btn = QPushButton("Save column mapping")
        btn.clicked.connect(self.save_mapping)
        row.addWidget(btn)
        row.addStretch(1)
        self.map_lay.addLayout(row)

    def mapping_picks(self) -> dict:
        picks = {}
        for feed, tab in self.map_tables.items():
            picks[feed] = {tab.item(r, 0).text(): tab.cellWidget(r, 2).currentText()
                           for r in range(tab.rowCount())}
        return picks

    # ---- actions ------------------------------------------------------------------------
    def browse(self, key: str, path: str | None = None) -> None:
        if path is None:
            path, _ = QFileDialog.getOpenFileName(self, "Choose a CSV file", "",
                                                  "CSV files (*.csv);;All files (*)")
        if path:
            self.paths[key].setText(path)

    def save_locations(self) -> None:
        self.say("Loading actuals from the remembered locations…")
        self.session.save_data_locations({k: e.text() for k, e in self.paths.items()})
        self._on_change(feeds=True)
        # Each settings section keeps its own typing (audit 2026-12-12, 1.7):
        # only the section just saved is redrawn from disk. The column mapping
        # follows the files, so it is redrawn with them.
        self.refresh(force=True, inputs=False)
        for key, edit in self.paths.items():
            edit.setText(self.rv["locations"].get(key, ""))
        self._draw_mapping(self.rv["columns"])
        if self.rv["status"] == "ok" and not self.rv["sample"]:
            self.inner.setCurrentWidget(self.actuals_tab)
        self.say(engine.data_locations_result())

    def save_closures(self) -> dict:
        res = self.session.save_closures(self.closure_text.toPlainText(),
                                         self.weekday.value(), self.saturday.value())
        self.closure_result.setText(rich(res["message"]))
        if res["ok"]:
            self._on_change()
            self.refresh(force=True, inputs=False)
            c = self.rv["closures"]
            self.weekday.setValue(c["weekday"])
            self.saturday.setValue(c["saturday"])
            self.closure_text.setPlainText(c["text"])
        return res

    def save_mapping(self) -> None:
        self.session.save_column_mapping(self.rv["columns"], self.mapping_picks())
        self._on_change(feeds=True)
        self.refresh(force=True, inputs=False)
        self._draw_mapping(self.rv["columns"])
        self.say("Saved — this export's layout is now remembered.")

    def create_lobs(self) -> bool:
        cal = (self.rv or {}).get("calibration")
        if cal and cal["sample"]:
            self.say("Sample data cannot be applied to the plan — set your own data locations.")
            return False
        msg = self.session.create_lobs_from_mapping(cal["missing"], cal["meas"]) if cal else ""
        if not msg:
            self.say("Take edit control or use a Sandbox to change the plan.")
            return False
        self._on_change(lines=True)
        self.refresh(force=True, inputs=False)
        self.say(msg)
        return True

    def apply_measured(self) -> bool:
        cal = (self.rv or {}).get("calibration")
        if cal and cal["sample"]:
            self.say("Sample data cannot be applied to the plan — set your own data locations.")
            return False
        sel = self.selection()
        # the token of the preview ON SCREEN: if the plan, the data or the
        # selection moved since it was drawn, the engine refuses
        msg = self.session.apply_measured(
            cal["meas"], sel["shrink"], sel["lines"], sel["start_week"], sel["end_week"],
            token=(self.pv or {}).get("token")) if cal else ""
        if msg == engine.PREVIEW_STALE:
            self.refresh(force=True, inputs=False)
            self.say(msg)
            return False
        if not msg:
            self.say("Take edit control or use a Sandbox to change the plan.")
            return False
        self._on_change()
        self.refresh(force=True, inputs=False)
        self.say(msg + " Undo reverses it.")
        return True
