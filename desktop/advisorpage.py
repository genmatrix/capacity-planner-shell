"""The Hiring Advisor page: interims for the specialty queues, and the class
plan for the donor line.

Nothing here computes or words anything: the page draws
`engine.advisor_view` — the same dict the browser page draws — and its two
buttons call the session, which books the change as one undo step."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QComboBox, QDoubleSpinBox, QHBoxLayout, QLabel,
                               QPushButton, QScrollArea, QSpinBox, QVBoxLayout, QWidget)

import engine

from .budgetpage import FmtModel, _note, _table
from .execview import _section, rich


def _text(md: str = "") -> QLabel:
    lab = QLabel(rich(md))
    lab.setWordWrap(True)
    lab.setTextFormat(Qt.RichText)
    return lab


class AdvisorPage(QScrollArea):
    def __init__(self, session, *, say, on_change, parent=None):
        super().__init__(parent)
        self.session, self.say, self._on_change = session, say, on_change
        self.stale, self.av = True, None
        self._seeded_for = None            # the donor the template was seeded from
        self.interim_buttons: list[QPushButton] = []
        self.setWidgetResizable(True)
        body = QWidget()
        self.setWidget(body)
        lay = QVBoxLayout(body)
        lay.setContentsMargins(14, 10, 14, 10)

        lay.addWidget(_section("Hiring Advisor"))
        self.message = QLabel("", objectName="warn")
        self.message.setWordWrap(True)
        lay.addWidget(self.message)
        lay.addWidget(_note(engine.ADVISOR_INTRO))
        lay.addWidget(_note(engine.ADVISOR_CAVEATS))

        row = QHBoxLayout()
        row.addWidget(QLabel(engine.ADVISOR_DONOR_LABEL))
        self.donor_box = QComboBox()
        self.donor_box.setToolTip(engine.ADVISOR_DONOR_HELP)
        row.addWidget(self.donor_box)
        row.addStretch(1)
        lay.addLayout(row)

        # ---- interims ---------------------------------------------------------------
        self.interim_title = _section("")
        lay.addWidget(self.interim_title)
        self.interim_box = QVBoxLayout()
        lay.addLayout(self.interim_box)
        self.interim_none = _note()
        lay.addWidget(self.interim_none)
        self.past_short = _note()
        lay.addWidget(self.past_short)

        # ---- class plan ---------------------------------------------------------------
        self.class_title = _section("")
        lay.addWidget(self.class_title)
        lay.addWidget(_note(engine.ADVISOR_CLASS_NOTE))
        trow = QHBoxLayout()
        self.inputs: dict[str, QSpinBox | QDoubleSpinBox] = {}
        for f in engine.ADVISOR_TEMPLATE_FIELDS:
            box = QSpinBox() if f["kind"] == "int" else QDoubleSpinBox()
            box.setRange(f["min"], f["max"])
            box.setSingleStep(f["step"])
            box.setKeyboardTracking(False)       # act on a finished number, not each key
            trow.addWidget(QLabel(f["label"]))
            trow.addWidget(box)
            trow.addSpacing(10)
            box.valueChanged.connect(lambda _v: self.refresh(force=True))
            self.inputs[f["key"]] = box
        trow.addStretch(1)
        lay.addLayout(trow)
        self.cadence = _note()
        lay.addWidget(self.cadence)
        self.past_note = _note()
        lay.addWidget(self.past_note)
        self.warn_box = QVBoxLayout()
        lay.addLayout(self.warn_box)
        self.rec_model = FmtModel()
        self.rec_table = _table(self.rec_model, stretch=False)
        self.rec_table.setMaximumHeight(230)
        lay.addWidget(self.rec_table)
        self.summary = _text()
        lay.addWidget(self.summary)
        arow = QHBoxLayout()
        self.apply_btn = QPushButton("")
        arow.addWidget(self.apply_btn)
        arow.addStretch(1)
        lay.addLayout(arow)
        self.none = _note()
        lay.addWidget(self.none)
        lay.addStretch(1)

        self.donor_box.activated.connect(lambda _i: self._donor_picked())
        self.apply_btn.clicked.connect(self.apply_classes)

    # ---- drawing ----------------------------------------------------------------------
    def mark_stale(self) -> None:
        self.stale = True

    def template(self) -> dict:
        return {k: b.value() for k, b in self.inputs.items()}

    def _donor_picked(self) -> None:
        self._seeded_for = None            # a new donor: its own last class seeds the template
        self.refresh(force=True)

    def _clear(self, box: QVBoxLayout) -> None:
        while box.count():
            item = box.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()
            elif item.layout() is not None:
                self._clear(item.layout())

    def refresh(self, force: bool = False) -> None:
        if not (self.stale or force):
            return
        self.stale = False
        names = self.session.lob_names()
        cur = self.donor_box.currentText()
        self.donor_box.blockSignals(True)
        self.donor_box.clear()
        self.donor_box.addItems(names)
        if cur in names:
            self.donor_box.setCurrentText(cur)
        elif names:
            self.donor_box.setCurrentText(engine._default_lob(names))
        self.donor_box.blockSignals(False)
        donor = self.donor_box.currentText() or None

        seeded = donor is not None and self._seeded_for != donor
        if seeded:                          # seed the template once per donor
            self._seeded_for = donor
            seed = engine.advisor_template(donor)
            for k, b in self.inputs.items():
                b.blockSignals(True)
                b.setValue(seed[k])
                b.blockSignals(False)
        av = self.av = self.session.advisor_view(donor, self.template())
        ok = av["status"] == "ok"
        self.message.setVisible(not ok)
        self.message.setText(av.get("message", ""))
        if not ok:
            return
        can = self.session.editable()

        self.interim_title.setText(av["interim_title"])
        self._clear(self.interim_box)
        self.interim_buttons = []
        for it in av["interims"]:
            self.interim_box.addWidget(_text(it["text"]))
            btn = QPushButton(it["button"])
            btn.setEnabled(can)
            btn.clicked.connect(lambda _c=False, it=it: self.apply_interim(it))
            line = QHBoxLayout()
            line.addWidget(btn)
            line.addStretch(1)
            self.interim_box.addLayout(line)
            self.interim_buttons.append(btn)
        for lab, text in ((self.interim_none, av["interims_none"]),
                          (self.past_short, av["past_short"]),
                          (self.cadence, av["cadence"]), (self.past_note, av["past_note"]),
                          (self.none, av["none"])):
            lab.setText(rich(text))
            lab.setVisible(bool(text))

        self.class_title.setText(av["class_title"])
        self._clear(self.warn_box)
        for w in av["warnings"]:
            lab = QLabel(rich(w), objectName="warn")
            lab.setWordWrap(True)
            lab.setTextFormat(Qt.RichText)
            self.warn_box.addWidget(lab)
        has = bool(av["recs"])
        self.rec_table.setVisible(has)
        self.rec_model.set_table(av["frame"])
        self.summary.setText(rich(av["summary"]))
        self.summary.setVisible(has)
        self.apply_btn.setText(av["apply_label"])
        self.apply_btn.setVisible(has)
        self.apply_btn.setEnabled(can)

    # ---- actions ------------------------------------------------------------------------
    def apply_interim(self, it: dict) -> bool:
        if not self.session.apply_interim(it, self.av["donor"]):
            self.say("Take edit control or use a Sandbox to apply this.")
            return False
        self.say(f"Interim booked: {it['agents']} agent(s) from {self.av['donor']} to "
                 f"{it['lob']}. Undo reverses it.")
        self._on_change()
        return True

    def apply_classes(self) -> bool:
        if self.av is None or self.av["status"] != "ok":
            return False
        msg = self.session.apply_class_plan(self.av["donor"], self.av["recs"])
        if not msg:
            self.say("Take edit control or use a Sandbox to apply this.")
            return False
        self._on_change()
        self.say(msg + " Undo reverses it.")
        return True
