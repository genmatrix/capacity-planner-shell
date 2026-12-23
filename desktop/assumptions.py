"""The assumptions panel, GENERATED from the engine's field list
(engine.ASSUMPTION_FIELDS / PLAN_FIELDS) — same labels, same ranges as the
Streamlit popover, with no second hand-written form to drift."""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QLabel,
                               QScrollArea, QSpinBox, QVBoxLayout, QWidget)

import engine


def _decimals(step: float) -> int:
    return 0 if float(step).is_integer() and step >= 1 else 1


class AssumptionsPanel(QScrollArea):
    changed = Signal()

    def __init__(self, session, parent=None):
        super().__init__(parent)
        self.session, self.lob = session, None
        self.setWidgetResizable(True)
        self.setMinimumWidth(330)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        host = QWidget(objectName="panel")
        self.setWidget(host)
        outer = QVBoxLayout(host)
        outer.setContentsMargins(12, 10, 12, 10)

        outer.addWidget(QLabel("Membership (all LOBs)", objectName="section"))
        _note = QLabel(engine.MEMBERSHIP_SIDE_NOTE, objectName="caption")
        _note.setWordWrap(True)
        outer.addWidget(_note)
        self.plan_form = self._form()
        outer.addLayout(self.plan_form)
        self.title = QLabel("Assumptions", objectName="section")
        outer.addWidget(self.title)
        self.form = self._form()
        outer.addLayout(self.form)
        outer.addStretch(1)

        self.inputs: dict[str, QWidget] = {}
        self.labels: dict[str, QLabel] = {}
        for field in engine.PLAN_FIELDS:
            self._add(field, self.plan_form, plan_level=True)
        for field in engine.ASSUMPTION_FIELDS:
            self._add(field, self.form, plan_level=False)

    @staticmethod
    def _form() -> QFormLayout:
        # Label above its input: the labels are long and the panel is narrow.
        form = QFormLayout()
        form.setRowWrapPolicy(QFormLayout.WrapAllRows)
        form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        form.setVerticalSpacing(6)
        return form

    def _add(self, field: dict, form: QFormLayout, plan_level: bool) -> None:
        key, kind = field["key"], field["kind"]
        if kind == "bool":
            w = QCheckBox()
            w.toggled.connect(lambda v, k=key, p=plan_level: self._set(k, v, p))
        elif kind == "choice":
            w = QComboBox()
            if field["key"] == "req_basis":
                w.setToolTip(engine.ERLANG_ESTIMATE_NOTE)
            for value, text in field["choices"]:
                w.addItem(text, value)
            w.activated.connect(lambda _i, k=key, b=w, p=plan_level: self._set(k, b.currentData(), p))
        else:
            w = QSpinBox() if kind == "int" else QDoubleSpinBox()
            if kind != "int":
                w.setDecimals(max(1, _decimals(field["step"])))
            w.setRange(field["min"], field["max"])
            w.setSingleStep(field["step"])
            w.setKeyboardTracking(False)     # commit on Enter / focus-out, not per keystroke
            w.setGroupSeparatorShown(True)
            w.valueChanged.connect(lambda v, k=key, p=plan_level: self._set(k, v, p))
        label = QLabel(field["label"])
        form.addRow(label, w)
        self.inputs[key], self.labels[key] = w, label

    def _set(self, key: str, value, plan_level: bool) -> None:
        if self.session.set_assumption(None if plan_level else self.lob, key, value):
            self.changed.emit()
        self.reload()          # show the stored (clamped) value and any newly visible inputs

    def set_lob(self, lob: str | None) -> None:
        self.lob = lob
        self.reload()

    def reload(self) -> None:
        s = self.session
        can = s.editable()
        a = s.state.lobs[self.lob]["assumptions"] if self.lob in s.state.lobs else None
        self.title.setText(f"Assumptions — {self.lob}" if a is not None
                           else "Assumptions — pick a line of business")
        for field in engine.PLAN_FIELDS + engine.ASSUMPTION_FIELDS:
            key, w = field["key"], self.inputs[field["key"]]
            plan_level = field in engine.PLAN_FIELDS
            src = s.state if plan_level else a
            show = plan_level or (a is not None and engine.field_visible(field, a))
            w.setVisible(show)
            self.labels[key].setVisible(show)
            w.setEnabled(can and (plan_level or a is not None))
            if src is None:
                continue
            value = src.get(key, field["default"])
            if value is None:
                value = field["default"]
            w.blockSignals(True)
            if field["kind"] == "bool":
                w.setChecked(bool(value))
            elif field["kind"] == "choice":
                w.setCurrentIndex(max(0, w.findData(value)))
            else:
                # A stored value outside the range is shown as it is (and named
                # by the warning strip), never quietly drawn as the limit.
                w.setRange(min(field["min"], type(field["min"])(value)),
                           max(field["max"], type(field["max"])(value)))
                w.setValue(int(value) if field["kind"] == "int" else float(value))
            w.blockSignals(False)
