"""The "Team plan" panel: who holds edit control, taking and releasing it,
publishing, saving what-ifs, and the version and what-if lists.

It only shows state and raises intents (signals). Every decision is made by
the engine through `Session`; the window carries each intent out and then
calls `reload()`."""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QFrame, QHBoxLayout, QLabel, QLineEdit, QListWidget,
                               QListWidgetItem, QPushButton, QScrollArea, QVBoxLayout,
                               QWidget)

import collab
import engine


def _when(stamp: str) -> str:
    return str(stamp or "")[:16].replace("T", " ")


class TeamPanel(QScrollArea):
    take_control = Signal()
    release = Signal()
    publish = Signal(str, str, bool)          # name, note, release afterwards
    save_whatif = Signal(str)
    open_version = Signal(str, int)           # file, version
    restore = Signal(str, int)
    load_whatif = Signal(str, str)            # file, name

    def __init__(self, session, parent=None):
        super().__init__(parent)
        self.session = session
        self.setWidgetResizable(True)
        self.setMinimumWidth(330)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        host = QWidget(objectName="panel")
        self.setWidget(host)
        lay = QVBoxLayout(host)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(6)

        lay.addWidget(QLabel("Edit control", objectName="section"))
        self.status = QLabel("")
        self.status.setWordWrap(True)
        lay.addWidget(self.status)
        row = QHBoxLayout()
        self.take_btn = QPushButton("Take control")
        self.release_btn = QPushButton("Release edit control")
        row.addWidget(self.take_btn)
        row.addWidget(self.release_btn)
        lay.addLayout(row)

        # ---- publish (only while holding edit control) ------------------------------
        self.pub_box = QFrame()
        pl = QVBoxLayout(self.pub_box)
        pl.setContentsMargins(0, 6, 0, 0)
        pl.addWidget(QLabel("Publish", objectName="section"))
        pl.addWidget(QLabel("Plan name"))
        self.pub_name = QLineEdit()
        pl.addWidget(self.pub_name)
        pl.addWidget(QLabel("What changed? (note) — required"))
        self.pub_note = QLineEdit()
        self.pub_note.setPlaceholderText("One line on WHY — it is the Change log's reason")
        pl.addWidget(self.pub_note)
        self.pub_notes = QLabel("", objectName="caption")   # light notes; they hold nothing
        self.pub_notes.setWordWrap(True)
        self.pub_notes.setVisible(False)
        pl.addWidget(self.pub_notes)
        prow = QHBoxLayout()
        self.pub_btn = QPushButton("Publish")
        self.pub_rel_btn = QPushButton("Publish && release")
        prow.addWidget(self.pub_btn)
        prow.addWidget(self.pub_rel_btn)
        pl.addLayout(prow)
        lay.addWidget(self.pub_box)

        # ---- sandbox (private) ---------------------------------------------------------
        self.sb_box = QFrame()
        sl = QVBoxLayout(self.sb_box)
        sl.setContentsMargins(0, 6, 0, 0)
        sl.addWidget(QLabel("Sandbox", objectName="section"))
        sl.addWidget(QLabel("What-if name"))
        self.sb_name = QLineEdit("my what-if")
        sl.addWidget(self.sb_name)
        self.sb_save_btn = QPushButton("Save as personal what-if")
        sl.addWidget(self.sb_save_btn)
        lay.addWidget(self.sb_box)

        # ---- versions ---------------------------------------------------------------------
        self.ver_title = QLabel("Version history", objectName="section")
        lay.addWidget(self.ver_title)
        self.versions = QListWidget()
        self.versions.setMinimumHeight(140)
        self.versions.setWordWrap(True)
        self.versions.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        lay.addWidget(self.versions)
        vrow = QHBoxLayout()
        self.open_btn = QPushButton("Open in Sandbox")
        self.open_btn.setToolTip("Open this version privately. Nothing shared changes.")
        self.restore_btn = QPushButton("Restore")
        self.restore_btn.setToolTip("Republish this version as the newest one "
                                    "(needs edit control).")
        vrow.addWidget(self.open_btn)
        vrow.addWidget(self.restore_btn)
        lay.addLayout(vrow)

        # ---- what-ifs ------------------------------------------------------------------------
        lay.addWidget(QLabel("My what-ifs", objectName="section"))
        self.whatifs = QListWidget()
        self.whatifs.setMinimumHeight(100)
        self.whatifs.setWordWrap(True)
        self.whatifs.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        lay.addWidget(self.whatifs)
        self.load_btn = QPushButton("Load what-if (opens in Sandbox)")
        lay.addWidget(self.load_btn)
        lay.addStretch(1)

        self.take_btn.clicked.connect(self.take_control)
        self.release_btn.clicked.connect(self.release)
        self.pub_btn.clicked.connect(lambda: self._publish(False))
        self.pub_rel_btn.clicked.connect(lambda: self._publish(True))
        self.sb_save_btn.clicked.connect(lambda: self.save_whatif.emit(self.sb_name.text()))
        self.open_btn.clicked.connect(lambda: self._version(self.open_version))
        self.restore_btn.clicked.connect(lambda: self._version(self.restore))
        self.load_btn.clicked.connect(self._load)
        self.versions.currentRowChanged.connect(lambda _r: self._enable())
        self.whatifs.currentRowChanged.connect(lambda _r: self._enable())
        self._mode = "viewer"
        self._form_year = None

    # ---- intents ------------------------------------------------------------------------------
    def _publish(self, release: bool) -> None:
        self.publish.emit(self.pub_name.text(), self.pub_note.text(), release)

    def _version(self, signal) -> None:
        item = self.versions.currentItem()
        if item is not None:
            j = item.data(Qt.UserRole)
            signal.emit(j["_file"], int(j["version"]))

    def _load(self) -> None:
        item = self.whatifs.currentItem()
        if item is not None:
            j = item.data(Qt.UserRole)
            self.load_whatif.emit(j["_file"], str(j.get("name") or ""))

    # ---- state ----------------------------------------------------------------------------------
    def reload(self) -> None:
        s = self.session
        t = s.team_status()
        year, lock, act = t["year"], t["lock"], t["active"]
        sandbox = bool(s.state.get("sandbox"))
        self._mode = "sandbox" if sandbox else ("editor" if t["i_edit"] else "viewer")
        live = bool(lock) and not t["lock_stale"]
        if sandbox:
            text = ("Sandbox — private what-if. Nothing here touches the team plan. "
                    "Leave the Sandbox to take control.")
        elif t["i_edit"]:
            text = f"You have edit control of {year} (since {t['lock_since']})."
        elif live and lock.get("user") == t["user"]:
            text = (f"Your edit lock on {year} belongs to another window or app "
                    "(or a previous run). Take control to edit HERE — the other "
                    "one becomes read-only.")
        elif live:
            text = (f"{lock.get('user')} is editing {year} (since {t['lock_since']}, "
                    f"active {t['lock_idle_min']}m ago). You're read-only.")
        elif lock:
            text = f"Stale lock on {year} from {lock.get('user')} — free to take."
        else:
            text = f"The {year} plan is unlocked."
        self.status.setText(text)
        self.take_btn.setText("Take over" if live else "Take control")
        self.take_btn.setVisible(self._mode == "viewer")
        self.release_btn.setVisible(self._mode == "editor")
        self.pub_box.setVisible(self._mode == "editor")
        self.sb_box.setVisible(self._mode == "sandbox")
        # The name and note belong to ONE year's publish. Kept across a year
        # switch, 2027 was offered (and would have been published) under
        # 2026's plan name.
        if self._form_year != year:
            self._form_year = year
            self.pub_name.clear()
            self.pub_note.clear()
        said = engine.publish_notes(s.state.lobs) if self._mode == "editor" else ""
        self.pub_notes.setText(said.replace("**", ""))
        self.pub_notes.setVisible(bool(said))
        if self._mode == "editor" and not self.pub_name.text():
            self.pub_name.setText((act or {}).get("name", "Current Outlook"))

        self.ver_title.setText(f"Version history — {year}")
        keep = (self.versions.currentItem() or QListWidgetItem()).data(Qt.UserRole)
        self.versions.clear()
        for j in s.versions():
            item = QListWidgetItem(
                f"v{j['version']} · {j.get('name', '')} · {j.get('author', '')} · "
                f"{_when(j.get('published_at'))}"
                + (f"\n    {j['note']}" if j.get("note") else ""))
            item.setData(Qt.UserRole, j)
            self.versions.addItem(item)
            if keep and keep.get("_file") == j["_file"]:
                self.versions.setCurrentItem(item)
        if not self.versions.count():
            self.versions.addItem(f"No {year} versions published yet.")
            self.versions.item(0).setFlags(Qt.NoItemFlags)
        self.whatifs.clear()
        for j in s.whatifs():
            item = QListWidgetItem(f"{j.get('name')} · {_when(j.get('published_at'))}")
            item.setData(Qt.UserRole, j)
            self.whatifs.addItem(item)
        self._enable()

    def _enable(self) -> None:
        ver = self.versions.currentItem()
        has_ver = ver is not None and ver.data(Qt.UserRole) is not None
        self.open_btn.setEnabled(has_ver)
        self.restore_btn.setEnabled(has_ver and self._mode == "editor")
        wi = self.whatifs.currentItem()
        self.load_btn.setEnabled(wi is not None and wi.data(Qt.UserRole) is not None)

    def clear_note(self) -> None:
        self.pub_note.clear()


__all__ = ["TeamPanel", "collab"]
