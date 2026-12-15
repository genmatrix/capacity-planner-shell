"""Guide — the self-checking weekly review and the task recipes.

Every sentence is the engine's (`weekly_checklist_items`, `guide_recipes`),
the same ones the browser app shows. The recipes were written for the browser
app: where one says "sidebar", the desktop's side panel is meant.
"""
from __future__ import annotations

import re

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel, QPushButton, QToolButton, QVBoxLayout, QWidget

import engine

from .budgetpage import scroll_layout
from .budgetview import rich

DESKTOP_NOTE = ("These recipes are shared with the browser app. Where one says **sidebar**, "
                "use this window's side panel (Assumptions and Team plan).")


def _italic(html: str) -> str:
    """`*words*` left over after `rich` has taken the bold pairs."""
    return re.sub(r"\*([^*<>]+)\*", r"<i>\1</i>", html)


class _Recipe(QWidget):
    """A title that opens and closes its text, and a button to the page."""

    def __init__(self, title: str, md: str, target: str | None, goto, parent=None):
        super().__init__(parent)
        self.title, self.target = title, target
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)
        self.head = QToolButton()
        self.head.setText(title)
        self.head.setCheckable(True)
        self.head.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.head.setArrowType(Qt.RightArrow)
        self.head.setAutoRaise(True)
        self.head.toggled.connect(self._toggle)
        lay.addWidget(self.head)
        self.body = QWidget()
        bl = QVBoxLayout(self.body)
        bl.setContentsMargins(22, 0, 0, 8)
        self.text = QLabel()
        self.text.setTextFormat(Qt.MarkdownText)
        self.text.setWordWrap(True)
        self.text.setText(md.strip())
        self.text.setTextInteractionFlags(Qt.TextSelectableByMouse)
        bl.addWidget(self.text)
        self.go = None
        if target:
            self.go = QPushButton(f"→ Go to {target}")
            self.go.clicked.connect(lambda: goto(target))
            bl.addWidget(self.go, 0, Qt.AlignLeft)
        self.body.setVisible(False)
        lay.addWidget(self.body)

    def _toggle(self, on: bool) -> None:
        self.head.setArrowType(Qt.DownArrow if on else Qt.RightArrow)
        self.body.setVisible(on)


class GuidePage(QWidget):
    def __init__(self, session, *, goto, pages, parent=None):
        """`pages()` lists the pages this window shows; a recipe for any other
        page is left out, exactly as the browser leaves out a hidden page's."""
        super().__init__(parent)
        self.session, self._goto, self._pages = session, goto, pages
        self.stale = True
        self.items: list[tuple[str, str]] = []
        self.recipes: list[_Recipe] = []
        lay = scroll_layout(self)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.addWidget(QLabel(engine.GUIDE_TITLE, objectName="section"))
        lay.addWidget(self._caption(engine.GUIDE_INTRO))
        lay.addWidget(self._caption(DESKTOP_NOTE))
        lay.addWidget(QLabel(engine.CHECKLIST_TITLE, objectName="section"))
        self.checklist = QLabel()
        self.checklist.setTextFormat(Qt.RichText)
        self.checklist.setWordWrap(True)
        lay.addWidget(self.checklist)
        lay.addWidget(self._caption(engine.CHECKLIST_NOTE))
        lay.addWidget(QLabel(engine.RECIPES_TITLE, objectName="section"))
        self.recipe_box = QVBoxLayout()
        self.recipe_box.setSpacing(0)
        lay.addLayout(self.recipe_box)
        lay.addStretch(1)

    @staticmethod
    def _caption(md: str) -> QLabel:
        lab = QLabel(rich(md), objectName="caption")
        lab.setWordWrap(True)
        lab.setTextFormat(Qt.RichText)
        return lab

    def hidden(self) -> set[str]:
        shown = set(self._pages())
        return {p for p in set(engine.RECIPE_PAGE.values()) if p not in shown}

    def mark_stale(self) -> None:
        self.stale = True

    def refresh(self, force: bool = False) -> None:
        if not (self.stale or force):
            return
        self.stale = False
        hidden = self.hidden()
        self.items = self.session.weekly_checklist(hidden)
        self.checklist.setText("<ul style='margin-left:-18px'>" + "".join(
            f"<li>{icon} {_italic(rich(txt))}</li>" for icon, txt in self.items) + "</ul>")
        want = engine.guide_recipes(hidden)
        if [r.title for r in self.recipes] != [t for t, _md in want]:
            while self.recipe_box.count():
                w = self.recipe_box.takeAt(0).widget()
                if w is not None:
                    w.deleteLater()
            self.recipes = []
            for title, md in want:
                r = _Recipe(title, md, engine.RECIPE_PAGE.get(title), self._goto)
                self.recipe_box.addWidget(r)
                self.recipes.append(r)
