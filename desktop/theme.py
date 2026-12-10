"""The desktop app's look: the house "Member Hall" LIGHT theme, always.

The app paints its own white cards and tables, so it cannot follow the
system's light/dark setting piecemeal: on a Mac in dark mode the native style
drew WHITE text on those white surfaces and every number disappeared except
the selected cell (user report 2026-11-25, first run of the window). So the
whole look is pinned here — Fusion style (identical on Windows and macOS), a
light colour scheme, an explicit palette, and a stylesheet that names BOTH the
ground and the ink of every widget it styles. Rule for new widgets: never set
a background without its text colour.
"""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication

import palette as P


def _palette() -> QPalette:
    pal = QPalette()
    for role, colour in (
            (QPalette.Window, P.BG), (QPalette.WindowText, P.TEXT),
            (QPalette.Base, P.SURFACE), (QPalette.AlternateBase, P.BG),
            (QPalette.Text, P.TEXT), (QPalette.Button, P.SURFACE),
            (QPalette.ButtonText, P.TEXT), (QPalette.ToolTipBase, P.SURFACE),
            (QPalette.ToolTipText, P.TEXT), (QPalette.PlaceholderText, P.MUTED),
            (QPalette.Highlight, P.TEAL_BG), (QPalette.HighlightedText, P.TEXT),
            (QPalette.Link, P.TEAL), (QPalette.BrightText, P.SHORT)):
        pal.setColor(role, QColor(colour))
    for role in (QPalette.WindowText, QPalette.Text, QPalette.ButtonText):
        pal.setColor(QPalette.Disabled, role, QColor(P.MUTED))
    return pal


QSS = f"""
QMainWindow, QWidget#root {{ background: {P.BG}; }}
QLabel {{ color: {P.TEXT}; background: transparent; }}
QToolTip {{ background: {P.SURFACE}; color: {P.TEXT}; border: 1px solid {P.BORDER}; }}
QLabel#chartTip {{ background: {P.SURFACE}; color: {P.TEXT}; border: 1px solid {P.BORDER};
                   border-radius: 6px; padding: 6px 8px; }}
QFrame#masthead {{ background: {P.SURFACE}; border-top: 4px solid {P.RED};
                   border-bottom: 1px solid {P.BORDER}; }}
QLabel#mark {{ background: {P.RED}; color: white; font-weight: 700;
               padding: 6px 9px; border-radius: 4px; }}
QLabel#word {{ font-size: 17px; font-weight: 700; }}
QLabel#sub, QLabel#meta, QLabel#caption {{ color: {P.MUTED}; font-size: 11px; }}
QFrame#card {{ background: {P.SURFACE}; border: 1px solid {P.BORDER};
               border-radius: 8px; }}
QLabel#tileLabel {{ color: {P.MUTED}; font-size: 10px; font-weight: 600; }}
QLabel#tileValue {{ font-size: 20px; font-weight: 700; }}
QLabel#banner {{ background: {P.TEAL_BG}; color: {P.TEAL_DK};
                 border: 1px solid {P.TEAL}; border-radius: 6px; padding: 6px 10px; }}
QPushButton {{ background: {P.SURFACE}; color: {P.TEAL_DK};
               border: 1px solid {P.TEAL}; border-radius: 6px; padding: 5px 12px; }}
QPushButton:hover {{ background: {P.TEAL_BG}; }}
QPushButton:disabled {{ color: {P.MUTED}; border-color: {P.BORDER}; }}
QComboBox {{ background: {P.SURFACE}; color: {P.TEXT}; border: 1px solid {P.BORDER};
             border-radius: 6px; padding: 4px 8px; }}
QComboBox:hover {{ border-color: {P.TEAL}; }}
QComboBox QAbstractItemView {{ background: {P.SURFACE}; color: {P.TEXT};
                               border: 1px solid {P.BORDER};
                               selection-background-color: {P.TEAL_BG};
                               selection-color: {P.TEXT}; }}
QTableView {{ background: {P.SURFACE}; color: {P.TEXT};
              alternate-background-color: {P.BG};
              gridline-color: {P.BORDER_SOFT}; border: 1px solid {P.BORDER};
              selection-background-color: {P.TEAL_BG}; selection-color: {P.TEXT};
              font-size: 12px; }}
QHeaderView {{ background: {P.BG}; }}
QHeaderView::section {{ background: {P.BG}; color: {P.BODY};
                        border: 0; border-bottom: 1px solid {P.BORDER};
                        border-right: 1px solid {P.BORDER_SOFT};
                        padding: 4px 8px; font-size: 11px; font-weight: 600; }}
QTableCornerButton::section {{ background: {P.BG}; border: 0;
                               border-bottom: 1px solid {P.BORDER};
                               border-right: 1px solid {P.BORDER_SOFT}; }}
QScrollBar {{ background: {P.BG}; }}
QLabel#section {{ color: {P.TEXT}; font-size: 12px; font-weight: 700; padding-top: 4px; }}
QWidget#panel QLabel {{ color: {P.BODY}; font-size: 11px; }}
QWidget#panel QLabel#section {{ color: {P.TEXT}; font-size: 12px; }}
QLabel#modeChip {{ background: {P.SURFACE}; color: {P.TEXT}; border: 1px solid {P.TEAL};
    border-radius: 8px; padding: 3px 10px; font-weight: 700; }}
QLabel#warn {{ background: {P.TIGHT_BG}; color: {P.AMBER_LT}; border: 1px solid {P.TIGHT};
               border-radius: 6px; padding: 6px 10px; }}
QPushButton:checked {{ background: {P.TEAL}; color: white; }}
QCheckBox {{ color: {P.TEXT}; }}
QTabWidget::pane {{ border: 1px solid {P.BORDER}; background: {P.SURFACE}; top: -1px; }}
QTabBar::tab {{ background: {P.BG}; color: {P.BODY}; border: 1px solid {P.BORDER};
                border-bottom: 0; padding: 6px 14px; margin-right: 2px;
                border-top-left-radius: 6px; border-top-right-radius: 6px; }}
QTabBar::tab:selected {{ background: {P.SURFACE}; color: {P.TEAL_DK}; font-weight: 600; }}
QScrollArea, QWidget#panel {{ background: {P.SURFACE}; border: 0; }}
QWidget#execPage {{ background: {P.SURFACE}; }}
QWidget#budgetPage {{ background: {P.SURFACE}; }}
QWidget#budgetPage QLabel {{ color: {P.TEXT}; }}
QWidget#budgetPage QLabel#h2 {{ color: {P.TEXT}; font-size: 15px; font-weight: 600; }}
QWidget#budgetPage QLabel#muted {{ color: {P.MUTED}; font-size: 11px; }}
QScrollArea {{ border: 1px solid {P.BORDER}; border-radius: 8px; }}
QSpinBox, QDoubleSpinBox, QLineEdit {{ background: {P.SURFACE}; color: {P.TEXT};
                                       border: 1px solid {P.BORDER}; border-radius: 5px;
                                       padding: 3px 6px;
                                       selection-background-color: {P.TEAL_BG};
                                       selection-color: {P.TEXT}; }}
QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled {{ background: {P.BG};
                                                                  color: {P.MUTED}; }}
QSplitter::handle {{ background: {P.BG}; }}
QMessageBox {{ background: {P.SURFACE}; }}
QListWidget {{ background: {P.SURFACE}; color: {P.TEXT}; border: 1px solid {P.BORDER};
               border-radius: 5px; font-size: 11px; }}
QListWidget::item {{ padding: 4px 6px; border-bottom: 1px solid {P.BORDER_SOFT}; }}
QListWidget::item:selected {{ background: {P.TEAL_BG}; color: {P.TEXT}; }}
"""


def apply(app: QApplication | None = None) -> None:
    """Pin the light house theme on the application. Safe to call twice."""
    app = app or QApplication.instance()
    if app is None or app.property("cp_theme"):
        return
    app.setStyle("Fusion")
    try:                                        # Qt 6.8+: stop following dark mode
        app.styleHints().setColorScheme(Qt.ColorScheme.Light)
    except AttributeError:
        pass
    app.setPalette(_palette())
    app.setStyleSheet(QSS)
    app.setProperty("cp_theme", True)
