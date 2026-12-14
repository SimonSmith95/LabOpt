"""
Phases 9 & 10 — Main Window + Warning System
Central PySide6 QMainWindow that ties all components together.
"""
from __future__ import annotations

import json
import os
from typing import List, Optional

import optuna
import pandas as pd
import sys

from PySide6.QtCore import Qt, QSettings
from PySide6.QtGui import QAction, QFont, QIcon, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDockWidget,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QStackedWidget,
    QStatusBar,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QTextBrowser,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from app_logger import get_logger, log_path
from batch_results_dialog import BatchResultsDialog
from dataset_health_widget import DatasetHealthWidget
from design_space_widget import ConvergenceWidget, DesignSpaceDialog, ParetoWidget

_log = get_logger(__name__)
from power_analysis_widget import PowerAnalysisCoordinator
from csv_loader import (
    aggregate_replicates,
    extract_param_defaults,
    get_excel_sheet_names,
    get_file_sheet_names,
    infer_context_defaults,
    load_csv,
    load_file,
    load_trials_from_csv,
    LoadOptions,
)
from data_edit_log import DataEditLog, DataEditOp
from data_table_widget import DataTableWidget
from data_workshop_widget import DataWorkshopWidget
from report_generator import (
    export_plots_as_png,
    generate_csv_report,
    generate_excel_report,
    generate_report,
    write_report,
    write_report_csv,
    write_report_excel,
)
from report_export_dialog import ReportExportDialog
from surrogate_quality import MIN_TRIALS, compute_surrogate_quality, predict_batch
from optuna_builder import (
    build_study,
    get_pareto_front,
    load_historical_trials,
    rebuild_study_without_trials,
    tell_batch,
)
from param_card_widget import ParamCardWidget
from constraint_dialog import ConstraintDialog
from objective_boundary_dialog import ObjectiveBoundaryDialog
from parameter_config import (
    BoundaryVariableConfig, ObjectiveBoundary,
    ObjectiveConfig, ParameterConfig, ParameterConstraint, ParameterType, StudyConfig,
)
from session_manager import SessionManager, SessionState
from new_session_dialog import NewSessionDialog
from session_browser import SessionBrowserDialog
from doe_widget import DoEWidget
from worker import OptimizationWorker

# ── Warning thresholds (Phase 10) ─────────────────────────────────────────────
TPE_PARAM_WARNING_THRESHOLD = 8
MIN_TRIALS_PER_PARAM_RATIO = 2

# ── Dark theme stylesheet ──────────────────────────────────────────────────────
DARK_STYLESHEET = """
/* ── Base ── */
QMainWindow, QWidget {
    background-color: #1e1e2e;
    color: #cdd6f4;
}
/* ── Dock widgets ── */
QDockWidget {
    background-color: #1e1e2e;
    color: #cdd6f4;
    titlebar-close-icon: none;
    titlebar-normal-icon: none;
}
QDockWidget::title {
    background-color: #2a2a3e;
    padding: 4px 8px;
    font-weight: bold;
}
/* ── Group boxes ── */
QGroupBox {
    border: 1px solid #45475a;
    border-radius: 5px;
    margin-top: 10px;
    color: #bac2de;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 8px;
    padding: 0 4px;
    color: #89b4fa;
}
/* ── Buttons ── */
QPushButton {
    background-color: #313244;
    color: #cdd6f4;
    border: 1px solid #45475a;
    border-radius: 5px;
    padding: 5px 12px;
}
QPushButton:hover {
    background-color: #45475a;
    border-color: #89b4fa;
}
QPushButton:pressed {
    background-color: #1e1e2e;
}
QPushButton:disabled {
    color: #585b70;
    background-color: #1e1e2e;
    border-color: #313244;
}
QPushButton:checked {
    background-color: #89b4fa;
    color: #1e1e2e;
    border-color: #89b4fa;
}
/* ── Combo boxes ── */
QComboBox {
    background-color: #313244;
    color: #cdd6f4;
    border: 1px solid #45475a;
    border-radius: 4px;
    padding: 3px 8px;
    selection-background-color: #89b4fa;
}
QComboBox::drop-down {
    border: none;
    width: 20px;
}
QComboBox QAbstractItemView {
    background-color: #2a2a3e;
    color: #cdd6f4;
    selection-background-color: #89b4fa;
    selection-color: #1e1e2e;
    border: 1px solid #45475a;
}
/* ── Spin boxes ── */
QSpinBox, QDoubleSpinBox, QLineEdit {
    background-color: #313244;
    color: #cdd6f4;
    border: 1px solid #45475a;
    border-radius: 4px;
    padding: 3px 6px;
    selection-background-color: #89b4fa;
}
QSpinBox::up-button, QSpinBox::down-button,
QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {
    background-color: #585b70;
    border: 1px solid #6c6f85;
    border-radius: 2px;
    width: 16px;
}
QSpinBox::up-button:hover, QSpinBox::down-button:hover,
QDoubleSpinBox::up-button:hover, QDoubleSpinBox::down-button:hover {
    background-color: #89b4fa;
    border-color: #89b4fa;
}
QSpinBox::up-button:pressed, QSpinBox::down-button:pressed,
QDoubleSpinBox::up-button:pressed, QDoubleSpinBox::down-button:pressed {
    background-color: #7aa2f7;
}
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {
    width: 0;
    height: 0;
    border-left:  5px solid transparent;
    border-right: 5px solid transparent;
    border-bottom: 6px solid #cdd6f4;
}
QSpinBox::up-arrow:hover, QDoubleSpinBox::up-arrow:hover {
    border-bottom-color: #1e1e2e;
}
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {
    width: 0;
    height: 0;
    border-left:  5px solid transparent;
    border-right: 5px solid transparent;
    border-top: 6px solid #cdd6f4;
}
QSpinBox::down-arrow:hover, QDoubleSpinBox::down-arrow:hover {
    border-top-color: #1e1e2e;
}
/* ── Labels ── */
QLabel {
    color: #cdd6f4;
}
/* ── Checkboxes & radio buttons ── */
QCheckBox, QRadioButton {
    color: #cdd6f4;
    spacing: 6px;
}
QCheckBox::indicator, QRadioButton::indicator {
    width: 14px;
    height: 14px;
    border: 1px solid #45475a;
    border-radius: 3px;
    background-color: #313244;
}
QCheckBox::indicator:checked {
    background-color: #89b4fa;
    border-color: #89b4fa;
}
QRadioButton::indicator {
    border-radius: 7px;
}
QRadioButton::indicator:checked {
    background-color: #89b4fa;
    border-color: #89b4fa;
}
/* ── Tables ── */
QTableWidget, QTableView {
    background-color: #1e1e2e;
    color: #cdd6f4;
    gridline-color: #313244;
    border: 1px solid #45475a;
    border-radius: 4px;
    alternate-background-color: #24243e;
}
QTableWidget::item, QTableView::item {
    padding: 4px;
}
QTableWidget::item:selected, QTableView::item:selected {
    background-color: #89b4fa;
    color: #1e1e2e;
}
QHeaderView::section {
    background-color: #2a2a3e;
    color: #89b4fa;
    border: 1px solid #45475a;
    padding: 5px;
    font-weight: bold;
}
/* ── Scroll bars ── */
QScrollBar:vertical {
    background-color: #1e1e2e;
    width: 10px;
    border-radius: 5px;
}
QScrollBar::handle:vertical {
    background-color: #45475a;
    border-radius: 5px;
    min-height: 20px;
}
QScrollBar::handle:vertical:hover {
    background-color: #585b70;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QScrollBar:horizontal {
    background-color: #1e1e2e;
    height: 10px;
    border-radius: 5px;
}
QScrollBar::handle:horizontal {
    background-color: #45475a;
    border-radius: 5px;
    min-width: 20px;
}
QScrollBar::handle:horizontal:hover {
    background-color: #585b70;
}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width: 0; }
/* ── Tabs ── */
QTabWidget::pane {
    border: 1px solid #45475a;
    border-radius: 4px;
    background-color: #1e1e2e;
}
QTabBar::tab {
    background-color: #2a2a3e;
    color: #bac2de;
    padding: 6px 14px;
    border: 1px solid #45475a;
    border-bottom: none;
    border-radius: 4px 4px 0 0;
}
QTabBar::tab:selected {
    background-color: #1e1e2e;
    color: #cdd6f4;
    border-bottom: 2px solid #89b4fa;
}
QTabBar::tab:hover:!selected {
    background-color: #313244;
}
/* ── Menu bar ── */
QMenuBar {
    background-color: #1e1e2e;
    color: #cdd6f4;
    border-bottom: 1px solid #313244;
}
QMenuBar::item:selected {
    background-color: #313244;
    border-radius: 3px;
}
QMenu {
    background-color: #2a2a3e;
    color: #cdd6f4;
    border: 1px solid #45475a;
    border-radius: 6px;
    padding: 4px;
}
QMenu::item:selected {
    background-color: #89b4fa;
    color: #1e1e2e;
    border-radius: 3px;
}
QMenu::separator {
    height: 1px;
    background-color: #45475a;
    margin: 4px 8px;
}
/* ── Toolbar ── */
QToolBar {
    background-color: #2a2a3e;
    border-bottom: 1px solid #313244;
    spacing: 4px;
    padding: 3px;
}
QToolBar QToolButton {
    background-color: transparent;
    color: #cdd6f4;
    border-radius: 4px;
    padding: 4px 8px;
}
QToolBar QToolButton:hover {
    background-color: #313244;
}
/* ── Status bar ── */
QStatusBar {
    background-color: #181825;
    color: #bac2de;
    border-top: 1px solid #313244;
}
/* ── Scroll area ── */
QScrollArea {
    border: none;
    background-color: #1e1e2e;
}
/* ── Text browser (docs viewer) ── */
QTextBrowser {
    background-color: #1e1e2e;
    color: #cdd6f4;
    border: 1px solid #45475a;
    border-radius: 4px;
    font-size: 13px;
    selection-background-color: #89b4fa;
    selection-color: #1e1e2e;
}
/* ── Dialog ── */
QDialog {
    background-color: #1e1e2e;
    color: #cdd6f4;
}
/* ── Frame separators ── */
QFrame[frameShape="4"], QFrame[frameShape="5"] {
    color: #45475a;
}
"""

LIGHT_STYLESHEET = """
/* ── Base ── */
QMainWindow, QWidget {
    background-color: #eff1f5;
    color: #4c4f69;
}
/* ── Dock widgets ── */
QDockWidget {
    background-color: #eff1f5;
    color: #4c4f69;
    titlebar-close-icon: none;
    titlebar-normal-icon: none;
}
QDockWidget::title {
    background-color: #e6e9ef;
    padding: 4px 8px;
    font-weight: bold;
}
/* ── Group boxes ── */
QGroupBox {
    border: 1px solid #bcc0cc;
    border-radius: 5px;
    margin-top: 10px;
    color: #5c5f77;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 8px;
    padding: 0 4px;
    color: #1e66f5;
}
/* ── Buttons ── */
QPushButton {
    background-color: #e6e9ef;
    color: #4c4f69;
    border: 1px solid #bcc0cc;
    border-radius: 5px;
    padding: 5px 12px;
}
QPushButton:hover {
    background-color: #ccd0da;
    border-color: #1e66f5;
}
QPushButton:pressed {
    background-color: #eff1f5;
}
QPushButton:disabled {
    color: #9ca0b0;
    background-color: #eff1f5;
    border-color: #e6e9ef;
}
QPushButton:checked {
    background-color: #1e66f5;
    color: #eff1f5;
    border-color: #1e66f5;
}
/* ── Combo boxes ── */
QComboBox {
    background-color: #e6e9ef;
    color: #4c4f69;
    border: 1px solid #bcc0cc;
    border-radius: 4px;
    padding: 3px 8px;
    selection-background-color: #1e66f5;
}
QComboBox::drop-down {
    border: none;
    width: 20px;
}
QComboBox QAbstractItemView {
    background-color: #eff1f5;
    color: #4c4f69;
    selection-background-color: #1e66f5;
    selection-color: #eff1f5;
    border: 1px solid #bcc0cc;
}
/* ── Spin boxes ── */
QSpinBox, QDoubleSpinBox, QLineEdit {
    background-color: #e6e9ef;
    color: #4c4f69;
    border: 1px solid #bcc0cc;
    border-radius: 4px;
    padding: 3px 6px;
    selection-background-color: #1e66f5;
}
QSpinBox::up-button, QSpinBox::down-button,
QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {
    background-color: #ccd0da;
    border: 1px solid #acb0be;
    border-radius: 2px;
    width: 16px;
}
QSpinBox::up-button:hover, QSpinBox::down-button:hover,
QDoubleSpinBox::up-button:hover, QDoubleSpinBox::down-button:hover {
    background-color: #1e66f5;
    border-color: #1e66f5;
}
/* ── Labels ── */
QLabel {
    color: #4c4f69;
}
/* ── Checkboxes & radio buttons ── */
QCheckBox, QRadioButton {
    color: #4c4f69;
    spacing: 6px;
}
QCheckBox::indicator, QRadioButton::indicator {
    width: 14px;
    height: 14px;
    border: 1px solid #bcc0cc;
    border-radius: 3px;
    background-color: #e6e9ef;
}
QCheckBox::indicator:checked {
    background-color: #1e66f5;
    border-color: #1e66f5;
}
QRadioButton::indicator {
    border-radius: 7px;
}
QRadioButton::indicator:checked {
    background-color: #1e66f5;
    border-color: #1e66f5;
}
/* ── Tables ── */
QTableWidget, QTableView {
    background-color: #eff1f5;
    color: #4c4f69;
    gridline-color: #e6e9ef;
    border: 1px solid #bcc0cc;
    border-radius: 4px;
    alternate-background-color: #e6e9ef;
}
QTableWidget::item, QTableView::item {
    padding: 4px;
}
QTableWidget::item:selected, QTableView::item:selected {
    background-color: #1e66f5;
    color: #eff1f5;
}
QHeaderView::section {
    background-color: #e6e9ef;
    color: #1e66f5;
    border: 1px solid #bcc0cc;
    padding: 5px;
    font-weight: bold;
}
/* ── Scroll bars ── */
QScrollBar:vertical {
    background-color: #eff1f5;
    width: 10px;
    border-radius: 5px;
}
QScrollBar::handle:vertical {
    background-color: #bcc0cc;
    border-radius: 5px;
    min-height: 20px;
}
QScrollBar::handle:vertical:hover {
    background-color: #9ca0b0;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QScrollBar:horizontal {
    background-color: #eff1f5;
    height: 10px;
    border-radius: 5px;
}
QScrollBar::handle:horizontal {
    background-color: #bcc0cc;
    border-radius: 5px;
    min-width: 20px;
}
QScrollBar::handle:horizontal:hover {
    background-color: #9ca0b0;
}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width: 0; }
/* ── Tabs ── */
QTabWidget::pane {
    border: 1px solid #bcc0cc;
    border-radius: 4px;
    background-color: #eff1f5;
}
QTabBar::tab {
    background-color: #e6e9ef;
    color: #5c5f77;
    padding: 6px 14px;
    border: 1px solid #bcc0cc;
    border-bottom: none;
    border-radius: 4px 4px 0 0;
}
QTabBar::tab:selected {
    background-color: #eff1f5;
    color: #4c4f69;
    border-bottom: 2px solid #1e66f5;
}
QTabBar::tab:hover:!selected {
    background-color: #ccd0da;
}
/* ── Menu bar ── */
QMenuBar {
    background-color: #eff1f5;
    color: #4c4f69;
    border-bottom: 1px solid #e6e9ef;
}
QMenuBar::item:selected {
    background-color: #e6e9ef;
    border-radius: 3px;
}
QMenu {
    background-color: #eff1f5;
    color: #4c4f69;
    border: 1px solid #bcc0cc;
    border-radius: 6px;
    padding: 4px;
}
QMenu::item:selected {
    background-color: #1e66f5;
    color: #eff1f5;
    border-radius: 3px;
}
QMenu::separator {
    height: 1px;
    background-color: #bcc0cc;
    margin: 4px 8px;
}
/* ── Toolbar ── */
QToolBar {
    background-color: #e6e9ef;
    border-bottom: 1px solid #e6e9ef;
    spacing: 4px;
    padding: 3px;
}
QToolBar QToolButton {
    background-color: transparent;
    color: #4c4f69;
    border-radius: 4px;
    padding: 4px 8px;
}
QToolBar QToolButton:hover {
    background-color: #ccd0da;
}
/* ── Status bar ── */
QStatusBar {
    background-color: #e6e9ef;
    color: #5c5f77;
    border-top: 1px solid #bcc0cc;
}
/* ── Scroll area ── */
QScrollArea {
    border: none;
    background-color: #eff1f5;
}
/* ── Text browser (docs viewer) ── */
QTextBrowser {
    background-color: #eff1f5;
    color: #4c4f69;
    border: 1px solid #bcc0cc;
    border-radius: 4px;
    font-size: 13px;
    selection-background-color: #1e66f5;
    selection-color: #eff1f5;
}
/* ── Dialog ── */
QDialog {
    background-color: #eff1f5;
    color: #4c4f69;
}
/* ── Frame separators ── */
QFrame[frameShape="4"], QFrame[frameShape="5"] {
    color: #bcc0cc;
}
"""

# Warning / banner colours per theme
_WARN_STYLE_DARK  = (
    "background:#3d2e00; color:#ffc107; padding:6px; border-radius:4px; border:1px solid #ffc107;"
)
_WARN_STYLE_LIGHT = (
    "background:#fff3cd; color:#856404; padding:6px; border-radius:4px; border:1px solid #ffc107;"
)
_BANNER_STYLE_DARK  = (
    "background:#3d2e00; border:1px solid #ffc107; padding:8px; border-radius:4px;"
)
_BANNER_STYLE_LIGHT = (
    "background:#fff3cd; border:1px solid #ffc107; padding:8px; border-radius:4px;"
)


# ── Simple Markdown → HTML converter (for the docs viewer) ─────────────────────
def _markdown_to_html(text: str) -> str:
    """
    Convert a subset of Markdown to HTML suitable for QTextBrowser.
    Handles: headings (##-####), bold (**), inline code (`),
    fenced code blocks (```), bullet lists (- ), blockquotes (>), tables (|).
    """
    import re
    lines = text.split("\n")
    html_lines: list[str] = []
    in_code_block = False
    in_list = False
    in_table = False

    def close_list():
        nonlocal in_list
        if in_list:
            html_lines.append("</ul>")
            in_list = False

    def close_table():
        nonlocal in_table
        if in_table:
            html_lines.append("</table>")
            in_table = False

    def inline(s: str) -> str:
        """Apply inline formatting: bold, inline code."""
        # Inline code first (to avoid double-processing)
        s = re.sub(r"`([^`]+)`", r"<code style='background:#2a2a3e;padding:1px 4px;"
                   r"border-radius:3px;font-family:monospace'>\1</code>", s)
        # Bold
        s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
        return s

    for line in lines:
        # Fenced code blocks
        if line.startswith("```"):
            if in_code_block:
                html_lines.append("</pre>")
                in_code_block = False
            else:
                close_list()
                close_table()
                html_lines.append(
                    "<pre style='background:#181825;color:#a6e3a1;"
                    "padding:10px;border-radius:6px;"
                    "border:1px solid #45475a;overflow-x:auto'>"
                )
                in_code_block = True
            continue

        if in_code_block:
            html_lines.append(line.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))
            continue

        # Headings
        if line.startswith("#### "):
            close_list(); close_table()
            html_lines.append(f"<h4 style='color:#cba6f7'>{inline(line[5:])}</h4>")
        elif line.startswith("### "):
            close_list(); close_table()
            html_lines.append(f"<h3 style='color:#89b4fa'>{inline(line[4:])}</h3>")
        elif line.startswith("## "):
            close_list(); close_table()
            html_lines.append(f"<h2 style='color:#89dceb;border-bottom:1px solid #45475a;"
                              f"padding-bottom:4px'>{inline(line[3:])}</h2>")
        elif line.startswith("# "):
            close_list(); close_table()
            html_lines.append(f"<h1 style='color:#89dceb'>{inline(line[2:])}</h1>")

        # Blockquotes
        elif line.startswith("> "):
            close_list(); close_table()
            html_lines.append(
                f"<blockquote style='border-left:3px solid #89b4fa;"
                f"margin:4px 0;padding:4px 12px;color:#bac2de'>"
                f"{inline(line[2:])}</blockquote>"
            )

        # Table rows
        elif line.startswith("|") and line.endswith("|"):
            stripped = line.strip("|")
            if re.match(r"^[\s\-|:]+$", stripped):
                # Separator row — skip
                continue
            cells = [c.strip() for c in stripped.split("|")]
            if not in_table:
                html_lines.append(
                    "<table style='border-collapse:collapse;width:100%;"
                    "margin:8px 0'>"
                )
                in_table = True
                tag = "th"
                style = ("background:#2a2a3e;color:#89b4fa;font-weight:bold;"
                         "padding:6px 10px;border:1px solid #45475a")
            else:
                tag = "td"
                style = "padding:5px 10px;border:1px solid #313244"
            row = "".join(f"<{tag} style='{style}'>{inline(c)}</{tag}>" for c in cells)
            html_lines.append(f"<tr>{row}</tr>")

        # Bullet list items
        elif re.match(r"^[-*] ", line):
            close_table()
            if not in_list:
                html_lines.append("<ul style='margin:4px 0 4px 20px;padding:0'>")
                in_list = True
            html_lines.append(f"<li style='margin:2px 0'>{inline(line[2:])}</li>")

        # Horizontal rules
        elif re.match(r"^---+$", line.strip()):
            close_list(); close_table()
            html_lines.append("<hr style='border:none;border-top:1px solid #45475a;margin:8px 0'>")

        # Blank lines
        elif line.strip() == "":
            close_list(); close_table()
            html_lines.append("<p></p>")

        # Normal paragraph text
        else:
            close_table()
            html_lines.append(f"<p style='margin:2px 0'>{inline(line)}</p>")

    close_list()
    close_table()

    body = "\n".join(html_lines)
    return (
        "<html><head><style>"
        "body{font-family:sans-serif;font-size:13px;margin:12px;color:#cdd6f4;"
        "background:#1e1e2e}"
        "code{font-family:monospace}"
        "</style></head>"
        f"<body>{body}</body></html>"
    )


class MainWindow(QMainWindow):
    """
    Main application window for LabOpt.

    Layout
    ------
    Menu bar   — File (session/config management) + Help
    Toolbar    — Load CSV / Reload CSV / path label
    Left dock  — Study settings (objectives, sampler, batch, warnings, Ask button)
    Centre     — Resume banner (if pending batch) + scrollable param cards
    Bottom dock— Results tabs (All Trials / Best-Pareto) + export button
    Status bar — trial count, best value, status text
    """

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("LabOpt — Lab Optimiser")
        # Cap initial size to the available screen geometry so the window never
        # opens larger than the display (common on 768-height laptops).
        _screen = QApplication.primaryScreen()
        if _screen is not None:
            _avail = _screen.availableGeometry()
            self.resize(
                min(1280, _avail.width()  - 40),
                min(820,  _avail.height() - 60),
            )
        else:
            self.resize(1280, 820)

        # ── Application state ──────────────────────────────────────────────
        self._study: Optional[optuna.Study] = None
        self._session_state: Optional[SessionState] = None
        self._df: Optional[pd.DataFrame] = None
        self._csv_path: Optional[str] = None
        self._param_cards: List[ParamCardWidget] = []
        self._worker: Optional[OptimizationWorker] = None
        self._batches_done: int = 0
        self._design_space_dlg: Optional[DesignSpaceDialog] = None

        # Surrogate validation state (Results-tab checkbox trigger)
        self._validation_results = None  # ValidationResults | None
        self._validation_worker  = None  # ValidationWorker  | None
        # Trial numbers the user has marked as invalid via the trials table checkboxes.
        # These are excluded when "Invalidate Unchecked" rebuilds the study.
        self._invalid_trial_numbers: set = set()

        # Objective-row widgets [(col_name_label, direction_combo), ...]
        self._obj_row_widgets: List[tuple] = []
        # Per-column checkboxes in the objectives selector
        self._obj_col_rows: List[tuple] = []  # (col, QCheckBox, QComboBox)
        # User-defined parameter constraints (equality / inequality rules)
        self._constraints: List[ParameterConstraint] = []
        # Objective boundary conditions (feasibility limits on measured outputs)
        self._objective_boundaries: List[ObjectiveBoundary] = []
        self._boundary_variables: List[BoundaryVariableConfig] = []
        # Replicate aggregation UI widgets (rebuilt when a CSV is loaded)
        self._repl_cb: Optional[QCheckBox] = None
        self._repl_tol_le: Optional[QLineEdit] = None
        # Context variable UI: (col_name, QCheckBox) per column
        self._ctx_col_checkboxes: List[tuple] = []
        # Context condition spinboxes shown in Settings tab: {col_name: QDoubleSpinBox}
        self._context_spinboxes: dict = {}
        # Planned context group box (created once, shown/hidden dynamically)
        self._ctx_conditions_group: Optional[QGroupBox] = None
        # Planned context values passed to worker (set just before asking)
        self._planned_context: Optional[dict] = None
        # Reference to results dialog so we can collect context corrections after submit
        self._active_batch_dlg: Optional[BatchResultsDialog] = None
        # Skip log from the most recent load_trials_from_csv call.
        # Stored so the user can open a detail dialog at any time.
        self._last_skip_log: List[dict] = []

        # ── Data Workshop state ────────────────────────────────────────────
        # Raw DataFrame as loaded from disk (never modified by user edits)
        self._df_raw: Optional[pd.DataFrame] = None
        # Ordered log of reproducible edit operations (renamed cols, dropped
        # cols, cell overwrites, etc.) — persisted to session JSON
        self._edit_log: DataEditLog = DataEditLog()
        # Widgets — set when _build_left_dock / _build_centre run
        self._data_workshop: Optional[DataWorkshopWidget] = None
        self._data_table: Optional[DataTableWidget] = None

        # ── Pending project identity (set by NewSessionDialog, consumed by _action_apply_objectives) ──
        self._pending_project_name: str = ""
        self._pending_owner: str = ""
        self._pending_description: str = ""
        self._pending_session_dir: str = ""

        # Centre stacked widget — created early so _build_left_dock (which adds
        # the power result panel as page 1) and _build_centre (which adds the
        # param-card scroll area as page 0) can both reference it.
        self._centre_stack = QStackedWidget()

        self._build_menu()
        self._build_toolbar()
        self._build_left_dock()
        self._build_centre()
        self._build_status_bar()

        # Ensure the param-card scroll area is visible at startup.
        # (_build_left_dock adds the power result panel first so it becomes
        # the QStackedWidget's default page; we correct that here.)
        self._centre_stack.setCurrentWidget(self._scroll)

        # ── Theme (dark by default, persisted via QSettings) ──────────────
        settings = QSettings()
        dark = settings.value("dark_mode", True, type=bool)
        self._dark_mode_action.setChecked(dark)
        self._apply_theme(dark)

        # ── Periodic system-metrics logger ─────────────────────────────────
        # Logs RSS memory, CPU %, and thread count every 60 seconds so that
        # any gradual memory leak or CPU spike is visible in labopt.log.
        from PySide6.QtCore import QTimer
        self._metrics_timer = QTimer(self)
        self._metrics_timer.setInterval(60_000)   # 60 s
        self._metrics_timer.timeout.connect(self._log_system_metrics)
        self._metrics_timer.start()
        _log.info("MainWindow ready  (log → %s)", log_path())

    # ══════════════════════════════════════════════════════════════════════
    # Menu bar
    # ══════════════════════════════════════════════════════════════════════

    def _build_menu(self) -> None:
        mb = self.menuBar()

        # ── File ──────────────────────────────────────────────────────────
        file_menu = mb.addMenu("File")

        new_act = QAction("New Session…", self)
        new_act.setShortcut("Ctrl+N")
        new_act.triggered.connect(self._action_new_session)
        file_menu.addAction(new_act)

        load_sess_act = QAction("Load Session…", self)
        load_sess_act.setShortcut("Ctrl+O")
        load_sess_act.triggered.connect(self._action_load_session)
        file_menu.addAction(load_sess_act)

        self._recent_menu = file_menu.addMenu("Recent Sessions")
        self._refresh_recent_menu()

        browse_sess_act = QAction("Browse All Sessions…", self)
        browse_sess_act.setToolTip(
            "Open the Session Browser to find and load any session\n"
            "in the configured session directory."
        )
        browse_sess_act.triggered.connect(self._action_browse_sessions)
        file_menu.addAction(browse_sess_act)

        file_menu.addSeparator()

        load_csv_act = QAction("Load Data File…", self)
        load_csv_act.setShortcut("Ctrl+L")
        load_csv_act.setToolTip(
            "Open a CSV or Excel file to load as the experiment dataset.\n"
            "The file will be shown in the Data tab for review and cleaning."
        )
        load_csv_act.triggered.connect(self._action_load_csv)
        file_menu.addAction(load_csv_act)

        reload_csv_act = QAction("Reload Data File", self)
        reload_csv_act.setShortcut("Ctrl+R")
        reload_csv_act.setToolTip(
            "Reload the current data file from disk.\n"
            "Useful when the file has been updated externally."
        )
        reload_csv_act.triggered.connect(self._action_reload_csv)
        file_menu.addAction(reload_csv_act)

        file_menu.addSeparator()

        save_cfg_act = QAction("Save Config…", self)
        save_cfg_act.triggered.connect(self._action_save_config)
        file_menu.addAction(save_cfg_act)

        load_cfg_act = QAction("Load Config…", self)
        load_cfg_act.triggered.connect(self._action_load_config)
        file_menu.addAction(load_cfg_act)

        file_menu.addSeparator()
        exit_act = QAction("Exit", self)
        exit_act.triggered.connect(self.close)
        file_menu.addAction(exit_act)

        # ── View ──────────────────────────────────────────────────────────
        view_menu = mb.addMenu("View")
        self._dark_mode_action = QAction("Dark Mode", self)
        self._dark_mode_action.setCheckable(True)
        self._dark_mode_action.setChecked(True)   # default; overridden in __init__
        self._dark_mode_action.setShortcut("Ctrl+Shift+D")
        self._dark_mode_action.setToolTip(
            "Toggle between dark (Catppuccin Mocha) and light (system default) theme."
        )
        self._dark_mode_action.triggered.connect(self._action_toggle_theme)
        view_menu.addAction(self._dark_mode_action)

        # ── Help ──────────────────────────────────────────────────────────
        help_menu = mb.addMenu("Help")

        how_to_act = QAction("How to Use…", self)
        how_to_act.setShortcut("F1")
        how_to_act.setToolTip("Open the How to Use section of the documentation.")
        how_to_act.triggered.connect(self._action_show_how_to_use)
        help_menu.addAction(how_to_act)

        help_menu.addSeparator()

        about_act = QAction("About", self)
        about_act.triggered.connect(self._action_about)
        help_menu.addAction(about_act)

    def _refresh_recent_menu(self) -> None:
        self._recent_menu.clear()
        recent = SessionManager.list_recent_sessions(5)
        for entry in recent:
            # Show human-readable project name + owner when available
            project = entry.get("project_name") or entry.get("study_name", "Unknown")
            owner = entry.get("owner", "")
            label = f"{project}  [{owner}]" if owner else project
            act = QAction(label, self)
            path = entry.get("session_path", "")
            act.triggered.connect(
                lambda _checked, p=path: self._load_session_from_path(p)
            )
            self._recent_menu.addAction(act)
        if not recent:
            dummy = QAction("(no recent sessions)", self)
            dummy.setEnabled(False)
            self._recent_menu.addAction(dummy)

    # ══════════════════════════════════════════════════════════════════════
    # Toolbar
    # ══════════════════════════════════════════════════════════════════════

    def _build_toolbar(self) -> None:
        # ── Action toolbar — path label + pending results button ───────────
        tb = QToolBar("Main", self)
        tb.setMovable(False)
        self.addToolBar(tb)

        self._csv_path_label = QLabel("  No data file loaded")
        self._csv_path_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        tb.addWidget(self._csv_path_label)

        tb.addSeparator()

        self._pending_results_btn = QPushButton("Enter Pending Results…")
        self._pending_results_btn.setToolTip(
            "Reopen the results dialog for the current pending batch.\n"
            "Use this when you come back after running experiments —\n"
            "you can correct the actual compositions and enter your measurements."
        )
        self._pending_results_btn.setEnabled(False)
        self._pending_results_btn.clicked.connect(self._action_enter_pending_results)
        tb.addWidget(self._pending_results_btn)

    # ══════════════════════════════════════════════════════════════════════
    # Left dock — Study settings
    # ══════════════════════════════════════════════════════════════════════

    def _build_left_dock(self) -> None:
        self._left_dock = QDockWidget("LabOpt Controls", self)
        self._left_dock.setAllowedAreas(Qt.LeftDockWidgetArea)
        self._left_dock.setFeatures(QDockWidget.NoDockWidgetFeatures)

        # Outer container holds a QTabWidget: ⚙ Settings | 📊 Results
        outer = QWidget()
        outer.setMinimumWidth(310)
        outer_layout = QVBoxLayout(outer)
        outer_layout.setContentsMargins(0, 0, 0, 0)
        outer_layout.setSpacing(0)

        self._left_tabs = QTabWidget()
        outer_layout.addWidget(self._left_tabs)

        # ══════════════════════════════════════════════════════════════
        # Tab 1 — ⚙ Settings
        # Outer widget: scroll area (top, flex) + buttons (bottom, fixed)
        # This prevents the Ask button from being pushed off-screen when
        # a CSV with many columns causes the objectives group to expand.
        # ══════════════════════════════════════════════════════════════
        settings_widget = QWidget()
        settings_outer = QVBoxLayout(settings_widget)
        settings_outer.setContentsMargins(0, 0, 0, 0)
        settings_outer.setSpacing(0)

        # ── Scrollable content area ────────────────────────────────────
        _settings_scroll = QScrollArea()
        _settings_scroll.setWidgetResizable(True)
        _settings_scroll.setStyleSheet("QScrollArea { border: none; }")
        _scroll_content = QWidget()
        vbox = QVBoxLayout(_scroll_content)
        vbox.setSpacing(8)
        vbox.setContentsMargins(6, 6, 6, 6)

        # ── Objectives ────────────────────────────────────────────────
        self._obj_group = QGroupBox("Objectives")
        self._obj_inner_layout = QVBoxLayout(self._obj_group)
        self._obj_inner_layout.addWidget(
            QLabel("Load a CSV to configure objectives, or define a study from scratch:")
        )
        _define_btn = QPushButton("Define Study Manually…")
        _define_btn.setToolTip(
            "Define parameters, objectives, and context variables without loading a CSV.\n"
            "Useful for brand-new studies where no data exists yet.\n"
            "You can then use the 🧪 DoE tab to generate experiment points."
        )
        _define_btn.clicked.connect(self._action_define_study_manually)
        self._obj_inner_layout.addWidget(_define_btn)
        vbox.addWidget(self._obj_group)

        # ── Sampler ───────────────────────────────────────────────────
        sampler_group = QGroupBox("Sampler")
        sf = QFormLayout(sampler_group)
        self._sampler_combo = QComboBox()
        self._sampler_combo.addItems(["TPE", "NSGAII", "Random", "GP"])
        self._sampler_combo.setToolTip(
            "TPE: good for single-objective, ≤8 parameters.\n"
            "NSGAII: recommended for multi-objective.\n"
            "Random: baseline / exploration only.\n"
            "GP (Gaussian Process): uncertainty-aware; best for smooth continuous\n"
            "  spaces with < 200 trials. Tells you where the model does not know.\n"
            "  May be slow for large datasets — switch to TPE above ~200 trials."
        )
        self._sampler_combo.currentIndexChanged.connect(self._update_warnings)
        sf.addRow("Sampler:", self._sampler_combo)
        vbox.addWidget(sampler_group)

        # ── Batch settings ────────────────────────────────────────────
        batch_group = QGroupBox("Batch Settings")
        bf = QFormLayout(batch_group)

        self._batch_size_spin = QSpinBox()
        self._batch_size_spin.setRange(1, 500)
        self._batch_size_spin.setValue(1)
        self._batch_size_spin.setToolTip(
            "How many experiments to suggest per batch (run in parallel in the lab)."
        )
        self._batch_size_spin.valueChanged.connect(self._update_warnings)
        bf.addRow("Batch size:", self._batch_size_spin)

        self._n_batches_spin = QSpinBox()
        self._n_batches_spin.setRange(1, 100_000)
        self._n_batches_spin.setValue(10)
        bf.addRow("Total batches:", self._n_batches_spin)

        self._batches_done_label = QLabel("0 / 10")
        bf.addRow("Batches done:", self._batches_done_label)

        # ── Auto-stop (Feature 12) ─────────────────────────────────────
        self._auto_stop_cb = QCheckBox("Auto-stop when converged")
        self._auto_stop_cb.setToolTip(
            "When enabled, LabOpt stops asking new batches as soon as the best\n"
            "objective value has not improved by more than the threshold over\n"
            "the last N consecutive batches.\n\n"
            "Recommended: set n_batches to a large number (e.g. 50) and rely\n"
            "on auto-stop to halt when the study has converged."
        )
        bf.addRow("", self._auto_stop_cb)

        # Threshold row (greyed-out when checkbox is off)
        _as_row = QWidget()
        _as_hl  = QHBoxLayout(_as_row)
        _as_hl.setContentsMargins(0, 0, 0, 0)
        _as_hl.setSpacing(4)
        _as_hl.addWidget(QLabel("Min improvement:"))
        self._as_improve_spin = QDoubleSpinBox()
        self._as_improve_spin.setRange(0.01, 100.0)
        self._as_improve_spin.setDecimals(2)
        self._as_improve_spin.setSingleStep(0.5)
        self._as_improve_spin.setValue(1.0)
        self._as_improve_spin.setSuffix(" %")
        self._as_improve_spin.setToolTip(
            "Minimum relative improvement required per batch to continue.\n"
            "E.g. 1.0% means: stop if the best value changes by less than 1%\n"
            "across all batches in the window."
        )
        self._as_improve_spin.setEnabled(False)
        self._as_improve_spin.setFixedWidth(80)
        _as_hl.addWidget(self._as_improve_spin)
        _as_hl.addWidget(QLabel("  over"))
        self._as_nbatches_spin = QSpinBox()
        self._as_nbatches_spin.setRange(1, 50)
        self._as_nbatches_spin.setValue(3)
        self._as_nbatches_spin.setToolTip(
            "Number of consecutive batches with no improvement before stopping."
        )
        self._as_nbatches_spin.setEnabled(False)
        self._as_nbatches_spin.setFixedWidth(52)
        _as_hl.addWidget(self._as_nbatches_spin)
        _as_hl.addWidget(QLabel("batches"))
        _as_hl.addStretch()
        bf.addRow("", _as_row)

        # Enable/disable sub-controls when checkbox is toggled
        self._auto_stop_cb.toggled.connect(
            lambda checked: (
                self._as_improve_spin.setEnabled(checked),
                self._as_nbatches_spin.setEnabled(checked),
            )
        )

        vbox.addWidget(batch_group)

        # ── Warning label ──────────────────────────────────────────────
        self._warning_label = QLabel()
        self._warning_label.setWordWrap(True)
        self._warning_label.hide()
        vbox.addWidget(self._warning_label)

        vbox.addStretch()
        _settings_scroll.setWidget(_scroll_content)
        settings_outer.addWidget(_settings_scroll, stretch=1)

        # ── Action buttons — always visible below the scroll area ──────
        _btn_container = QWidget()
        _btn_vbox = QVBoxLayout(_btn_container)
        _btn_vbox.setContentsMargins(6, 4, 6, 6)
        _btn_vbox.setSpacing(4)

        # ── Compact surrogate readiness indicator ──────────────────────
        self._compact_readiness_lbl = QLabel("Readiness: — / —")
        self._compact_readiness_lbl.setStyleSheet(
            "font-size: 10px; color: #6c6f85; padding: 2px 0;"
        )
        self._compact_readiness_lbl.setAlignment(Qt.AlignCenter)
        self._compact_readiness_lbl.setToolTip(
            "Surrogate readiness: number of completed trials vs. recommended minimum.\n"
            "Open the 🧪 DoE tab for the full readiness bar and formula details."
        )
        _btn_vbox.addWidget(self._compact_readiness_lbl)

        self._ask_btn = QPushButton("Ask Next Batch")
        self._ask_btn.setEnabled(False)
        bold_big = QFont()
        bold_big.setBold(True)
        bold_big.setPointSize(11)
        self._ask_btn.setFont(bold_big)
        self._ask_btn.setMinimumHeight(42)
        self._ask_btn.setToolTip("Suggest the next batch of parameters from Optuna.")
        self._ask_btn.clicked.connect(self._action_ask_next_batch)
        _btn_vbox.addWidget(self._ask_btn)

        self._pause_btn = QPushButton("Pause")
        self._pause_btn.setEnabled(False)
        self._pause_btn.setCheckable(True)
        self._pause_btn.clicked.connect(self._action_toggle_pause)
        _btn_vbox.addWidget(self._pause_btn)

        settings_outer.addWidget(_btn_container)
        self._left_tabs.addTab(settings_widget, "Settings")

        # ══════════════════════════════════════════════════════════════
        # Tab 2 — 📊 Results
        # ══════════════════════════════════════════════════════════════
        results_widget = QWidget()
        rvbox = QVBoxLayout(results_widget)
        rvbox.setContentsMargins(4, 4, 4, 4)
        rvbox.setSpacing(4)

        rbtn_row = QHBoxLayout()
        rbtn_row.addStretch()
        export_btn = QPushButton("Export CSV")
        export_btn.setToolTip("Export all completed trial results to a CSV file.")
        export_btn.clicked.connect(self._action_export_results)
        rbtn_row.addWidget(export_btn)
        export_xlsx_btn = QPushButton("Export Excel")
        export_xlsx_btn.setToolTip(
            "Export all completed trial results to an Excel (.xlsx) file.\n"
            "Numbers are stored as numbers — no formatting issues.\n"
            "Requires openpyxl (included in requirements.txt)."
        )
        export_xlsx_btn.clicked.connect(self._action_export_results_excel)
        rbtn_row.addWidget(export_xlsx_btn)
        rvbox.addLayout(rbtn_row)

        # ── Export Report + Surrogate Validation checkbox ──────────────
        rbtn_row2 = QHBoxLayout()
        export_report_btn = QPushButton("Export Report…")
        export_report_btn.setToolTip(
            "Generate a self-contained HTML report of the optimisation session.\n"
            "Includes: session metadata, best results, all plots (embedded as\n"
            "PNG images), and the full trials table.\n"
            "The file works offline — no internet connection required."
        )
        export_report_btn.clicked.connect(self._action_export_report)
        rbtn_row2.addWidget(export_report_btn)
        rbtn_row2.addStretch()

        self._val_checkbox_main = QCheckBox("Surrogate Validation")
        self._val_checkbox_main.setEnabled(False)
        self._val_checkbox_main.setToolTip(
            "Run a rigorous validation of the surrogate model on the current dataset:\n"
            "  §0  Data quality check\n"
            "  §1  RF + GP hold-out and cross-validated accuracy\n"
            "  §2  Virtual BO benchmark (GP+EI vs RF+EI vs Greedy vs Random)\n"
            "  §3  Expected Improvement marginals per parameter\n"
            "  §5  Pass/fail summary\n\n"
            "Requires ≥ 30 unique rows.  Runtime: 3–10 minutes.\n"
            "Results are embedded in the HTML report export and shown\n"
            "as tabs in the Design Space dialog."
        )
        self._val_checkbox_main.toggled.connect(self._on_main_val_toggled)
        rbtn_row2.addWidget(self._val_checkbox_main)
        rvbox.addLayout(rbtn_row2)

        # ── Validation progress (hidden by default, above quality badge) ──
        self._val_progress_main = QProgressBar()
        self._val_progress_main.setRange(0, 100)
        self._val_progress_main.setValue(0)
        self._val_progress_main.setVisible(False)
        self._val_progress_main.setFixedHeight(14)
        rvbox.addWidget(self._val_progress_main)

        self._val_status_lbl_main = QLabel("")
        self._val_status_lbl_main.setStyleSheet("font-size: 10px; color: #a6e3a1;")
        self._val_status_lbl_main.setVisible(False)
        rvbox.addWidget(self._val_status_lbl_main)

        # ── Surrogate quality badge (Feature 2) ───────────────────────
        self._quality_badge = QLabel("Surrogate quality: —")
        self._quality_badge.setWordWrap(True)
        self._quality_badge.setAlignment(Qt.AlignCenter)
        self._quality_badge.setToolTip(
            "Hover after loading data for surrogate quality details."
        )
        self._quality_badge.setStyleSheet(
            "background-color: #45475a; color: #cdd6f4; "
            "padding: 4px 8px; border-radius: 4px;"
        )
        rvbox.addWidget(self._quality_badge)

        # ── Trial management buttons (invalidate / rebuild / restore) ─────
        rbtn_row3 = QHBoxLayout()
        self._invalidate_btn = QPushButton("Exclude Unchecked (0)")
        self._invalidate_btn.setToolTip(
            "Remove unchecked trials from the surrogate model.\n\n"
            "Uncheck any rows in the All Trials table that have bad / erroneous data,\n"
            "then click this button.  The study is rebuilt without those trials —\n"
            "mathematically identical to the surrogate state before they were added.\n\n"
            "This is a true undo: the rebuilt surrogate produces exactly the same\n"
            "suggestions it would have if those experiments had never been run."
        )
        self._invalidate_btn.setEnabled(False)
        self._invalidate_btn.clicked.connect(self._action_invalidate_unchecked)
        rbtn_row3.addWidget(self._invalidate_btn)

        self._rebuild_from_csv_btn = QPushButton("Rebuild from CSV")
        self._rebuild_from_csv_btn.setToolTip(
            "Nuclear option: delete ALL trials and rebuild the study from the\n"
            "current CSV from scratch.  Use this when the CSV itself has been\n"
            "cleaned (bad rows removed) and you want a completely fresh surrogate.\n\n"
            "A confirmation dialog will show how many trials will be deleted."
        )
        self._rebuild_from_csv_btn.setEnabled(False)
        self._rebuild_from_csv_btn.clicked.connect(self._action_rebuild_from_csv)
        rbtn_row3.addWidget(self._rebuild_from_csv_btn)

        self._restore_all_btn = QPushButton("Include All")
        self._restore_all_btn.setToolTip(
            "Re-check all trials in the All Trials table (undo any unchecking).\n"
            "Does NOT change the Optuna study — only resets the checkbox states."
        )
        self._restore_all_btn.setEnabled(False)
        self._restore_all_btn.clicked.connect(self._action_restore_all_valid)
        rbtn_row3.addWidget(self._restore_all_btn)
        rvbox.addLayout(rbtn_row3)

        # ── Inner sub-tabs for the Analysis tab ───────────────────────
        self._analysis_tabs = QTabWidget()

        # Inner sub-tab 0 — Dataset Health
        # The statistics content lives in the centre panel (DatasetHealthWidget).
        # The left-panel inner tab just carries the label; a small note guides
        # the user to look right.
        _health_left = QWidget()
        _health_left_vbox = QVBoxLayout(_health_left)
        _health_left_vbox.setContentsMargins(6, 6, 6, 6)
        _health_left_note = QLabel(
            "Dataset statistics are displayed in the right panel."
        )
        _health_left_note.setAlignment(Qt.AlignCenter)
        _health_left_note.setWordWrap(True)
        _health_left_note.setStyleSheet(
            "color: #6c6f85; font-style: italic; font-size: 11px; padding: 20px;"
        )
        _health_left_vbox.addWidget(_health_left_note)
        self._analysis_tabs.addTab(_health_left, "Dataset Health")

        # Inner sub-tab 1 — Trials
        self._trials_table = QTableWidget()
        self._trials_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self._trials_table.horizontalHeader().setStretchLastSection(True)
        self._trials_table.setAlternatingRowColors(True)
        self._analysis_tabs.addTab(self._trials_table, "Trials")

        # Inner sub-tab 2 — Best / Pareto
        self._pareto_table = QTableWidget()
        self._pareto_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self._pareto_table.horizontalHeader().setStretchLastSection(True)
        self._pareto_table.setAlternatingRowColors(True)
        self._analysis_tabs.addTab(self._pareto_table, "Best / Pareto")

        # Inner sub-tab 3 — Power Analysis (input panel only;
        # result panel lives in the centre stack)
        self._power = PowerAnalysisCoordinator()
        self._analysis_tabs.addTab(self._power.input_panel, "Power Analysis")
        self._centre_stack.addWidget(self._power.result_panel)

        self._analysis_tabs.currentChanged.connect(self._on_analysis_inner_tab_changed)
        rvbox.addWidget(self._analysis_tabs, stretch=1)
        self._left_tabs.addTab(results_widget, "Analysis")

        # ══════════════════════════════════════════════════════════════
        # Tab 2 — DoE
        # ══════════════════════════════════════════════════════════════
        self._doe_widget = DoEWidget(parent=self)
        self._left_tabs.addTab(self._doe_widget, "DoE")
        self._doe_widget.readiness_changed.connect(self._on_doe_readiness_changed)
        self._doe_widget.start_bo_requested.connect(self._on_start_bo_from_doe)

        # ══════════════════════════════════════════════════════════════
        # Tab 3 — Data Workshop
        # Controls for loading, cleaning, and previewing the dataset.
        # The editable table lives in the centre stack (DataTableWidget).
        # ══════════════════════════════════════════════════════════════
        self._data_workshop = DataWorkshopWidget(parent=self)
        self._left_tabs.addTab(self._data_workshop, "Data")

        # Wire up all DataWorkshopWidget signals
        self._data_workshop.reload_requested.connect(self._on_workshop_reload)
        self._data_workshop.preview_requested.connect(self._on_workshop_preview)
        self._data_workshop.apply_requested.connect(self._on_workshop_apply)
        self._data_workshop.reset_requested.connect(self._on_workshop_reset)
        self._data_workshop.filter_changed.connect(self._on_workshop_filter)
        self._data_workshop.fill_col_requested.connect(self._on_workshop_fill_col)
        self._data_workshop.set_dtype_requested.connect(self._on_workshop_set_dtype)
        self._data_workshop.find_duplicates_requested.connect(self._on_workshop_preview)
        self._data_workshop.col_renamed_from_tools.connect(self._on_workshop_col_rename)
        self._data_workshop.col_dropped_from_tools.connect(self._on_workshop_col_drop)

        self._left_tabs.currentChanged.connect(self._on_left_tab_changed)

        self._left_dock.setWidget(outer)
        self.addDockWidget(Qt.LeftDockWidgetArea, self._left_dock)
        # Give the dock a generous initial width so the results table is readable
        self.resizeDocks([self._left_dock], [480], Qt.Horizontal)

    # ══════════════════════════════════════════════════════════════════════
    # Centre — resume banner + param card scroll area
    # ══════════════════════════════════════════════════════════════════════

    def _build_centre(self) -> None:
        centre = QWidget()
        vbox = QVBoxLayout(centre)
        vbox.setContentsMargins(4, 4, 4, 4)
        vbox.setSpacing(6)

        # Resume banner (hidden by default; style applied by _apply_theme())
        self._resume_banner = QFrame()
        self._resume_banner.setFrameShape(QFrame.StyledPanel)
        banner_h = QHBoxLayout(self._resume_banner)
        self._resume_label = QLabel()
        self._resume_label.setWordWrap(True)
        banner_h.addWidget(self._resume_label, stretch=1)
        load_updated_btn = QPushButton("Load Updated CSV…")
        load_updated_btn.clicked.connect(self._action_load_updated_csv)
        banner_h.addWidget(load_updated_btn)
        _dismiss_btn = QPushButton("✕")
        _dismiss_btn.setFixedSize(22, 22)
        _dismiss_btn.setFlat(True)
        _dismiss_btn.setToolTip(
            "Dismiss this notice.\n"
            "The pending batch is still saved — use the toolbar button\n"
            "'📋 Enter Pending Results…' to submit your measurements later."
        )
        _dismiss_btn.clicked.connect(self._resume_banner.hide)
        banner_h.addWidget(_dismiss_btn)
        self._resume_banner.hide()
        vbox.addWidget(self._resume_banner)

        # Param card scroll area
        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._cards_container = QWidget()
        self._cards_layout = QVBoxLayout(self._cards_container)
        self._cards_layout.setAlignment(Qt.AlignTop)
        self._cards_layout.setSpacing(6)

        self._placeholder_lbl = QLabel(
            "No CSV loaded.\n\nUse  File → New Session…  or  Load CSV…  to begin."
        )
        self._placeholder_lbl.setAlignment(Qt.AlignCenter)
        italic = QFont()
        italic.setItalic(True)
        self._placeholder_lbl.setFont(italic)
        self._cards_layout.addWidget(self._placeholder_lbl)

        self._scroll.setWidget(self._cards_container)
        # Add scroll area as page 0 of the centre stacked widget.
        # Page 1 (power result panel) is added in _build_left_dock().
        self._centre_stack.addWidget(self._scroll)
        # (self._power.result_panel added in _build_left_dock)

        # ── Dataset Health panel ─────────────────────────────────────────
        # Shown when Analysis tab + "Dataset Health" inner sub-tab is active.
        self._health_widget = DatasetHealthWidget(parent=self)
        self._health_widget.refresh_requested.connect(self._on_health_refresh_requested)
        self._centre_stack.addWidget(self._health_widget)

        # ── Embedded Design Space panel ───────────────────────────────────
        # Full-featured tabbed analysis view (pairplot, correlation, importance,
        # profiler, convergence, Pareto, validation) embedded permanently.
        # Shown when Analysis → Trials or Best / Pareto inner sub-tab is active.
        self._design_space_panel = DesignSpaceDialog(parent=self, embedded=True)
        self._centre_stack.addWidget(self._design_space_panel)

        # Aliases so existing code continues to work without changes:
        self._design_space_dlg   = self._design_space_panel
        self._convergence_widget = self._design_space_panel._convergence_widget
        self._pareto_widget      = self._design_space_panel._pareto_widget

        # Wire up "Use This Sampler" signal from the Sampler Compare tab so
        # clicking the button immediately changes the active sampler in the study config.
        self._design_space_panel.sampler_switch_requested.connect(
            self._on_sampler_switch_requested
        )

        # ── DoE visualisation panel ───────────────────────────────────────
        # Pairplot (left) + coverage metrics bar chart (right).
        # Shown when the user switches to the DoE tab (outer tab 2).
        self._doe_panel = self._build_doe_panel()
        self._centre_stack.addWidget(self._doe_panel)

        # ── Data Workshop table (editable, with status column) ────────────
        # Shown when the user switches to the Data tab (outer tab 3).
        self._data_table = DataTableWidget(parent=self)
        self._data_table.cell_edited.connect(self._on_data_table_cell_edited)
        self._data_table.col_renamed.connect(self._on_workshop_col_rename)
        self._data_table.col_dropped.connect(self._on_workshop_col_drop)
        self._data_table.col_type_changed.connect(self._on_workshop_set_dtype)
        self._centre_stack.addWidget(self._data_table)

        vbox.addWidget(self._centre_stack)

        self.setCentralWidget(centre)

    # ── DoE centre panel ──────────────────────────────────────────────────

    def _build_doe_panel(self) -> QWidget:
        """
        Create the DoE centre panel widget.

        Left side : pairplot of the generated DoE points (up to 5 parameters).
                    Coloured by objective value when results have been entered.
        Right side : bar chart comparing maximin distance and L2 discrepancy
                     of the DoE design against a random baseline.

        Both canvases are updated by _refresh_doe_panel() when the DoE tab
        becomes active.
        """
        import matplotlib
        matplotlib.use("Agg")
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg

        panel = QWidget()
        panel_layout = QHBoxLayout(panel)
        panel_layout.setContentsMargins(4, 4, 4, 4)
        panel_layout.setSpacing(6)

        # ── Left: pairplot ────────────────────────────────────────────────
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(2)

        lbl_pair = QLabel("DoE Design Space")
        lbl_pair.setStyleSheet("color: #89b4fa; font-weight: bold; font-size: 11px;")
        left_layout.addWidget(lbl_pair)

        self._doe_pairplot_fig = Figure(facecolor="#1e1e2e", layout="constrained")
        self._doe_pairplot_canvas = FigureCanvasQTAgg(self._doe_pairplot_fig)
        self._doe_pairplot_canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        left_layout.addWidget(self._doe_pairplot_canvas, stretch=1)

        self._doe_pairplot_placeholder = QLabel(
            "Generate a DoE design in the 🧪 DoE tab\n"
            "to see the parameter space visualisation here."
        )
        self._doe_pairplot_placeholder.setAlignment(Qt.AlignCenter)
        self._doe_pairplot_placeholder.setStyleSheet(
            "color: #6c6f85; font-style: italic; font-size: 12px;"
        )
        left_layout.addWidget(self._doe_pairplot_placeholder)
        self._doe_pairplot_canvas.hide()

        panel_layout.addWidget(left, stretch=3)

        # ── Right: coverage metrics ───────────────────────────────────────
        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(2)

        lbl_cov = QLabel("📏  Coverage Metrics")
        lbl_cov.setStyleSheet("color: #89b4fa; font-weight: bold; font-size: 11px;")
        right_layout.addWidget(lbl_cov)

        self._doe_metrics_fig = Figure(facecolor="#1e1e2e", layout="constrained")
        self._doe_metrics_canvas = FigureCanvasQTAgg(self._doe_metrics_fig)
        self._doe_metrics_canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        right_layout.addWidget(self._doe_metrics_canvas, stretch=1)

        self._doe_metrics_placeholder = QLabel(
            "Coverage metrics appear\nafter DoE generation."
        )
        self._doe_metrics_placeholder.setAlignment(Qt.AlignCenter)
        self._doe_metrics_placeholder.setStyleSheet(
            "color: #6c6f85; font-style: italic; font-size: 12px;"
        )
        right_layout.addWidget(self._doe_metrics_placeholder)
        self._doe_metrics_canvas.hide()

        panel_layout.addWidget(right, stretch=2)
        return panel

    def _refresh_doe_panel(self) -> None:
        """
        Update the DoE centre panel with the current DoE pairplot and
        coverage metrics.  Called each time the 🧪 DoE tab becomes visible.
        """
        doe_df = getattr(self._doe_widget, '_doe_df', None)
        if doe_df is None or doe_df.empty:
            self._doe_pairplot_placeholder.show()
            self._doe_pairplot_canvas.hide()
            self._doe_metrics_placeholder.show()
            self._doe_metrics_canvas.hide()
            return

        numeric_cols = doe_df.select_dtypes(include='number').columns.tolist()
        if not numeric_cols:
            self._doe_pairplot_placeholder.show()
            self._doe_pairplot_canvas.hide()
            return

        import numpy as np
        import matplotlib.colors as mcolors
        import matplotlib.cm as cm
        from matplotlib.gridspec import GridSpec

        _BG   = "#1e1e2e"
        _FG   = "#cdd6f4"
        _GRID = "#313244"
        _BLUE = "#89b4fa"
        _GRN  = "#a6e3a1"
        _RED  = "#f38ba8"

        doe_state = (
            self._session_state.doe_state if self._session_state else None
        )
        obj_cols = getattr(self._doe_widget, '_obj_cols', [])

        # ── Colour by objective if results exist ──────────────────────────
        colours = [_BLUE] * len(doe_df)
        result_label = ""
        if doe_state and obj_cols and any(r is not None for r in doe_state.results):
            y_vals = [r[0] if r is not None else None for r in doe_state.results]
            numeric_y = [v for v in y_vals if v is not None]
            if numeric_y:
                vmin, vmax = min(numeric_y), max(numeric_y)
                norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
                cmap = cm.viridis
                colours = [
                    cmap(norm(v)) if v is not None else (0.35, 0.35, 0.35, 0.6)
                    for v in y_vals
                ]
                result_label = f"  (coloured by {obj_cols[0]})"

        # ── Pairplot ──────────────────────────────────────────────────────
        self._doe_pairplot_fig.clear()
        n_show = min(len(numeric_cols), 5)  # max 5 params to keep it readable
        cols = numeric_cols[:n_show]
        n = len(cols)

        if n == 1:
            ax = self._doe_pairplot_fig.add_subplot(111)
            ax.set_facecolor(_BG)
            for sp in ax.spines.values():
                sp.set_edgecolor(_GRID)
            ax.hist(doe_df[cols[0]].values, bins=min(12, len(doe_df)),
                    color=_BLUE, alpha=0.75, edgecolor=_BG)
            ax.set_xlabel(cols[0], color=_FG, fontsize=8)
            ax.tick_params(colors=_FG, labelsize=7)
            ax.set_title(f"Distribution — {cols[0]}", color=_FG, fontsize=9)
        else:
            gs = GridSpec(n, n, figure=self._doe_pairplot_fig,
                          hspace=0.06, wspace=0.06)
            for i in range(n):
                for j in range(n):
                    ax = self._doe_pairplot_fig.add_subplot(gs[i, j])
                    ax.set_facecolor(_BG)
                    for sp in ax.spines.values():
                        sp.set_edgecolor(_GRID)
                    ax.tick_params(colors=_FG, labelsize=5)
                    xi = doe_df[cols[i]].values
                    xj = doe_df[cols[j]].values
                    if i == j:
                        ax.hist(xi, bins=min(8, len(doe_df)),
                                color=_BLUE, alpha=0.7, edgecolor=_BG)
                    elif i > j:
                        ax.scatter(xj, xi, c=colours,
                                   s=15, alpha=0.85, linewidths=0)
                    else:
                        ax.set_visible(False)
                    if i == n - 1:
                        ax.set_xlabel(cols[j], color=_FG, fontsize=6)
                    else:
                        ax.set_xticklabels([])
                    if j == 0:
                        ax.set_ylabel(cols[i], color=_FG, fontsize=6)
                    else:
                        ax.set_yticklabels([])

        hidden_note = (
            f"  (+{len(numeric_cols) - n_show} more)"
            if len(numeric_cols) > n_show else ""
        )
        self._doe_pairplot_fig.suptitle(
            f"DoE Pairplot  ({len(doe_df)} points{result_label}{hidden_note})",
            color=_FG, fontsize=9,
        )
        self._doe_pairplot_fig.patch.set_facecolor(_BG)
        self._doe_pairplot_canvas.draw_idle()
        self._doe_pairplot_placeholder.hide()
        self._doe_pairplot_canvas.show()

        # ── Coverage metrics ──────────────────────────────────────────────
        if doe_state is not None:
            try:
                from doe_math import coverage_metrics
                metrics = coverage_metrics(doe_df)
                mm    = metrics.get("maximin_distance") or 0.0
                discr = metrics.get("discrepancy")     or 0.0
                ref_mm = metrics.get("random_maximin_ref") or 0.0
                ref_d  = metrics.get("random_discr_ref")  or 0.0

                self._doe_metrics_fig.clear()
                axes = self._doe_metrics_fig.subplots(2, 1)
                for ax in axes:
                    ax.set_facecolor(_BG)
                    for sp in ax.spines.values():
                        sp.set_edgecolor(_GRID)
                    ax.tick_params(colors=_FG, labelsize=7)

                # Maximin — higher is better
                axes[0].bar(["DoE", "Random"], [mm, ref_mm],
                            color=[_GRN, _RED], alpha=0.85, edgecolor=_BG)
                axes[0].set_title("Maximin Distance  (↑ better)",
                                  color=_FG, fontsize=8)
                for v, x in zip([mm, ref_mm], [0, 1]):
                    axes[0].text(x, v + max(mm, ref_mm) * 0.04,
                                 f"{v:.4f}", ha="center", va="bottom",
                                 color=_FG, fontsize=7)

                # Discrepancy — lower is better
                axes[1].bar(["DoE", "Random"], [discr, ref_d],
                            color=[_GRN, _RED], alpha=0.85, edgecolor=_BG)
                axes[1].set_title("L2 Discrepancy  (↓ better)",
                                  color=_FG, fontsize=8)
                for v, x in zip([discr, ref_d], [0, 1]):
                    axes[1].text(x, v + max(discr, ref_d) * 0.04,
                                 f"{v:.4f}", ha="center", va="bottom",
                                 color=_FG, fontsize=7)

                self._doe_metrics_fig.patch.set_facecolor(_BG)
                self._doe_metrics_canvas.draw_idle()
                self._doe_metrics_placeholder.hide()
                self._doe_metrics_canvas.show()
            except Exception:
                pass

    # ══════════════════════════════════════════════════════════════════════
    # Status bar
    # ══════════════════════════════════════════════════════════════════════

    def _build_status_bar(self) -> None:
        sb = self.statusBar()
        self._status_trials = QLabel("Trials: 0")
        self._status_best   = QLabel("Best: —")
        self._status_text   = QLabel("Status: Ready")
        for lbl in (self._status_trials, self._status_best, self._status_text):
            sb.addWidget(lbl)
            sb.addWidget(self._make_separator())

        # ── Repository credit (right-aligned permanent widget) ─────────────
        _credit = QLabel(
            '<a href="https://github.com/SimonSmith95/LabOpt" '
            'style="color:#585b70; font-size:11px; text-decoration:none;">'
            "github.com/SimonSmith95/LabOpt</a>"
        )
        _credit.setOpenExternalLinks(True)
        _credit.setContentsMargins(0, 0, 8, 0)
        sb.addPermanentWidget(_credit)

    @staticmethod
    def _make_separator() -> QFrame:
        sep = QFrame()
        sep.setFrameShape(QFrame.VLine)
        sep.setFrameShadow(QFrame.Sunken)
        return sep

    # ══════════════════════════════════════════════════════════════════════
    # CSV loading
    # ══════════════════════════════════════════════════════════════════════

    def _action_load_csv(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Open Experiment Data File", "",
            "Data files (*.csv *.xlsx *.xls);;"
            "CSV files (*.csv);;"
            "Excel files (*.xlsx *.xls)"
        )
        if not path:
            return

        # For Excel workbooks with multiple sheets, ask the user which one to load.
        sheet_name: Optional[str] = None
        _ext = os.path.splitext(path)[1].lower()
        if _ext in (".xlsx", ".xls"):
            _sheets = get_excel_sheet_names(path)
            if len(_sheets) > 1:
                sheet_name = self._pick_excel_sheet(path, _sheets)
                if sheet_name is None:
                    return   # user cancelled the sheet picker

        self._do_load_csv(path, sheet_name=sheet_name)

    def _pick_excel_sheet(self, path: str, sheets: List[str]) -> Optional[str]:
        """
        Show a simple selection dialog when an Excel workbook has multiple sheets.

        Returns the chosen sheet name, or None if the user cancelled.
        """
        from PySide6.QtWidgets import QInputDialog
        filename = os.path.basename(path)
        sheet, ok = QInputDialog.getItem(
            self,
            "Select Worksheet",
            f"'{filename}' contains {len(sheets)} sheets.\n"
            "Select the sheet that contains your experiment data:",
            sheets,
            0,       # pre-select the first sheet
            False,   # not user-editable (must choose from list)
        )
        return sheet if ok else None

    def _action_define_study_manually(self) -> None:
        """
        Open the StudyDefinitionDialog so the user can define parameters,
        objectives and context variables without a pre-existing CSV.

        On accept, an empty DataFrame (headers only, 0 rows) is created and
        used as if it were a loaded CSV.  The user can then click
        'Apply Objectives →' to create the session and move to the DoE tab.
        """
        from study_definition_dialog import StudyDefinitionDialog
        dlg = StudyDefinitionDialog(parent=self)
        if dlg.exec() != QDialog.Accepted:
            return

        df  = dlg.empty_dataframe    # headers only, 0 rows
        cfg = dlg.study_config

        # Use the DataFrame exactly as if it had been loaded from a CSV
        self._df      = df
        self._csv_path = ""   # no actual file on disk
        self._csv_path_label.setText("  Study defined manually (no CSV)")

        # Build the objectives selector from the empty DataFrame
        self._populate_objectives_selector(df)

        # Auto-check objective columns with their saved directions
        obj_map = {o.column_name: o.direction for o in cfg.objectives}
        for col, cb, dir_combo in self._obj_col_rows:
            if col in obj_map:
                cb.setChecked(True)
                dir_combo.setCurrentText(obj_map[col])

        # Auto-check context variable columns
        ctx_set = {cv.column_name for cv in cfg.context_variables}
        for col, ctx_cb in self._ctx_col_checkboxes:
            if col in ctx_set:
                ctx_cb.setChecked(True)

        self._set_status(
            "Study defined manually — click 'Apply Objectives →' to continue, "
            "then use the 🧪 DoE tab to generate experiment points."
        )

    def _action_reload_csv(self) -> None:
        if self._csv_path:
            self._do_load_csv(self._csv_path)
        elif self._session_state and self._session_state.csv_path:
            self._do_load_csv(self._session_state.csv_path)

    def _do_load_csv(self, path: str, sheet_name: Optional[str] = None) -> None:
        try:
            df = load_csv(path, sheet_name=sheet_name)
        except ValueError as exc:
            _log.error("CSV load failed: %s  (%s)", path, exc)
            QMessageBox.critical(self, "CSV Error", str(exc))
            return
        _log.info("CSV loaded: %s  (%d rows × %d cols)", path, len(df), len(df.columns))
        self._df     = df
        self._df_raw = df.copy()   # Data Workshop raw reference
        self._csv_path = path
        if self._session_state:
            self._session_state.csv_path = path
        self._csv_path_label.setText(f"  {os.path.basename(path)}")
        self._populate_objectives_selector(df)

        # Update Data Workshop controls
        if self._data_workshop is not None:
            self._data_workshop.set_file_path(path)
            self._data_workshop.set_edit_log_count(
                len(self._edit_log),
                [f"{op.op}: {op.params}" for op in self._edit_log.ops],
            )

        self._set_status("CSV loaded")

    def _populate_objectives_selector(self, df: pd.DataFrame) -> None:
        # Clear existing objective widgets
        while self._obj_inner_layout.count():
            item = self._obj_inner_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        self._obj_col_rows = []

        self._obj_inner_layout.addWidget(QLabel("Select result column(s):"))

        for col in df.columns:
            row_w = QWidget()
            row_l = QHBoxLayout(row_w)
            row_l.setContentsMargins(0, 0, 0, 0)

            cb = QCheckBox(col)
            dir_combo = QComboBox()
            dir_combo.addItems(["minimize", "maximize"])
            dir_combo.setFixedWidth(96)
            dir_combo.hide()
            cb.toggled.connect(lambda checked, c=dir_combo: c.setVisible(checked))

            row_l.addWidget(cb)
            row_l.addWidget(dir_combo)
            self._obj_inner_layout.addWidget(row_w)
            self._obj_col_rows.append((col, cb, dir_combo))

        # ── Context Variables section ─────────────────────────────────────
        self._ctx_col_checkboxes = []
        ctx_header = QLabel("Context variables (uncontrollable conditions):")
        ctx_header.setToolTip(
            "Mark columns that are measured environmental conditions you cannot\n"
            "control (e.g. temperature, ambient_pressure, batch_age).\n"
            "The surrogate will learn from them without suggesting their values."
        )
        ctx_header.setStyleSheet("color: #a6e3a1; font-size: 11px;")
        self._obj_inner_layout.addWidget(ctx_header)

        for col in df.columns:
            ctx_cb = QCheckBox(col)
            ctx_cb.setStyleSheet("color: #a6e3a1;")
            ctx_cb.setToolTip(
                f"Mark '{col}' as a context variable.\n"
                "It will be excluded from the parameter search space and treated\n"
                "as an environmental condition the surrogate can learn from."
            )
            self._obj_inner_layout.addWidget(ctx_cb)
            self._ctx_col_checkboxes.append((col, ctx_cb))

        # ── Replicate aggregation controls (Feature 8) ────────────────────
        repl_row = QWidget()
        repl_layout = QHBoxLayout(repl_row)
        repl_layout.setContentsMargins(0, 4, 0, 2)
        repl_layout.setSpacing(6)

        self._repl_cb = QCheckBox("Aggregate replicates")
        self._repl_cb.setToolTip(
            "When enabled, rows with numeric parameter values that agree within\n"
            "the ±tolerance are treated as replicate measurements of the same\n"
            "experiment. Their objective values are averaged, and an n_replicates\n"
            "column is added to the All Trials table.\n\n"
            "Categorical/string parameters must always match exactly.\n"
            "Tolerance is in the same units as your parameter columns.\n"
            "  1e-6 = exact-match only (default)\n"
            "  0.5  = merge rows within ±0.5 of each numeric param\n"
            "  5    = merge rows within ±5 (e.g. temperatures in K)"
        )
        repl_layout.addWidget(self._repl_cb)
        repl_layout.addWidget(QLabel("  ±"))

        self._repl_tol_le = QLineEdit("1e-6")
        self._repl_tol_le.setFixedWidth(80)
        self._repl_tol_le.setEnabled(False)
        self._repl_tol_le.setPlaceholderText("1e-6")
        self._repl_tol_le.setToolTip("Absolute ±tolerance for numeric parameters.")
        repl_layout.addWidget(self._repl_tol_le)
        repl_layout.addStretch()

        # Enable the tolerance field only when the checkbox is on
        self._repl_cb.toggled.connect(self._repl_tol_le.setEnabled)
        self._obj_inner_layout.addWidget(repl_row)

        apply_btn = QPushButton("Apply Objectives →")
        apply_btn.clicked.connect(self._action_apply_objectives)
        self._obj_inner_layout.addWidget(apply_btn)

        constraint_btn = QPushButton("Constraints…")
        constraint_btn.setToolTip(
            "Define rules that constrain how parameter values relate to each other.\n"
            "Examples:\n"
            "  • a + b + c = 1  (compositional fractions must sum to 1)\n"
            "  • temp * time ≤ 50000  (processing budget)"
        )
        constraint_btn.clicked.connect(self._action_open_constraints)
        self._obj_inner_layout.addWidget(constraint_btn)

        obj_boundary_btn = QPushButton("🚧  Objective Boundaries…")
        obj_boundary_btn.setToolTip(
            "Define hard feasibility limits on measured output columns.\n"
            "Example: purity >= 95.0\n\n"
            "Unlike objectives, boundaries are pass/fail gates — the surrogate\n"
            "learns to avoid parameter regions that historically violated them.\n"
            "All data is kept; violations guide learning, not deletion."
        )
        obj_boundary_btn.clicked.connect(self._action_open_obj_boundaries)
        self._obj_inner_layout.addWidget(obj_boundary_btn)

    # ══════════════════════════════════════════════════════════════════════
    # Apply objectives → build param cards + study
    # ══════════════════════════════════════════════════════════════════════

    def _action_apply_objectives(self) -> None:
        if self._df is None:
            QMessageBox.warning(self, "No CSV", "Load a CSV file first.")
            return

        selected = [
            (col, combo.currentText())
            for col, cb, combo in self._obj_col_rows
            if cb.isChecked()
        ]
        if not selected:
            QMessageBox.warning(
                self, "No Objectives", "Select at least one result column."
            )
            return

        objectives = [ObjectiveConfig(col, direction) for col, direction in selected]
        result_cols = [o.column_name for o in objectives]

        # Collect context variable columns (checked green checkboxes)
        # Validate mutual exclusivity with objectives
        obj_col_set = set(result_cols)
        from parameter_config import ContextConfig
        ctx_configs = []
        ctx_col_names = []
        for col, ctx_cb in self._ctx_col_checkboxes:
            if ctx_cb.isChecked():
                if col in obj_col_set:
                    QMessageBox.warning(
                        self, "Column Conflict",
                        f"Column '{col}' cannot be both an objective and a context variable.\n"
                        "Please uncheck it from one of the two sections."
                    )
                    return
                ctx_configs.append(ContextConfig(column_name=col))
                ctx_col_names.append(col)

        # Auto-detect parameter types and ranges from the CSV.
        # If param cards already exist (the user is re-applying after manually
        # changing types or disabling columns), preserve those manual overrides
        # rather than re-detecting everything from scratch.
        auto_params = extract_param_defaults(self._df, result_cols, context_columns=ctx_col_names)

        if self._param_cards:
            # Build a lookup of current param card configurations keyed by column name.
            # These reflect any manual type changes (e.g. CATEGORICAL → INT) or
            # disabled columns the user made since the last Apply.
            existing_configs = {
                c.get_config().name: c.get_config()
                for c in self._param_cards
            }
            params = []
            for auto_p in auto_params:
                if auto_p.name in existing_configs:
                    # Preserve the user's manual settings entirely.
                    # This means type overrides, dead regions, enabled state, etc.
                    # are all kept across Apply Objectives clicks.
                    params.append(existing_configs[auto_p.name])
                else:
                    # New column that wasn't a param before → use auto-detected config.
                    params.append(auto_p)
        else:
            # First Apply — use purely auto-detected configs.
            params = auto_params

        config = StudyConfig(
            parameters=params,
            objectives=objectives,
            constraints=list(self._constraints),
            context_variables=ctx_configs,
            # Preserve any objective boundaries and boundary variables that were
            # defined before this Apply click — without this they would be silently
            # wiped from the saved session config every time Apply is pressed.
            objective_boundaries=list(self._objective_boundaries),
            boundary_variables=list(self._boundary_variables),
            batch_size=self._batch_size_spin.value(),
            n_batches=self._n_batches_spin.value(),
            sampler_name=self._sampler_combo.currentText(),
        )

        # Rebuild the Current Conditions spinboxes for any context variables
        self._rebuild_context_conditions_ui(ctx_configs)

        # Create a new session if one doesn't exist yet
        if self._session_state is None:
            session_dir = (
                self._pending_session_dir
                or (os.path.dirname(self._csv_path) if self._csv_path else "")
                or os.path.join(os.path.expanduser("~"), "labopt_sessions")
            )
            self._session_state = SessionManager.create_new_session(
                config, self._csv_path or "", session_dir,
                project_name=self._pending_project_name,
                owner=self._pending_owner,
                description=self._pending_description,
            )
            # Clear consumed identity fields
            self._pending_project_name = ""
            self._pending_owner = ""
            self._pending_description = ""
            self._pending_session_dir = ""
            self._update_window_title()

        self._session_state.study_config = config
        # Persist the updated config (including constraints) immediately so it
        # survives a restart even if the user never runs a batch.
        SessionManager.save(self._session_state)

        # Build / reload the Optuna study
        self._study = build_study(
            config,
            self._session_state.storage_path,
            self._session_state.study_name,
        )

        # ── Detect distribution-kind conflicts ─────────────────────────────
        # If a parameter's type was changed (e.g. CATEGORICAL → INT) the old
        # Optuna study in the SQLite DB will have trials with the old distribution
        # type.  Calling study.ask() with the new distribution would raise
        # "Cannot set different distribution kind to the same parameter name."
        # Detect this and rebuild the study from scratch so the CSV historical
        # data is reloaded with the correct distributions.
        from optuna_builder import build_distributions as _build_dists
        _new_dists = _build_dists(config)
        _has_dist_conflict = any(
            type(_old_d) != type(_new_dists[_pname])
            for _t in self._study.trials
            for _pname, _old_d in _t.distributions.items()
            if _pname in _new_dists
        )
        if _has_dist_conflict:
            _log.info(
                "Distribution-kind conflict detected after type change — "
                "rebuilding study from scratch so the new parameter types apply cleanly."
            )
            self._study = rebuild_study_without_trials(
                config,
                self._session_state.storage_path,
                self._session_state.study_name,
                [],   # empty — CSV historical data is reloaded below
            )

        # ── Replicate aggregation (Feature 8) ─────────────────────────────
        repl_enabled = (
            self._repl_cb is not None and self._repl_cb.isChecked()
        )
        repl_tol = 1e-6
        if repl_enabled and self._repl_tol_le is not None:
            try:
                repl_tol = float(self._repl_tol_le.text())
            except ValueError:
                repl_tol = 1e-6

        # Persist replicate settings to config so they survive session save/load
        config.replicate_aggregation = repl_enabled
        config.replicate_tolerance   = repl_tol
        self._session_state.study_config = config
        SessionManager.save(self._session_state)

        # Build the loading DataFrame (aggregated or raw)
        param_col_names = [p.name for p in params if p.enabled]
        obj_col_names   = [o.column_name for o in objectives]
        n_raw = len(self._df)

        if repl_enabled and repl_tol > 0:
            df_to_load = aggregate_replicates(
                self._df, param_col_names, obj_col_names, tolerance=repl_tol
            )
        else:
            df_to_load = self._df.copy()
            df_to_load["n_replicates"] = 1

        n_agg = len(df_to_load)

        # Seed historical trials from (potentially aggregated) DataFrame.
        # Collect per-row skip reasons so the user can understand why rows
        # were not loaded (missing objective, missing parameter, duplicate).
        self._last_skip_log.clear()
        trial_dicts = load_trials_from_csv(
            df_to_load, config, skip_log=self._last_skip_log
        )

        # Inject n_replicates into each trial dict's user_attrs so the
        # All Trials table can display it.  The injection aligns trial_dicts
        # with the valid rows from df_to_load (same filter as load_trials_from_csv).
        if "n_replicates" in df_to_load.columns:
            param_names_enabled = [p.name for p in config.parameters if p.enabled]
            filtered_rep_counts: list[int] = []
            for _, row in df_to_load.iterrows():
                if any(pd.isna(row.get(c)) for c in obj_col_names):
                    continue
                row_params = {
                    name: row[name]
                    for name in param_names_enabled
                    if name in row.index and not pd.isna(row[name])
                }
                if len(row_params) < len([n for n in param_names_enabled if n in row.index]):
                    continue
                try:
                    filtered_rep_counts.append(int(row["n_replicates"]))
                except (TypeError, ValueError):
                    filtered_rep_counts.append(1)
            for i, td in enumerate(trial_dicts):
                n_rep = filtered_rep_counts[i] if i < len(filtered_rep_counts) else 1
                td.setdefault("user_attrs", {})["n_replicates"] = n_rep

        added, skipped = load_historical_trials(self._study, trial_dicts, config)
        _log.info(
            "Objectives applied: %s | sampler=%s | %d params | %d trials loaded (%d skipped)",
            [o.column_name for o in objectives],
            config.sampler_name,
            len([p for p in params if p.enabled]),
            added, skipped,
        )

        # Build parameter cards
        self._build_param_cards(params)
        self._ask_btn.setEnabled(True)
        self._update_warnings()
        self._refresh_results_tables()
        self._update_status_bar()
        self._refresh_recent_menu()
        self._refresh_design_space()   # show historical data, no suggestions yet
        self._update_main_val_checkbox()  # enable if ≥ 30 unique rows

        # Refresh DoE widget with new session + study
        self._doe_widget.refresh(self._session_state, self._study)

        # Refresh Benchmark + Sampler Compare tabs with the new study
        self._design_space_panel.set_study(self._study, config)

        # ── Status message with skip breakdown ────────────────────────────
        # Build a brief human-readable summary of why rows were skipped.
        skip_summary = ""
        if self._last_skip_log:
            from collections import Counter as _Counter
            counts = _Counter(e["reason"] for e in self._last_skip_log)
            parts = [f"{n} {r.lower()}" for r, n in sorted(counts.items())]
            skip_summary = "  (" + ", ".join(parts) + ")"
            # Log full details for the developer / power user
            for entry in self._last_skip_log:
                _log.debug(
                    "Row %d skipped — %s: %s",
                    entry["row"], entry["reason"], entry["detail"],
                )

        if repl_enabled and n_agg < n_raw:
            self._set_status(
                f"Ready — {n_agg} aggregated trials loaded from {n_raw} rows "
                f"(tolerance ±{repl_tol}), {skipped} skipped{skip_summary}."
            )
        else:
            self._set_status(
                f"Ready — {added} historical trials loaded, "
                f"{skipped} skipped{skip_summary}."
            )

        # If rows were skipped, offer to show the detail report
        if self._last_skip_log and skipped > 0:
            self._status_text.setToolTip(
                f"{skipped} row(s) from your file were not loaded as historical trials.\n"
                + skip_summary.strip(" ()")
                + "\n\nCommon causes:\n"
                "  - Rows without a result value yet (planned experiments)\n"
                "  - Rows with a blank parameter column\n"
                "  - Duplicate parameter combinations (only first loaded)\n\n"
                "Click 'Data Loading Report…' in the status bar for row-by-row details."
            )
        else:
            self._status_text.setToolTip("")

        # ── Dataset Health: run analysis and show the panel ───────────────
        # Runs after all study/session state is set so obj/param names are
        # available. Switches Analysis tab to "Dataset Health" inner tab.
        try:
            from dataset_health import analyze_dataset as _analyze_ds
            _health_report = _analyze_ds(self._df, obj_col_names, param_col_names)
            self._health_widget.update(_health_report)
        except Exception:
            self._health_widget.update(None)
        self._left_tabs.setCurrentIndex(1)         # Analysis tab
        self._analysis_tabs.setCurrentIndex(0)     # Dataset Health inner tab

    # ══════════════════════════════════════════════════════════════════════
    # Constraint editor
    # ══════════════════════════════════════════════════════════════════════

    def _action_open_constraints(self) -> None:
        """Open the ConstraintDialog so the user can add / edit / remove rules."""
        # Build the list of available parameter names from the current CSV
        # (all non-objective columns).
        param_names: List[str] = []
        if self._df is not None and self._session_state is not None:
            result_cols = {o.column_name for o in self._session_state.study_config.objectives}
            param_names = [c for c in self._df.columns if c not in result_cols]
        elif self._df is not None:
            param_names = list(self._df.columns)

        dlg = ConstraintDialog(
            constraints=list(self._constraints),
            param_names=param_names,
            parent=self,
        )
        if dlg.exec() == QDialog.Accepted:
            self._constraints = dlg.constraints
            # Persist immediately so constraints survive a restart without needing
            # the user to click "Apply Objectives" again.
            if self._session_state:
                self._session_state.study_config.constraints = list(self._constraints)
                SessionManager.save(self._session_state)
            n = len(self._constraints)
            self._set_status(
                f"{n} constraint(s) defined. "
                "Click 'Apply Objectives' to rebuild the study with these constraints."
            )

    def _action_open_obj_boundaries(self) -> None:
        """Open ObjectiveBoundaryDialog to manage feasibility gates on measured outputs."""
        import ast as _ast
        all_result_cols: List[str] = []
        if self._df is not None and self._session_state is not None:
            # Include ALL non-objective columns so users can define boundaries
            # on measurement/calculation columns — including disabled parameter
            # columns and any other derived values in the CSV.
            obj_col_set = {o.column_name for o in self._session_state.study_config.objectives}
            all_result_cols = [c for c in self._df.columns if c not in obj_col_set]
        elif self._df is not None:
            all_result_cols = list(self._df.columns)

        dlg = ObjectiveBoundaryDialog(
            column_names=all_result_cols,
            boundaries=list(self._objective_boundaries),
            parent=self,
        )
        if dlg.exec() == QDialog.Accepted:
            self._objective_boundaries = dlg.boundaries
            referenced: set = set()
            for b in self._objective_boundaries:
                try:
                    tree = _ast.parse(b.expression.strip(), mode="eval")
                    for node in _ast.walk(tree):
                        if isinstance(node, _ast.Name):
                            referenced.add(node.id)
                except SyntaxError:
                    pass
            self._boundary_variables = [
                BoundaryVariableConfig(col) for col in referenced
                if col in all_result_cols
            ]
            if self._session_state:
                self._session_state.study_config.objective_boundaries = list(self._objective_boundaries)
                self._session_state.study_config.boundary_variables   = list(self._boundary_variables)
                SessionManager.save(self._session_state)
            n = len(self._objective_boundaries)
            cols_str = ", ".join(bv.column_name for bv in self._boundary_variables)
            self._set_status(
                f"{n} objective boundary condition(s) defined"
                + (f" — measuring: {cols_str}" if cols_str else "")
                + ". Click 'Apply Objectives' to activate."
            )

    # ══════════════════════════════════════════════════════════════════════
    # Parameter cards
    # ══════════════════════════════════════════════════════════════════════

    def _rebuild_context_conditions_ui(self, ctx_configs: list) -> None:
        """
        Create or update the "🌡 Current Conditions" group box in the Settings
        scrollable area.  Called by _action_apply_objectives whenever the set
        of context variables changes.

        If no context variables are defined the group is hidden.
        """
        # Remove the old group box from the layout if it exists
        if self._ctx_conditions_group is not None:
            self._ctx_conditions_group.hide()
            self._ctx_conditions_group.deleteLater()
            self._ctx_conditions_group = None
        self._context_spinboxes.clear()

        if not ctx_configs:
            return   # no context variables — nothing to show

        # Build the group box
        from parameter_config import ContextConfig
        grp = QGroupBox("Current Conditions")
        grp.setToolTip(
            "Enter expected environmental conditions for the NEXT batch of experiments.\n"
            "These values are used to condition the surrogate suggestions.\n"
            "You can correct them per-trial in the Batch Results Dialog if\n"
            "actual conditions differed from planned."
        )
        grp_layout = QVBoxLayout(grp)

        help_lbl = QLabel(
            "<i>Enter expected conditions before asking for the next batch.<br>"
            "Correct per-trial in the results dialog if conditions differed.</i>"
        )
        help_lbl.setWordWrap(True)
        help_lbl.setTextFormat(Qt.TextFormat.RichText)
        help_lbl.setStyleSheet("color: #a6e3a1; font-size: 11px;")
        grp_layout.addWidget(help_lbl)

        # One spinbox per context variable, pre-filled with historical mean
        ctx_defaults: dict = {}
        if self._df is not None:
            col_names = [c.column_name for c in ctx_configs]
            for d in infer_context_defaults(self._df, col_names):
                ctx_defaults[d["column_name"]] = d["mean"]

        form = QFormLayout()
        form.setSpacing(4)
        for cv in ctx_configs:
            spin = QDoubleSpinBox()
            spin.setRange(-1e9, 1e9)
            spin.setDecimals(4)
            spin.setSingleStep(1.0)
            default = ctx_defaults.get(cv.column_name, 0.0)
            spin.setValue(default)
            spin.setToolTip(
                f"Planned value of '{cv.column_name}' for the next experiments.\n"
                f"Historical mean: {default:.4g}"
            )
            label_text = cv.description if cv.description else cv.column_name
            form.addRow(f"{label_text}:", spin)
            self._context_spinboxes[cv.column_name] = spin

        grp_layout.addLayout(form)
        self._ctx_conditions_group = grp

        # Insert just before the warning label in the scrollable vbox.
        # The scrollable content widget's layout is the one inside _settings_scroll.
        # We find it via the warning label's parent layout.
        vbox = self._warning_label.parent().layout()
        if vbox is not None:
            # Find the index of the warning label so we can insert before it
            warn_idx = -1
            for i in range(vbox.count()):
                if vbox.itemAt(i) and vbox.itemAt(i).widget() is self._warning_label:
                    warn_idx = i
                    break
            if warn_idx >= 0:
                vbox.insertWidget(warn_idx, grp)
            else:
                vbox.addWidget(grp)
        grp.show()

    def _build_param_cards(self, params: List[ParameterConfig]) -> None:
        self._placeholder_lbl.hide()

        for card in self._param_cards:
            card.deleteLater()
        self._param_cards.clear()

        for param in params:
            card = ParamCardWidget(param, self._cards_container)
            card.config_changed.connect(self._update_warnings)
            self._cards_layout.addWidget(card)
            self._param_cards.append(card)

    # ══════════════════════════════════════════════════════════════════════
    # Phase 10 — Warning system
    # ══════════════════════════════════════════════════════════════════════

    def _update_warnings(self) -> None:
        n_enabled = sum(1 for c in self._param_cards if c.get_config().enabled)
        # Count only COMPLETE trials — FAILED trials (created by the constraint-correct
        # tell_batch path) are excluded from surrogate training and must not inflate
        # the data-sufficiency count shown in warnings.
        n_trials = (
            sum(
                1 for t in self._study.trials
                if t.state == optuna.trial.TrialState.COMPLETE
            )
            if self._study else 0
        )
        sampler    = self._sampler_combo.currentText()
        batch_size = self._batch_size_spin.value()

        warnings: List[str] = []

        if sampler == "TPE" and n_enabled > TPE_PARAM_WARNING_THRESHOLD:
            warnings.append(
                f"TPE may struggle with {n_enabled} parameters "
                f"(recommended ≤ {TPE_PARAM_WARNING_THRESHOLD}). "
                "Consider switching to NSGAII or reducing parameters."
            )
        if n_enabled > 0 and n_trials < MIN_TRIALS_PER_PARAM_RATIO * n_enabled:
            warnings.append(
                f"Only {n_trials} historical trials for {n_enabled} parameters. "
                "Initial suggestions may be poor — add more data first."
            )
        if sampler == "TPE" and n_trials > 0 and batch_size > n_trials:
            warnings.append(
                f"Batch size ({batch_size}) exceeds historical trial count ({n_trials}). "
                "TPE batch quality degrades without sufficient prior data."
            )

        # GP performance warning: O(n³) cost becomes significant above ~200 trials
        if sampler == "GP" and self._study:
            n_completed = sum(
                1 for t in self._study.trials
                if t.state == optuna.trial.TrialState.COMPLETE
            )
            if n_completed > 200:
                warnings.append(
                    f"GP may be slow for {n_completed} completed trials (> 200). "
                    "Consider switching to TPE for faster suggestions."
                )

        if warnings:
            self._warning_label.setText("\n\n".join(warnings))
            self._warning_label.show()
        else:
            self._warning_label.hide()

        self._batches_done_label.setText(
            f"{self._batches_done} / {self._n_batches_spin.value()}"
        )

    # ══════════════════════════════════════════════════════════════════════
    # Ask next batch
    # ══════════════════════════════════════════════════════════════════════

    def _action_ask_next_batch(self) -> None:
        if self._study is None or self._session_state is None:
            QMessageBox.warning(
                self, "No Session", "Load a CSV and apply objectives first."
            )
            return

        # Warn confirmation
        if self._warning_label.isVisible():
            reply = QMessageBox.question(
                self,
                "Warnings Active",
                f"There are active warnings:\n\n{self._warning_label.text()}\n\n"
                "Proceed anyway?",
                QMessageBox.Yes | QMessageBox.No,
            )
            if reply != QMessageBox.Yes:
                return

        self._sync_config_from_ui()

        config = self._session_state.study_config
        self._worker = OptimizationWorker(
            self._study, config, SessionManager, self._session_state, parent=self
        )
        self._worker.batch_ready.connect(self._on_batch_ready)
        self._worker.batch_complete.connect(self._on_batch_complete)
        self._worker.optimization_done.connect(self._on_optimization_done)
        self._worker.error.connect(self._on_worker_error)

        # Collect planned context values from the Current Conditions spinboxes
        if self._context_spinboxes:
            self._planned_context = {
                col: spin.value()
                for col, spin in self._context_spinboxes.items()
            }
            self._worker.planned_context = self._planned_context
            # Persist planned context in session state for resume support
            if self._session_state:
                self._session_state.pending_planned_context = self._planned_context
                SessionManager.save(self._session_state)
        else:
            self._planned_context = None
            self._worker.planned_context = None

        _log.info(
            "Asking batch: size=%d  sampler=%s  batches_done=%d",
            config.batch_size, config.sampler_name, self._batches_done,
        )
        self._ask_btn.setEnabled(False)
        self._pause_btn.setEnabled(True)
        self._set_status("Asking batch…")
        self._worker.start()

    def _sync_config_from_ui(self) -> None:
        if not self._session_state:
            return
        cfg = self._session_state.study_config
        cfg.batch_size   = self._batch_size_spin.value()
        cfg.n_batches    = self._n_batches_spin.value()
        cfg.sampler_name = self._sampler_combo.currentText()
        cfg.parameters   = [c.get_config() for c in self._param_cards]
        # Auto-stop settings (Feature 12)
        cfg.auto_stop                = self._auto_stop_cb.isChecked()
        cfg.auto_stop_min_improvement = self._as_improve_spin.value() / 100.0
        cfg.auto_stop_n_batches      = self._as_nbatches_spin.value()

    # ── Worker callbacks ───────────────────────────────────────────────────

    def _on_batch_ready(self, param_dicts: list) -> None:
        if not self._session_state or not self._session_state.pending_batch:
            return

        # Overlay the suggested points on the design space BEFORE opening the dialog
        # so the user can switch to the Design Space tab to review placement
        suggestions = [item["params"] for item in self._session_state.pending_batch]
        self._refresh_design_space(suggestions=suggestions)

        from optuna.trial import TrialState as _TS
        _existing = [
            {"number": t.number, **t.params}
            for t in self._study.trials if t.state == _TS.COMPLETE
        ]
        # Compute surrogate predictions for each suggestion so the dialog
        # can show the expected value alongside the actual input field.
        try:
            _predictions = predict_batch(
                self._study,
                self._session_state.study_config,
                suggestions,
            )
        except Exception:
            _predictions = None
        dlg = BatchResultsDialog(
            self._session_state.pending_batch,
            self._session_state.study_config.objectives,
            self._session_state,
            parent=self,
            existing_trials=_existing,
            study=self._study,
            predictions=_predictions,
            planned_context=self._planned_context,
        )
        self._active_batch_dlg = dlg   # keep ref so _on_results_submitted can call get_context_corrections()
        dlg.results_submitted.connect(self._on_results_submitted)
        if dlg.exec() != QDialog.Accepted:
            # User closed/cancelled the dialog without submitting results.
            # The pending batch was already saved to disk by the worker
            # (mark_batch_pending was called before batch_ready was emitted).
            # We must unblock the worker so it can exit cleanly, but we do NOT
            # re-enable "Ask Next Batch" — there are still WAITING trials in
            # Optuna.  Instead we put the UI into the "pending" state so the
            # user can enter results later via the toolbar button.
            if self._worker:
                self._worker.cancel_results()   # unblocks the worker thread
            self._ask_btn.setEnabled(False)
            self._pause_btn.setEnabled(False)
            # _on_optimization_done will fire next (worker exits); it will
            # detect the pending batch and skip the "All done!" message.
            # Pre-emptively update the UI so it is correct even before that signal.
            self._update_pending_btn_state()
            n_pending = (len(self._session_state.pending_batch)
                         if self._session_state and self._session_state.pending_batch
                         else 0)
            self._resume_label.setText(
                f"<b>{n_pending}</b> pending trial(s) awaiting lab results.\n"
                "Click <b>Enter Pending Results…</b> in the toolbar when you "
                "have your measurements."
            )
            self._resume_banner.show()
            self._set_status(
                "Results not entered — use '📋 Enter Pending Results…' when ready."
            )

    def _on_results_submitted(self, results: list) -> None:
        # Append actual compositions + results to the CSV before telling Optuna
        self._append_results_to_csv(results)
        if self._worker:
            # Collect context corrections (actual conditions) from the dialog
            # and pass them to the worker before unblocking it.
            if self._active_batch_dlg is not None:
                try:
                    ctx_corrections = self._active_batch_dlg.get_context_corrections()
                    self._worker.pending_context_values = ctx_corrections
                except Exception:
                    self._worker.pending_context_values = None
                # Collect boundary variable measurements (feasibility gates)
                try:
                    bnd_values = self._active_batch_dlg.get_boundary_values()
                    self._worker.pending_boundary_values = bnd_values
                except Exception:
                    self._worker.pending_boundary_values = None
            self._worker.submit_results(results)
        self._active_batch_dlg = None
        self._update_pending_btn_state()
        self._set_status("Submitting results…")

    def _on_batch_complete(self, done: int, total: int) -> None:
        _log.info("Batch %d/%d complete", done, total)
        self._batches_done = done
        self._batches_done_label.setText(f"{done} / {total}")
        self._refresh_results_tables()
        self._update_status_bar()
        # Update DoE readiness bar with new trial count
        if self._study:
            try:
                from optuna.trial import TrialState as _TS_bc
                n_done = len([t for t in self._study.trials if t.state == _TS_bc.COMPLETE])
                self._doe_widget.update_n_done(n_done)
            except Exception:
                pass
        # Auto-switch to Results tab so the user sees the new data immediately
        self._left_tabs.setCurrentIndex(1)
        self._set_status(f"Batch {done}/{total} complete.")

    def _on_optimization_done(self, reason: str = "completed") -> None:
        """
        Called when the worker loop ends.

        Parameters
        ----------
        reason : str
            "completed"  — all n_batches processed normally.
            "converged"  — auto-stop triggered (no improvement in N batches).
            "cancelled"  — stop() was called or the user cancelled results.
        """
        self._pause_btn.setEnabled(False)
        # Guard: if there is still a pending batch, the worker exited because
        # the user closed the results dialog without submitting.  Don't show
        # any "done" message or re-enable Ask.
        if self._session_state and self._session_state.pending_batch:
            self._ask_btn.setEnabled(False)
            self._update_pending_btn_state()
            return

        self._ask_btn.setEnabled(True)
        self._refresh_results_tables()

        if reason == "converged":
            cfg = self._session_state.study_config if self._session_state else None
            n_window = cfg.auto_stop_n_batches if cfg else 3
            pct      = (cfg.auto_stop_min_improvement * 100) if cfg else 1.0
            self._set_status(
                f"Converged after {self._batches_done} batch(es) — "
                f"best value unchanged (< {pct:.1f}%) "
                f"for {n_window} consecutive batches."
            )
            QMessageBox.information(
                self,
                "Auto-Stop: Converged",
                f"Optimisation converged after {self._batches_done} batch(es).\n\n"
                f"The best objective value has not improved by more than {pct:.1f}%\n"
                f"in the last {n_window} consecutive batches.\n\n"
                "You can continue by clicking 'Ask Next Batch' or review the results.",
            )
        elif reason == "cancelled":
            self._set_status("Optimisation paused.")
        else:   # "completed"
            total = self._n_batches_spin.value()
            self._set_status(
                f"Optimisation complete ({self._batches_done}/{total} batches)."
            )
            QMessageBox.information(self, "Done", "All batches complete!")

    def _on_worker_error(self, msg: str) -> None:
        _log.error("Worker error: %s", msg)
        QMessageBox.critical(self, "Worker Error", msg)
        self._ask_btn.setEnabled(True)
        self._pause_btn.setEnabled(False)
        self._set_status("Error — see dialog.")

    def _action_toggle_pause(self, checked: bool) -> None:
        if self._worker:
            if checked:
                self._worker.pause()
                self._pause_btn.setText("Resume")
                self._set_status("Paused.")
            else:
                self._worker.resume()
                self._pause_btn.setText("Pause")
                self._set_status("Running…")

    # ══════════════════════════════════════════════════════════════════════
    # Resume path (pending batch on session load)
    # ══════════════════════════════════════════════════════════════════════

    def _action_load_updated_csv(self) -> None:
        """Resume path: user loads CSV with completed results."""
        path, _ = QFileDialog.getOpenFileName(
            self, "Load Updated CSV", "", "CSV Files (*.csv)"
        )
        if not path:
            return
        try:
            df = load_csv(path)
        except ValueError as exc:
            QMessageBox.critical(self, "CSV Error", str(exc))
            return
        self._df = df
        self._csv_path = path

        if not self._session_state or not self._session_state.pending_batch:
            return

        matches = SessionManager.match_pending_to_csv(self._session_state, df)
        dlg = BatchResultsDialog(
            self._session_state.pending_batch,
            self._session_state.study_config.objectives,
            self._session_state,
            parent=self,
        )
        if matches:
            dlg.prefill_results(matches)
        dlg.results_submitted.connect(self._on_resume_results_submitted)
        dlg.exec()

    def _on_resume_results_submitted(self, results: list) -> None:
        if not self._session_state or not self._study:
            return
        trial_numbers = [r["trial_number"] for r in results]
        values_list   = [r["values"]        for r in results]
        self._append_results_to_csv(results)
        # Pass constrained params so the surrogate trains on feasible values.
        pending_by_num = {
            p["trial_number"]: p["params"]
            for p in (self._session_state.pending_batch or [])
        }
        constrained = [pending_by_num.get(n, {}) for n in trial_numbers]
        tell_batch(self._study, trial_numbers, values_list,
                   constrained, self._session_state.study_config)
        SessionManager.clear_pending_batch(self._session_state)
        self._resume_banner.hide()
        self._refresh_results_tables()
        self._update_status_bar()
        self._update_pending_btn_state()
        self._ask_btn.setEnabled(True)
        self._set_status("Results submitted. Ready for next batch.")
        QMessageBox.information(
            self, "Resumed", "Results submitted. Ready to ask the next batch."
        )

    # ══════════════════════════════════════════════════════════════════════
    # Session management
    # ══════════════════════════════════════════════════════════════════════

    def _action_new_session(self) -> None:
        """Open the two-step New Session wizard."""
        dlg = NewSessionDialog(parent=self)
        if dlg.exec() != QDialog.Accepted:
            return

        # Clear all data from the previous session before setting up the new one.
        # This ensures no param cards, dead regions, data table rows, results,
        # or any other view retains stale data from the old session.
        self._reset_ui_for_new_session()

        # Store project identity so _action_apply_objectives can pass it to create_new_session
        self._pending_project_name = dlg.project_name
        self._pending_owner = dlg.owner
        self._pending_description = dlg.description
        self._pending_session_dir = dlg.session_dir
        self._session_state = None  # will be created on Apply Objectives
        if dlg.start_from_scratch:
            self._set_status(
                f"New session '{dlg.project_name}': define parameters, "
                "then generate a DoE or click Apply Objectives."
            )
        elif dlg.csv_path:
            self._do_load_csv(dlg.csv_path)
            self._set_status(
                f"New session '{dlg.project_name}': select objectives, "
                "then click Apply Objectives."
            )

    def _action_browse_sessions(self) -> None:
        """Open the Session Browser dialog (File → Browse All Sessions…)."""
        dlg = SessionBrowserDialog(
            parent=self,
            open_callback=self._load_session_from_path,
        )
        dlg.exec()

    def _action_load_session(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Load Session", "", "Session Files (*_session.json)"
        )
        if path:
            self._load_session_from_path(path)

    def _reset_ui_for_new_session(self) -> None:
        """
        Clear all UI state before loading or switching sessions.

        Ensures that loading a second session gives exactly the same fresh
        state as opening the app from scratch and loading a session.
        """
        # ── Data state ─────────────────────────────────────────────────────
        self._df       = None
        self._csv_path = None
        self._csv_path_label.setText("  No CSV loaded")

        # ── Stop any running validation worker ─────────────────────────────
        if self._validation_worker is not None and \
                self._validation_worker.isRunning():
            self._validation_worker.terminate()
            self._validation_worker.wait(2000)
        self._validation_results = None
        self._validation_worker  = None

        # ── Reset Results-tab validation UI ────────────────────────────────
        self._val_progress_main.setValue(0)
        self._val_progress_main.setVisible(False)
        self._val_status_lbl_main.setVisible(False)
        self._val_checkbox_main.blockSignals(True)
        self._val_checkbox_main.setChecked(False)
        self._val_checkbox_main.setText("Surrogate Validation")
        self._val_checkbox_main.setEnabled(False)
        self._val_checkbox_main.blockSignals(False)

        # ── Clear Design Space dialog ───────────────────────────────────────
        if self._design_space_dlg is not None:
            try:
                self._design_space_dlg.clear()
            except Exception:
                pass

        # ── Clear results tables ────────────────────────────────────────────
        self._trials_table.clearContents()
        self._trials_table.setRowCount(0)
        self._pareto_table.clearContents()
        self._pareto_table.setRowCount(0)

        # ── Clear convergence / pareto plots ────────────────────────────────
        try:
            self._convergence_widget.clear()
        except Exception:
            pass
        try:
            self._pareto_widget.clear()
        except Exception:
            pass

        # ── Clear session-specific study state ─────────────────────────────
        # Reset these so no data from the previous session lingers in memory
        # while the new session is being loaded.  They are immediately
        # overwritten by the correct values from the new session config.
        self._constraints          = []
        self._objective_boundaries = []
        self._boundary_variables   = []

        # ── Reset misc UI state ─────────────────────────────────────────────
        self._resume_banner.hide()
        self._batches_done = 0
        self._batches_done_label.setText("0 / —")
        self._compact_readiness_lbl.setText("Readiness: — / —")
        self._compact_readiness_lbl.setStyleSheet(
            "font-size: 10px; color: #6c6f85; padding: 2px 0;"
        )
        self._set_status("Loading session…")

        # ── Reset Dataset Health widget to placeholder ──────────────────────
        try:
            self._health_widget.update(None)
        except Exception:
            pass

        # ── Reset Data Workshop state ───────────────────────────────────────
        self._df_raw   = None
        self._edit_log.clear()
        if self._data_table is not None:
            try:
                self._data_table.load_data(pd.DataFrame(), None)
            except Exception:
                pass
        if self._data_workshop is not None:
            try:
                self._data_workshop.set_edit_log_count(0)
                self._data_workshop.set_rejection_summary(0, {})
                self._data_workshop.set_column_list([])
                self._data_workshop._fmt_lbl.setText("—")
            except Exception:
                pass

        # ── Clear param cards (removes dead regions too) ────────────────────
        for card in self._param_cards:
            try:
                card.deleteLater()
            except Exception:
                pass
        self._param_cards.clear()
        self._placeholder_lbl.show()

        # ── Clear objectives selector ────────────────────────────────────────
        while self._obj_inner_layout.count():
            item = self._obj_inner_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self._obj_col_rows = []
        self._ctx_col_checkboxes = []
        # Restore the default "no CSV loaded" content
        self._obj_inner_layout.addWidget(
            QLabel("Load a CSV to configure objectives, or define a study from scratch:")
        )
        _reset_define_btn = QPushButton("Define Study Manually…")
        _reset_define_btn.setToolTip(
            "Define parameters, objectives, and context variables without loading a CSV.\n"
            "Useful for brand-new studies where no data exists yet.\n"
            "You can then use the 🧪 DoE tab to generate experiment points."
        )
        _reset_define_btn.clicked.connect(self._action_define_study_manually)
        self._obj_inner_layout.addWidget(_reset_define_btn)

        # ── Reset study and session state ────────────────────────────────────
        self._study         = None
        self._session_state = None
        self._invalid_trial_numbers.clear()
        self._ask_btn.setEnabled(False)
        self._pause_btn.setEnabled(False)
        self._pause_btn.setText("Pause")

        # ── Reset DoE widget ─────────────────────────────────────────────────
        try:
            self._doe_widget.refresh(None, None)
        except Exception:
            pass

    def _load_session_from_path(self, path: str) -> None:
        self._reset_ui_for_new_session()
        try:
            state = SessionManager.load(path)
        except Exception as exc:
            QMessageBox.critical(self, "Load Error", str(exc))
            return

        self._session_state = state
        cfg = state.study_config

        try:
            self._study = build_study(cfg, state.storage_path, state.study_name)
        except Exception as exc:
            QMessageBox.critical(self, "Study Load Error", str(exc))
            return

        # Restore UI from config (including constraints and objective boundaries)
        self._constraints          = list(cfg.constraints)
        self._objective_boundaries = list(getattr(cfg, 'objective_boundaries', []))
        self._boundary_variables   = list(getattr(cfg, 'boundary_variables', []))
        self._sampler_combo.setCurrentText(cfg.sampler_name)
        self._batch_size_spin.setValue(cfg.batch_size)
        self._n_batches_spin.setValue(cfg.n_batches)
        # Auto-stop settings (Feature 12)
        self._auto_stop_cb.setChecked(cfg.auto_stop)
        self._as_improve_spin.setValue(cfg.auto_stop_min_improvement * 100.0)
        self._as_nbatches_spin.setValue(cfg.auto_stop_n_batches)
        self._as_improve_spin.setEnabled(cfg.auto_stop)
        self._as_nbatches_spin.setEnabled(cfg.auto_stop)
        self._build_param_cards(cfg.parameters)
        # Rebuild the "Current Conditions" spinboxes for context variables so they
        # appear immediately on session load — without requiring a re-Apply.
        self._rebuild_context_conditions_ui(list(getattr(cfg, 'context_variables', [])))
        self._refresh_results_tables()
        self._update_warnings()
        self._update_status_bar()
        self._ask_btn.setEnabled(True)
        self._refresh_recent_menu()

        # ── Restore Data Workshop edit log and load options ────────────────
        self._edit_log = DataEditLog.from_list(state.data_edits or [])
        if state.load_options and self._data_workshop is not None:
            try:
                self._data_workshop.set_load_options(
                    LoadOptions.from_dict(state.load_options)
                )
            except Exception:
                pass

        # Load CSV if path is still valid
        if state.csv_path and os.path.exists(state.csv_path):
            try:
                # Use saved LoadOptions for the initial load (respects custom
                # delimiter / decimal / encoding settings the user chose)
                if state.load_options:
                    try:
                        opts = LoadOptions.from_dict(state.load_options)
                        df = load_file(state.csv_path, opts)
                    except Exception:
                        df = load_csv(state.csv_path)
                else:
                    df = load_csv(state.csv_path)
                self._df     = df
                self._df_raw = df.copy()   # Data Workshop raw reference
                self._csv_path = state.csv_path
                self._csv_path_label.setText(f"  {os.path.basename(state.csv_path)}")
                self._populate_objectives_selector(df)
                # ── Restore objective checkbox states ───────────────────────
                # Check the appropriate columns and set their optimisation direction
                obj_map = {o.column_name: o.direction for o in cfg.objectives}
                for col, cb, dir_combo in self._obj_col_rows:
                    if col in obj_map:
                        cb.setChecked(True)
                        dir_combo.setCurrentText(obj_map[col])
                # ── Restore context variable checkbox states ─────────────────
                ctx_set = {
                    cv.column_name
                    for cv in getattr(cfg, 'context_variables', [])
                }
                for col, ctx_cb in self._ctx_col_checkboxes:
                    if col in ctx_set:
                        ctx_cb.setChecked(True)
                # ── Restore replicate aggregation settings ───────────────────
                if self._repl_cb is not None:
                    self._repl_cb.setChecked(cfg.replicate_aggregation)
                if self._repl_tol_le is not None:
                    self._repl_tol_le.setText(str(cfg.replicate_tolerance))
                    self._repl_tol_le.setEnabled(cfg.replicate_aggregation)
                # Update Data Workshop sidebar info
                if self._data_workshop is not None:
                    self._data_workshop.set_file_path(state.csv_path)
                    self._data_workshop.set_edit_log_count(
                        len(self._edit_log),
                        [f"{op.op}: {op.params}" for op in self._edit_log.ops],
                    )
                # ── Detect new rows in the file not yet in the study ─────────
                # This handles the common workflow: user asks for a batch, runs
                # experiments, adds rows to the CSV, then reloads the session.
                # We compare what COULD be loaded against what IS in the study.
                self._check_new_csv_rows_on_load(df, cfg)
            except Exception:
                pass

        elif state.csv_path and not os.path.exists(state.csv_path):
            # File path is remembered but the file no longer exists on disk.
            # Show a clear, actionable notice instead of silently ignoring it.
            self._csv_path_label.setText(
                f"  ⚠ File not found: {os.path.basename(state.csv_path)}"
            )
            self._csv_path_label.setStyleSheet("color: #f38ba8; font-size: 11px;")
            self._set_status(
                f"Data file not found: {state.csv_path}  "
                "— session loaded from database. "
                "Use File → Load Data File… to reconnect it."
            )
            _log.warning("Session data file missing on reload: %s", state.csv_path)

        # Check for pending batch — update toolbar button and optional banner
        self._update_pending_btn_state()
        if state.pending_batch:
            n = len(state.pending_batch)
            self._resume_label.setText(
                f"⚠  Session has <b>{n}</b> pending trial(s) awaiting lab results.\n"
                "Click <b>📋 Enter Pending Results…</b> in the toolbar to enter your "
                "measurements, or use 'Load Updated CSV…' to auto-fill from a file."
            )
            self._resume_banner.show()
        else:
            self._resume_banner.hide()

        # Refresh DoE widget with loaded session + study
        self._doe_widget.refresh(self._session_state, self._study)

        # Refresh Benchmark + Sampler Compare tabs with the loaded study
        self._design_space_panel.set_study(self._study, cfg)

        # Render all analysis plots (convergence, design space pairplot,
        # correlation matrix, parameter importance) using the loaded data.
        # Without this call the analysis tab only shows placeholders on reload
        # even though the study is fully populated.
        if self._df is not None:
            self._refresh_design_space()

        _log.info(
            "Session loaded: %s  (%d trials)",
            state.display_name,
            len(self._study.trials) if self._study else 0,
        )
        self._update_main_val_checkbox()   # re-enable if loaded CSV has ≥ 30 unique rows
        self._update_window_title()
        self._set_status(f"Session '{state.display_name}' loaded.")

    # ══════════════════════════════════════════════════════════════════════
    # Config save / load
    # ══════════════════════════════════════════════════════════════════════

    def _action_save_config(self) -> None:
        if not self._session_state:
            QMessageBox.warning(self, "No Config", "No active session to save from.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Config", "", "JSON Files (*.json)"
        )
        if not path:
            return
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self._session_state.study_config.to_dict(), fh, indent=2)

    def _action_load_config(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Load Config", "", "JSON Files (*.json)"
        )
        if not path:
            return
        try:
            with open(path, "r", encoding="utf-8") as fh:
                cfg = StudyConfig.from_dict(json.load(fh))
        except Exception as exc:
            QMessageBox.critical(self, "Config Error", str(exc))
            return

        if self._session_state:
            self._session_state.study_config = cfg
        # Restore constraints to UI state so they are included in the next Apply
        self._constraints = list(cfg.constraints)
        self._sampler_combo.setCurrentText(cfg.sampler_name)
        self._batch_size_spin.setValue(cfg.batch_size)
        self._n_batches_spin.setValue(cfg.n_batches)
        self._build_param_cards(cfg.parameters)
        self._update_warnings()

    # ══════════════════════════════════════════════════════════════════════
    # Results tables
    # ══════════════════════════════════════════════════════════════════════

    def _refresh_results_tables(self) -> None:
        if not self._study:
            self._convergence_widget.clear()
            self._pareto_widget.clear()
            self._power.set_objective_data(None)
            return
        from optuna.trial import TrialState

        completed = [t for t in self._study.trials if t.state == TrialState.COMPLETE]
        if not completed:
            self._convergence_widget.clear()
            self._pareto_widget.clear()
            # Still pass df data so the calculator works as a planning tool
            self._refresh_power_widget(n_current=0)
            return

        obj_cols = (
            [o.column_name for o in self._session_state.study_config.objectives]
            if self._session_state
            else ["value"]
        )
        param_cols = list(completed[0].params.keys())
        # Include n_replicates column so users can see how many raw rows were merged
        all_cols   = ["Trial #"] + param_cols + obj_cols + ["n_replicates"]

        all_cols_cb = ["✓"] + all_cols   # trials table: checkbox col first

        from PySide6.QtGui import QColor
        _INVALID_BG = QColor("#3d1a1a")   # dark red for unchecked/invalid rows

        def _fill_table(table: QTableWidget, trials: list,
                        with_checkboxes: bool = False) -> None:
            cols = all_cols_cb if with_checkboxes else all_cols
            offset = 1 if with_checkboxes else 0
            table.setRowCount(len(trials))
            table.setColumnCount(len(cols))
            table.setHorizontalHeaderLabels(cols)
            for r, trial in enumerate(sorted(trials, key=lambda t: t.number)):
                if with_checkboxes:
                    cb_item = QTableWidgetItem()
                    cb_item.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled)
                    is_invalid = trial.number in self._invalid_trial_numbers
                    cb_item.setCheckState(
                        Qt.Unchecked if is_invalid else Qt.Checked
                    )
                    if is_invalid:
                        cb_item.setBackground(_INVALID_BG)
                    cb_item.setToolTip(
                        "Uncheck to mark this trial as invalid.\n"
                        "Then click 'Invalidate Unchecked' to rebuild the surrogate\n"
                        "without it — a mathematically exact undo of adding that trial."
                    )
                    table.setItem(r, 0, cb_item)

                table.setItem(r, offset, QTableWidgetItem(str(trial.number)))
                for ci, pname in enumerate(param_cols, start=1):
                    table.setItem(r, offset + ci,
                                  QTableWidgetItem(str(trial.params.get(pname, ""))))
                for oi in range(len(obj_cols)):
                    if trial.values and oi < len(trial.values):
                        val = trial.values[oi]
                    elif trial.value is not None and oi == 0:
                        val = trial.value
                    else:
                        val = ""
                    table.setItem(r, offset + len(param_cols) + 1 + oi,
                                  QTableWidgetItem(str(val)))
                n_rep = 1
                if trial.user_attrs:
                    try:
                        n_rep = int(trial.user_attrs.get("n_replicates", 1))
                    except (TypeError, ValueError):
                        n_rep = 1
                table.setItem(
                    r, offset + len(param_cols) + 1 + len(obj_cols),
                    QTableWidgetItem(str(n_rep)),
                )
                if with_checkboxes and trial.number in self._invalid_trial_numbers:
                    for c in range(len(cols)):
                        it = table.item(r, c)
                        if it:
                            it.setBackground(_INVALID_BG)
            table.resizeColumnsToContents()
            if with_checkboxes:
                table.setColumnWidth(0, 28)

        _fill_table(self._trials_table, completed, with_checkboxes=True)
        # Connect checkbox changes to update _invalid_trial_numbers and button label
        self._trials_table.itemChanged.connect(self._on_trial_checkbox_changed)
        _fill_table(self._pareto_table, get_pareto_front(self._study))

        # Enable trial management buttons now that trials exist
        self._invalidate_btn.setEnabled(True)
        self._rebuild_from_csv_btn.setEnabled(True)
        self._restore_all_btn.setEnabled(True)

        # Refresh the convergence plot
        objectives = (
            self._session_state.study_config.objectives
            if self._session_state
            else []
        )
        if objectives:
            self._convergence_widget.refresh(self._study, objectives)
        else:
            self._convergence_widget.clear()

        # Refresh the Pareto scatter widget (multi-objective only)
        if objectives and len(objectives) >= 2:
            self._pareto_widget.refresh(self._study, objectives)
        else:
            self._pareto_widget.clear()

        # Refresh surrogate quality badge
        self._update_quality_badge()

        # Refresh power analysis widget
        self._refresh_power_widget(n_current=len(completed))

    # ══════════════════════════════════════════════════════════════════════
    # Feature 2 — Surrogate quality badge
    # ══════════════════════════════════════════════════════════════════════

    def _refresh_power_widget(self, n_current: int = 0) -> None:
        """Feed the power analysis coordinator with the first objective's data column."""
        if self._session_state is None or self._df is None:
            self._power.set_objective_data(None, n_current=n_current)
            return
        objectives = self._session_state.study_config.objectives
        if not objectives:
            self._power.set_objective_data(None, n_current=n_current)
            return
        obj_col = objectives[0].column_name
        if obj_col not in self._df.columns:
            self._power.set_objective_data(None, n_current=n_current)
            return
        series = self._df[obj_col].dropna()
        self._power.set_objective_data(series, n_current=n_current)

    def _on_left_tab_changed(self, index: int) -> None:
        """
        Switch the centre panel to the view that makes sense for the active tab.

          0 — Settings  → param cards (scroll area)
          1 — Analysis  → depends on active inner sub-tab (Dataset Health /
                          Trials / Best-Pareto / Power Analysis)
          2 — DoE       → DoE pairplot + coverage metrics
          3 — Data      → editable DataTableWidget

        Uses setCurrentWidget() so the correct page is shown regardless of the
        order widgets were inserted into the stack.
        """
        if index == 1:    # Analysis — delegate to inner sub-tab
            self._on_analysis_inner_tab_changed(self._analysis_tabs.currentIndex())
        elif index == 2:  # DoE
            self._refresh_doe_panel()
            self._centre_stack.setCurrentWidget(self._doe_panel)
        elif index == 3 and self._data_table is not None:  # Data Workshop
            self._centre_stack.setCurrentWidget(self._data_table)
            if self._df is not None:
                # Ensure df_raw is set
                if self._df_raw is None:
                    self._df_raw = self._df.copy()
                # Populate table if it's currently empty (first visit or after session reset)
                if self._data_table._model.total_rows == 0:
                    self._workshop_populate_table()
        else:             # Settings (index 0) or any other
            self._centre_stack.setCurrentWidget(self._scroll)

    def _on_analysis_inner_tab_changed(self, inner_index: int) -> None:
        """
        Switch the centre panel based on the active Analysis inner sub-tab.

          0 — Dataset Health  → DatasetHealthWidget (statistics in centre panel)
          1 — Trials          → Design Space panel (convergence, Pareto, etc.)
          2 — Best / Pareto   → Design Space panel
          3 — Power Analysis  → Power Analysis result panel

        Only switches the centre panel when the outer Analysis tab (index 1) is
        currently active, to avoid interfering with other tabs.
        """
        if self._left_tabs.currentIndex() != 1:
            return
        if inner_index == 0:    # Dataset Health
            self._centre_stack.setCurrentWidget(self._health_widget)
        elif inner_index == 3:  # Power Analysis
            self._centre_stack.setCurrentWidget(self._power.result_panel)
        else:                   # Trials (1) or Best / Pareto (2)
            self._centre_stack.setCurrentWidget(self._design_space_panel)

    def _on_health_refresh_requested(self) -> None:
        """Re-compute dataset statistics when the user clicks Refresh."""
        if self._df is None or not self._session_state:
            self._health_widget.update(None)
            return
        try:
            from dataset_health import analyze_dataset as _analyze_ds
            cfg        = self._session_state.study_config
            obj_cols   = [o.column_name for o in cfg.objectives]
            param_cols = [p.name for p in cfg.parameters if p.enabled]
            report     = _analyze_ds(self._df, obj_cols, param_cols)
            self._health_widget.update(report)
        except Exception:
            self._health_widget.update(None)

    def _update_quality_badge(self) -> None:
        """Recompute surrogate quality and update the badge label."""
        if not self._study or not self._session_state:
            self._quality_badge.setText("Surrogate quality: —")
            self._quality_badge.setStyleSheet(
                "background-color: #45475a; color: #cdd6f4; "
                "padding: 4px 8px; border-radius: 4px;"
            )
            return

        try:
            result = compute_surrogate_quality(
                self._study, self._session_state.study_config
            )
        except Exception:
            # Never let a quality computation error surface to the user
            self._quality_badge.setText("Surrogate quality: —")
            self._quality_badge.setStyleSheet(
                "background-color: #45475a; color: #cdd6f4; "
                "padding: 4px 8px; border-radius: 4px;"
            )
            return

        status = result["status"]
        n      = result["n"]
        r2     = result.get("r2")
        rmse   = result.get("rmse")

        pearson_r = result.get("pearson_r")
        r2_str    = f"{r2:.2f}"        if r2        is not None else "n/a"
        r_str     = f"{pearson_r:.2f}" if pearson_r is not None else "n/a"
        rmse_str  = f"{rmse:.4g}"      if rmse      is not None else "n/a"

        # Shared methodology preamble — shown in every tooltip state
        _METHOD_TIP = (
            "Method: Random Forest trained on all completed trials.\n"
            "Repeated 5-fold cross-validation (5 repeats, 25 total scores).\n"
            "\n"
            "R\u00b2 tiers (cross-validated):\n"
            "  R\u00b2 > 0.85   Strong predictive performance\n"
            "  0.70 \u2013 0.85  Good predictive performance\n"
            "  0.50 \u2013 0.70  Useful predictive performance\n"
            "  0.30 \u2013 0.50  Moderate signal\n"
            "  0.00 \u2013 0.30  Weak predictive performance\n"
            "\n"
        )

        if status == "insufficient":
            text  = f"Surrogate  {n}/{MIN_TRIALS} trials"
            style = (
                "background-color: #45475a; color: #cdd6f4; "
                "padding: 4px 8px; border-radius: 4px;"
            )
            tip = (
                _METHOD_TIP
                + f"Current: Fewer than {MIN_TRIALS} completed trials.\n"
                "R\u00b2 cannot be estimated reliably with so few data points."
            )
        elif status == "strong":
            text  = f"Surrogate \u2014 Strong  R\u00b2={r2_str}  r={r_str}  n={n}"
            style = (
                "background-color: #2ecc71; color: #1e1e2e; "
                "padding: 4px 8px; border-radius: 4px; font-weight: bold;"
            )
            tip = (
                _METHOD_TIP
                + "Current: Strong predictive performance (R\u00b2 > 0.85).\n"
                "The surrogate has identified a clear and consistent relationship\n"
                "in the data. Suggestions are likely well-guided."
            )
        elif status == "good":
            text  = f"Surrogate \u2014 Good  R\u00b2={r2_str}  r={r_str}  n={n}"
            style = (
                "background-color: #27ae60; color: #ffffff; "
                "padding: 4px 8px; border-radius: 4px; font-weight: bold;"
            )
            tip = (
                _METHOD_TIP
                + "Current: Good predictive performance (R\u00b2 0.70\u20130.85).\n"
                "The surrogate captures the objective reasonably well.\n"
                "Suggestions are likely reliable."
            )
        elif status == "useful":
            text  = f"Surrogate \u2014 Useful  R\u00b2={r2_str}  r={r_str}  n={n}"
            style = (
                "background-color: #2980b9; color: #ffffff; "
                "padding: 4px 8px; border-radius: 4px;"
            )
            tip = (
                _METHOD_TIP
                + "Current: Useful predictive performance (R\u00b2 0.50\u20130.70).\n"
                "The surrogate captures meaningful structure in the data.\n"
                "Suggestions are informative but carry moderate uncertainty."
            )
        elif status == "moderate":
            text  = f"Surrogate \u2014 Moderate  R\u00b2={r2_str}  r={r_str}  n={n}"
            style = (
                "background-color: #f39c12; color: #1e1e2e; "
                "padding: 4px 8px; border-radius: 4px;"
            )
            tip = (
                _METHOD_TIP
                + "Current: Moderate signal (R\u00b2 0.30\u20130.50).\n"
                "The model has some predictive value but limited accuracy.\n"
                "Possible contributing factors include measurement noise,\n"
                "a complex response surface, insufficient data coverage,\n"
                "or a genuinely modest learnable signal. More experiments,\n"
                "better feature selection, or a revised experimental design\n"
                "may or may not improve this."
            )
        else:  # weak (R2 <= 0.30)
            text  = f"Surrogate \u2014 Weak  R\u00b2={r2_str}  r={r_str}  n={n}"
            style = (
                "background-color: #e74c3c; color: #ffffff; "
                "padding: 4px 8px; border-radius: 4px;"
            )
            tip = (
                _METHOD_TIP
                + "Current: Weak predictive performance (R\u00b2 \u2264 0.30).\n"
                "The model has not identified a clear learnable pattern.\n"
                "Suggestions may offer limited benefit over random exploration.\n"
                "This does not mean optimisation will fail, but treat results\n"
                "with caution."
            )

        self._quality_badge.setText(text)
        self._quality_badge.setStyleSheet(style)
        self._quality_badge.setToolTip(tip)

    def _update_status_bar(self) -> None:
        if not self._study:
            return
        from optuna.trial import TrialState

        done = [t for t in self._study.trials if t.state == TrialState.COMPLETE]
        self._status_trials.setText(f"Trials: {len(done)}")
        try:
            pareto = get_pareto_front(self._study)
            if pareto:
                t = pareto[0]
                if t.value is not None:
                    self._status_best.setText(f"Best: {t.value:.4g}")
                elif t.values:
                    vals = ", ".join(f"{v:.4g}" for v in t.values)
                    self._status_best.setText(f"Best: [{vals}]")
        except Exception:
            pass

    def _action_export_results(self) -> None:
        if not self._study:
            QMessageBox.warning(self, "No Study", "No study loaded.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Export Results", "", "CSV Files (*.csv)"
        )
        if not path:
            return
        from optuna.trial import TrialState

        rows = []
        obj_cols = (
            [o.column_name for o in self._session_state.study_config.objectives]
            if self._session_state
            else []
        )
        for t in self._study.trials:
            if t.state != TrialState.COMPLETE:
                continue
            row: dict = {"trial_number": t.number}
            row.update(t.params)
            if t.values:
                for i, v in enumerate(t.values):
                    col = obj_cols[i] if i < len(obj_cols) else f"objective_{i}"
                    row[col] = v
            elif t.value is not None:
                col = obj_cols[0] if obj_cols else "value"
                row[col] = t.value
            rows.append(row)

        pd.DataFrame(rows).to_csv(path, index=False)
        QMessageBox.information(self, "Exported", f"Results exported to:\n{path}")

    # ══════════════════════════════════════════════════════════════════════
    # Feature 10 — Export as Excel (.xlsx)
    # ══════════════════════════════════════════════════════════════════════

    def _action_export_results_excel(self) -> None:
        """Export all completed trial results to an Excel (.xlsx) file."""
        if not self._study:
            QMessageBox.warning(self, "No Study", "No study loaded.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Export Results as Excel", "",
            "Excel files (*.xlsx);;All files (*)"
        )
        if not path:
            return
        if not path.lower().endswith(".xlsx"):
            path += ".xlsx"
        from optuna.trial import TrialState

        rows = []
        obj_cols = (
            [o.column_name for o in self._session_state.study_config.objectives]
            if self._session_state
            else []
        )
        for t in self._study.trials:
            if t.state != TrialState.COMPLETE:
                continue
            row: dict = {"trial_number": t.number}
            row.update(t.params)
            if t.values:
                for i, v in enumerate(t.values):
                    col = obj_cols[i] if i < len(obj_cols) else f"objective_{i}"
                    row[col] = v
            elif t.value is not None:
                col = obj_cols[0] if obj_cols else "value"
                row[col] = t.value
            rows.append(row)

        try:
            pd.DataFrame(rows).to_excel(path, index=False, engine="openpyxl")
            QMessageBox.information(self, "Exported", f"Results exported to:\n{path}")
        except ImportError:
            QMessageBox.critical(
                self, "Export Error",
                "openpyxl is required for Excel export.\n"
                "Install it with:  pip install openpyxl"
            )
        except Exception as exc:
            QMessageBox.critical(self, "Export Error", f"Failed to export:\n{exc}")

    # ══════════════════════════════════════════════════════════════════════
    # Surrogate Validation — Results-tab checkbox handlers
    # ══════════════════════════════════════════════════════════════════════

    def _update_main_val_checkbox(self) -> None:
        """Enable the Results-tab validation checkbox iff n_unique ≥ 30."""
        if self._df is None or not self._session_state:
            self._val_checkbox_main.setEnabled(False)
            return
        cfg = self._session_state.study_config
        numeric_cols = [
            p.name for p in cfg.parameters
            if p.enabled
            and p.ptype in (ParameterType.FLOAT, ParameterType.INT)
            and p.name in self._df.columns
        ]
        if not numeric_cols:
            self._val_checkbox_main.setEnabled(False)
            return
        try:
            n_unique = len(
                self._df.dropna(subset=numeric_cols)
                        .drop_duplicates(subset=numeric_cols)
            )
        except Exception:
            n_unique = len(self._df)
        enabled = n_unique >= 30
        self._val_checkbox_main.setEnabled(enabled)
        if not enabled and self._val_checkbox_main.isChecked():
            self._val_checkbox_main.blockSignals(True)
            self._val_checkbox_main.setChecked(False)
            self._val_checkbox_main.blockSignals(False)

    def _on_main_val_toggled(self, checked: bool) -> None:
        if checked:
            if self._validation_results is not None:
                # Results already exist — push to dialog if open, show status
                if self._design_space_dlg is not None:
                    try:
                        self._design_space_dlg.set_validation_results(
                            self._validation_results
                        )
                    except Exception:
                        pass
                r = self._validation_results
                self._val_status_lbl_main.setText(
                    f"✅  {r.n_pass}/{r.n_checks} checks passed ({r.summary})"
                )
                self._val_status_lbl_main.setVisible(True)
                self._val_progress_main.setValue(100)
                self._val_progress_main.setVisible(True)
                return

            # Extract data arrays
            try:
                X, y, feature_names = self._extract_xy_for_val()
            except ValueError as exc:
                QMessageBox.warning(
                    self, "Validation Error",
                    f"Cannot start validation:\n{exc}"
                )
                self._val_checkbox_main.setChecked(False)
                return

            ctx_X, ctx_names = self._extract_context_for_val()
            objectives = (
                self._session_state.study_config.objectives
                if self._session_state else []
            )
            direction   = objectives[0].direction   if objectives else "minimize"
            target_name = objectives[0].column_name if objectives else "objective"

            # Show progress UI
            self._val_progress_main.setValue(0)
            self._val_progress_main.setVisible(True)
            self._val_status_lbl_main.setText("Starting validation…")
            self._val_status_lbl_main.setVisible(True)
            self._val_checkbox_main.setText("Running validation…")
            self._val_checkbox_main.setEnabled(False)

            from validation_worker import ValidationWorker
            self._validation_worker = ValidationWorker(
                X=X, y=y,
                feature_names=feature_names,
                target_name=target_name,
                direction=direction,
                context_X=ctx_X,
                context_names=ctx_names,
                parent=self,
            )
            self._validation_worker.progress_updated.connect(
                self._on_main_val_progress
            )
            self._validation_worker.validation_done.connect(self._on_main_val_done)
            self._validation_worker.error_occurred.connect(self._on_main_val_error)
            self._validation_worker.start()

        else:
            if self._validation_worker is not None and \
                    self._validation_worker.isRunning():
                self._validation_worker.terminate()
                self._validation_worker.wait(3000)
            self._val_progress_main.setVisible(False)
            self._val_status_lbl_main.setVisible(False)
            self._val_checkbox_main.setText("Surrogate Validation")
            self._update_main_val_checkbox()   # re-enable if still ≥ 30 rows

    def _on_main_val_progress(self, pct: int, msg: str) -> None:
        self._val_progress_main.setValue(pct)
        self._val_status_lbl_main.setText(msg)

    def _on_main_val_done(self, results) -> None:
        _log.info(
            "Surrogate validation complete: %d/%d checks passed  %s",
            results.n_pass, results.n_checks, results.summary,
        )
        self._validation_results = results
        self._val_progress_main.setValue(100)
        self._val_status_lbl_main.setText(
            f"✅  {results.n_pass}/{results.n_checks} checks passed "
            f"({results.summary})"
        )
        self._val_checkbox_main.setText("🔬  Surrogate Validation  ✅")
        self._update_main_val_checkbox()   # re-enable
        # Push results to Design Space dialog if it is open
        if self._design_space_dlg is not None:
            try:
                self._design_space_dlg.set_validation_results(results)
            except Exception:
                pass

    def _on_main_val_error(self, msg: str) -> None:
        _log.error("Surrogate validation failed: %s", msg[:200])
        self._val_progress_main.setVisible(False)
        self._val_status_lbl_main.setVisible(False)
        self._val_checkbox_main.setText("🔬  Surrogate Validation  ❌")
        self._update_main_val_checkbox()   # re-enable if possible
        QMessageBox.critical(
            self, "Validation Error",
            f"The validation run failed:\n\n{msg[:600]}"
        )

    def _extract_xy_for_val(self):
        """Extract X, y, feature_names from the current df + session config."""
        if self._df is None:
            raise ValueError("No CSV loaded.")
        if not self._session_state:
            raise ValueError("No objectives configured (apply objectives first).")
        cfg = self._session_state.study_config
        if not cfg.objectives:
            raise ValueError("No objectives configured.")
        feature_cols = [
            p.name for p in cfg.parameters
            if p.enabled
            and p.ptype in (ParameterType.FLOAT, ParameterType.INT)
            and p.name in self._df.columns
        ]
        if not feature_cols:
            raise ValueError("No enabled numeric feature parameters found.")
        obj_col = cfg.objectives[0].column_name
        if obj_col not in self._df.columns:
            raise ValueError(f"Objective column '{obj_col}' not found in CSV.")
        sub = self._df[feature_cols + [obj_col]].dropna()
        if len(sub) < 5:
            raise ValueError(
                f"Too few valid rows after removing NaNs ({len(sub)} rows)."
            )
        import numpy as _np
        X = sub[feature_cols].values.astype(float)
        y = sub[obj_col].values.astype(float)
        return X, y, feature_cols

    def _extract_context_for_val(self):
        """Extract context variable arrays from the current session config."""
        if self._df is None or not self._session_state:
            return None, None
        ctx_names = [
            cv.column_name
            for cv in getattr(
                self._session_state.study_config, "context_variables", []
            )
            if cv.column_name in self._df.columns
        ]
        if not ctx_names:
            return None, None
        ctx_sub = self._df[ctx_names].copy()
        ctx_sub = ctx_sub.fillna(ctx_sub.mean())
        import numpy as _np
        return ctx_sub.values.astype(float), ctx_names

    # ══════════════════════════════════════════════════════════════════════
    # Feature 9 — Export HTML report
    # ══════════════════════════════════════════════════════════════════════

    def _action_export_report(self) -> None:
        """
        Open the Export Report dialog where the user selects which sections
        to include.  The actual generation is handled by _do_generate_report()
        which is passed as the dialog callback.
        """
        doe_state = (
            getattr(self._session_state, 'doe_state', None)
            if self._session_state else None
        )
        dlg = ReportExportDialog(
            parent=self,
            session_state=self._session_state,
            study=self._study,
            df=self._df,
            validation_results=self._validation_results,
            doe_state=doe_state,
            export_callback=self._do_generate_report,
        )
        dlg.exec()

    def _do_generate_report(
        self,
        sections: set,
        validation_results=None,
        fmt: str = "html",
        theme: str = "dark",
    ) -> None:
        """
        Generate and save a report with the given sections.

        Called by ReportExportDialog.  Collects metadata, figures, and trial
        data, then dispatches to the appropriate generator based on *fmt*.

        Parameters
        ----------
        sections           : Set of section keys selected in the dialog.
        validation_results : ValidationResults from the dialog's worker run,
                             or None (falls back to self._validation_results).
        fmt                : ``"html"`` (default), ``"csv"``, or ``"excel"``.
        """
        import datetime
        import webbrowser

        # Merge validation results: prefer freshly-run results from dialog
        _val_res = validation_results or self._validation_results

        # ── Collect metadata ───────────────────────────────────────────────
        if self._session_state:
            cfg          = self._session_state.study_config
            session_name = self._session_state.study_name
            sampler      = cfg.sampler_name
            n_batches    = self._batches_done
            objectives   = [
                f"{o.column_name} ({o.direction})"
                for o in cfg.objectives
            ]
        else:
            session_name = "Untitled Session"
            sampler      = "—"
            n_batches    = 0
            objectives   = []

        # Include project identity and DoE info in the report metadata
        _project = getattr(self._session_state, "project_name", "") if self._session_state else ""
        _owner   = getattr(self._session_state, "owner", "") if self._session_state else ""
        _desc    = getattr(self._session_state, "description", "") if self._session_state else ""
        _doe     = ""
        if self._session_state and self._session_state.doe_state:
            _doe = (f"{self._session_state.doe_state.strategy} "
                    f"({self._session_state.doe_state.n_points} pts)")

        metadata = {
            "session_name": session_name,
            "date": datetime.date.today().isoformat(),
            "sampler": sampler,
            "n_batches": n_batches,
            "objectives": objectives,
            "project_name": _project,
            "owner": _owner,
            "description": _desc,
            "doe_strategy": _doe,
        }

        # ── Build trials DataFrame ─────────────────────────────────────────
        trials_rows: list[dict] = []
        best_rows:   list[dict] = []
        if self._study:
            from optuna.trial import TrialState
            cfg      = self._session_state.study_config if self._session_state else None
            obj_cols = [o.column_name for o in cfg.objectives] if cfg else []
            completed = [t for t in self._study.trials if t.state == TrialState.COMPLETE]
            for t in sorted(completed, key=lambda x: x.number):
                row: dict = {"trial_number": t.number}
                row.update(t.params)
                if t.values:
                    for i, v in enumerate(t.values):
                        col = obj_cols[i] if i < len(obj_cols) else f"obj_{i}"
                        row[col] = v
                elif t.value is not None:
                    col = obj_cols[0] if obj_cols else "value"
                    row[col] = t.value
                trials_rows.append(row)

            # Best / Pareto rows
            for t in get_pareto_front(self._study):
                row = {"trial_number": t.number}
                row.update(t.params)
                if t.values:
                    for i, v in enumerate(t.values):
                        col = obj_cols[i] if i < len(obj_cols) else f"obj_{i}"
                        row[col] = v
                elif t.value is not None:
                    col = obj_cols[0] if obj_cols else "value"
                    row[col] = t.value
                best_rows.append(row)

        trials_df = pd.DataFrame(trials_rows)

        # ── Temporarily switch to the export palette for figure rendering ──
        # HTML reports embed figures as base64 PNGs.  fig_to_base64() is called
        # inside generate_report(), so the figures must already be rendered in the
        # export palette BEFORE that call.  We switch the module-level colour
        # globals now, run all widget refreshes, then restore after generate_report
        # returns (at which point all PNGs have been captured).
        import design_space_widget as _dsw
        app_dark    = self._dark_mode_action.isChecked()
        export_dark = (theme != "light")
        _switch_palette = (fmt == "html") and (export_dark != app_dark)
        if _switch_palette:
            _dsw.set_plot_theme(export_dark)

        # ── Collect figures ────────────────────────────────────────────────
        # NOTE: We force-refresh each widget before collecting its figure.
        # We do NOT use canvas.isVisible() because that returns False for any
        # widget inside a QTabWidget whose tab is not currently selected —
        # which would silently drop every plot that isn't on screen right now.
        figures: dict = {}

        if self._study and self._session_state:
            from optuna.trial import TrialState as _TS_exp
            _completed = [t for t in self._study.trials if t.state == _TS_exp.COMPLETE]
            _objectives = self._session_state.study_config.objectives if self._session_state else []

            # ── Convergence plot ───────────────────────────────────────────
            if _completed and _objectives:
                try:
                    self._convergence_widget.refresh(self._study, _objectives)
                    figures["convergence"] = self._convergence_widget._fig
                except Exception:
                    pass

            # ── Pareto scatter (multi-objective only) ──────────────────────
            if _completed and len(_objectives) >= 2:
                try:
                    self._pareto_widget.refresh(self._study, _objectives)
                    figures["pareto"] = self._pareto_widget._fig
                except Exception:
                    pass

        # ── Design Space, Correlation, Importance ─────────────────────────
        # Create the dialog if the user never opened it, then force-refresh
        # so all three canvases render fresh plots for the report.
        if self._df is not None and self._session_state:
            cfg = self._session_state.study_config
            try:
                if self._design_space_dlg is None:
                    self._design_space_dlg = DesignSpaceDialog(parent=self)
                # Refresh all tabs (pairplot, correlation, importance, profiler)
                self._design_space_dlg.refresh(
                    df=self._df,
                    params=cfg.parameters,
                    objectives=cfg.objectives,
                    suggestions=None,
                )
                # Collect each sub-widget figure if it was rendered by refresh().
                # Use _fig is not None as the guard — simpler and correct.
                # The old condition "not placeholder.isHidden() OR canvas.isVisible()"
                # was logically inverted: it captured even when no figure existed.
                ds_w = self._design_space_dlg._widget
                if getattr(ds_w, "_fig", None) is not None:
                    figures["design_space"] = ds_w._fig

                corr_w = self._design_space_dlg._corr_widget
                # Force-render if deferred (user may not have visited the tab yet)
                if getattr(corr_w, '_needs_redraw', False):
                    corr_w._needs_redraw = False
                    try:
                        corr_w._redraw()
                    except Exception:
                        pass
                if not corr_w._placeholder.isVisible():
                    figures["correlation"] = corr_w._fig

                imp_w = self._design_space_dlg._importance_widget
                # Force-render if deferred
                if getattr(imp_w, '_needs_redraw', False):
                    imp_w._needs_redraw = False
                    try:
                        imp_w._redraw()
                    except Exception:
                        pass
                if not imp_w._placeholder.isVisible():
                    figures["importance"] = imp_w._fig
            except Exception:
                pass

        # ── Validation results ─────────────────────────────────────────────
        # Priority: dialog-triggered results > existing results > design space dialog
        if _val_res is None:
            _val_res = (
                self._design_space_dlg._validation_results
                if self._design_space_dlg is not None else None
            )
        if _val_res is not None and "validation" in sections:
            for key, fig in _val_res.figures.items():
                figures[f"validation_{key}"] = fig

        # ── Dataset health (needed by all formats) ─────────────────────────
        health_report = None
        if "dataset_health" in sections and self._df is not None and self._session_state:
            try:
                from dataset_health import analyze_dataset as _analyze_ds
                cfg        = self._session_state.study_config
                obj_cols   = [o.column_name for o in cfg.objectives]
                param_cols = [p.name for p in cfg.parameters if p.enabled]
                health_report = _analyze_ds(self._df, obj_cols, param_cols)
            except Exception:
                health_report = None

        # Determine where to save (session directory or cwd)
        report_dir = (
            os.path.dirname(self._session_state.storage_path)
            if self._session_state
            else (os.path.dirname(self._csv_path) if self._csv_path else os.getcwd())
        )

        # ── Dispatch to format-specific generator ──────────────────────────
        if fmt == "csv":
            self._export_report_csv(
                metadata, trials_df, best_rows, sections,
                health_report, report_dir,
            )
            return

        if fmt == "excel":
            self._export_report_excel(
                metadata, trials_df, best_rows, sections,
                health_report, report_dir,
            )
            return

        # ── HTML (default) ─────────────────────────────────────────────────
        try:
            html = generate_report(
                metadata, trials_df, figures, best_rows,
                sections=sections,
                health_report=health_report,
                theme=theme,
            )
        except Exception as exc:
            # Restore app palette on error so the UI doesn't stay in export theme
            if _switch_palette:
                _dsw.set_plot_theme(app_dark)
            QMessageBox.critical(
                self, "Report Error",
                f"Failed to generate report:\n{exc}"
            )
            return

        # ── Restore app display palette now that PNGs have been rasterised ─
        # generate_report() calls fig_to_base64() → fig.savefig() for every
        # figure, capturing all PNG data.  It is now safe to re-render the
        # live widgets back to the user's chosen app palette without affecting
        # anything that was just embedded in the HTML string.
        if _switch_palette:
            _dsw.set_plot_theme(app_dark)
            try:
                if getattr(self, "_design_space_panel", None) is not None:
                    self._design_space_panel.apply_theme(app_dark)
                if (getattr(self, "_design_space_dlg", None) is not None
                        and self._design_space_dlg is not self._design_space_panel):
                    self._design_space_dlg.apply_theme(app_dark)
            except Exception:
                pass
            try:
                from optuna.trial import TrialState as _TS_rest
                _obj_r  = (self._session_state.study_config.objectives
                           if self._session_state else [])
                _comp_r = ([t for t in self._study.trials
                            if t.state == _TS_rest.COMPLETE]
                           if self._study else [])
                if _comp_r and _obj_r:
                    self._convergence_widget.refresh(self._study, _obj_r)
                if _comp_r and len(_obj_r) >= 2:
                    self._pareto_widget.refresh(self._study, _obj_r)
            except Exception:
                pass

        try:
            report_path = write_report(html, report_dir)
        except Exception as exc:
            QMessageBox.critical(
                self, "Report Save Error",
                f"Failed to save report:\n{exc}"
            )
            return

        # ── Export individual PNGs (200 dpi, PowerPoint-ready) ─────────────
        plots_dir = ""
        try:
            plots_dir = export_plots_as_png(figures, report_path, dpi=200)
        except Exception:
            pass   # non-fatal — HTML report is still valid

        n_pngs = len([f for f in os.listdir(plots_dir) if f.endswith(".png")]) \
            if plots_dir and os.path.isdir(plots_dir) else 0

        self._set_status(
            f"Report saved: {os.path.basename(report_path)}"
            + (f"  |  {n_pngs} PNG(s) in …_plots/" if n_pngs else "")
        )

        png_note = (
            f"\n\n📁 Individual plots (200 dpi PNG) saved to:\n"
            f"  {os.path.basename(plots_dir)}/\n"
            f"  → drag these directly into PowerPoint, Word, etc."
        ) if n_pngs else ""

        pdf_note = (
            "\n\n💡 To export as PDF: open the HTML file in your browser "
            "→ File → Print → Save as PDF"
        )

        reply = QMessageBox.question(
            self,
            "Report Exported",
            f"HTML report saved to:\n{report_path}"
            f"{png_note}"
            f"{pdf_note}"
            f"\n\nOpen HTML report in browser now?",
            QMessageBox.Yes | QMessageBox.No,
        )
        if reply == QMessageBox.Yes:
            try:
                webbrowser.open(report_path)
            except Exception:
                pass   # non-fatal — user can open manually

    # ── CSV / Excel report helpers ─────────────────────────────────────────

    def _export_report_csv(
        self,
        metadata: dict,
        trials_df,
        best_rows: list,
        sections: set,
        health_report,
        report_dir: str,
    ) -> None:
        """Generate and save a CSV report; show a success message."""
        try:
            csv_text = generate_csv_report(
                metadata, trials_df, best_rows,
                sections=sections,
                health_report=health_report,
            )
        except Exception as exc:
            QMessageBox.critical(
                self, "CSV Report Error",
                f"Failed to generate CSV report:\n{exc}"
            )
            return

        try:
            report_path = write_report_csv(csv_text, report_dir)
        except Exception as exc:
            QMessageBox.critical(
                self, "CSV Save Error",
                f"Failed to save CSV report:\n{exc}"
            )
            return

        self._set_status(f"CSV report saved: {os.path.basename(report_path)}")
        reply = QMessageBox.question(
            self,
            "CSV Report Exported",
            f"CSV report saved to:\n{report_path}"
            f"\n\nOpen containing folder now?",
            QMessageBox.Yes | QMessageBox.No,
        )
        if reply == QMessageBox.Yes:
            try:
                import subprocess, sys as _sys
                folder = os.path.dirname(report_path)
                if _sys.platform == "win32":
                    subprocess.Popen(["explorer", folder])
                elif _sys.platform == "darwin":
                    subprocess.Popen(["open", folder])
                else:
                    subprocess.Popen(["xdg-open", folder])
            except Exception:
                pass   # non-fatal

    def _export_report_excel(
        self,
        metadata: dict,
        trials_df,
        best_rows: list,
        sections: set,
        health_report,
        report_dir: str,
    ) -> None:
        """Generate and save an Excel (.xlsx) report; show a success message."""
        try:
            xlsx_data = generate_excel_report(
                metadata, trials_df, best_rows,
                sections=sections,
                health_report=health_report,
            )
        except ImportError as exc:
            # openpyxl not installed — show a friendly error with install instructions
            QMessageBox.critical(
                self, "Excel Export — Missing Dependency",
                str(exc)
            )
            return
        except Exception as exc:
            QMessageBox.critical(
                self, "Excel Report Error",
                f"Failed to generate Excel report:\n{exc}"
            )
            return

        try:
            report_path = write_report_excel(xlsx_data, report_dir)
        except Exception as exc:
            QMessageBox.critical(
                self, "Excel Save Error",
                f"Failed to save Excel report:\n{exc}"
            )
            return

        self._set_status(f"Excel report saved: {os.path.basename(report_path)}")
        reply = QMessageBox.question(
            self,
            "Excel Report Exported",
            f"Excel report saved to:\n{report_path}"
            f"\n\nOpen containing folder now?",
            QMessageBox.Yes | QMessageBox.No,
        )
        if reply == QMessageBox.Yes:
            try:
                import subprocess, sys as _sys
                folder = os.path.dirname(report_path)
                if _sys.platform == "win32":
                    subprocess.Popen(["explorer", folder])
                elif _sys.platform == "darwin":
                    subprocess.Popen(["open", folder])
                else:
                    subprocess.Popen(["xdg-open", folder])
            except Exception:
                pass   # non-fatal

    # ══════════════════════════════════════════════════════════════════════
    # Helpers
    # ══════════════════════════════════════════════════════════════════════

    # ── DoE signal handlers ────────────────────────────────────────────────

    def _on_doe_readiness_changed(self, n_done: int, target: int) -> None:
        """
        Called when the DoE widget emits readiness_changed.
        Updates the compact readiness indicator in the ⚙ Settings tab.
        """
        pct = min(100, int(100 * n_done / max(1, target)))
        if pct >= 100:
            colour = "#2ecc71"   # green
            dot = "●"
        elif pct >= 50:
            colour = "#f39c12"   # amber
            dot = "●"
        else:
            colour = "#e74c3c"   # red
            dot = "●"
        self._compact_readiness_lbl.setText(
            f"Surrogate: {n_done}/{target} runs  "
            f"<span style='color:{colour}'>{dot}</span>"
        )
        self._compact_readiness_lbl.setTextFormat(Qt.TextFormat.RichText)

    def _on_sampler_switch_requested(self, sampler_name: str) -> None:
        """
        Called when the user clicks '🔀 Use This Sampler' in the Sampler Compare tab.

        Updates the sampler combo in the Settings tab, syncs the session config,
        and persists the change so it takes effect on the next 'Ask Next Batch'.
        """
        # Map display names to combo entries
        _name_map = {
            "TPE": "TPE",
            "Random": "Random",
            "CmaEs": "Random",   # CmaEs → falls back; NSGAII unsupported in combo
            "NSGAii": "NSGAII",
            "QMC": "Random",
        }
        combo_name = _name_map.get(sampler_name, sampler_name)
        # Try to set the combo to the exact name first, then the mapped name
        for candidate in (sampler_name, combo_name):
            idx = self._sampler_combo.findText(candidate)
            if idx >= 0:
                self._sampler_combo.setCurrentIndex(idx)
                break

        # Persist to session config
        if self._session_state:
            self._session_state.study_config.sampler_name = self._sampler_combo.currentText()
            from session_manager import SessionManager
            SessionManager.save(self._session_state)

        self._set_status(
            f"Active sampler switched to: {self._sampler_combo.currentText()}. "
            "Click 'Ask Next Batch' to use it."
        )

    def _on_start_bo_from_doe(self) -> None:
        """
        Called when the user clicks 'Start Optimisation' in the DoE tab.
        Switches to the ⚙ Settings tab and enables the Ask Next Batch button.
        """
        self._left_tabs.setCurrentIndex(0)   # ⚙ Settings tab
        self._ask_btn.setEnabled(True)
        # Show a brief banner informing the user that BO is now active
        self._resume_label.setText(
            "✅  <b>DoE phase complete.</b>  BO is now active — "
            "click <b>Ask Next Batch</b> to get the first suggested experiments."
        )
        self._resume_banner.show()
        self._set_status(
            "DoE complete. Surrogate seeded — click 'Ask Next Batch' to start BO."
        )

    def _update_window_title(self) -> None:
        """Update window title bar to show the current project name and owner."""
        if self._session_state and self._session_state.project_name:
            title = f"LabOpt — {self._session_state.project_name}"
            if self._session_state.owner:
                title += f"  [{self._session_state.owner}]"
        else:
            title = "LabOpt — Lab Optimiser"
        self.setWindowTitle(title)

    # ── System metrics logger (called every 60 s by QTimer) ───────────────

    def _log_system_metrics(self) -> None:
        """Log RSS memory, CPU %, and thread count for the current process."""
        try:
            import psutil, os as _os
            proc = psutil.Process(_os.getpid())
            mem_mb   = proc.memory_info().rss / (1024 * 1024)
            cpu_pct  = proc.cpu_percent(interval=None)   # non-blocking
            n_threads = proc.num_threads()
            n_trials = (
                len(self._study.trials) if self._study else 0
            )
            _log.info(
                "System metrics — RSS: %.1f MB  CPU: %.1f%%  "
                "Threads: %d  Trials: %d",
                mem_mb, cpu_pct, n_threads, n_trials,
            )
        except Exception:
            pass   # psutil not installed or OS error — silent skip

    def _set_status(self, msg: str) -> None:
        self._status_text.setText(f"Status: {msg}")

    def _update_pending_btn_state(self) -> None:
        """Enable the 'Enter Pending Results…' button iff there is a pending batch."""
        has_pending = bool(
            self._session_state and self._session_state.pending_batch
        )
        self._pending_results_btn.setEnabled(has_pending)

    def _action_enter_pending_results(self) -> None:
        """
        Open the BatchResultsDialog for the current pending batch.

        This is the primary way to re-enter results after closing the dialog
        (e.g. because experiments take 1–2 days).  The user can correct the
        actual composition values before submitting.
        """
        if not self._session_state or not self._session_state.pending_batch:
            QMessageBox.information(
                self,
                "No Pending Batch",
                "There is no pending batch to enter results for.\n"
                "Use 'Ask Next Batch' to generate a new suggestion.",
            )
            return
        if not self._study:
            QMessageBox.warning(
                self, "No Study",
                "Load a session first (File → Load Session…).",
            )
            return

        from optuna.trial import TrialState as _TS2
        _existing2 = [
            {"number": t.number, **t.params}
            for t in self._study.trials if t.state == _TS2.COMPLETE
        ]
        dlg = BatchResultsDialog(
            self._session_state.pending_batch,
            self._session_state.study_config.objectives,
            self._session_state,
            parent=self,
            existing_trials=_existing2,
            study=self._study,
        )
        dlg.results_submitted.connect(self._on_pending_results_submitted)
        dlg.exec()

    def _on_pending_results_submitted(self, results: list) -> None:
        """
        Handle results entered via the toolbar '📋 Enter Pending Results…' button.

        Tells Optuna, appends to CSV, clears the pending batch, and re-enables
        the 'Ask Next Batch' button.
        """
        if not self._session_state or not self._study:
            return
        trial_numbers = [r["trial_number"] for r in results]
        values_list   = [r["values"]        for r in results]
        # Append actual compositions + results to the experiment CSV
        self._append_results_to_csv(results)
        # Pass constrained params so the surrogate trains on feasible values.
        pending_by_num = {
            p["trial_number"]: p["params"]
            for p in (self._session_state.pending_batch or [])
        }
        constrained = [pending_by_num.get(n, {}) for n in trial_numbers]
        tell_batch(self._study, trial_numbers, values_list,
                   constrained, self._session_state.study_config)
        SessionManager.clear_pending_batch(self._session_state)
        self._resume_banner.hide()
        self._refresh_results_tables()
        self._update_status_bar()
        self._update_pending_btn_state()
        self._ask_btn.setEnabled(True)
        self._set_status("Results submitted. Ready for next batch.")
        QMessageBox.information(
            self, "Results Submitted",
            "Results recorded successfully. Ready to ask the next batch."
        )

    def _append_results_to_csv(self, results: list) -> None:
        """
        Append actual compositions + measured objective values to the experiment CSV.

        Handles file-lock errors (e.g. file open in Excel) with a Retry/Skip dialog
        so the user can close the conflicting program and retry without losing data.
        Results are always submitted to the Optuna study regardless of CSV outcome.
        """
        if not self._csv_path or not os.path.exists(self._csv_path):
            return   # no CSV to append to
        if not self._session_state:
            return
        cfg = self._session_state.study_config
        obj_cols = [o.column_name for o in cfg.objectives]

        # ── Build the rows to append (pure Python — no I/O) ───────────────
        rows = []
        for r in results:
            params = r.get("actual_params") or r.get("nominal_params") or {}
            row: dict = dict(params)
            for i, v in enumerate(r.get("values", [])):
                col = obj_cols[i] if i < len(obj_cols) else f"objective_{i}"
                row[col] = v
            rows.append(row)

        if not rows:
            return

        def _do_write() -> pd.DataFrame:
            """Read → merge → write.  Raises on any I/O error."""
            df_existing = pd.read_csv(self._csv_path)
            df_new      = pd.DataFrame(rows)
            for c in df_existing.columns:
                if c not in df_new.columns:
                    df_new[c] = float("nan")
            df_new = df_new[df_existing.columns]
            df_combined = pd.concat([df_existing, df_new], ignore_index=True)
            df_combined.to_csv(self._csv_path, index=False)
            return df_combined

        last_exc_msg = ""
        while True:
            try:
                df_combined = _do_write()
                self._df = df_combined
                return   # success
            except PermissionError as exc:
                last_exc_msg = str(exc)
                is_lock = True
            except OSError as exc:
                last_exc_msg = str(exc)
                is_lock = "access" in last_exc_msg.lower() or "locked" in last_exc_msg.lower()
            except Exception as exc:
                last_exc_msg = str(exc)
                is_lock = False

            if is_lock:
                msg = (
                    f"The CSV file appears to be open in another program (e.g. Excel):\n"
                    f"  {os.path.basename(self._csv_path)}\n\n"
                    f"Results were recorded in the study but could not be written to the CSV.\n\n"
                    f"Please close the file in other programs, then click Retry.\n"
                    f"Click Skip to continue without updating the CSV (you can add results manually later)."
                )
            else:
                msg = (
                    f"Could not write results to the CSV file:\n{last_exc_msg}\n\n"
                    f"Results were recorded in the study database.\n"
                    f"Click Retry to try again, or Skip to continue."
                )

            reply = QMessageBox.warning(
                self,
                "CSV Write Failed",
                msg,
                QMessageBox.Retry | QMessageBox.Ignore,
                QMessageBox.Retry,
            )
            if reply != QMessageBox.Retry:
                break   # user chose Skip/Ignore — give up gracefully
            # else: loop continues and tries again

    def _check_new_csv_rows_on_load(self, df: pd.DataFrame, cfg) -> None:
        """
        Called after a session reload detects the CSV file is still valid.

        Compares the CSV's loadable rows against trials already in the Optuna
        study.  If new rows with objective values exist (not yet in the study),
        offers to import them silently — no "Apply Objectives" click needed.

        Also checks whether any new rows with objective values match the
        parameters of the pending batch (the user ran the suggested experiments
        and added the results to the CSV).  If matches exist, the existing
        pending-batch banner already handles this via "Load Updated CSV…", so
        we only act when there is NO pending batch.

        Non-fatal: any exception is swallowed so a bad CSV never blocks reload.
        """
        if not self._study or not cfg.objectives:
            return
        try:
            from optuna_builder import _csv_params_to_internal, _param_fingerprint
            from optuna_builder import build_distributions as _build_dists
            from optuna.trial import TrialState as _TS

            # Existing complete trial fingerprints
            existing_fps = {
                _param_fingerprint(t.params)
                for t in self._study.trials
                if t.state == _TS.COMPLETE
            }

            # All valid trial dicts from the current CSV
            trial_dicts = load_trials_from_csv(df, cfg, skip_log=[])
            if not trial_dicts:
                return

            # Find rows whose fingerprint is NOT in the existing study
            dists = _build_dists(cfg)
            new_dicts = []
            for td in trial_dicts:
                internal = _csv_params_to_internal(td["params"], cfg)
                trial_params = {k: internal[k] for k in dists if k in internal}
                fp = _param_fingerprint(trial_params)
                if fp not in existing_fps:
                    new_dicts.append(td)

            if not new_dicts:
                return   # CSV is in sync with the study — nothing to do

            # Skip if there is a pending batch — the existing banner already
            # handles that case with "Load Updated CSV…".
            if self._session_state and self._session_state.pending_batch:
                return

            n_new = len(new_dicts)
            fname = os.path.basename(self._csv_path or "")
            reply = QMessageBox.question(
                self,
                "New Data Found",
                f"{n_new} new row(s) in '{fname}' are not yet in the study.\n\n"
                "These are rows that were added to the file after the last "
                "'Apply Objectives' and contain measured objective values.\n\n"
                "Import them into the surrogate model now?\n\n"
                "You can always import them later via 'Rebuild from CSV' "
                "in the Analysis tab.",
                QMessageBox.Yes | QMessageBox.No,
            )
            if reply == QMessageBox.Yes:
                added, skipped = load_historical_trials(
                    self._study, new_dicts, cfg
                )
                self._refresh_results_tables()
                self._update_status_bar()
                if self._df is not None:
                    self._refresh_design_space()
                self._set_status(
                    f"Imported {added} new trial(s) from '{fname}'. "
                    f"Session updated."
                )
                _log.info(
                    "New CSV rows imported on session load: %d added, %d skipped.",
                    added, skipped,
                )
        except Exception as exc:
            _log.debug("_check_new_csv_rows_on_load: %s", exc)

    def _refresh_design_space(
        self, suggestions: Optional[List[dict]] = None
    ) -> None:
        """
        Push fresh data to the Design Space dialog (if it is open).

        Parameters
        ----------
        suggestions : optional list of param-value dicts for the latest
                      suggested batch; if None the plot shows historical
                      data only (suggestions are cleared).
        """
        if self._df is None or not self._session_state:
            return
        if self._design_space_dlg is None:
            return  # dialog not opened yet — nothing to update
        cfg = self._session_state.study_config
        self._design_space_dlg.refresh(
            df=self._df,
            params=cfg.parameters,
            objectives=cfg.objectives,
            suggestions=suggestions,
            study_config=cfg,
        )

    def _action_open_design_space(self) -> None:
        """
        Switch to the 📊 Results tab where the Design Space is permanently embedded.

        The Design Space is no longer a floating popup — it lives in the right
        panel of the Results tab alongside Convergence, Pareto and Validation.
        """
        self._left_tabs.setCurrentIndex(1)   # switch to Results tab
        if self._df is not None and self._session_state:
            cfg = self._session_state.study_config
            self._design_space_dlg.refresh(
                df=self._df,
                params=cfg.parameters,
                objectives=cfg.objectives,
                suggestions=None,
                study_config=cfg,
            )
            if self._validation_results is not None:
                try:
                    self._design_space_dlg.set_validation_results(
                        self._validation_results
                    )
                except Exception:
                    pass

    # ══════════════════════════════════════════════════════════════════════
    # Trial invalidation / surrogate rebuild
    # ══════════════════════════════════════════════════════════════════════

    def _on_trial_checkbox_changed(self, item: QTableWidgetItem) -> None:
        """Update _invalid_trial_numbers and the Invalidate button label."""
        if item.column() != 0 or not (item.flags() & Qt.ItemIsUserCheckable):
            return
        row = item.row()
        # Trial number is in column 1 (offset=1 due to checkbox in col 0)
        trial_num_item = self._trials_table.item(row, 1)
        if trial_num_item is None:
            return
        try:
            trial_num = int(trial_num_item.text())
        except ValueError:
            return

        from PySide6.QtGui import QColor
        _INVALID_BG = QColor("#3d1a1a")

        if item.checkState() == Qt.Unchecked:
            self._invalid_trial_numbers.add(trial_num)
            # Colour the whole row red
            for c in range(self._trials_table.columnCount()):
                it = self._trials_table.item(row, c)
                if it:
                    it.setBackground(_INVALID_BG)
        else:
            self._invalid_trial_numbers.discard(trial_num)
            # Restore default background
            for c in range(self._trials_table.columnCount()):
                it = self._trials_table.item(row, c)
                if it:
                    it.setBackground(
                        self._trials_table.palette().color(
                            self._trials_table.palette().ColorRole.Base
                            if row % 2 == 0
                            else self._trials_table.palette().ColorRole.AlternateBase
                        )
                    )

        n_invalid = len(self._invalid_trial_numbers)
        self._invalidate_btn.setText(
            f"🗑 Invalidate Unchecked ({n_invalid})"
            if n_invalid else "🗑 Invalidate Unchecked (0)"
        )

    def _action_invalidate_unchecked(self) -> None:
        """
        Rebuild the Optuna study excluding all trials marked invalid (unchecked).

        This is a true undo — the rebuilt surrogate is mathematically identical
        to the state before those trials were added.
        """
        if not self._study or not self._session_state:
            QMessageBox.warning(self, "No Study", "No active session.")
            return

        if not self._invalid_trial_numbers:
            QMessageBox.information(
                self, "Nothing to Invalidate",
                "No trials are currently unchecked.\n\n"
                "Uncheck rows in the All Trials table to mark them as invalid,\n"
                "then click this button to remove them from the surrogate."
            )
            return

        n_invalid = len(self._invalid_trial_numbers)
        from optuna.trial import TrialState
        completed = [t for t in self._study.trials if t.state == TrialState.COMPLETE]
        n_keep = len(completed) - n_invalid

        reply = QMessageBox.question(
            self, "Invalidate Trials?",
            f"Remove {n_invalid} unchecked trial(s) from the surrogate model?\n\n"
            f"The study will be rebuilt with {n_keep} remaining trial(s).\n"
            f"This is reversible only by reloading the CSV or session.\n\n"
            f"Trial numbers to remove: {sorted(self._invalid_trial_numbers)}",
            QMessageBox.Yes | QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return

        try:
            cfg = self._session_state.study_config
            # Build trial_dicts from surviving COMPLETE trials only
            surviving = [t for t in completed
                         if t.number not in self._invalid_trial_numbers]
            trial_dicts = []
            for t in surviving:
                values = list(t.values) if t.values else ([t.value] if t.value is not None else [])
                trial_dicts.append({
                    "params": dict(t.params),
                    "values": values,
                    "user_attrs": dict(t.user_attrs) if t.user_attrs else {},
                })

            self._study = rebuild_study_without_trials(
                cfg,
                self._session_state.storage_path,
                self._session_state.study_name,
                trial_dicts,
            )
            self._invalid_trial_numbers.clear()
            self._invalidate_btn.setText("🗑 Invalidate Unchecked (0)")

            self._refresh_results_tables()
            self._update_status_bar()
            self._set_status(
                f"Surrogate rebuilt: {n_keep} trial(s) kept, "
                f"{n_invalid} removed.  Surrogate is now at t-{n_invalid} state."
            )
            _log.info("Invalidated %d trial(s); study rebuilt with %d.", n_invalid, n_keep)
        except Exception as exc:
            QMessageBox.critical(self, "Rebuild Error", str(exc))

    def _action_rebuild_from_csv(self) -> None:
        """
        Nuclear option: delete ALL trials and rebuild the study from the
        current CSV.  Use when the CSV has been cleaned (bad rows removed).
        """
        if not self._study or not self._session_state:
            QMessageBox.warning(self, "No Study", "No active session.")
            return
        if self._df is None or self._df.empty:
            QMessageBox.warning(
                self, "No CSV",
                "No CSV data is currently loaded.\n"
                "Load a cleaned CSV first, then click Rebuild from CSV."
            )
            return

        from optuna.trial import TrialState
        n_existing = len([t for t in self._study.trials if t.state == TrialState.COMPLETE])
        reply = QMessageBox.question(
            self, "Rebuild Study from CSV?",
            f"Delete all {n_existing} existing trial(s) and rebuild the\n"
            f"surrogate from the current CSV ({len(self._df)} rows)?\n\n"
            "Use this when you have already cleaned the CSV by removing\n"
            "bad rows.  All in-memory trial history will be replaced.\n\n"
            "This cannot be undone without reloading the original session.",
            QMessageBox.Yes | QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return

        try:
            cfg = self._session_state.study_config
            trial_dicts = load_trials_from_csv(self._df, cfg)
            self._study = rebuild_study_without_trials(
                cfg,
                self._session_state.storage_path,
                self._session_state.study_name,
                trial_dicts,
            )
            self._invalid_trial_numbers.clear()
            self._invalidate_btn.setText("🗑 Invalidate Unchecked (0)")

            self._refresh_results_tables()
            self._update_status_bar()
            n_new = len([t for t in self._study.trials if t.state == TrialState.COMPLETE])
            self._set_status(
                f"Study rebuilt from CSV: {n_new} trial(s) loaded "
                f"(was {n_existing})."
            )
            _log.info("Rebuilt study from CSV: %d → %d trials.", n_existing, n_new)
        except Exception as exc:
            QMessageBox.critical(self, "Rebuild Error", str(exc))

    def _action_restore_all_valid(self) -> None:
        """Re-check all rows in the All Trials table (undo all unchecking)."""
        self._invalid_trial_numbers.clear()
        # Unblock signals temporarily so we don't re-trigger _on_trial_checkbox_changed
        self._trials_table.blockSignals(True)
        for r in range(self._trials_table.rowCount()):
            cb_item = self._trials_table.item(r, 0)
            if cb_item and (cb_item.flags() & Qt.ItemIsUserCheckable):
                cb_item.setCheckState(Qt.Checked)
        self._trials_table.blockSignals(False)
        # Restore all row backgrounds
        self._refresh_results_tables()
        self._invalidate_btn.setText("🗑 Invalidate Unchecked (0)")
        self._set_status("All trials restored to valid state.")

    def _action_about(self) -> None:
        QMessageBox.information(
            self,
            "About LabOpt",
            "LabOpt — Lab Optimisation Tool\n\n"
            "Built with Optuna + PySide6\n\n"
            "Supports:\n"
            "  • CSV-seeded historical trials\n"
            "  • Dead regions (excluded parameter zones)\n"
            "  • Multi-objective optimisation (Pareto front)\n"
            "  • Batched experiment suggestions\n"
            "  • Full session persistence (close & resume)\n"
            "  • TPE / NSGAII / Random / GP samplers",
        )

    # ══════════════════════════════════════════════════════════════════════
    # Theme management
    # ══════════════════════════════════════════════════════════════════════

    def _apply_theme(self, dark: bool) -> None:
        """Apply dark or light theme to the whole application and update themed widgets."""
        app = QApplication.instance()
        if app is not None:
            app.setStyleSheet(DARK_STYLESHEET if dark else LIGHT_STYLESHEET)

        # Update matplotlib plot themes (Catppuccin Mocha ↔ Catppuccin Latte)
        try:
            import design_space_widget as _dsw
            _dsw.set_plot_theme(dark)
        except Exception:
            pass
        # Cascade to all embedded plot widgets
        if getattr(self, "_design_space_panel", None) is not None:
            try:
                self._design_space_panel.apply_theme(dark)
            except Exception:
                pass

        # Re-render convergence / pareto plots with the new palette.
        # These widgets store no reference to the study, so we pass it here.
        if self._study and self._session_state:
            try:
                from optuna.trial import TrialState as _TS_theme
                _obj_th  = self._session_state.study_config.objectives
                _comp_th = [t for t in self._study.trials
                            if t.state == _TS_theme.COMPLETE]
                if _comp_th and _obj_th:
                    self._convergence_widget.refresh(self._study, _obj_th)
                if _comp_th and len(_obj_th) >= 2:
                    self._pareto_widget.refresh(self._study, _obj_th)
            except Exception:
                pass

        # Data workshop table uses hardcoded QColor — not covered by stylesheet
        if getattr(self, "_data_table", None) is not None:
            try:
                self._data_table.apply_theme(dark)
            except Exception:
                pass

        # Warning label (theme-specific amber style)
        self._warning_label.setStyleSheet(
            _WARN_STYLE_DARK if dark else _WARN_STYLE_LIGHT
        )
        # Resume banner
        self._resume_banner.setStyleSheet(
            _BANNER_STYLE_DARK if dark else _BANNER_STYLE_LIGHT
        )

        # Persist choice
        QSettings().setValue("dark_mode", dark)

    def _action_toggle_theme(self) -> None:
        """Called when the user clicks View → Dark Mode (checkable action)."""
        self._apply_theme(self._dark_mode_action.isChecked())

    # ══════════════════════════════════════════════════════════════════════
    # In-app documentation viewer
    # ══════════════════════════════════════════════════════════════════════

    def _action_show_how_to_use(self) -> None:
        """Help → How to Use… — shows §3 of DOCUMENTATION.md in a QTextBrowser."""
        doc_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "DOCUMENTATION.md")
        if not os.path.exists(doc_path):
            QMessageBox.warning(
                self, "Documentation Not Found",
                f"Could not find DOCUMENTATION.md at:\n{doc_path}"
            )
            return

        with open(doc_path, "r", encoding="utf-8") as fh:
            content = fh.read()

        # Extract §3 (How to Use) through end of §3 (before §4)
        start = content.find("## 3. How to Use")
        end   = content.find("\n## 4.", start) if start != -1 else -1
        if start == -1:
            section_text = content          # fallback: show everything
        elif end == -1:
            section_text = content[start:]
        else:
            section_text = content[start:end]

        html = _markdown_to_html(section_text)

        dlg = QDialog(self)
        dlg.setWindowTitle("How to Use LabOpt")
        dlg.resize(820, 640)

        vbox = QVBoxLayout(dlg)
        vbox.setContentsMargins(8, 8, 8, 8)
        vbox.setSpacing(6)

        browser = QTextBrowser()
        browser.setOpenExternalLinks(False)
        browser.setHtml(html)
        vbox.addWidget(browser, stretch=1)

        close_btn = QPushButton("Close")
        close_btn.setFixedWidth(100)
        close_btn.clicked.connect(dlg.accept)
        btn_row = QHBoxLayout()
        btn_row.addStretch()
        btn_row.addWidget(close_btn)
        vbox.addLayout(btn_row)

        dlg.exec()

    # ══════════════════════════════════════════════════════════════════════
    # Data Workshop handlers
    # ══════════════════════════════════════════════════════════════════════

    def _build_workshop_skip_map(
        self, df: "pd.DataFrame"
    ) -> "Optional[dict]":
        """
        Build a ``{1-based_row: reason_str}`` dict from ``load_trials_from_csv``
        for the Data Workshop status column.

        Returns ``None`` when no study / objectives are configured yet
        (the status column will show "– No study" for all rows).
        """
        if self._session_state is None:
            return None
        cfg = self._session_state.study_config
        if not cfg.objectives:
            return None
        skip_log: List[dict] = []
        try:
            load_trials_from_csv(df, cfg, skip_log=skip_log)
        except Exception:
            return None
        skip_map: dict = {}
        for entry in skip_log:
            skip_map[entry["row"]] = entry["reason"]
        return skip_map

    def _workshop_populate_table(self) -> None:
        """
        Populate the DataTableWidget with the current edited DataFrame and
        rejection status.  Called when the Data tab becomes visible for the
        first time (or after a reload / apply / reset).
        """
        if self._data_table is None or self._data_workshop is None:
            return

        # Apply edit log to raw data
        if self._df_raw is not None and self._edit_log:
            df_edited, warnings = self._edit_log.apply(self._df_raw)
        elif self._df is not None:
            df_edited = self._df.copy()
            warnings = []
        else:
            return

        skip_map = self._build_workshop_skip_map(df_edited)
        self._data_table.load_data(df_edited, skip_map, warnings or None)

        # Update left-dock sidebar counts and column dropdown
        from collections import Counter as _C
        counts = _C(skip_map.values()) if skip_map else {}
        self._data_workshop.set_rejection_summary(
            len(df_edited), dict(counts)
        )
        self._data_workshop.set_edit_log_count(
            len(self._edit_log),
            [f"{op.op}: {op.params}" for op in self._edit_log.ops],
        )
        if not df_edited.empty:
            self._data_workshop.set_column_list(list(df_edited.columns))
        if self._csv_path:
            self._data_workshop.set_file_path(self._csv_path)

    def _on_workshop_reload(self, options_dict: dict) -> None:
        """Reload the file from disk with new LoadOptions."""
        if not self._csv_path:
            return
        try:
            opts = LoadOptions.from_dict(options_dict)
            df = load_file(self._csv_path, opts)
        except Exception as exc:
            from PySide6.QtWidgets import QMessageBox
            QMessageBox.critical(self, "Reload Error", str(exc))
            return

        self._df_raw = df.copy()
        self._df     = df.copy()

        # Persist load_options to session
        if self._session_state:
            self._session_state.load_options = options_dict
            SessionManager.save(self._session_state)

        self._workshop_populate_table()
        self._set_status(
            f"File reloaded with custom options: "
            f"delim={options_dict.get('delimiter','auto')}, "
            f"decimal={options_dict.get('decimal','auto')}"
        )

    def _on_workshop_preview(self) -> None:
        """Re-evaluate rejection status without committing to the study."""
        if self._data_table is None:
            return
        df = self._data_table.get_dataframe()
        skip_map = self._build_workshop_skip_map(df)
        # Refresh only the skip_map — keep the user's edits in the table
        self._data_table.load_data(df, skip_map)

        from collections import Counter as _C
        counts = _C(skip_map.values()) if skip_map else {}
        if self._data_workshop:
            self._data_workshop.set_rejection_summary(len(df), dict(counts))
        self._set_status("Rejection status preview updated.")

    def _on_workshop_apply(self) -> None:
        """
        Commit the current edited DataFrame to the study.
        1. Save edit log to session.
        2. Reload trials from edited data.
        3. Rebuild the surrogate model.
        """
        if self._data_table is None or self._session_state is None or self._study is None:
            from PySide6.QtWidgets import QMessageBox
            QMessageBox.warning(
                self, "Cannot Apply",
                "A session with objectives must be active before applying data edits."
            )
            return

        df_edited = self._data_table.get_dataframe()

        # Save edit log to session JSON
        self._session_state.data_edits = self._edit_log.to_list()
        SessionManager.save(self._session_state)

        # Rebuild the study from the edited DataFrame
        cfg = self._session_state.study_config
        trial_dicts = load_trials_from_csv(df_edited, cfg)
        try:
            self._study = rebuild_study_without_trials(
                cfg,
                self._session_state.storage_path,
                self._session_state.study_name,
                trial_dicts,
            )
        except Exception as exc:
            from PySide6.QtWidgets import QMessageBox
            QMessageBox.critical(self, "Apply Error", str(exc))
            return

        # Update main app df to the edited version
        self._df = df_edited

        self._refresh_results_tables()
        self._update_status_bar()
        n_loaded = len(trial_dicts)
        self._set_status(
            f"Data Workshop applied: {n_loaded} trials loaded from edited dataset."
        )
        _log.info("Data Workshop applied: %d trials.", n_loaded)

        # Refresh preview
        self._on_workshop_preview()

    def _on_workshop_reset(self) -> None:
        """Clear the edit log and reload the raw file."""
        self._edit_log.clear()

        # Reload raw file
        if self._df_raw is not None:
            self._df = self._df_raw.copy()
        elif self._csv_path:
            try:
                self._df = load_csv(self._csv_path)
                self._df_raw = self._df.copy()
            except Exception:
                pass

        # Persist cleared edit log to session
        if self._session_state:
            self._session_state.data_edits = []
            SessionManager.save(self._session_state)

        self._workshop_populate_table()
        self._set_status("Data Workshop reset to original file.")

    def _on_workshop_filter(self, mode: str, reason: str) -> None:
        """Forward filter changes to the DataTableWidget."""
        if self._data_table is not None:
            self._data_table.set_filter(mode, reason)

    def _on_workshop_fill_col(self, col: str, method: str, value: object) -> None:
        """Fill empty cells in a column and record the operation in the edit log."""
        if self._data_table is None:
            return
        df = self._data_table.get_dataframe()
        if col not in df.columns:
            return

        # Push to edit log
        op = DataEditLog.fill_col(col, method, value)
        self._edit_log.push(op)

        # Apply to the current in-memory df inside the table
        df_copy = df.copy()
        series = df_copy[col]
        if method == "mean":
            fill_val = series.mean()
        elif method == "median":
            fill_val = series.median()
        elif method == "zero":
            fill_val = 0
        elif method == "constant":
            fill_val = value
        elif method == "ffill":
            df_copy[col] = series.ffill()
            fill_val = None
        elif method == "bfill":
            df_copy[col] = series.bfill()
            fill_val = None
        else:
            fill_val = None

        if fill_val is not None:
            df_copy[col] = series.fillna(fill_val)

        # Update the model
        from data_table_widget import DataTableModel
        self._data_table._model.set_data(df_copy, None)
        skip_map = self._build_workshop_skip_map(df_copy)
        self._data_table._model.set_data(df_copy, skip_map)
        self._data_table._update_status_label()
        self._data_table._update_pagination_ui()

        if self._data_workshop:
            self._data_workshop.set_edit_log_count(
                len(self._edit_log),
                [f"{op2.op}: {op2.params}" for op2 in self._edit_log.ops],
            )
        self._set_status(
            f"Filled empty cells in '{col}' with {method}."
        )

    def _on_workshop_set_dtype(self, col: str, dtype: str) -> None:
        """Change a column's data type and record the operation in the edit log."""
        if self._data_table is None:
            return
        df = self._data_table.get_dataframe()
        if col not in df.columns:
            return

        op = DataEditLog.set_dtype(col, dtype)
        self._edit_log.push(op)

        # Apply immediately to the in-memory df
        df_copy = df.copy()
        if dtype == "numeric":
            df_copy[col] = pd.to_numeric(df_copy[col], errors="coerce")
        elif dtype == "text":
            df_copy[col] = df_copy[col].astype(str).replace("nan", "")
        elif dtype in ("bool", "int"):
            # int: attempt numeric coercion then round
            df_copy[col] = pd.to_numeric(df_copy[col], errors="coerce")
            if dtype == "int":
                df_copy[col] = df_copy[col].round().astype("Int64")

        skip_map = self._build_workshop_skip_map(df_copy)
        self._data_table._model.set_data(df_copy, skip_map)
        self._data_table._update_status_label()
        self._data_table._update_pagination_ui()

        if self._data_workshop:
            self._data_workshop.set_edit_log_count(
                len(self._edit_log),
                [f"{op2.op}: {op2.params}" for op2 in self._edit_log.ops],
            )
        self._set_status(f"Column '{col}' type set to {dtype}.")

    def _on_workshop_col_rename(self, old_name: str, new_name: str) -> None:
        """Rename a column in the table and record the operation in the edit log."""
        if self._data_table is None:
            return
        # The table model might have already applied the rename (from header context menu)
        # or it might not have (from the tools panel button).
        # Attempt model rename — it's a no-op if already done.
        self._data_table._model.rename_column(old_name, new_name)

        op = DataEditLog.rename_col(old_name, new_name)
        self._edit_log.push(op)

        if self._data_workshop:
            self._data_workshop.set_edit_log_count(
                len(self._edit_log),
                [f"{op2.op}: {op2.params}" for op2 in self._edit_log.ops],
            )
        self._set_status(f"Column renamed: '{old_name}' → '{new_name}'.")

    def _on_workshop_col_drop(self, col_name: str) -> None:
        """Drop a column from the table and record the operation in the edit log."""
        if self._data_table is None:
            return
        # Table model may have already applied (from header context menu)
        self._data_table._model.drop_column(col_name)

        op = DataEditLog.drop_col(col_name)
        self._edit_log.push(op)

        if self._data_workshop:
            self._data_workshop.set_edit_log_count(
                len(self._edit_log),
                [f"{op2.op}: {op2.params}" for op2 in self._edit_log.ops],
            )
        self._set_status(f"Column '{col_name}' dropped.")

    def _on_data_table_cell_edited(
        self, row_idx: int, col_name: str, value: object
    ) -> None:
        """
        Called when the user double-clicks and edits a cell in the DataTableWidget.
        Records a set_cell operation in the edit log.
        """
        if self._df_raw is None or self._data_table is None:
            return
        df = self._data_table.get_dataframe()
        # Build op with row hash for external-change detection
        if 0 <= row_idx < len(df):
            df_row_series = df.iloc[row_idx]
        else:
            df_row_series = None
        op = DataEditLog.set_cell(row_idx, col_name, value, df_row_series)
        self._edit_log.push(op)

        if self._data_workshop:
            self._data_workshop.set_edit_log_count(
                len(self._edit_log),
                [f"{op2.op}: {op2.params}" for op2 in self._edit_log.ops],
            )

    # ══════════════════════════════════════════════════════════════════════
    # Close event — save session before exit
    # ══════════════════════════════════════════════════════════════════════

    def closeEvent(self, event) -> None:  # type: ignore[override]
        if self._session_state:
            if self._session_state.pending_batch:
                n = len(self._session_state.pending_batch)
                reply = QMessageBox.question(
                    self,
                    "Pending Trials",
                    f"You have {n} suggested trial(s) awaiting lab results.\n\n"
                    "The session will be saved automatically.\n"
                    "When your experiments are done, reopen the app, reload\n"
                    "this session, then click  📋 Enter Pending Results…  in\n"
                    "the toolbar to submit your measurements.\n\n"
                    "Close anyway?",
                    QMessageBox.Yes | QMessageBox.No,
                )
                if reply != QMessageBox.Yes:
                    event.ignore()
                    return
            # Sync UI state into config then save
            self._sync_config_from_ui()
            # Persist Data Workshop edit log before closing
            self._session_state.data_edits = self._edit_log.to_list()
            SessionManager.save(self._session_state)

        _log.info("Application closing — session saved: %s",
                  bool(self._session_state))
        if self._worker and self._worker.isRunning():
            self._worker.stop()
            self._worker.wait(3000)

        event.accept()
