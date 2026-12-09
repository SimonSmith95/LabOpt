"""
data_workshop_widget.py
=======================
Left-dock "Data" tab widget for the Data Workshop.
"""
from __future__ import annotations

from typing import List, Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from csv_loader import FORMAT_DISPLAY_NAMES, LoadOptions, get_file_sheet_names


# ── Helpers ───────────────────────────────────────────────────────────────────

def _section_label(text: str) -> QLabel:
    lbl = QLabel(text)
    lbl.setStyleSheet("color: #89b4fa; font-weight: bold; font-size: 11px;")
    return lbl


# ── Fill Empty dialog ─────────────────────────────────────────────────────────

class _FillEmptyDialog(QDialog):
    """Small dialog for choosing fill method and optional constant value."""

    def __init__(self, col_name: str, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Fill Empty Cells")
        self.setMinimumWidth(300)
        layout = QVBoxLayout(self)

        layout.addWidget(QLabel(f"Fill empty cells in column:  <b>{col_name}</b>"))

        form = QFormLayout()
        self._method_combo = QComboBox()
        self._method_combo.addItems(["Mean", "Median", "Zero (0)", "Forward-fill", "Back-fill", "Constant…"])
        self._method_combo.currentIndexChanged.connect(self._on_method_changed)
        form.addRow("Method:", self._method_combo)

        self._const_le = QLineEdit()
        self._const_le.setPlaceholderText("Enter constant value")
        self._const_le.setEnabled(False)
        form.addRow("Constant:", self._const_le)
        layout.addLayout(form)

        btns = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        layout.addWidget(btns)

    def _on_method_changed(self, idx: int) -> None:
        self._const_le.setEnabled(idx == 5)  # "Constant…"

    def get_method(self) -> str:
        mapping = {
            0: "mean", 1: "median", 2: "zero",
            3: "ffill", 4: "bfill", 5: "constant",
        }
        return mapping.get(self._method_combo.currentIndex(), "mean")

    def get_value(self):
        """Return the constant value (None unless method == "constant")."""
        if self.get_method() != "constant":
            return None
        text = self._const_le.text().strip()
        try:
            return float(text)
        except ValueError:
            return text if text else None


# ── DataWorkshopWidget ────────────────────────────────────────────────────────

class DataWorkshopWidget(QWidget):
    """
    Left-dock tab widget for the Data Workshop.

    Use :meth:`set_file_path` to tell the widget which file is currently
    loaded (updates sheet selector, format label, etc.).
    Use :meth:`set_edit_log_count` to update the pending-ops badge.
    Use :meth:`set_rejection_summary` to update the filter group counts.
    Use :meth:`set_column_list` to populate the target-column dropdown.
    """

    # Signals ──────────────────────────────────────────────────────────────────
    reload_requested          = Signal(dict)         # LoadOptions.to_dict()
    preview_requested         = Signal()
    apply_requested           = Signal()
    reset_requested           = Signal()
    filter_changed            = Signal(str, str)     # mode, reason
    fill_col_requested        = Signal(str, str, object)  # col, method, value
    set_dtype_requested       = Signal(str, str)     # col, dtype
    find_duplicates_requested = Signal()
    # Column operations forwarded from the tools panel buttons
    col_renamed_from_tools    = Signal(str, str)     # old_name, new_name
    col_dropped_from_tools    = Signal(str)          # col_name

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._current_path: str = ""
        self._sheet_names: List[str] = []
        self._edit_log_count: int = 0
        self._build_ui()

    # ── UI construction ───────────────────────────────────────────────────────

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # Scrollable content
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setStyleSheet("QScrollArea { border: none; }")
        content = QWidget()
        vbox = QVBoxLayout(content)
        vbox.setContentsMargins(6, 6, 6, 6)
        vbox.setSpacing(8)

        # ── 1. Load Options ───────────────────────────────────────────────────
        load_grp = QGroupBox("Load Options")
        load_form = QFormLayout(load_grp)
        load_form.setSpacing(4)

        # Format (read-only display — set by host after file open)
        self._fmt_lbl = QLabel("—")
        self._fmt_lbl.setStyleSheet("color: #bac2de;")
        load_form.addRow("Format:", self._fmt_lbl)

        # Delimiter
        self._delim_combo = QComboBox()
        self._delim_combo.addItems(["Auto-detect", "Comma  ( , )", "Semicolon  ( ; )", "Tab  ( \\t )", "Pipe  ( | )", "Space"])
        self._delim_combo.setToolTip(
            "Column separator used in text files (CSV / TSV).\n"
            "'Auto-detect' uses Python's csv sniffer."
        )
        load_form.addRow("Delimiter:", self._delim_combo)

        # Decimal separator
        self._decimal_combo = QComboBox()
        self._decimal_combo.addItems(["Auto-detect", "Dot  ( . )  — US/UK", "Comma  ( , )  — SE/EU"])
        self._decimal_combo.setToolTip(
            "Decimal point character used in numeric columns.\n"
            "Swedish/EU format uses a comma: 3,14 instead of 3.14."
        )
        load_form.addRow("Decimal:", self._decimal_combo)

        # Encoding
        self._enc_combo = QComboBox()
        self._enc_combo.addItems(["Auto-detect", "UTF-8-BOM (Excel)", "UTF-8", "Latin-1", "CP-1252 (Windows)"])
        self._enc_combo.setToolTip(
            "Character encoding for text files.\n"
            "'Auto-detect' tries UTF-8-BOM, UTF-8, then Latin-1 in order."
        )
        load_form.addRow("Encoding:", self._enc_combo)

        # Sheet / key (hidden for non-tabular formats)
        self._sheet_combo = QComboBox()
        self._sheet_combo.setToolTip(
            "Worksheet (Excel / ODS) or dataset key (HDF5) to load.\n"
            "Only visible for multi-sheet formats."
        )
        self._sheet_row_lbl = QLabel("Sheet / Key:")
        load_form.addRow(self._sheet_row_lbl, self._sheet_combo)
        self._sheet_row_lbl.setVisible(False)
        self._sheet_combo.setVisible(False)

        # Header row
        self._header_spin = QSpinBox()
        self._header_spin.setRange(0, 20)
        self._header_spin.setValue(0)
        self._header_spin.setToolTip(
            "0-based row index to use as the column header.\n"
            "0 = first row (default). Set to 1 if the file has a title row above the headers."
        )
        load_form.addRow("Header row:", self._header_spin)

        reload_btn = QPushButton("Reload with these settings")
        reload_btn.setToolTip(
            "Re-read the file from disk using the options above.\n"
            "Useful when auto-detection chose the wrong delimiter or encoding."
        )
        reload_btn.clicked.connect(self._on_reload_clicked)
        load_form.addRow("", reload_btn)

        vbox.addWidget(load_grp)

        # ── 2. Row Filter ─────────────────────────────────────────────────────
        filter_grp = QGroupBox("Row Filter")
        filter_vbox = QVBoxLayout(filter_grp)
        filter_vbox.setSpacing(4)

        # Toggle buttons: All | Accepted | Rejected
        toggle_row = QHBoxLayout()
        self._all_btn      = QPushButton("All")
        self._ok_btn       = QPushButton("Accepted")
        self._reject_btn   = QPushButton("Rejected")
        for btn in (self._all_btn, self._ok_btn, self._reject_btn):
            btn.setCheckable(True)
            btn.setFixedHeight(26)
            toggle_row.addWidget(btn)
        self._all_btn.setChecked(True)
        self._filter_btn_grp = QButtonGroup(self)
        self._filter_btn_grp.setExclusive(True)
        self._filter_btn_grp.addButton(self._all_btn,    0)
        self._filter_btn_grp.addButton(self._ok_btn,     1)
        self._filter_btn_grp.addButton(self._reject_btn, 2)
        self._filter_btn_grp.buttonClicked.connect(self._on_filter_toggle)
        filter_vbox.addLayout(toggle_row)

        # Reason sub-filter (only meaningful when "Rejected" is active)
        reason_row = QHBoxLayout()
        reason_row.addWidget(QLabel("Reason:"))
        self._reason_combo = QComboBox()
        self._reason_combo.addItem("All reasons")
        self._reason_combo.setToolTip("Further restrict rejected rows to a specific rejection reason.")
        self._reason_combo.currentIndexChanged.connect(self._on_filter_toggle)
        reason_row.addWidget(self._reason_combo, stretch=1)
        filter_vbox.addLayout(reason_row)

        # Summary label
        self._summary_lbl = QLabel("No data loaded.")
        self._summary_lbl.setStyleSheet("color: #6c6f85; font-size: 10px;")
        self._summary_lbl.setWordWrap(True)
        filter_vbox.addWidget(self._summary_lbl)

        vbox.addWidget(filter_grp)

        # ── 3. Column Tools ───────────────────────────────────────────────────
        tools_grp = QGroupBox("Column Tools")
        tools_vbox = QVBoxLayout(tools_grp)
        tools_vbox.setSpacing(4)

        tools_vbox.addWidget(_section_label("Target column:"))
        # Dropdown of available column names (populated via set_column_list)
        self._col_combo = QComboBox()
        self._col_combo.setEditable(True)       # allow typing a custom name
        self._col_combo.setInsertPolicy(QComboBox.NoInsert)
        self._col_combo.setToolTip(
            "Select the column to act on from the dropdown, or type its name.\n"
            "The list is populated from the currently loaded dataset.\n"
            "You can also right-click any column header in the table."
        )
        self._col_combo.lineEdit().setPlaceholderText("Select or type column name…")
        tools_vbox.addWidget(self._col_combo)

        # Rename
        rename_btn = QPushButton("Rename Column…")
        rename_btn.setToolTip("Rename the target column.")
        rename_btn.clicked.connect(self._on_rename_clicked)
        tools_vbox.addWidget(rename_btn)

        # Drop
        drop_btn = QPushButton("Drop Column")
        drop_btn.setToolTip(
            "Remove the target column from the working dataset.\n"
            "Recorded in the edit log — can be undone via Reset."
        )
        drop_btn.clicked.connect(self._on_drop_clicked)
        tools_vbox.addWidget(drop_btn)

        # Fill empty
        fill_btn = QPushButton("Fill Empty Cells…")
        fill_btn.setToolTip(
            "Replace NaN / empty cells in the target column with a computed\n"
            "or constant value (mean, median, zero, forward-fill, constant)."
        )
        fill_btn.clicked.connect(self._on_fill_clicked)
        tools_vbox.addWidget(fill_btn)

        # Set type
        type_row = QHBoxLayout()
        type_row.addWidget(QLabel("Set type:"))
        self._type_combo = QComboBox()
        self._type_combo.addItems(["Numeric (float)", "Integer", "Text / categorical", "Boolean"])
        type_row.addWidget(self._type_combo, stretch=1)
        set_type_btn = QPushButton("Apply")
        set_type_btn.setFixedWidth(55)
        set_type_btn.clicked.connect(self._on_set_type_clicked)
        type_row.addWidget(set_type_btn)
        tools_vbox.addLayout(type_row)

        # Find duplicates
        dup_btn = QPushButton("Find / Highlight Duplicates")
        dup_btn.setToolTip(
            "Re-run duplicate detection and refresh the Status column.\n"
            "Rows with identical parameter values will be shown as 'Duplicate'."
        )
        dup_btn.clicked.connect(self.find_duplicates_requested)
        tools_vbox.addWidget(dup_btn)

        vbox.addWidget(tools_grp)

        # ── 4. Edit Log / Actions ─────────────────────────────────────────────
        actions_grp = QGroupBox("Edit Log & Actions")
        actions_vbox = QVBoxLayout(actions_grp)
        actions_vbox.setSpacing(6)

        self._edit_log_lbl = QLabel("Edit log: 0 pending operations")
        self._edit_log_lbl.setStyleSheet("color: #6c6f85; font-size: 10px;")
        self._edit_log_lbl.setWordWrap(True)
        actions_vbox.addWidget(self._edit_log_lbl)

        self._preview_btn = QPushButton("Preview Rejection Status")
        self._preview_btn.setToolTip(
            "Re-evaluate which rows will be accepted as training trials\n"
            "based on the current objectives and the edited data.\n\n"
            "The Status column in the table updates immediately.\n"
            "No changes are committed to the study."
        )
        self._preview_btn.clicked.connect(self.preview_requested)
        actions_vbox.addWidget(self._preview_btn)

        self._apply_btn = QPushButton("Apply to Study")
        self._apply_btn.setToolTip(
            "Commit the edited dataset to the surrogate model:\n"
            "  1. Saves the edit log to the session file.\n"
            "  2. Re-runs trial loading from the edited DataFrame.\n"
            "  3. Rebuilds the Optuna study with the new data.\n\n"
            "This is equivalent to 'Rebuild from CSV' but uses the\n"
            "cleaned / edited data instead of the raw file."
        )
        from PySide6.QtGui import QFont as _QFont
        _bold = _QFont()
        _bold.setBold(True)
        self._apply_btn.setFont(_bold)
        self._apply_btn.setMinimumHeight(36)
        self._apply_btn.clicked.connect(self._on_apply_clicked)
        actions_vbox.addWidget(self._apply_btn)

        self._reset_btn = QPushButton("Reset to File")
        self._reset_btn.setToolTip(
            "Discard ALL pending edits and reload the original file.\n"
            "The edit log will be cleared.  Previously applied edits\n"
            "(committed to the study) are not affected."
        )
        self._reset_btn.clicked.connect(self._on_reset_clicked)
        actions_vbox.addWidget(self._reset_btn)

        vbox.addWidget(actions_grp)

        vbox.addStretch()
        scroll.setWidget(content)
        outer.addWidget(scroll, stretch=1)

    # ── Public API ────────────────────────────────────────────────────────────

    def set_file_path(self, path: str) -> None:
        """
        Update the widget for a newly loaded file.
        * Updates the format label.
        * Populates the sheet / key selector for multi-sheet formats.
        """
        import os as _os
        self._current_path = path
        ext = _os.path.splitext(path)[1].lower()
        fmt_name = FORMAT_DISPLAY_NAMES.get(ext, f"Unknown ({ext})")
        self._fmt_lbl.setText(fmt_name)

        # Sheet / key selector
        sheets = get_file_sheet_names(path)
        is_multi = bool(sheets)
        self._sheet_row_lbl.setVisible(is_multi)
        self._sheet_combo.setVisible(is_multi)
        if is_multi:
            self._sheet_combo.blockSignals(True)
            self._sheet_combo.clear()
            self._sheet_combo.addItems(sheets)
            self._sheet_combo.blockSignals(False)

        # For non-tabular formats hide delimiter / decimal / encoding
        is_text = ext in (".csv", ".tsv", ".txt")
        self._delim_combo.setEnabled(is_text)
        self._decimal_combo.setEnabled(is_text)
        self._enc_combo.setEnabled(is_text)

    def set_column_list(self, columns: List[str]) -> None:
        """Populate the target-column dropdown with the current column names."""
        current = self._col_combo.currentText()
        self._col_combo.blockSignals(True)
        self._col_combo.clear()
        self._col_combo.addItems(columns)
        # Restore previous selection if it still exists
        idx = self._col_combo.findText(current)
        if idx >= 0:
            self._col_combo.setCurrentIndex(idx)
        elif columns:
            self._col_combo.setCurrentIndex(0)
        self._col_combo.blockSignals(False)

    def set_edit_log_count(self, count: int, descriptions: Optional[List[str]] = None) -> None:
        """Update the edit log badge and optional description list."""
        self._edit_log_count = count
        if count == 0:
            self._edit_log_lbl.setText("Edit log: no pending operations")
            self._edit_log_lbl.setStyleSheet("color: #6c6f85; font-size: 10px;")
        else:
            ops_str = "operation" if count == 1 else "operations"
            detail = ""
            if descriptions:
                shown = descriptions[:5]
                detail = "\n  " + "\n  ".join(f"- {d}" for d in shown)
                if len(descriptions) > 5:
                    detail += f"\n  ... and {len(descriptions) - 5} more"
            self._edit_log_lbl.setText(
                f"Edit log: {count} pending {ops_str}{detail}"
            )
            self._edit_log_lbl.setStyleSheet("color: #ffa040; font-size: 10px;")

    def set_rejection_summary(
        self,
        total: int,
        counts: dict,
        reasons: Optional[List[str]] = None,
    ) -> None:
        """
        Update the filter-group summary label and reason combo.
        """
        n_reject = sum(counts.values())
        n_ok = total - n_reject

        lines = [f"{n_ok} accepted   {n_reject} rejected   total {total}"]
        for reason, cnt in sorted(counts.items()):
            lines.append(f"  {cnt}  {reason}")
        self._summary_lbl.setText("\n".join(lines))

        # Rebuild reason combo
        self._reason_combo.blockSignals(True)
        prev = self._reason_combo.currentText()
        self._reason_combo.clear()
        self._reason_combo.addItem("All reasons")
        for r in (reasons or sorted(counts.keys())):
            self._reason_combo.addItem(r)
        idx = self._reason_combo.findText(prev)
        if idx >= 0:
            self._reason_combo.setCurrentIndex(idx)
        self._reason_combo.blockSignals(False)

    def get_load_options(self) -> LoadOptions:
        """Return a :class:`LoadOptions` reflecting the current UI selections."""
        _delim_map = {
            0: "auto", 1: ",", 2: ";", 3: "\t", 4: "|", 5: " ",
        }
        _decimal_map = {0: "auto", 1: ".", 2: ","}
        _enc_map = {
            0: "auto", 1: "utf-8-sig", 2: "utf-8", 3: "latin-1", 4: "cp1252",
        }
        sheet = (
            self._sheet_combo.currentText()
            if self._sheet_combo.isVisible() and self._sheet_combo.count() > 0
            else None
        )
        return LoadOptions(
            delimiter  = _delim_map.get(self._delim_combo.currentIndex(), "auto"),
            decimal    = _decimal_map.get(self._decimal_combo.currentIndex(), "auto"),
            encoding   = _enc_map.get(self._enc_combo.currentIndex(), "auto"),
            sheet_name = sheet,
            header_row = self._header_spin.value(),
        )

    def set_load_options(self, options: LoadOptions) -> None:
        """Restore the UI to match a previously saved :class:`LoadOptions`."""
        _delim_rev = {"auto": 0, ",": 1, ";": 2, "\t": 3, "|": 4, " ": 5}
        _dec_rev   = {"auto": 0, ".": 1, ",": 2}
        _enc_rev   = {"auto": 0, "utf-8-sig": 1, "utf-8": 2, "latin-1": 3, "cp1252": 4}

        self._delim_combo.setCurrentIndex(_delim_rev.get(options.delimiter, 0))
        self._decimal_combo.setCurrentIndex(_dec_rev.get(options.decimal, 0))
        self._enc_combo.setCurrentIndex(_enc_rev.get(options.encoding, 0))
        self._header_spin.setValue(options.header_row)

        if options.sheet_name and self._sheet_combo.isVisible():
            idx = self._sheet_combo.findText(options.sheet_name)
            if idx >= 0:
                self._sheet_combo.setCurrentIndex(idx)

    def set_target_column(self, col_name: str) -> None:
        """Pre-fill the target column box (called when user clicks table header)."""
        idx = self._col_combo.findText(col_name)
        if idx >= 0:
            self._col_combo.setCurrentIndex(idx)
        else:
            self._col_combo.setEditText(col_name)

    def _get_target_col(self) -> str:
        """Return the currently selected/typed target column name."""
        return self._col_combo.currentText().strip()

    # ── Signal handlers ───────────────────────────────────────────────────────

    def _on_reload_clicked(self) -> None:
        opts = self.get_load_options()
        self.reload_requested.emit(opts.to_dict())

    def _on_filter_toggle(self) -> None:
        btn_id = self._filter_btn_grp.checkedId()
        mode_map = {0: "all", 1: "ok", 2: "rejected"}
        mode = mode_map.get(btn_id, "all")
        reason = ""
        if btn_id == 2:  # Rejected
            reason_text = self._reason_combo.currentText()
            if reason_text != "All reasons":
                reason = reason_text
        self.filter_changed.emit(mode, reason)

    def _on_rename_clicked(self) -> None:
        old = self._get_target_col()
        if not old:
            QMessageBox.information(
                self, "Rename Column",
                "Select or type the column name to rename in the 'Target column' box above."
            )
            return
        from PySide6.QtWidgets import QInputDialog, QLineEdit
        new_name, ok = QInputDialog.getText(
            self, "Rename Column",
            f"New name for  '{old}':",
            QLineEdit.Normal, old,
        )
        new_name = new_name.strip()
        if ok and new_name and new_name != old:
            self.col_renamed_from_tools.emit(old, new_name)

    def _on_drop_clicked(self) -> None:
        col = self._get_target_col()
        if not col:
            QMessageBox.information(
                self, "Drop Column",
                "Select or type the column name to drop in the 'Target column' box above."
            )
            return
        reply = QMessageBox.question(
            self,
            "Drop Column",
            f"Remove column  '{col}'  from the working dataset?\n\n"
            "This is recorded in the edit log and can be undone via 'Reset to File'.",
            QMessageBox.Yes | QMessageBox.Cancel,
        )
        if reply == QMessageBox.Yes:
            self.col_dropped_from_tools.emit(col)

    def _on_fill_clicked(self) -> None:
        col = self._get_target_col()
        if not col:
            QMessageBox.information(
                self, "Fill Empty Cells",
                "Select or type the column name in the 'Target column' box above."
            )
            return
        dlg = _FillEmptyDialog(col, self)
        if dlg.exec() == QDialog.Accepted:
            self.fill_col_requested.emit(col, dlg.get_method(), dlg.get_value())

    def _on_set_type_clicked(self) -> None:
        col = self._get_target_col()
        if not col:
            QMessageBox.information(
                self, "Set Type",
                "Select or type the column name in the 'Target column' box above."
            )
            return
        dtype_map = {
            0: "numeric", 1: "int", 2: "text", 3: "bool",
        }
        dtype = dtype_map.get(self._type_combo.currentIndex(), "numeric")
        self.set_dtype_requested.emit(col, dtype)

    def _on_apply_clicked(self) -> None:
        reply = QMessageBox.question(
            self,
            "Apply to Study",
            "Apply the current edited dataset to the surrogate model?\n\n"
            "This will:\n"
            "  - Save the edit log to the session file\n"
            "  - Rebuild the surrogate from the edited data\n\n"
            "Previously committed edits are not affected.",
            QMessageBox.Yes | QMessageBox.Cancel,
        )
        if reply == QMessageBox.Yes:
            self.apply_requested.emit()

    def _on_reset_clicked(self) -> None:
        if self._edit_log_count == 0:
            QMessageBox.information(
                self, "Reset to File",
                "No pending edits to reset.  The table already shows the raw file."
            )
            return
        reply = QMessageBox.question(
            self,
            "Reset to File",
            f"Discard all {self._edit_log_count} pending edit(s) and reload the raw file?\n\n"
            "Previously applied edits (committed to the study) are not affected.",
            QMessageBox.Yes | QMessageBox.Cancel,
        )
        if reply == QMessageBox.Yes:
            self.reset_requested.emit()
