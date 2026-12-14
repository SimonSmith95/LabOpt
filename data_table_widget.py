"""
data_table_widget.py
====================
Centre-panel widget for the Data Workshop tab.

Displays the loaded (and optionally edited) DataFrame in a scrollable,
editable table with a leading **Status** column that shows, per row, whether
that row will be accepted as a training trial or rejected (and why).

Architecture
------------
``DataTableModel``
    ``QAbstractTableModel`` that owns the DataFrame and the skip-log.
    Column layout: ``[Row #]  [Status]  [data_col_0]  [data_col_1]  …``
    Data columns are editable; Row # and Status are read-only.

``DataTableWidget``
    ``QWidget`` that hosts a ``QTableView`` backed by ``DataTableModel``,
    plus a pagination footer and a column-header context menu (Rename /
    Drop / Set Type).

Signals emitted by ``DataTableWidget``
---------------------------------------
``cell_edited(row_idx: int, col_name: str, new_value: object)``
    Emitted whenever the user confirms a cell edit.  The host (main_window)
    receives this and pushes a ``set_cell`` op to the edit log.

``col_renamed(old_name: str, new_name: str)``
    Emitted when the user renames a column.

``col_dropped(col_name: str)``
    Emitted when the user drops a column via the context menu.

``col_type_changed(col_name: str, dtype: str)``
    Emitted when the user changes the inferred type of a column.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from PySide6.QtCore import (
    QAbstractTableModel,
    QModelIndex,
    Qt,
    Signal,
)
from PySide6.QtGui import QBrush, QColor, QFont,QAction
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMenu,
    QPushButton,
    QSizePolicy,
    QTableView,
    QVBoxLayout,
    QWidget,
)

# ── Colour variables (Catppuccin Mocha by default; call set_table_theme to swap) ──
# Python resolves these names at *call time* inside the model's data() method,
# so reassigning them via set_table_theme() immediately affects all future repaints
# without any other changes — same technique used in design_space_widget.py.
_COL_OK_FG        = QColor("#cdd6f4")   # normal text
_COL_OK_BG        = QColor("#1e1e2e")   # normal background
_COL_OK_ALT_BG    = QColor("#24243e")   # alternating normal row
_COL_WARN_BG      = QColor("#3d2000")   # rejected row background (amber-dark)
_COL_WARN_FG      = QColor("#ffa040")   # rejected row text (amber)
_COL_STATUS_COL   = QColor("#2a2a3e")   # status column background (slightly lighter)
_COL_ROWNUM_COL   = QColor("#181825")   # row-number column background


def set_table_theme(dark: bool) -> None:
    """
    Switch all DataTableWidget colour globals to dark (Catppuccin Mocha) or
    light (Catppuccin Latte).

    Call from ``MainWindow._apply_theme()`` **before** triggering any repaints
    so every subsequent ``data(… BackgroundRole / ForegroundRole …)`` call picks
    up the new palette automatically.
    """
    global _COL_OK_FG, _COL_OK_BG, _COL_OK_ALT_BG
    global _COL_WARN_BG, _COL_WARN_FG, _COL_STATUS_COL, _COL_ROWNUM_COL
    if dark:
        _COL_OK_FG        = QColor("#cdd6f4")
        _COL_OK_BG        = QColor("#1e1e2e")
        _COL_OK_ALT_BG    = QColor("#24243e")
        _COL_WARN_BG      = QColor("#3d2000")
        _COL_WARN_FG      = QColor("#ffa040")
        _COL_STATUS_COL   = QColor("#2a2a3e")
        _COL_ROWNUM_COL   = QColor("#181825")
    else:                                       # Catppuccin Latte (light)
        _COL_OK_FG        = QColor("#4c4f69")
        _COL_OK_BG        = QColor("#eff1f5")
        _COL_OK_ALT_BG    = QColor("#e6e9ef")
        _COL_WARN_BG      = QColor("#fef3c7")   # light amber
        _COL_WARN_FG      = QColor("#92400e")   # dark amber text
        _COL_STATUS_COL   = QColor("#e6e9ef")
        _COL_ROWNUM_COL   = QColor("#ccd0da")

# Status display text per rejection reason
_STATUS_ICONS: Dict[str, str] = {
    "ok":                "✓ OK",
    "Missing objective":  "⚠ No objective",
    "Missing parameter":  "⚠ No parameter",
    "Duplicate":          "⚠ Duplicate",
    "no_study":           "– No study",
}

# Number of rows rendered per page
_PAGE_SIZE = 200


# ── DataTableModel ────────────────────────────────────────────────────────────

class DataTableModel(QAbstractTableModel):
    """
    QAbstractTableModel that wraps a pandas DataFrame and a skip-log dict.

    Columns
    -------
    0        → "Row #"   (read-only, 1-based index from original file)
    1        → "Status"  (read-only, computed from skip_log)
    2 … N+1  → data columns (editable)

    The model only renders the current *page* (rows ``page_start`` to
    ``page_start + page_size``) for performance on large datasets.  The host
    widget manages pagination and calls :meth:`set_page`.

    Parameters
    ----------
    df
        The DataFrame to display.
    skip_log_map
        Dict mapping **1-based** row numbers to their rejection reason string.
        E.g. ``{3: "Missing objective", 7: "Duplicate"}``.
        Rows not in this dict are shown as "✓ OK".
        When ``None``, the status column shows "– No study" for all rows.
    page_start
        0-based index of the first row on the current page.
    page_size
        Number of rows to show on one page.
    filter_mode
        ``"all"``      → show all rows
        ``"ok"``       → show only accepted rows
        ``"rejected"`` → show only rejected rows
    filter_reason
        When non-empty, further restrict *rejected* rows to only those whose
        reason contains this string (case-insensitive).
    """

    def __init__(
        self,
        df: Optional[pd.DataFrame] = None,
        skip_log_map: Optional[Dict[int, str]] = None,
        page_start: int = 0,
        page_size: int = _PAGE_SIZE,
        filter_mode: str = "all",
        filter_reason: str = "",
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._df: pd.DataFrame = df if df is not None else pd.DataFrame()
        self._skip_map: Optional[Dict[int, str]] = skip_log_map  # 1-based row → reason
        self._page_start = page_start
        self._page_size  = page_size
        self._filter_mode   = filter_mode
        self._filter_reason = filter_reason.lower()

        # Build filtered row-index list
        self._filtered_indices: List[int] = []
        self._rebuild_filter()

    # ── Filter / page management ──────────────────────────────────────────────

    def _rebuild_filter(self) -> None:
        """Recompute which rows are visible under the current filter."""
        total = len(self._df)
        indices: List[int] = []
        for i in range(total):
            row_1based = i + 1
            reason = (self._skip_map or {}).get(row_1based, "ok") if self._skip_map is not None else "ok"
            if self._filter_mode == "ok" and reason != "ok":
                continue
            if self._filter_mode == "rejected" and reason == "ok":
                continue
            if self._filter_reason and self._filter_mode in ("all", "rejected"):
                if reason == "ok" and self._filter_mode == "rejected":
                    continue
                if reason != "ok" and self._filter_reason not in reason.lower():
                    continue
            indices.append(i)
        self._filtered_indices = indices

    def set_data(
        self,
        df: pd.DataFrame,
        skip_log_map: Optional[Dict[int, str]],
    ) -> None:
        """Replace the DataFrame and skip-log, then reset the view."""
        self.beginResetModel()
        self._df = df
        self._skip_map = skip_log_map
        self._page_start = 0
        self._rebuild_filter()
        self.endResetModel()

    def set_filter(self, mode: str, reason: str = "") -> None:
        """Update filter and reset to page 0."""
        self.beginResetModel()
        self._filter_mode   = mode
        self._filter_reason = reason.lower()
        self._page_start    = 0
        self._rebuild_filter()
        self.endResetModel()

    def set_page(self, page_start: int) -> None:
        """Jump to a new page start."""
        self.beginResetModel()
        self._page_start = max(0, page_start)
        self.endResetModel()

    # ── Counts (used by pagination widget) ───────────────────────────────────

    @property
    def total_filtered(self) -> int:
        return len(self._filtered_indices)

    @property
    def total_rows(self) -> int:
        return len(self._df)

    @property
    def page_start(self) -> int:
        return self._page_start

    @property
    def page_size(self) -> int:
        return self._page_size

    def _current_page_indices(self) -> List[int]:
        """Return df row indices for the current page."""
        return self._filtered_indices[self._page_start: self._page_start + self._page_size]

    # ── QAbstractTableModel interface ─────────────────────────────────────────

    def rowCount(self, parent: QModelIndex = QModelIndex()) -> int:
        if parent.isValid():
            return 0
        return len(self._current_page_indices())

    def columnCount(self, parent: QModelIndex = QModelIndex()) -> int:
        if parent.isValid():
            return 0
        return len(self._df.columns) + 2  # Row# + Status + data cols

    def _df_col_index(self, model_col: int) -> int:
        """Map model column index to DataFrame column index (0-based)."""
        return model_col - 2  # subtract Row# and Status columns

    def _page_row_to_df_row(self, page_row: int) -> int:
        """Map page row (0-based) to df row (0-based)."""
        indices = self._current_page_indices()
        if page_row < len(indices):
            return indices[page_row]
        return -1

    def data(self, index: QModelIndex, role: int = Qt.DisplayRole) -> Any:
        if not index.isValid():
            return None

        page_row = index.row()
        model_col = index.column()
        df_row = self._page_row_to_df_row(page_row)
        if df_row < 0:
            return None

        row_1based = df_row + 1

        # Determine status
        if self._skip_map is None:
            status_key = "no_study"
            reason_str = ""
        else:
            reason_str = self._skip_map.get(row_1based, "ok")
            status_key = reason_str if reason_str != "ok" else "ok"

        is_rejected = (status_key != "ok" and status_key != "no_study")

        # ── Background colour ──────────────────────────────────────────────
        if role == Qt.BackgroundRole:
            if model_col == 0:
                return QBrush(_COL_ROWNUM_COL)
            if model_col == 1:
                return QBrush(_COL_STATUS_COL)
            if is_rejected:
                return QBrush(_COL_WARN_BG)
            # Alternating rows for accepted
            if page_row % 2 == 1:
                return QBrush(_COL_OK_ALT_BG)
            return QBrush(_COL_OK_BG)

        # ── Foreground colour ──────────────────────────────────────────────
        if role == Qt.ForegroundRole:
            if is_rejected:
                return QBrush(_COL_WARN_FG)
            return QBrush(_COL_OK_FG)

        # ── Tooltip ───────────────────────────────────────────────────────
        if role == Qt.ToolTipRole:
            if model_col == 1 and is_rejected:
                return reason_str
            return None

        # ── Font (bold for status when rejected) ─────────────────────────
        if role == Qt.FontRole:
            if model_col == 1 and is_rejected:
                f = QFont()
                f.setBold(True)
                return f
            return None

        # ── Display / Edit data ────────────────────────────────────────────
        if role in (Qt.DisplayRole, Qt.EditRole):
            if model_col == 0:
                return str(row_1based)
            if model_col == 1:
                return _STATUS_ICONS.get(status_key, f"⚠ {status_key}")
            # Data column
            df_col_idx = self._df_col_index(model_col)
            if 0 <= df_col_idx < len(self._df.columns):
                val = self._df.iloc[df_row, df_col_idx]
                if pd.isna(val):
                    return "" if role == Qt.DisplayRole else None
                return str(val) if role == Qt.DisplayRole else val

        return None

    def setData(
        self, index: QModelIndex, value: Any, role: int = Qt.EditRole
    ) -> bool:
        if not index.isValid() or role != Qt.EditRole:
            return False
        model_col = index.column()
        if model_col < 2:
            return False  # Row# and Status are read-only

        df_col_idx = self._df_col_index(model_col)
        if df_col_idx < 0 or df_col_idx >= len(self._df.columns):
            return False

        df_row = self._page_row_to_df_row(index.row())
        if df_row < 0:
            return False

        col_name = self._df.columns[df_col_idx]
        # Try to coerce to the column's dtype
        try:
            if pd.api.types.is_numeric_dtype(self._df[col_name]):
                value = float(value) if value not in ("", None) else float("nan")
        except (TypeError, ValueError):
            pass

        self._df.iat[df_row, df_col_idx] = value
        self.dataChanged.emit(index, index, [Qt.DisplayRole, Qt.EditRole])
        return True

    def flags(self, index: QModelIndex) -> Qt.ItemFlag:
        if not index.isValid():
            return Qt.NoItemFlags
        base = Qt.ItemIsEnabled | Qt.ItemIsSelectable
        if index.column() >= 2:
            base |= Qt.ItemIsEditable
        return base

    def headerData(
        self, section: int, orientation: Qt.Orientation, role: int = Qt.DisplayRole
    ) -> Any:
        if orientation == Qt.Horizontal and role == Qt.DisplayRole:
            if section == 0:
                return "Row #"
            if section == 1:
                return "Status"
            df_col_idx = self._df_col_index(section)
            if 0 <= df_col_idx < len(self._df.columns):
                return str(self._df.columns[df_col_idx])
        if orientation == Qt.Vertical and role == Qt.DisplayRole:
            return ""   # suppress row headers
        return None

    # ── Accessors for the host widget ─────────────────────────────────────────

    def get_dataframe(self) -> pd.DataFrame:
        """Return the current (possibly edited) DataFrame."""
        return self._df

    def get_df_col_name(self, model_col: int) -> Optional[str]:
        """Return the DataFrame column name for a model column index."""
        df_col_idx = self._df_col_index(model_col)
        if 0 <= df_col_idx < len(self._df.columns):
            return str(self._df.columns[df_col_idx])
        return None

    def get_df_row(self, page_row: int) -> int:
        """Return the 0-based df row for a page row index."""
        return self._page_row_to_df_row(page_row)

    def rejection_counts(self) -> Dict[str, int]:
        """Return {reason: count} for all rejected rows in the full df."""
        counts: Dict[str, int] = {}
        if self._skip_map is None:
            return counts
        for _row, reason in self._skip_map.items():
            if reason and reason != "ok":
                counts[reason] = counts.get(reason, 0) + 1
        return counts

    def rename_column(self, old_name: str, new_name: str) -> bool:
        """Rename a column in the backing DataFrame."""
        if old_name not in self._df.columns:
            return False
        if new_name in self._df.columns:
            return False
        self.beginResetModel()
        self._df = self._df.rename(columns={old_name: new_name})
        self.endResetModel()
        return True

    def drop_column(self, col_name: str) -> bool:
        """Drop a column from the backing DataFrame."""
        if col_name not in self._df.columns:
            return False
        self.beginResetModel()
        self._df = self._df.drop(columns=[col_name])
        self.endResetModel()
        return True


# ── DataTableWidget ───────────────────────────────────────────────────────────

class DataTableWidget(QWidget):
    """
    Centre-panel editable data table with status column and pagination.

    Signals
    -------
    cell_edited(row_idx, col_name, new_value)
        Emitted when the user confirms a cell edit (row_idx is 0-based in the
        full, unfiltered DataFrame).
    col_renamed(old_name, new_name)
        Emitted when a column is renamed via the context menu.
    col_dropped(col_name)
        Emitted when a column is dropped via the context menu.
    col_type_changed(col_name, dtype)
        Emitted when the user changes a column's inferred type.
    """

    cell_edited      = Signal(int, str, object)
    col_renamed      = Signal(str, str)
    col_dropped      = Signal(str)
    col_type_changed = Signal(str, str)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._model = DataTableModel(parent=self)
        self._build_ui()
        self._connect_signals()

    # ── UI construction ───────────────────────────────────────────────────────

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)

        # ── Title / status bar ────────────────────────────────────────────────
        title_row = QHBoxLayout()
        self._title_lbl = QLabel("Data Workshop")
        self._title_lbl.setStyleSheet(
            "font-size: 13px; font-weight: bold; color: #cdd6f4;"
        )
        title_row.addWidget(self._title_lbl)
        title_row.addStretch()

        self._status_lbl = QLabel("")
        self._status_lbl.setStyleSheet("font-size: 11px; color: #6c6f85;")
        title_row.addWidget(self._status_lbl)
        layout.addLayout(title_row)

        # ── Warnings banner (hidden by default) ───────────────────────────────
        self._warn_lbl = QLabel("")
        self._warn_lbl.setWordWrap(True)
        self._warn_lbl.setStyleSheet(
            "background:#3d2e00; color:#ffc107; padding:6px; "
            "border-radius:4px; border:1px solid #ffc107;"
        )
        self._warn_lbl.hide()
        layout.addWidget(self._warn_lbl)

        # ── Placeholder (shown when no data loaded) ───────────────────────────
        self._placeholder = QLabel(
            "Load a data file from the Data tab to view and edit it here."
        )
        self._placeholder.setAlignment(Qt.AlignCenter)
        self._placeholder.setStyleSheet(
            "color: #6c6f85; font-style: italic; font-size: 12px; padding: 60px;"
        )
        layout.addWidget(self._placeholder)

        # ── Table view ────────────────────────────────────────────────────────
        self._view = QTableView()
        self._view.setModel(self._model)
        self._view.setAlternatingRowColors(False)   # handled by model
        self._view.setSelectionBehavior(QAbstractItemView.SelectItems)
        self._view.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self._view.setEditTriggers(QAbstractItemView.DoubleClicked)
        self._view.verticalHeader().setVisible(False)
        self._view.horizontalHeader().setStretchLastSection(True)
        self._view.horizontalHeader().setContextMenuPolicy(Qt.CustomContextMenu)
        self._view.horizontalHeader().customContextMenuRequested.connect(
            self._on_header_context_menu
        )
        # Fixed-width for Row # and Status
        self._view.horizontalHeader().setSectionResizeMode(
            QHeaderView.Interactive
        )
        self._view.setVisible(False)
        layout.addWidget(self._view, stretch=1)

        # ── Pagination footer ─────────────────────────────────────────────────
        self._page_footer = QWidget()
        page_hl = QHBoxLayout(self._page_footer)
        page_hl.setContentsMargins(0, 0, 0, 0)

        self._prev_btn = QPushButton("◀ Prev")
        self._prev_btn.setFixedWidth(70)
        self._prev_btn.clicked.connect(self._on_prev_page)
        page_hl.addWidget(self._prev_btn)

        self._page_lbl = QLabel("Rows 1–200 of 0")
        self._page_lbl.setAlignment(Qt.AlignCenter)
        self._page_lbl.setStyleSheet("color: #bac2de; font-size: 11px;")
        self._page_lbl.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        page_hl.addWidget(self._page_lbl)

        self._next_btn = QPushButton("Next ▶")
        self._next_btn.setFixedWidth(70)
        self._next_btn.clicked.connect(self._on_next_page)
        page_hl.addWidget(self._next_btn)

        self._page_footer.setVisible(False)
        layout.addWidget(self._page_footer)

    def _connect_signals(self) -> None:
        self._model.dataChanged.connect(self._on_model_data_changed)

    # ── Public API ────────────────────────────────────────────────────────────

    def load_data(
        self,
        df: pd.DataFrame,
        skip_log_map: Optional[Dict[int, str]],
        warnings: Optional[List[str]] = None,
    ) -> None:
        """
        Populate the table with *df* and rejection status from *skip_log_map*.

        Parameters
        ----------
        df
            The edited DataFrame to display.
        skip_log_map
            Dict mapping 1-based row numbers → rejection reason strings.
            ``None`` means "no study configured yet" (shows "– No study").
        warnings
            Optional list of warning strings from DataEditLog.apply() to
            display in the warnings banner.
        """
        self._model.set_data(df, skip_log_map)
        self._placeholder.setVisible(df.empty)
        self._view.setVisible(not df.empty)
        self._page_footer.setVisible(not df.empty)

        if not df.empty:
            # Set comfortable column widths
            self._view.setColumnWidth(0, 55)   # Row #
            self._view.setColumnWidth(1, 130)  # Status
            for c in range(2, self._model.columnCount()):
                self._view.setColumnWidth(c, 110)

        self._update_pagination_ui()
        self._update_status_label()

        if warnings:
            self._warn_lbl.setText("⚠ Edit replay warnings:\n" + "\n".join(f"  • {w}" for w in warnings))
            self._warn_lbl.show()
        else:
            self._warn_lbl.hide()

    def set_filter(self, mode: str, reason: str = "") -> None:
        """Update the row filter.  *mode* ∈ ``{"all", "ok", "rejected"}``."""
        self._model.set_filter(mode, reason)
        self._update_pagination_ui()
        self._update_status_label()

    def get_dataframe(self) -> pd.DataFrame:
        """Return the current (possibly user-edited) DataFrame."""
        return self._model.get_dataframe()

    def set_warnings(self, warnings: List[str]) -> None:
        """Display edit-log replay warnings in the banner."""
        if warnings:
            self._warn_lbl.setText("⚠ Edit replay warnings:\n" + "\n".join(f"  • {w}" for w in warnings))
            self._warn_lbl.show()
        else:
            self._warn_lbl.hide()

    def apply_theme(self, dark: bool) -> None:
        """
        Switch the table to dark (Catppuccin Mocha) or light (Catppuccin Latte).

        Reassigns the module-level colour globals via ``set_table_theme()`` and
        then forces a viewport repaint so all visible cells immediately pick up
        the new palette.  Also updates the inline stylesheets on labels that
        are not covered by the app-level Qt stylesheet.

        Call from ``MainWindow._apply_theme()`` after the global stylesheet has
        been applied.
        """
        set_table_theme(dark)
        # Repaint all visible cells without resetting the model structure
        self._view.viewport().update()

        if dark:
            self._title_lbl.setStyleSheet(
                "font-size: 13px; font-weight: bold; color: #cdd6f4;"
            )
            self._status_lbl.setStyleSheet("font-size: 11px; color: #6c6f85;")
            self._warn_lbl.setStyleSheet(
                "background:#3d2e00; color:#ffc107; padding:6px; "
                "border-radius:4px; border:1px solid #ffc107;"
            )
            self._page_lbl.setStyleSheet("color: #bac2de; font-size: 11px;")
            self._placeholder.setStyleSheet(
                "color: #6c6f85; font-style: italic; font-size: 12px; padding: 60px;"
            )
        else:  # Catppuccin Latte
            self._title_lbl.setStyleSheet(
                "font-size: 13px; font-weight: bold; color: #4c4f69;"
            )
            self._status_lbl.setStyleSheet("font-size: 11px; color: #8c8fa1;")
            self._warn_lbl.setStyleSheet(
                "background:#fef3c7; color:#92400e; padding:6px; "
                "border-radius:4px; border:1px solid #d97706;"
            )
            self._page_lbl.setStyleSheet("color: #5c5f77; font-size: 11px;")
            self._placeholder.setStyleSheet(
                "color: #8c8fa1; font-style: italic; font-size: 12px; padding: 60px;"
            )

    # ── Pagination ────────────────────────────────────────────────────────────

    def _on_prev_page(self) -> None:
        new_start = max(0, self._model.page_start - self._model.page_size)
        self._model.set_page(new_start)
        self._update_pagination_ui()

    def _on_next_page(self) -> None:
        new_start = self._model.page_start + self._model.page_size
        if new_start < self._model.total_filtered:
            self._model.set_page(new_start)
            self._update_pagination_ui()

    def _update_pagination_ui(self) -> None:
        total = self._model.total_filtered
        ps    = self._model.page_start
        psize = self._model.page_size
        first = ps + 1 if total > 0 else 0
        last  = min(ps + psize, total)
        self._page_lbl.setText(f"Rows {first}–{last} of {total}")
        self._prev_btn.setEnabled(ps > 0)
        self._next_btn.setEnabled(ps + psize < total)

    def _update_status_label(self) -> None:
        total    = self._model.total_rows
        filtered = self._model.total_filtered
        counts   = self._model.rejection_counts()
        n_reject = sum(counts.values())
        n_ok     = total - n_reject
        self._status_lbl.setText(
            f"{n_ok} accepted  |  {n_reject} rejected  |  {total} total"
            + (f"  (showing {filtered})" if filtered != total else "")
        )

    # ── Cell edit signal ──────────────────────────────────────────────────────

    def _on_model_data_changed(
        self, top_left: QModelIndex, bottom_right: QModelIndex, roles: list
    ) -> None:
        """Re-emit cell_edited signal when the model data changes via editing."""
        if Qt.EditRole not in roles and Qt.DisplayRole not in roles:
            return
        for row in range(top_left.row(), bottom_right.row() + 1):
            for col in range(top_left.column(), bottom_right.column() + 1):
                if col < 2:
                    continue
                df_row   = self._model.get_df_row(row)
                col_name = self._model.get_df_col_name(col)
                if df_row >= 0 and col_name:
                    val = self._model.get_dataframe().iloc[df_row][col_name]
                    self.cell_edited.emit(df_row, col_name, val)

    # ── Column header context menu ────────────────────────────────────────────

    def _on_header_context_menu(self, pos) -> None:
        """Show a context menu for the clicked column header."""
        logical = self._view.horizontalHeader().logicalIndexAt(pos)
        col_name = self._model.get_df_col_name(logical)
        if col_name is None:
            return  # Row # or Status — no menu

        menu = QMenu(self)
        rename_act = QAction(f"Rename '{col_name}'…", self)
        drop_act   = QAction(f"Drop column '{col_name}'", self)
        type_menu  = menu.addMenu(f"Set type of '{col_name}'")

        num_act  = type_menu.addAction("Numeric (float)")
        int_act  = type_menu.addAction("Integer")
        text_act = type_menu.addAction("Text (categorical)")
        bool_act = type_menu.addAction("Boolean")

        menu.addAction(rename_act)
        menu.addAction(drop_act)

        rename_act.triggered.connect(lambda: self._do_rename_col(col_name))
        drop_act.triggered.connect(lambda: self._do_drop_col(col_name))
        num_act.triggered.connect(lambda: self.col_type_changed.emit(col_name, "numeric"))
        int_act.triggered.connect(lambda: self.col_type_changed.emit(col_name, "int"))
        text_act.triggered.connect(lambda: self.col_type_changed.emit(col_name, "text"))
        bool_act.triggered.connect(lambda: self.col_type_changed.emit(col_name, "bool"))

        menu.exec(self._view.horizontalHeader().mapToGlobal(pos))

    def _do_rename_col(self, old_name: str) -> None:
        new_name, ok = QInputDialog.getText(
            self,
            "Rename Column",
            f"New name for '{old_name}':",
            QLineEdit.Normal,
            old_name,
        )
        new_name = new_name.strip()
        if ok and new_name and new_name != old_name:
            if self._model.rename_column(old_name, new_name):
                self.col_renamed.emit(old_name, new_name)

    def _do_drop_col(self, col_name: str) -> None:
        from PySide6.QtWidgets import QMessageBox
        reply = QMessageBox.question(
            self,
            "Drop Column",
            f"Remove column '{col_name}' from the working dataset?\n\n"
            "This change is recorded in the edit log and can be undone by\n"
            "clicking 'Reset to File' in the Data tab.",
            QMessageBox.Yes | QMessageBox.Cancel,
        )
        if reply == QMessageBox.Yes:
            if self._model.drop_column(col_name):
                self.col_dropped.emit(col_name)
                self._update_status_label()
                self._update_pagination_ui()
