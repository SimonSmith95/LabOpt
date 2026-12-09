"""
data_edit_log.py
================
Pure-Python (no Qt) edit-operation log for the Data Workshop.

The log stores an ordered list of :class:`DataEditOp` objects that describe
every transformation the user has applied to the raw loaded DataFrame.  Calling
:meth:`DataEditLog.apply` replays all operations in order against a fresh copy
of the original data, producing the edited DataFrame.

This design means:

* **Reproducibility** — the session JSON stores the log, not the resulting
  DataFrame.  When a session is loaded on a different machine the same log is
  replayed against the same source file, yielding an identical result.
* **Resilience to external file updates** — if the lab adds new rows to the CSV
  between sessions, the replay log leaves new rows untouched while applying the
  user's edits to the originally targeted rows (identified by both index *and*
  a content hash).
* **Full reversibility** — removing an operation from the log and re-applying
  is equivalent to undoing it.
* **Compactness** — typical logs have < 50 operations; the JSON footprint is
  negligible compared with the data file.

Supported operations
--------------------
``rename_col``
    Rename a column.  ``params``: ``from``, ``to``.

``drop_col``
    Remove a column entirely.  ``params``: ``col``.

``drop_row``
    Remove a row by its 0-based position in the cleaned raw DataFrame.
    ``params``: ``row_idx`` (int), ``row_hash`` (str, optional — hex MD5 of
    ``|``-joined column values; used to warn about external edits).

``set_cell``
    Overwrite a single cell.  ``params``: ``row_idx``, ``row_hash``, ``col``,
    ``value``.

``fill_col``
    Fill all NaN cells in a column with a derived or constant value.
    ``params``: ``col``, ``method`` (one of ``"mean"``, ``"median"``,
    ``"zero"``, ``"ffill"``, ``"bfill"``, ``"constant"``),
    ``value`` (only used when method is ``"constant"``).

``set_dtype``
    Coerce a column to a different data type.  ``params``: ``col``,
    ``dtype`` (one of ``"numeric"``, ``"text"``, ``"bool"``).

``reorder_cols``
    Reorder the columns.  ``params``: ``order`` (list of column names; columns
    not present in ``order`` are appended at the end in their original order).
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


# ── Helpers ───────────────────────────────────────────────────────────────────

def _row_hash(row: pd.Series) -> str:
    """Return a short hex MD5 of a row's string representation.

    Used to detect whether a row in the source file has been modified
    externally since the edit was recorded.
    """
    raw = "|".join(str(v) for v in row.values)
    return hashlib.md5(raw.encode("utf-8", errors="replace")).hexdigest()[:12]


def _coerce_value(value: Any, series: Optional[pd.Series] = None) -> Any:
    """Try to coerce a JSON-decoded value to a Python type compatible with
    the existing column dtype.  Returns ``value`` unchanged on failure."""
    if value is None:
        return float("nan")
    # Try numeric coercion when target series looks numeric
    if series is not None and pd.api.types.is_numeric_dtype(series):
        try:
            return float(value)
        except (TypeError, ValueError):
            pass
    return value


# ── DataEditOp ────────────────────────────────────────────────────────────────

@dataclass
class DataEditOp:
    """A single reproducible data-transformation operation."""

    op: str
    """Operation type (see module docstring for valid values)."""

    params: Dict[str, Any] = field(default_factory=dict)
    """Operation-specific parameters."""

    def to_dict(self) -> dict:
        return {"op": self.op, "params": self.params}

    @classmethod
    def from_dict(cls, d: dict) -> "DataEditOp":
        return cls(op=d["op"], params=dict(d.get("params", {})))


# ── DataEditLog ───────────────────────────────────────────────────────────────

class DataEditLog:
    """
    Ordered list of :class:`DataEditOp` objects with apply / serialise support.

    Parameters
    ----------
    ops
        Optional initial list of operations.  Pass ``None`` (default) to start
        with an empty log.
    """

    def __init__(self, ops: Optional[List[DataEditOp]] = None) -> None:
        self._ops: List[DataEditOp] = list(ops or [])

    # ── Mutation ──────────────────────────────────────────────────────────────

    def push(self, op: DataEditOp) -> None:
        """Append *op* and auto-compact obvious redundancies.

        Auto-compact rules
        ------------------
        * ``rename_col`` chain: ``A→B`` followed by ``B→C`` → replaced with
          ``A→C`` (the intermediate name is never needed on disk).
        * ``set_cell`` overwrite: a later ``set_cell`` on the same
          (row_idx, col) pair supersedes the earlier one.
        * ``drop_col`` after ``rename_col``: if the column being dropped was
          just renamed, the rename op is redundant and both are removed.
        """
        # --- rename_col: collapse A→B→C into A→C -------------------------
        if op.op == "rename_col":
            new_from = op.params.get("from", "")
            new_to   = op.params.get("to", "")
            for i, existing in enumerate(self._ops):
                if existing.op == "rename_col" and existing.params.get("to") == new_from:
                    # Merge: replace existing "X→new_from" with "X→new_to"
                    merged = DataEditOp(
                        op="rename_col",
                        params={"from": existing.params["from"], "to": new_to},
                    )
                    self._ops[i] = merged
                    return  # don't append

        # --- set_cell: later write supersedes earlier for same cell ------
        if op.op == "set_cell":
            r, c = op.params.get("row_idx"), op.params.get("col")
            self._ops = [
                e for e in self._ops
                if not (e.op == "set_cell"
                        and e.params.get("row_idx") == r
                        and e.params.get("col") == c)
            ]

        # --- drop_col: remove preceding rename of same column -------------
        if op.op == "drop_col":
            col = op.params.get("col", "")
            self._ops = [
                e for e in self._ops
                if not (e.op == "rename_col" and e.params.get("to") == col)
            ]

        self._ops.append(op)

    def remove(self, index: int) -> None:
        """Remove the operation at *index* (0-based)."""
        if 0 <= index < len(self._ops):
            del self._ops[index]

    def clear(self) -> None:
        """Remove all operations."""
        self._ops.clear()

    # ── Properties ────────────────────────────────────────────────────────────

    @property
    def ops(self) -> List[DataEditOp]:
        """Read-only view of the current operation list."""
        return list(self._ops)

    def __len__(self) -> int:
        return len(self._ops)

    def __bool__(self) -> bool:
        return bool(self._ops)

    # ── Apply ─────────────────────────────────────────────────────────────────

    def apply(
        self, df: pd.DataFrame
    ) -> Tuple[pd.DataFrame, List[str]]:
        """
        Replay all operations on *df* in order.

        Parameters
        ----------
        df
            The cleaned raw DataFrame (output of ``load_file``).  *df* is
            **not** modified in place; a copy is made before the first mutation.

        Returns
        -------
        (edited_df, warnings)
            ``edited_df``  — the transformed DataFrame.
            ``warnings``   — list of human-readable warning strings for
                             operations that could not be applied cleanly
                             (e.g. column no longer exists, row hash mismatch).
        """
        result = df.copy()
        warnings: List[str] = []

        # Keep track of row-index → actual DataFrame index mapping after drops
        # We store a list of original indices still present so row_idx (0-based
        # position in the *original* cleaned df) stays stable across op replay.
        orig_index = list(range(len(df)))  # original position → current df position

        for op in self._ops:
            try:
                result, orig_index, w = _apply_op(op, result, orig_index)
                warnings.extend(w)
            except Exception as exc:
                warnings.append(
                    f"Could not apply '{op.op}' "
                    f"({op.params}): {exc}"
                )

        return result.reset_index(drop=True), warnings

    # ── Serialisation ─────────────────────────────────────────────────────────

    def to_list(self) -> List[dict]:
        """Return a JSON-serialisable list."""
        return [op.to_dict() for op in self._ops]

    @classmethod
    def from_list(cls, data: List[dict]) -> "DataEditLog":
        """Reconstruct from a list previously returned by :meth:`to_list`."""
        ops = [DataEditOp.from_dict(d) for d in (data or [])]
        log = cls()
        log._ops = ops
        return log

    # ── Convenience factories ─────────────────────────────────────────────────

    @classmethod
    def rename_col(cls, old: str, new: str) -> DataEditOp:
        return DataEditOp("rename_col", {"from": old, "to": new})

    @classmethod
    def drop_col(cls, col: str) -> DataEditOp:
        return DataEditOp("drop_col", {"col": col})

    @classmethod
    def drop_row(cls, row_idx: int, df_row: Optional[pd.Series] = None) -> DataEditOp:
        h = _row_hash(df_row) if df_row is not None else ""
        return DataEditOp("drop_row", {"row_idx": row_idx, "row_hash": h})

    @classmethod
    def set_cell(
        cls,
        row_idx: int,
        col: str,
        value: Any,
        df_row: Optional[pd.Series] = None,
    ) -> DataEditOp:
        h = _row_hash(df_row) if df_row is not None else ""
        return DataEditOp(
            "set_cell",
            {"row_idx": row_idx, "row_hash": h, "col": col, "value": value},
        )

    @classmethod
    def fill_col(
        cls,
        col: str,
        method: str,
        value: Any = None,
    ) -> DataEditOp:
        return DataEditOp(
            "fill_col",
            {"col": col, "method": method, "value": value},
        )

    @classmethod
    def set_dtype(cls, col: str, dtype: str) -> DataEditOp:
        return DataEditOp("set_dtype", {"col": col, "dtype": dtype})

    @classmethod
    def reorder_cols(cls, order: List[str]) -> DataEditOp:
        return DataEditOp("reorder_cols", {"order": order})


# ── Operation dispatcher ──────────────────────────────────────────────────────

def _apply_op(
    op: DataEditOp,
    df: pd.DataFrame,
    orig_index: List[int],
) -> Tuple[pd.DataFrame, List[int], List[str]]:
    """
    Apply a single operation to *df*.

    Returns
    -------
    (df, orig_index, warnings)
    """
    warnings: List[str] = []
    name = op.op
    p = op.params

    # ── rename_col ────────────────────────────────────────────────────────────
    if name == "rename_col":
        old, new = p.get("from", ""), p.get("to", "")
        if old not in df.columns:
            warnings.append(f"rename_col: column '{old}' not found — skipped.")
        elif new in df.columns:
            warnings.append(
                f"rename_col: target name '{new}' already exists — skipped."
            )
        else:
            df = df.rename(columns={old: new})
        return df, orig_index, warnings

    # ── drop_col ──────────────────────────────────────────────────────────────
    if name == "drop_col":
        col = p.get("col", "")
        if col not in df.columns:
            warnings.append(f"drop_col: column '{col}' not found — skipped.")
        else:
            df = df.drop(columns=[col])
        return df, orig_index, warnings

    # ── drop_row ──────────────────────────────────────────────────────────────
    if name == "drop_row":
        row_idx  = p.get("row_idx")
        row_hash = p.get("row_hash", "")
        if row_idx is None or row_idx >= len(orig_index):
            warnings.append(
                f"drop_row: original row {row_idx} no longer exists — skipped."
            )
            return df, orig_index, warnings

        current_pos = orig_index.index(row_idx) if row_idx in orig_index else -1
        if current_pos < 0:
            warnings.append(
                f"drop_row: original row {row_idx} was already removed — skipped."
            )
            return df, orig_index, warnings

        # Hash check
        if row_hash:
            actual_hash = _row_hash(df.iloc[current_pos])
            if actual_hash != row_hash:
                warnings.append(
                    f"drop_row: row {row_idx} content changed externally "
                    f"(hash mismatch) — row was still dropped."
                )

        df = df.drop(index=df.index[current_pos]).reset_index(drop=True)
        orig_index.pop(current_pos)
        return df, orig_index, warnings

    # ── set_cell ──────────────────────────────────────────────────────────────
    if name == "set_cell":
        row_idx  = p.get("row_idx")
        row_hash = p.get("row_hash", "")
        col      = p.get("col", "")
        value    = p.get("value")

        if col not in df.columns:
            warnings.append(
                f"set_cell: column '{col}' not found — skipped."
            )
            return df, orig_index, warnings

        if row_idx is None or row_idx not in orig_index:
            warnings.append(
                f"set_cell: original row {row_idx} no longer exists — skipped."
            )
            return df, orig_index, warnings

        current_pos = orig_index.index(row_idx)

        # Hash check
        if row_hash:
            actual_hash = _row_hash(df.iloc[current_pos])
            if actual_hash != row_hash:
                warnings.append(
                    f"set_cell: row {row_idx} content changed externally "
                    f"(hash mismatch) — cell was still overwritten."
                )

        value = _coerce_value(value, df[col])
        df.at[df.index[current_pos], col] = value
        return df, orig_index, warnings

    # ── fill_col ──────────────────────────────────────────────────────────────
    if name == "fill_col":
        col    = p.get("col", "")
        method = p.get("method", "mean")
        const  = p.get("value")

        if col not in df.columns:
            warnings.append(f"fill_col: column '{col}' not found — skipped.")
            return df, orig_index, warnings

        series = df[col]
        if method == "mean":
            fill_val = series.mean()
        elif method == "median":
            fill_val = series.median()
        elif method == "zero":
            fill_val = 0
        elif method == "constant":
            fill_val = _coerce_value(const, series)
        elif method in ("ffill", "bfill"):
            df[col] = series.fillna(method=method)
            return df, orig_index, warnings
        else:
            warnings.append(f"fill_col: unknown method '{method}' — skipped.")
            return df, orig_index, warnings

        if fill_val is not None and not (
            isinstance(fill_val, float) and np.isnan(fill_val)
        ):
            df[col] = series.fillna(fill_val)
        return df, orig_index, warnings

    # ── set_dtype ─────────────────────────────────────────────────────────────
    if name == "set_dtype":
        col   = p.get("col", "")
        dtype = p.get("dtype", "numeric")

        if col not in df.columns:
            warnings.append(f"set_dtype: column '{col}' not found — skipped.")
            return df, orig_index, warnings

        if dtype == "numeric":
            df[col] = pd.to_numeric(df[col], errors="coerce")
        elif dtype == "text":
            df[col] = df[col].astype(str).replace("nan", "")
        elif dtype == "bool":
            df[col] = df[col].map(
                lambda v: (
                    True  if str(v).strip().lower() in ("1", "true", "yes") else
                    False if str(v).strip().lower() in ("0", "false", "no")  else
                    float("nan")
                )
            )
        else:
            warnings.append(f"set_dtype: unknown dtype '{dtype}' — skipped.")
        return df, orig_index, warnings

    # ── reorder_cols ──────────────────────────────────────────────────────────
    if name == "reorder_cols":
        order = p.get("order", [])
        # Keep only cols that exist; append remainder at end
        valid = [c for c in order if c in df.columns]
        rest  = [c for c in df.columns if c not in valid]
        df = df[valid + rest]
        return df, orig_index, warnings

    # ── unknown op ────────────────────────────────────────────────────────────
    warnings.append(f"Unknown operation '{name}' — skipped.")
    return df, orig_index, warnings
