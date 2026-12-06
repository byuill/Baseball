"""Shared GUI infrastructure: application state, worker threads, table models."""
from __future__ import annotations

import traceback
from typing import Callable, Optional

import pandas as pd
from PySide6.QtCore import (QAbstractTableModel, QModelIndex, QObject, QSortFilterProxyModel, Qt, QThread,
                            Signal)
from PySide6.QtWidgets import (QAbstractItemView, QHeaderView, QMessageBox, QTableView, QWidget)

from ..engine.settings import SimSettings, gui_defaults
from ..model.league import League

RATE_COLS = {"AVG", "OBP", "SLG", "OPS", "wOBA", "BABIP", "ISO", "real AVG", "real OBP", "real SLG",
             "Win%", "Pyth%", "Away Win%", "Home Win%"}
PCT_COLS = {"K%", "BB%", "real K%", "Playoff%", "Division%", "Bye%", "Best record%", "GB%", "LD%", "FB%",
            "PU%", "Pull%", "Cent%", "Oppo%", "Hard%", "HR%", "HBP%"}


class AppState(QObject):
    league_changed = Signal()      # a different league was loaded
    roster_changed = Signal()      # trades, synthetic players, depth chart edits
    settings_changed = Signal()
    results_ready = Signal(object)
    watch_game = Signal(object)    # open a single game in the Pixel Park retro viewer

    def __init__(self):
        super().__init__()
        self.league: Optional[League] = None
        self.league_path = None
        self.settings, self.default_description = gui_defaults()
        self.automatic_defaults = True
        self.dirty = False
        self._ratings = None

    def set_league(self, lg: League, path=None):
        self.league = lg
        self.league_path = path
        self.dirty = False
        self._ratings = None
        if self.automatic_defaults:
            self.use_gui_defaults()
        self.league_changed.emit()

    def mark_roster_changed(self):
        self.dirty = True
        self._ratings = None
        if self.automatic_defaults:
            self.use_gui_defaults()
        self.roster_changed.emit()

    def use_gui_defaults(self):
        self.settings, self.default_description = gui_defaults(self.league)
        self.automatic_defaults = True
        self._ratings = None
        self.settings_changed.emit()

    def set_settings(self, s: SimSettings):
        self.automatic_defaults = False
        self.default_description = "Custom assumptions (preserved when loading leagues)."
        self.settings = s
        self._ratings = None
        self.settings_changed.emit()

    def ratings(self):
        if self._ratings is None and self.league is not None:
            from ..engine.ratings import Ratings
            from ..engine.matchup import MatchupModel
            R = Ratings(self.league, self.settings)
            self._ratings = (R, MatchupModel(R))
        return self._ratings


class Worker(QThread):
    """Run fn(log=, progress=, cancelled=) in a background thread."""
    log = Signal(str)
    progress = Signal(int, int, str)
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, fn: Callable, parent=None):
        super().__init__(parent)
        self.fn = fn
        self._cancel = False

    def cancel(self):
        self._cancel = True

    def run(self):
        try:
            res = self.fn(log=lambda m: self.log.emit(str(m)),
                          progress=lambda a, b, m="": self.progress.emit(int(a), int(b), str(m)),
                          cancelled=lambda: self._cancel)
            self.done.emit(res)
        except Exception:
            self.failed.emit(traceback.format_exc())


def fmt_value(col: str, v) -> str:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return ""
    if isinstance(v, bool):
        return "yes" if v else ""
    if isinstance(v, float):
        if col in PCT_COLS:
            return f"{100 * v:.1f}%"
        if col in RATE_COLS:
            return f"{v:.3f}"
        if abs(v) >= 100:
            return f"{v:.0f}"
        if v == int(v):
            return f"{int(v)}"
        if abs(v) < 1:
            return f"{v:.3f}"
        return f"{v:.2f}"
    return str(v)


class DataFrameModel(QAbstractTableModel):
    def __init__(self, df: Optional[pd.DataFrame] = None, editable: set = frozenset()):
        super().__init__()
        self.df = df if df is not None else pd.DataFrame()
        self.editable = set(editable)

    def set_df(self, df: pd.DataFrame):
        self.beginResetModel()
        self.df = df.reset_index(drop=True) if df is not None else pd.DataFrame()
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.df)

    def columnCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.df.columns)

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid():
            return None
        col = self.df.columns[index.column()]
        v = self.df.iat[index.row(), index.column()]
        if role == Qt.DisplayRole:
            return fmt_value(col, v)
        if role == Qt.EditRole:
            return None if pd.isna(v) else (float(v) if isinstance(v, (int, float)) else str(v))
        if role == Qt.UserRole:  # raw value for sorting
            if isinstance(v, (int, float)) and not pd.isna(v):
                return float(v)
            return str(v)
        if role == Qt.TextAlignmentRole:
            return int(Qt.AlignRight | Qt.AlignVCenter) if isinstance(v, (int, float)) else int(Qt.AlignLeft | Qt.AlignVCenter)
        return None

    def setData(self, index, value, role=Qt.EditRole):
        if role != Qt.EditRole or not index.isValid():
            return False
        col = self.df.columns[index.column()]
        try:
            self.df.iat[index.row(), index.column()] = float(value)
        except (TypeError, ValueError):
            return False
        self.dataChanged.emit(index, index)
        return True

    def flags(self, index):
        f = Qt.ItemIsSelectable | Qt.ItemIsEnabled
        if index.isValid() and self.df.columns[index.column()] in self.editable:
            f |= Qt.ItemIsEditable
        return f

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        if role != Qt.DisplayRole:
            return None
        if orientation == Qt.Horizontal:
            return str(self.df.columns[section]) if section < len(self.df.columns) else None
        return str(section + 1)


class DataTable(QTableView):
    """Sortable table bound to a DataFrame. Hidden columns (e.g. pid) stay in the model."""

    def __init__(self, parent: Optional[QWidget] = None, hidden=("pid",), editable=frozenset()):
        super().__init__(parent)
        self.model_ = DataFrameModel(editable=editable)
        self.proxy = QSortFilterProxyModel(self)
        self.proxy.setSourceModel(self.model_)
        self.proxy.setSortRole(Qt.UserRole)
        self.setModel(self.proxy)
        self.setSortingEnabled(True)
        self.horizontalHeader().setSortIndicator(-1, Qt.AscendingOrder)  # keep the DataFrame's own order
        self.proxy.sort(-1)
        self.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.setAlternatingRowColors(True)
        self.verticalHeader().setDefaultSectionSize(22)
        self.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        self.hidden = set(hidden)

    def set_df(self, df: pd.DataFrame):
        self.model_.set_df(df)
        for i, c in enumerate(self.model_.df.columns):
            self.setColumnHidden(i, c in self.hidden)
        self.resizeColumnsToContents()
        for i in range(len(self.model_.df.columns)):
            if self.columnWidth(i) > 220:
                self.setColumnWidth(i, 220)

    def df(self) -> pd.DataFrame:
        return self.model_.df

    def selected_rows(self) -> list:
        rows = sorted({self.proxy.mapToSource(ix).row() for ix in self.selectionModel().selectedRows()})
        return rows

    def selected_values(self, col: str) -> list:
        df = self.model_.df
        if col not in df.columns:
            return []
        return [df.iloc[r][col] for r in self.selected_rows()]

    def current_value(self, col: str):
        ix = self.currentIndex()
        if not ix.isValid():
            return None
        r = self.proxy.mapToSource(ix).row()
        df = self.model_.df
        return df.iloc[r][col] if col in df.columns else None


def error_box(parent, title: str, text: str):
    QMessageBox.critical(parent, title, text[-4000:])


def info_box(parent, title: str, text: str):
    QMessageBox.information(parent, title, text)
