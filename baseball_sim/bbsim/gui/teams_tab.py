"""Teams tab: roster explorer and depth-chart editor."""
from __future__ import annotations

import pandas as pd
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QAbstractItemView, QComboBox, QGroupBox, QHBoxLayout, QLabel, QListWidget,
                               QListWidgetItem, QMessageBox, QPushButton, QSpinBox, QSplitter, QTableWidget,
                               QTabWidget, QVBoxLayout, QWidget)

from ..model.constants import LINEUP_POS
from ..model.depth import build_depth, validate_team
from .common import AppState, DataTable, info_box
from .player_view import PlayerDialog, player_rows


class LineupEditor(QWidget):
    def __init__(self):
        super().__init__()
        self.table = QTableWidget(9, 2)
        self.table.setHorizontalHeaderLabels(["Batter", "Pos"])
        self.table.setColumnWidth(0, 230)
        self.table.setColumnWidth(1, 70)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        up, down = QPushButton("Move up"), QPushButton("Move down")
        up.clicked.connect(lambda: self.move(-1))
        down.clicked.connect(lambda: self.move(1))
        h = QHBoxLayout()
        h.addWidget(up)
        h.addWidget(down)
        h.addStretch()
        v = QVBoxLayout(self)
        v.addWidget(self.table)
        v.addLayout(h)
        self.hitters = []

    def load(self, lineup, hitters, names):
        self.hitters = hitters
        self.names = names
        for r in range(9):
            pc = QComboBox()
            for pid in hitters:
                pc.addItem(names[pid], pid)
            pos = QComboBox()
            pos.addItems(LINEUP_POS)
            if r < len(lineup):
                pid, ps = lineup[r]
                i = pc.findData(pid)
                if i < 0:
                    pc.addItem(names.get(pid, str(pid)), pid)
                    i = pc.count() - 1
                pc.setCurrentIndex(i)
                pos.setCurrentText(ps)
            self.table.setCellWidget(r, 0, pc)
            self.table.setCellWidget(r, 1, pos)

    def lineup(self):
        out = []
        for r in range(9):
            pc, pos = self.table.cellWidget(r, 0), self.table.cellWidget(r, 1)
            if pc is not None and pc.currentData() is not None:
                out.append([int(pc.currentData()), pos.currentText()])
        return out

    def move(self, d):
        r = self.table.currentRow()
        o = r + d
        if r < 0 or o < 0 or o > 8:
            return
        lu = self.lineup()
        lu[r], lu[o] = lu[o], lu[r]
        self.load(lu, self.hitters, self.names)
        self.table.selectRow(o)


class TeamsTab(QWidget):
    def __init__(self, app: AppState):
        super().__init__()
        self.app = app
        top = QHBoxLayout()
        self.team = QComboBox()
        self.team.currentIndexChanged.connect(self.show_team)
        top.addWidget(QLabel("Team:"))
        top.addWidget(self.team)
        self.park_label = QLabel()
        top.addWidget(self.park_label, 1)

        # roster table
        self.table = DataTable()
        self.table.doubleClicked.connect(self.open_player)
        left = QWidget()
        lv = QVBoxLayout(left)
        lv.addWidget(QLabel("Active roster (double-click a player for details; * = synthetic; counts are Marcel-weighted multi-season totals)"))
        lv.addWidget(self.table)
        self.reserve_table = DataTable()
        self.reserve_table.doubleClicked.connect(lambda: self.open_player(table=self.reserve_table))
        lv.addWidget(QLabel("Reserves (40-man, not active)"))
        lv.addWidget(self.reserve_table)
        lv.setStretch(1, 3)
        lv.setStretch(3, 1)

        # depth chart editor
        right = QWidget()
        rv = QVBoxLayout(right)
        lt = QTabWidget()
        self.lu_r, self.lu_l = LineupEditor(), LineupEditor()
        lt.addTab(self.lu_r, "Lineup vs RHP")
        lt.addTab(self.lu_l, "Lineup vs LHP")
        rv.addWidget(lt)
        pg = QGroupBox("Pitching staff (drag to reorder)")
        pgl = QHBoxLayout(pg)
        self.rot = QListWidget()
        self.pen = QListWidget()
        for w in (self.rot, self.pen):
            w.setDragDropMode(QAbstractItemView.InternalMove)
        c1 = QVBoxLayout()
        c1.addWidget(QLabel("Rotation"))
        c1.addWidget(self.rot)
        c2 = QVBoxLayout()
        c2.addWidget(QLabel("Bullpen (best first)"))
        c2.addWidget(self.pen)
        mid = QVBoxLayout()
        b1, b2 = QPushButton("-> bullpen"), QPushButton("<- rotation")
        b1.clicked.connect(lambda: self.move_between(self.rot, self.pen))
        b2.clicked.connect(lambda: self.move_between(self.pen, self.rot))
        mid.addStretch()
        mid.addWidget(b1)
        mid.addWidget(b2)
        mid.addStretch()
        pgl.addLayout(c1)
        pgl.addLayout(mid)
        pgl.addLayout(c2)
        rv.addWidget(pg)
        h = QHBoxLayout()
        h.addWidget(QLabel("Closer:"))
        self.closer = QComboBox()
        h.addWidget(self.closer, 1)
        h.addWidget(QLabel("Setup men = first"))
        self.n_setup = QSpinBox()
        self.n_setup.setRange(0, 4)
        self.n_setup.setValue(2)
        h.addWidget(self.n_setup)
        h.addWidget(QLabel("in bullpen"))
        rv.addLayout(h)
        h2 = QHBoxLayout()
        b_apply, b_auto, b_val = QPushButton("Apply depth chart"), QPushButton("Auto-build"), QPushButton("Validate")
        b_apply.clicked.connect(self.apply)
        b_auto.clicked.connect(self.auto)
        b_val.clicked.connect(self.validate)
        for b in (b_apply, b_auto, b_val):
            h2.addWidget(b)
        rv.addLayout(h2)

        split = QSplitter(Qt.Horizontal)
        split.addWidget(left)
        split.addWidget(right)
        split.setSizes([800, 420])
        lay = QVBoxLayout(self)
        lay.addLayout(top)
        lay.addWidget(split, 1)
        app.league_changed.connect(self.reload)
        app.roster_changed.connect(self.show_team)
        app.settings_changed.connect(lambda: None)

    # ------------------------------------------------------------------
    def reload(self):
        lg = self.app.league
        self.team.blockSignals(True)
        self.team.clear()
        if lg:
            for abbr in sorted(lg.teams):
                t = lg.teams[abbr]
                self.team.addItem(f"{abbr} - {t.name} ({t.division})", abbr)
        self.team.blockSignals(False)
        self.show_team()

    def current(self):
        lg = self.app.league
        abbr = self.team.currentData()
        return (lg.teams.get(abbr) if lg and abbr else None)

    def show_team(self):
        lg = self.app.league
        t = self.current()
        if t is None:
            self.table.set_df(pd.DataFrame())
            self.reserve_table.set_df(pd.DataFrame())
            return
        park = lg.home_park(t.abbr)
        f = park.factors.get("All", {})
        self.park_label.setText(f"  Home park: <b>{park.name}</b> - HR {f.get('hr', 100):.0f}, runs {f.get('runs', 100):.0f}, "
                                f"2B {f.get('2b', 100):.0f}, 3B {f.get('3b', 100):.0f} (100 = neutral), {park.roof}, {park.turf}")
        role = {}
        for k, (pid, pos) in enumerate(t.lineup_R):
            role[pid] = f"#{k + 1} {pos} (vR)"
        for k, (pid, pos) in enumerate(t.lineup_L):
            role.setdefault(pid, f"#{k + 1} {pos} (vL only)")
        for k, pid in enumerate(t.rotation):
            role[pid] = f"SP{k + 1}"
        if t.closer:
            role[t.closer] = "CL"
        for pid in t.setup:
            role[pid] = "SU"
        for pid in t.bullpen:
            role.setdefault(pid, "RP")
        for pid in t.roster:
            role.setdefault(pid, "bench")
        self.table.set_df(player_rows(lg, t.roster, role))
        self.reserve_table.set_df(player_rows(lg, t.reserves))
        names = {pid: f"{lg.players[pid].name} ({lg.players[pid].pos})" for pid in t.roster + t.reserves if pid in lg.players}
        hitters = [pid for pid in t.roster if pid in lg.players and lg.players[pid].pos != "P"]
        self.lu_r.load(t.lineup_R, hitters, names)
        self.lu_l.load(t.lineup_L, hitters, names)
        pitchers = [pid for pid in t.roster if pid in lg.players and lg.players[pid].pos in ("P", "TWP")]
        self.rot.clear()
        self.pen.clear()
        for pid in t.rotation:
            self._item(self.rot, pid, names)
        pen = [pid for pid in t.bullpen if pid != t.closer]
        for pid in pen:
            self._item(self.pen, pid, names)
        for pid in pitchers:
            if pid not in t.rotation and pid not in pen and pid != t.closer:
                self._item(self.pen, pid, names)
        self.closer.clear()
        self.closer.addItem("(none)", None)
        for pid in pitchers:
            self.closer.addItem(names[pid], pid)
        if t.closer:
            self.closer.setCurrentIndex(max(self.closer.findData(t.closer), 0))
        self.n_setup.setValue(len(t.setup) if t.setup else 2)

    @staticmethod
    def _item(w, pid, names):
        it = QListWidgetItem(names.get(pid, str(pid)))
        it.setData(Qt.UserRole, pid)
        w.addItem(it)

    @staticmethod
    def _ids(w):
        return [w.item(i).data(Qt.UserRole) for i in range(w.count())]

    def move_between(self, a, b):
        for it in a.selectedItems():
            a.takeItem(a.row(it))
            b.addItem(it)

    def apply(self):
        t = self.current()
        if t is None:
            return
        t.lineup_R = self.lu_r.lineup()
        t.lineup_L = self.lu_l.lineup()
        t.rotation = self._ids(self.rot)
        closer = self.closer.currentData()
        t.closer = closer
        pen = [p for p in self._ids(self.pen) if p != closer]
        t.bullpen = pen
        t.setup = pen[: self.n_setup.value()]
        t.custom_depth = True
        probs = validate_team(t, self.app.league)
        self.app.mark_roster_changed()
        if probs:
            QMessageBox.warning(self, "Depth chart saved with warnings", "\n".join(probs))

    def auto(self):
        t = self.current()
        if t is None:
            return
        build_depth(t, self.app.league)
        self.app.mark_roster_changed()

    def validate(self):
        t = self.current()
        if t is None:
            return
        probs = validate_team(t, self.app.league)
        info_box(self, "Validation", "\n".join(probs) if probs else "Depth chart looks valid.")

    def open_player(self, *_, table=None):
        table = table or self.table
        pid = table.current_value("pid")
        if pid is not None and self.app.league:
            PlayerDialog(self.app, int(pid), self).exec()
