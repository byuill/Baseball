"""Players tab: searchable table of every player in the league."""
from __future__ import annotations

from PySide6.QtWidgets import (QCheckBox, QComboBox, QHBoxLayout, QLabel, QLineEdit, QPushButton, QSpinBox,
                               QVBoxLayout, QWidget)

from .common import AppState, DataTable
from .player_view import PlayerDialog, player_rows


class PlayersTab(QWidget):
    def __init__(self, app: AppState):
        super().__init__()
        self.app = app
        h = QHBoxLayout()
        self.search = QLineEdit()
        self.search.setPlaceholderText("search name ...")
        self.team = QComboBox()
        self.kind = QComboBox()
        self.kind.addItems(["All players", "Batters", "Pitchers", "Synthetic only"])
        self.pos = QComboBox()
        self.pos.addItems(["Any pos", "C", "1B", "2B", "3B", "SS", "LF", "CF", "RF", "DH", "P", "TWP"])
        self.min_pa = QSpinBox()
        self.min_pa.setRange(0, 3000)
        self.min_pa.setPrefix("min PA/BF ")
        self.rostered = QCheckBox("Rostered only")
        for w in (QLabel("Find:"), self.search, self.team, self.kind, self.pos, self.min_pa, self.rostered):
            h.addWidget(w)
        b = QPushButton("Apply filter")
        b.clicked.connect(self.refresh)
        h.addWidget(b)
        self.search.returnPressed.connect(self.refresh)
        self.table = DataTable()
        self.table.doubleClicked.connect(self.open_player)
        self.count = QLabel()
        v = QVBoxLayout(self)
        v.addLayout(h)
        v.addWidget(self.table)
        v.addWidget(self.count)
        app.league_changed.connect(self.reload)
        app.roster_changed.connect(self.refresh)

    def reload(self):
        lg = self.app.league
        self.team.clear()
        self.team.addItem("All teams", None)
        self.team.addItem("Free agents", "FA")
        if lg:
            for abbr in sorted(lg.teams):
                self.team.addItem(abbr, abbr)
        self.refresh()

    def refresh(self):
        lg = self.app.league
        if lg is None:
            return
        rm = lg.roster_map()
        text = self.search.text().strip().lower()
        team = self.team.currentData()
        kind = self.kind.currentText()
        pos = self.pos.currentText()
        mn = self.min_pa.value()
        ids = []
        for pid, p in lg.players.items():
            if text and text not in p.name.lower():
                continue
            if team == "FA" and pid in rm:
                continue
            if team not in (None, "FA") and rm.get(pid) != team:
                continue
            if self.rostered.isChecked() and pid not in rm:
                continue
            if kind == "Batters" and not p.batting:
                continue
            if kind == "Pitchers" and not p.pitching:
                continue
            if kind == "Synthetic only" and not p.synthetic:
                continue
            if pos != "Any pos" and p.pos != pos:
                continue
            if mn and max(p.pa, p.bf) < mn:
                continue
            ids.append(pid)
        df = player_rows(lg, ids, status_of={pid: rm.get(pid, "FA") for pid in ids})
        if not df.empty:
            df = df.rename(columns={"Status": "Team"})
        self.table.set_df(df)
        self.count.setText(f"{len(ids)} players.  Counting stats (PA, HR, SB, IP...) are Marcel-weighted totals of "
                           f"the stat seasons (most recent season weight 1); rates are from the same weighted totals.")

    def open_player(self):
        pid = self.table.current_value("pid")
        if pid is not None:
            PlayerDialog(self.app, int(pid), self).exec()
